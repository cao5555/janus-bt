//! Multi-block CFG AArch64 guest frontend (`ARM64 -> IrRegion`).
//!
//! Designed for bidirectional `ARM64 -> x86_64` translation (including macOS 27
//! `arm64`/`arm64e` hints such as `PACIBSP`/`AUTIBSP`/`BTI` and `TPIDRRO_EL0`).

use crate::frontend::GuestFrontend;
use crate::ir::{
    AluBinOp, BasicBlock, CondCode, CondSelOp, FpBinOp, GuestArch, IndexExt, IrInst, IrRegion,
    MemAddr, MemOrder, Operand, SegBase, ShiftKind, SimdBitOp, SimdElem, SysReg, Terminator,
    VecPermOp, VecReduceOp, Width, XmmSrc,
};
use crate::state::{ARM64_REG_SP, EXIT_HALT, EXIT_SYSCALL, EXIT_UNIMPL};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub struct Arm64Frontend;

impl GuestFrontend for Arm64Frontend {
    fn lift_region(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<IrRegion, String> {
        if arch != GuestArch::Arm64 {
            return Err("Arm64Frontend only lifts GuestArch::Arm64".to_string());
        }
        let end_va = base_va + code.len() as u64;
        if entry_va < base_va || entry_va + 4 > end_va {
            return Err(format!(
                "entry_va 0x{entry_va:x} outside code range [0x{base_va:x}, 0x{end_va:x})"
            ));
        }
        if (entry_va & 3) != 0 {
            return Err(format!("entry_va 0x{entry_va:x} is not 4-byte aligned"));
        }

        let read_u32 = |va: u64| -> Option<u32> {
            if va < base_va || va + 4 > end_va || (va & 3) != 0 {
                return None;
            }
            let off = (va - base_va) as usize;
            Some(u32::from_le_bytes(code[off..off + 4].try_into().ok()?))
        };

        // Pass 1: BFS basic-block leader discovery.
        let mut leaders = BTreeSet::new();
        let mut work = VecDeque::new();
        leaders.insert(entry_va);
        work.push_back(entry_va);

        while let Some(bb_start) = work.pop_front() {
            let mut va = bb_start;
            while let Some(w) = read_u32(va) {
                let next_va = va + 4;
                if let Some(target) = decode_b_target(va, w) {
                    if target >= base_va && target + 4 <= end_va && leaders.insert(target) {
                        work.push_back(target);
                    }
                    break;
                }
                if (w & 0xFC00_0000) == 0x9400_0000 {
                    // BL #imm26
                    if next_va + 4 <= end_va && leaders.insert(next_va) {
                        work.push_back(next_va);
                    }
                    break;
                }
                if let Some(target) = decode_cond_target(va, w) {
                    if target >= base_va && target + 4 <= end_va && leaders.insert(target) {
                        work.push_back(target);
                    }
                    if next_va + 4 <= end_va && leaders.insert(next_va) {
                        work.push_back(next_va);
                    }
                    break;
                }
                if (w & 0xFFFF_FC1F) == 0xD65F_0000 // RET
                    || (w & 0xFFFF_FC1F) == 0xD61F_0000 // BR
                    || (w & 0xFFFF_FC1F) == 0xD63F_0000 // BLR
                    || (w & 0xFFE0_001F) == 0xD400_0001 // SVC
                    || (w & 0xFFE0_001F) == 0xD420_0000 // BRK
                    || (w & 0xFFE0_001F) == 0xD440_0000 // HLT
                {
                    break;
                }
                va = next_va;
                if leaders.contains(&va) {
                    break;
                }
            }
        }

        let mut sorted: Vec<u64> = leaders.into_iter().collect();
        sorted.sort();
        if let Some(pos) = sorted.iter().position(|&v| v == entry_va) {
            sorted.remove(pos);
            sorted.insert(0, entry_va);
        }
        let va_to_id: BTreeMap<u64, usize> =
            sorted.iter().enumerate().map(|(i, &va)| (va, i)).collect();

        // Pass 2: Lift basic blocks.
        let mut blocks = Vec::with_capacity(sorted.len());
        for (id, &start_va) in sorted.iter().enumerate() {
            let mut insts = Vec::new();
            let term: Terminator;
            let mut va = start_va;

            loop {
                let Some(w) = read_u32(va) else {
                    term = Terminator::Exit {
                        next_rip: va,
                        reason: EXIT_UNIMPL,
                    };
                    break;
                };
                insts.push(IrInst::GuestPc(va));
                let next_va = va + 4;

                // --- Branches ---
                if let Some(target_va) = decode_b_target(va, w) {
                    term = if let Some(&t) = va_to_id.get(&target_va) {
                        Terminator::Branch { target: t }
                    } else {
                        Terminator::DirectBranchExt { target_va }
                    };
                    break;
                }
                if (w & 0xFC00_0000) == 0x9400_0000 {
                    // BL #imm26
                    let target_va = va.wrapping_add(sign_ext_i64(w & 0x03FF_FFFF, 26) << 2);
                    insts.push(IrInst::Mov {
                        dst: 30,
                        src: Operand::Imm(next_va),
                        width: Width::B64,
                    });
                    term = if let Some(&f) = va_to_id.get(&next_va) {
                        Terminator::DirectCallExt {
                            target_va,
                            ret_va: next_va,
                            fallthrough: f,
                        }
                    } else {
                        Terminator::DirectBranchExt { target_va }
                    };
                    break;
                }
                if (w & 0xFF00_0010) == 0x5400_0000 {
                    // B.cond #imm19
                    let target_va = va.wrapping_add(sign_ext_i64((w >> 5) & 0x7_FFFF, 19) << 2);
                    let cond = w & 0xF;
                    let cc = arm64_cond_to_cc(cond)
                        .ok_or_else(|| format!("unsupported B.cond={cond} at 0x{va:x}"))?;
                    term = match (va_to_id.get(&target_va), va_to_id.get(&next_va)) {
                        (Some(&t), Some(&f)) => Terminator::CondBranch {
                            cc,
                            target: t,
                            fallthrough: f,
                        },
                        _ => Terminator::Exit {
                            next_rip: target_va,
                            reason: EXIT_UNIMPL,
                        },
                    };
                    break;
                }
                if (w & 0x7E00_0000) == 0x3400_0000 {
                    // CBZ / CBNZ
                    let is64 = (w >> 31) != 0;
                    let is_nz = ((w >> 24) & 1) != 0;
                    let rt = (w & 31) as u8;
                    let target_va = va.wrapping_add(sign_ext_i64((w >> 5) & 0x7_FFFF, 19) << 2);
                    term = match (va_to_id.get(&target_va), va_to_id.get(&next_va)) {
                        (Some(&t), Some(&f)) => {
                            if rt == 31 {
                                let always_taken = !is_nz;
                                Terminator::Branch {
                                    target: if always_taken { t } else { f },
                                }
                            } else {
                                Terminator::CbzBranch {
                                    reg: rt,
                                    is_nz,
                                    is64,
                                    target: t,
                                    fallthrough: f,
                                }
                            }
                        }
                        _ => Terminator::Exit {
                            next_rip: target_va,
                            reason: EXIT_UNIMPL,
                        },
                    };
                    break;
                }
                if (w & 0x7E00_0000) == 0x3600_0000 {
                    // TBZ / TBNZ
                    let is_nz = ((w >> 24) & 1) != 0;
                    let bit = (((w >> 31) & 1) << 5) | ((w >> 19) & 0x1F);
                    let rt = (w & 31) as u8;
                    let target_va = va.wrapping_add(sign_ext_i64((w >> 5) & 0x3FFF, 14) << 2);
                    term = match (va_to_id.get(&target_va), va_to_id.get(&next_va)) {
                        (Some(&t), Some(&f)) => {
                            if rt == 31 {
                                Terminator::Branch {
                                    target: if !is_nz { t } else { f },
                                }
                            } else if bit == 63 {
                                insts.push(IrInst::Test {
                                    lhs: rt,
                                    rhs: Operand::Reg(rt),
                                    width: Width::B64,
                                });
                                Terminator::CondBranch {
                                    cc: if is_nz { CondCode::S } else { CondCode::Ns },
                                    target: t,
                                    fallthrough: f,
                                }
                            } else if bit == 31 {
                                insts.push(IrInst::Test {
                                    lhs: rt,
                                    rhs: Operand::Reg(rt),
                                    width: Width::B32,
                                });
                                Terminator::CondBranch {
                                    cc: if is_nz { CondCode::S } else { CondCode::Ns },
                                    target: t,
                                    fallthrough: f,
                                }
                            } else if bit >= 32 {
                                insts.push(IrInst::BitTest {
                                    src: Operand::Reg(rt),
                                    bit: Operand::Imm(bit as u64),
                                    width: Width::B64,
                                });
                                Terminator::CondBranch {
                                    cc: if is_nz { CondCode::B } else { CondCode::Ae },
                                    target: t,
                                    fallthrough: f,
                                }
                            } else {
                                insts.push(IrInst::Test {
                                    lhs: rt,
                                    rhs: Operand::Imm(1u64 << bit),
                                    width: Width::B64,
                                });
                                Terminator::CondBranch {
                                    cc: if is_nz { CondCode::Ne } else { CondCode::E },
                                    target: t,
                                    fallthrough: f,
                                }
                            }
                        }
                        _ => Terminator::Exit {
                            next_rip: target_va,
                            reason: EXIT_UNIMPL,
                        },
                    };
                    break;
                }
                if (w & 0xFFFF_FC1F) == 0xD65F_0000 {
                    // RET [Rn]
                    let rn = ((w >> 5) & 31) as u8;
                    term = Terminator::Arm64Return { reg: rn };
                    break;
                }
                if (w & 0xFFFF_FC1F) == 0xD61F_0000 {
                    // BR Rn
                    let rn = ((w >> 5) & 31) as u8;
                    term = Terminator::IndirectBranch { reg: rn };
                    break;
                }
                if (w & 0xFFFF_FC1F) == 0xD63F_0000 {
                    // BLR Rn
                    let rn = ((w >> 5) & 31) as u8;
                    insts.push(IrInst::Mov {
                        dst: 30,
                        src: Operand::Imm(next_va),
                        width: Width::B64,
                    });
                    term = Terminator::IndirectBranch { reg: rn };
                    break;
                }
                if (w & 0xFFE0_001F) == 0xD400_0001 {
                    // SVC #imm16
                    insts.push(IrInst::Syscall { next_rip: next_va });
                    term = Terminator::Exit {
                        next_rip: next_va,
                        reason: EXIT_SYSCALL,
                    };
                    break;
                }
                if (w & 0xFFE0_001F) == 0xD420_0000 || (w & 0xFFE0_001F) == 0xD440_0000 {
                    // BRK / HLT
                    term = Terminator::Exit {
                        next_rip: va,
                        reason: EXIT_HALT,
                    };
                    break;
                }

                // --- Non-branch instructions ---
                lift_one(va, w, &mut insts)?;

                va = next_va;
                if let Some(&next_bb) = va_to_id.get(&va) {
                    term = Terminator::Branch { target: next_bb };
                    break;
                }
            }

            blocks.push(BasicBlock {
                id,
                start_va,
                insts,
                term,
            });
        }

        Ok(IrRegion {
            arch: GuestArch::Arm64,
            entry_va,
            blocks,
        })
    }
}

fn sign_ext_i64(val: u32, bits: u32) -> u64 {
    let shift = 64 - bits;
    (((val as u64) << shift) as i64 >> shift) as u64
}

fn decode_b_target(va: u64, w: u32) -> Option<u64> {
    if (w & 0xFC00_0000) == 0x1400_0000 {
        Some(va.wrapping_add(sign_ext_i64(w & 0x03FF_FFFF, 26) << 2))
    } else {
        None
    }
}

fn decode_cond_target(va: u64, w: u32) -> Option<u64> {
    if (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7E00_0000) == 0x3400_0000 {
        Some(va.wrapping_add(sign_ext_i64((w >> 5) & 0x7_FFFF, 19) << 2))
    } else if (w & 0x7E00_0000) == 0x3600_0000 {
        Some(va.wrapping_add(sign_ext_i64((w >> 5) & 0x3FFF, 14) << 2))
    } else {
        None
    }
}

fn arm64_cond_to_cc(cond: u32) -> Option<CondCode> {
    match cond & 0xF {
        0 => Some(CondCode::E),
        1 => Some(CondCode::Ne),
        2 => Some(CondCode::Ae),
        3 => Some(CondCode::B),
        4 => Some(CondCode::S),
        5 => Some(CondCode::Ns),
        8 => Some(CondCode::A),
        9 => Some(CondCode::Be),
        10 => Some(CondCode::Ge),
        11 => Some(CondCode::L),
        12 => Some(CondCode::G),
        13 => Some(CondCode::Le),
        _ => None,
    }
}

fn width_of_sf(w: u32) -> Width {
    if (w >> 31) != 0 {
        Width::B64
    } else {
        Width::B32
    }
}

fn mem_addr_base_disp(base: u8, disp: i32) -> MemAddr {
    MemAddr {
        seg: SegBase::None,
        abs_base: None,
        base: Some(base),
        index: None,
        index_ext: IndexExt::None,
        scale: 1,
        disp,
    }
}

/// Emit `Alu3` safely handling `XZR` (reg 31) for `lhs`/`dst` (non-SP context).
fn emit_alu3_xzr(
    insts: &mut Vec<IrInst>,
    op: AluBinOp,
    dst: u8,
    lhs: u8,
    rhs: Operand,
    width: Width,
    set_flags: bool,
) {
    if dst == 31 && !set_flags {
        return;
    }
    if lhs == 31 {
        if set_flags {
            if dst == 31 {
                match op {
                    AluBinOp::Sub => {
                        insts.push(IrInst::Cmp { lhs: 31, rhs, width });
                    }
                    AluBinOp::And => {
                        insts.push(IrInst::Test { lhs: 31, rhs, width });
                    }
                    _ => {
                        insts.push(IrInst::Mov {
                            dst: 31,
                            src: Operand::Imm(0),
                            width,
                        });
                    }
                }
                return;
            }
            insts.push(IrInst::Mov {
                dst,
                src: Operand::Imm(0),
                width,
            });
            insts.push(IrInst::Alu {
                op,
                dst,
                src: rhs,
                width,
                set_flags: true,
            });
            return;
        }
        match op {
            AluBinOp::Add | AluBinOp::Or | AluBinOp::Xor => {
                insts.push(IrInst::Mov {
                    dst,
                    src: rhs,
                    width,
                });
            }
            AluBinOp::Sub => {
                insts.push(IrInst::Mov {
                    dst,
                    src: rhs,
                    width,
                });
                insts.push(IrInst::Neg {
                    dst,
                    width,
                    set_flags: false,
                });
            }
            _ => {
                insts.push(IrInst::Mov {
                    dst,
                    src: Operand::Imm(0),
                    width,
                });
            }
        }
        return;
    }
    if dst == 31 && set_flags {
        match op {
            AluBinOp::Sub => insts.push(IrInst::Cmp { lhs, rhs, width }),
            AluBinOp::And => insts.push(IrInst::Test { lhs, rhs, width }),
            AluBinOp::Add => {
                // ADDS XZR, lhs, rhs (discard value, set flags)
                insts.push(IrInst::Alu3 {
                    op: AluBinOp::Add,
                    dst: 31,
                    lhs,
                    rhs,
                    width,
                    set_flags: true,
                });
            }
            _ => {}
        }
        return;
    }
    insts.push(IrInst::Alu3 {
        op,
        dst,
        lhs,
        rhs,
        width,
        set_flags,
    });
}

fn read_gpr_or_zero(r: u8) -> Operand {
    if r == 31 {
        Operand::Imm(0)
    } else {
        Operand::Reg(r)
    }
}

/// Exact ARMv8 logical immediate decoder (`N`, `imms`, `immr`, `is64`).
fn decode_bitmasks(n: u32, imms: u32, immr: u32, is64: bool) -> Option<u64> {
    let val = (n << 6) | ((!imms) & 0x3F);
    if val == 0 {
        return None;
    }
    let len = 31 - val.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let esize = 1u32 << len;
    if !is64 && esize > 32 {
        return None;
    }
    let welem = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let elem = if esize == 64 {
        welem.rotate_right(r)
    } else {
        let mask = (1u64 << esize) - 1;
        let rot = r % esize;
        ((welem >> rot) | (welem << (esize - rot))) & mask
    };
    let mut out = 0u64;
    let bits = if is64 { 64 } else { 32 };
    let mut pos = 0;
    while pos < bits {
        out |= elem << pos;
        pos += esize;
    }
    Some(out)
}

fn lift_one(va: u64, w: u32, insts: &mut Vec<IrInst>) -> Result<(), String> {
    let rd = (w & 31) as u8;
    let rn = ((w >> 5) & 31) as u8;
    let rm = ((w >> 16) & 31) as u8;
    let ra = ((w >> 10) & 31) as u8;
    let is64 = (w >> 31) != 0;
    let width = width_of_sf(w);

    // 1. HINT (NOP, YIELD, PACIBSP, AUTIBSP, BTI...)
    if (0xD503_201F..=0xD503_2FFF).contains(&w) {
        insts.push(IrInst::Nop);
        return Ok(());
    }

    // 2. DMB / DSB / ISB
    if (w & 0xFFFF_F09F) == 0xD503_309F || (w & 0xFFFF_F0FF) == 0xD503_30DF {
        insts.push(IrInst::Fence);
        return Ok(());
    }

    // 3. MRS Xt, TPIDR_EL0 / TPIDRRO_EL0
    if (w & 0xFFFF_FFE0) == 0xD53B_D040 {
        if rd != 31 {
            insts.push(IrInst::ReadSysReg {
                dst: rd,
                sys: SysReg::TpidrEl0,
            });
        }
        return Ok(());
    }
    if (w & 0xFFFF_FFE0) == 0xD53B_D060 {
        if rd != 31 {
            insts.push(IrInst::ReadSysReg {
                dst: rd,
                sys: SysReg::TpidrroEl0,
            });
        }
        return Ok(());
    }

    // 4. ADR / ADRP
    if (w & 0x1F00_0000) == 0x1000_0000 {
        let op = (w >> 31) != 0;
        let immlo = (w >> 29) & 3;
        let immhi = (w >> 5) & 0x7_FFFF;
        let imm21 = (immhi << 2) | immlo;
        let off = sign_ext_i64(imm21, 21) as i64;
        let addr = if op {
            ((va & !0xFFF) as i64).wrapping_add(off << 12) as u64
        } else {
            (va as i64).wrapping_add(off) as u64
        };
        if rd != 31 {
            insts.push(IrInst::Mov {
                dst: rd,
                src: Operand::Imm(addr),
                width: Width::B64,
            });
        }
        return Ok(());
    }

    // 5. Move wide (MOVZ / MOVN / MOVK)
    if (w & 0x1F80_0000) == 0x1280_0000 {
        if rd == 31 {
            return Ok(());
        }
        let opc = (w >> 29) & 3;
        let hw = (w >> 21) & 3;
        let imm16 = ((w >> 5) & 0xFFFF) as u64;
        let shift = hw * 16;
        if !is64 && hw >= 2 {
            return Err(format!("invalid 32-bit move-wide hw={hw} at 0x{va:x}"));
        }
        match opc {
            2 => {
                // MOVZ
                insts.push(IrInst::Mov {
                    dst: rd,
                    src: Operand::Imm(imm16 << shift),
                    width,
                });
            }
            0 => {
                // MOVN
                let v = !(imm16 << shift);
                let v = if is64 { v } else { v as u32 as u64 };
                insts.push(IrInst::Mov {
                    dst: rd,
                    src: Operand::Imm(v),
                    width,
                });
            }
            3 => {
                // MOVK
                let mask = !(0xFFFFu64 << shift);
                let mask = if is64 { mask } else { mask as u32 as u64 };
                insts.push(IrInst::Alu {
                    op: AluBinOp::And,
                    dst: rd,
                    src: Operand::Imm(mask),
                    width,
                    set_flags: false,
                });
                insts.push(IrInst::Alu {
                    op: AluBinOp::Or,
                    dst: rd,
                    src: Operand::Imm(imm16 << shift),
                    width,
                    set_flags: false,
                });
            }
            _ => return Err(format!("invalid move-wide opc={opc} at 0x{va:x}")),
        }
        return Ok(());
    }

    // 6. ADD/ADDS/SUB/SUBS immediate
    if (w & 0x1F80_0000) == 0x1100_0000 {
        let is_sub = ((w >> 30) & 1) != 0;
        let set_flags = ((w >> 29) & 1) != 0;
        let sh = ((w >> 22) & 1) != 0;
        let imm12 = ((w >> 10) & 0xFFF) as u64;
        let imm = if sh { imm12 << 12 } else { imm12 };
        let op = if is_sub { AluBinOp::Sub } else { AluBinOp::Add };
        if set_flags && rd == 31 {
            if is_sub {
                insts.push(IrInst::Cmp {
                    lhs: rn,
                    rhs: Operand::Imm(imm),
                    width,
                });
            } else {
                insts.push(IrInst::Alu3 {
                    op: AluBinOp::Add,
                    dst: 31,
                    lhs: rn,
                    rhs: Operand::Imm(imm),
                    width,
                    set_flags: true,
                });
            }
        } else if !set_flags && imm == 0 && rd == rn {
            // NOP
        } else if !set_flags && imm == 0 {
            insts.push(IrInst::Mov {
                dst: rd,
                src: Operand::Reg(rn),
                width,
            });
        } else {
            // In ADD/SUB imm, Rn=31 and non-flag Rd=31 mean SP!
            insts.push(IrInst::Alu3 {
                op,
                dst: rd,
                lhs: rn,
                rhs: Operand::Imm(imm),
                width,
                set_flags,
            });
        }
        return Ok(());
    }

    // 7. Logical immediate (AND/ORR/EOR/ANDS)
    if (w & 0x1F80_0000) == 0x1200_0000 {
        let opc = (w >> 29) & 3;
        let n = (w >> 22) & 1;
        let immr = (w >> 16) & 0x3F;
        let imms = (w >> 10) & 0x3F;
        let imm = decode_bitmasks(n, imms, immr, is64)
            .ok_or_else(|| format!("invalid logical imm 0x{w:08x} at 0x{va:x}"))?;
        let (op, set_flags) = match opc {
            0 => (AluBinOp::And, false),
            1 => (AluBinOp::Or, false),
            2 => (AluBinOp::Xor, false),
            3 => (AluBinOp::And, true),
            _ => unreachable!(),
        };
        if opc == 3 && rd == 31 {
            if rn == 31 {
                insts.push(IrInst::Test {
                    lhs: 31,
                    rhs: Operand::Imm(imm),
                    width,
                });
            } else {
                insts.push(IrInst::Test {
                    lhs: rn,
                    rhs: Operand::Imm(imm),
                    width,
                });
            }
        } else {
            emit_alu3_xzr(insts, op, rd, rn, Operand::Imm(imm), width, set_flags);
        }
        return Ok(());
    }

    // 8. ADD/ADDS/SUB/SUBS extended register (e.g. ADD Xd, SP, Xm)
    if (w & 0x1FE0_0000) == 0x0B20_0000 {
        let is_sub = ((w >> 30) & 1) != 0;
        let set_flags = ((w >> 29) & 1) != 0;
        let option = (w >> 13) & 7;
        let imm3 = (w >> 10) & 7;
        let op = if is_sub { AluBinOp::Sub } else { AluBinOp::Add };
        if imm3 == 0 && (option == 3 || option == 7) {
            if set_flags && rd == 31 {
                if is_sub {
                    insts.push(IrInst::Cmp {
                        lhs: rn,
                        rhs: read_gpr_or_zero(rm),
                        width,
                    });
                } else {
                    insts.push(IrInst::Alu3 {
                        op: AluBinOp::Add,
                        dst: 31,
                        lhs: rn,
                        rhs: read_gpr_or_zero(rm),
                        width,
                        set_flags: true,
                    });
                }
            } else {
                insts.push(IrInst::Alu3 {
                    op,
                    dst: rd,
                    lhs: rn,
                    rhs: read_gpr_or_zero(rm),
                    width,
                    set_flags,
                });
            }
            return Ok(());
        }
        if !set_flags && !is_sub && (1..=3).contains(&imm3) && (option == 3 || option == 7) && rm != 31 {
            insts.push(IrInst::Lea {
                dst: rd,
                addr: MemAddr {
                    seg: SegBase::None,
                    abs_base: None,
                    base: Some(rn),
                    index: Some(rm),
                    index_ext: IndexExt::None,
                    scale: 1u8 << imm3,
                    disp: 0,
                },
                width,
            });
            return Ok(());
        }
        if imm3 <= 4 {
            let ext_width = match option & 3 {
                0 => Width::B8,
                1 => Width::B16,
                2 => Width::B32,
                _ => Width::B64,
            };
            let signed_ext = option >= 4;
            insts.push(IrInst::Alu3Ext {
                op,
                dst: rd,
                lhs: rn,
                rhs: rm,
                ext_width,
                signed_ext,
                shift_amt: imm3 as u8,
                width,
                set_flags,
            });
            return Ok(());
        }
        return Err(format!("unsupported ADD/SUB extended option={option} imm3={imm3} at 0x{va:x}"));
    }

    // 9. ADD/ADDS/SUB/SUBS shifted register
    if (w & 0x1F20_0000) == 0x0B00_0000 {
        let is_sub = ((w >> 30) & 1) != 0;
        let set_flags = ((w >> 29) & 1) != 0;
        let shift_type = (w >> 22) & 3;
        let imm6 = (w >> 10) & 0x3F;
        let op = if is_sub { AluBinOp::Sub } else { AluBinOp::Add };

        if imm6 == 0 {
            let rhs = read_gpr_or_zero(rm);
            emit_alu3_xzr(insts, op, rd, rn, rhs, width, set_flags);
            return Ok(());
        }
        if !set_flags && !is_sub && shift_type == 0 && (1..=3).contains(&imm6) && rn != 31 && rm != 31 && rd != 31 {
            insts.push(IrInst::Lea {
                dst: rd,
                addr: MemAddr {
                    seg: SegBase::None,
                    abs_base: None,
                    base: Some(rn),
                    index: Some(rm),
                    index_ext: IndexExt::None,
                    scale: 1u8 << imm6,
                    disp: 0,
                },
                width,
            });
            return Ok(());
        }
        let shift = match shift_type {
            0 => ShiftKind::Lsl,
            1 => ShiftKind::Lsr,
            2 => ShiftKind::Asr,
            _ => return Err(format!("unsupported ADD/SUB shifted type={shift_type} at 0x{va:x}")),
        };
        if rd == 31 && !set_flags {
            return Ok(());
        }
        insts.push(IrInst::Alu3Shifted {
            op,
            dst: rd,
            lhs: rn,
            rhs: rm,
            shift,
            shift_amt: imm6 as u8,
            invert_rhs: false,
            width,
            set_flags,
        });
        return Ok(());
    }

    // 10. Logical shifted register (AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS)
    if (w & 0x1F00_0000) == 0x0A00_0000 {
        let opc = (w >> 29) & 3;
        let n_bit = ((w >> 21) & 1) != 0;
        let shift_type = (w >> 22) & 3;
        let imm6 = (w >> 10) & 0x3F;
        let shift = match shift_type {
            0 => ShiftKind::Lsl,
            1 => ShiftKind::Lsr,
            2 => ShiftKind::Asr,
            _ => ShiftKind::Ror,
        };
        if imm6 == 0 && shift_type == 0 {
            if opc == 1 && !n_bit && rn == 31 {
                // MOV Rd, Rm (ORR Rd, XZR, Rm)
                if rd != 31 {
                    insts.push(IrInst::Mov {
                        dst: rd,
                        src: read_gpr_or_zero(rm),
                        width,
                    });
                }
                return Ok(());
            }
            if opc == 1 && n_bit && rn == 31 {
                // MVN Rd, Rm (ORN Rd, XZR, Rm)
                if rd != 31 {
                    insts.push(IrInst::Mov {
                        dst: rd,
                        src: read_gpr_or_zero(rm),
                        width,
                    });
                    insts.push(IrInst::Not { dst: rd, width });
                }
                return Ok(());
            }
        }
        let (op, set_flags) = match opc {
            0 => (AluBinOp::And, false),
            1 => (AluBinOp::Or, false),
            2 => (AluBinOp::Xor, false),
            3 => (AluBinOp::And, true),
            _ => unreachable!(),
        };
        if rd == 31 && !set_flags {
            return Ok(());
        }
        if imm6 == 0 && !n_bit {
            let rhs = read_gpr_or_zero(rm);
            emit_alu3_xzr(insts, op, rd, rn, rhs, width, set_flags);
        } else {
            insts.push(IrInst::Alu3Shifted {
                op,
                dst: rd,
                lhs: rn,
                rhs: rm,
                shift,
                shift_amt: imm6 as u8,
                invert_rhs: n_bit,
                width,
                set_flags,
            });
        }
        return Ok(());
    }

    // 11. Bitfield (SBFM / BFM / UBFM)
    if (w & 0x1F80_0000) == 0x1300_0000 {
        let opc = (w >> 29) & 3;
        let immr = (w >> 16) & 0x3F;
        let imms = (w >> 10) & 0x3F;
        let bits = if is64 { 64u32 } else { 32u32 };
        if rd == 31 {
            return Ok(());
        }
        match opc {
            2 => {
                // UBFM
                if imms == 7 && immr == 0 {
                    insts.push(IrInst::MovZx {
                        dst: rd,
                        src: read_gpr_or_zero(rn),
                        src_width: Width::B8,
                    });
                } else if imms == 15 && immr == 0 {
                    insts.push(IrInst::MovZx {
                        dst: rd,
                        src: read_gpr_or_zero(rn),
                        src_width: Width::B16,
                    });
                } else if imms == bits - 1 {
                    // LSR Rd, Rn, #immr
                    emit_alu3_xzr(
                        insts,
                        AluBinOp::Shr,
                        rd,
                        rn,
                        Operand::Imm(immr as u64),
                        width,
                        false,
                    );
                } else if imms + 1 == immr {
                    // LSL Rd, Rn, #(bits - immr)
                    emit_alu3_xzr(
                        insts,
                        AluBinOp::Shl,
                        rd,
                        rn,
                        Operand::Imm((bits - immr) as u64),
                        width,
                        false,
                    );
                } else if imms >= immr {
                    // UBFX Rd, Rn, #lsb=immr, #width=(imms-immr+1)
                    let field_w = imms - immr + 1;
                    let mask = if field_w == 64 {
                        u64::MAX
                    } else {
                        (1u64 << field_w) - 1
                    };
                    if immr == 0 {
                        emit_alu3_xzr(insts, AluBinOp::And, rd, rn, Operand::Imm(mask), width, false);
                    } else {
                        emit_alu3_xzr(
                            insts,
                            AluBinOp::Shr,
                            rd,
                            rn,
                            Operand::Imm(immr as u64),
                            width,
                            false,
                        );
                        insts.push(IrInst::Alu {
                            op: AluBinOp::And,
                            dst: rd,
                            src: Operand::Imm(mask),
                            width,
                            set_flags: false,
                        });
                    }
                } else {
                    return Err(format!("unsupported UBFM immr={immr} imms={imms} at 0x{va:x}"));
                }
            }
            0 => {
                // SBFM
                if immr == 0 && imms == 7 {
                    insts.push(IrInst::MovSx {
                        dst: rd,
                        src: read_gpr_or_zero(rn),
                        src_width: Width::B8,
                        dst_width: width,
                    });
                } else if immr == 0 && imms == 15 {
                    insts.push(IrInst::MovSx {
                        dst: rd,
                        src: read_gpr_or_zero(rn),
                        src_width: Width::B16,
                        dst_width: width,
                    });
                } else if immr == 0 && imms == 31 && is64 {
                    insts.push(IrInst::MovSx {
                        dst: rd,
                        src: read_gpr_or_zero(rn),
                        src_width: Width::B32,
                        dst_width: Width::B64,
                    });
                } else if imms == bits - 1 {
                    // ASR Rd, Rn, #immr
                    emit_alu3_xzr(
                        insts,
                        AluBinOp::Sar,
                        rd,
                        rn,
                        Operand::Imm(immr as u64),
                        width,
                        false,
                    );
                } else if imms >= immr {
                    // SBFX Rd, Rn, #lsb=immr, #width=(imms-immr+1)
                    let shl_amt = (bits - 1) - imms;
                    let sar_amt = (bits - 1) - (imms - immr);
                    if shl_amt == 0 {
                        insts.push(IrInst::Mov {
                            dst: rd,
                            src: read_gpr_or_zero(rn),
                            width,
                        });
                    } else {
                        emit_alu3_xzr(
                            insts,
                            AluBinOp::Shl,
                            rd,
                            rn,
                            Operand::Imm(shl_amt as u64),
                            width,
                            false,
                        );
                    }
                    if sar_amt > 0 {
                        insts.push(IrInst::Alu {
                            op: AluBinOp::Sar,
                            dst: rd,
                            src: Operand::Imm(sar_amt as u64),
                            width,
                            set_flags: false,
                        });
                    }
                } else {
                    return Err(format!("unsupported SBFM immr={immr} imms={imms} at 0x{va:x}"));
                }
            }
            _ => return Err(format!("unsupported BFM opc={opc} at 0x{va:x}")),
        }
        return Ok(());
    }

    // 12. EXTR (ROR immediate when rn == rm)
    if (w & 0x7F80_0000) == 0x1380_0000 && rn == rm {
        let lsb = ((w >> 10) & 0x3F) as u64;
        if rd != 31 {
            insts.push(IrInst::Mov {
                dst: rd,
                src: read_gpr_or_zero(rn),
                width,
            });
            insts.push(IrInst::Rotate {
                dst: rd,
                count: Operand::Imm(lsb),
                width,
                left: false,
            });
        }
        return Ok(());
    }

    // 13. MADD / MSUB (including MUL when ra == 31) and SMULH / UMULH
    if (w & 0x7FE0_8000) == 0x1B00_0000 {
        if rd == 31 {
            return Ok(());
        }
        if ra == 31 {
            // MUL Rd, Rn, Rm
            let rhs = read_gpr_or_zero(rm);
            emit_alu3_xzr(insts, AluBinOp::Mul, rd, rn, rhs, width, false);
        } else if rn != 31 && rm != 31 {
            insts.push(IrInst::Madd {
                dst: rd,
                mul_lhs: rn,
                mul_rhs: rm,
                addend: ra,
                width,
            });
        } else {
            insts.push(IrInst::Mov {
                dst: rd,
                src: Operand::Reg(ra),
                width,
            });
        }
        return Ok(());
    }
    if (w & 0x7FE0_8000) == 0x1B00_8000 {
        if rd != 31 {
            insts.push(IrInst::Msub {
                dst: rd,
                mul_lhs: rn,
                mul_rhs: rm,
                minuend: ra,
                width,
            });
        }
        return Ok(());
    }
    if (w & 0xFF60_FC00) == 0x9B40_7C00 {
        if rd != 31 {
            let signed = ((w >> 23) & 1) == 0;
            insts.push(IrInst::MulHigh {
                dst: rd,
                lhs: rn,
                rhs: rm,
                signed,
            });
        }
        return Ok(());
    }
    // SMADDL / SMSUBL / UMADDL / UMSUBL (SMULL/UMULL when ra == 31)
    if (w & 0xFF60_0000) == 0x9B20_0000 {
        if rd != 31 {
            let signed = ((w >> 23) & 1) == 0;
            let negate_prod = ((w >> 15) & 1) != 0;
            let addend = if ra == 31 { None } else { Some(ra) };
            insts.push(IrInst::MulWidenAdd {
                dst: rd,
                mul_lhs: rn,
                mul_rhs: rm,
                addend,
                signed,
                negate_prod,
            });
        }
        return Ok(());
    }

    // 14. Data-processing 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV)
    if (w & 0x7FE0_0000) == 0x1AC0_0000 {
        let opcode = (w >> 10) & 0x3F;
        if rd == 31 {
            return Ok(());
        }
        match opcode {
            2 => insts.push(IrInst::Div3 {
                dst: rd,
                lhs: rn,
                rhs: rm,
                width,
                signed: false,
            }),
            3 => insts.push(IrInst::Div3 {
                dst: rd,
                lhs: rn,
                rhs: rm,
                width,
                signed: true,
            }),
            8 => emit_alu3_xzr(insts, AluBinOp::Shl, rd, rn, read_gpr_or_zero(rm), width, false),
            9 => emit_alu3_xzr(insts, AluBinOp::Shr, rd, rn, read_gpr_or_zero(rm), width, false),
            10 => emit_alu3_xzr(insts, AluBinOp::Sar, rd, rn, read_gpr_or_zero(rm), width, false),
            11 => {
                insts.push(IrInst::Mov {
                    dst: rd,
                    src: read_gpr_or_zero(rn),
                    width,
                });
                insts.push(IrInst::Rotate {
                    dst: rd,
                    count: read_gpr_or_zero(rm),
                    width,
                    left: false,
                });
            }
            _ => return Err(format!("unsupported dp2 opcode={opcode} at 0x{va:x}")),
        }
        return Ok(());
    }

    // 15. Data-processing 1-source (RBIT/REV32/REV64/CLZ)
    if (w & 0x7FFF_E000) == 0x5AC0_0000 {
        let opcode = (w >> 10) & 0x3F;
        if rd == 31 {
            return Ok(());
        }
        match opcode {
            2 | 3 => {
                insts.push(IrInst::Mov {
                    dst: rd,
                    src: read_gpr_or_zero(rn),
                    width,
                });
                insts.push(IrInst::Bswap { dst: rd, width });
            }
            4 => {
                insts.push(IrInst::BitScan {
                    dst: rd,
                    src: read_gpr_or_zero(rn),
                    width,
                    reverse: true,
                    count_zeros: true,
                });
            }
            _ => return Err(format!("unsupported dp1 opcode={opcode} at 0x{va:x}")),
        }
        return Ok(());
    }

    // 16. Conditional select (CSEL / CSINC / CINC / CSET / CSINV / CSNEG)
    if (w & 0x1FE0_0000) == 0x1A80_0000 {
        if rd == 31 {
            return Ok(());
        }
        let op = (w >> 30) & 1;
        let op2 = (w >> 10) & 3;
        let cond = (w >> 12) & 0xF;
        if op == 0 && op2 == 1 && rn == 31 && rm == 31 {
            // CSET Rd, inv(cond)
            let cc = arm64_cond_to_cc(cond ^ 1)
                .ok_or_else(|| format!("unsupported CSET cond={cond} at 0x{va:x}"))?;
            insts.push(IrInst::Mov {
                dst: rd,
                src: Operand::Imm(0),
                width,
            });
            insts.push(IrInst::SetCc { cc, dst: rd });
            return Ok(());
        }
        let cc = arm64_cond_to_cc(cond)
            .ok_or_else(|| format!("unsupported CondSelect cond={cond} at 0x{va:x}"))?;
        let f_op = match (op, op2) {
            (0, 0) => CondSelOp::Plain,
            (0, 1) => CondSelOp::Inc,
            (1, 0) => CondSelOp::Inv,
            (1, 1) => CondSelOp::Neg,
            _ => return Err(format!("unsupported conditional select 0x{w:08x} at 0x{va:x}")),
        };
        insts.push(IrInst::CondSelect {
            dst: rd,
            t_reg: rn,
            f_reg: rm,
            cc,
            width,
            f_op,
        });
        return Ok(());
    }

    // 16b. PC-relative literal loads (GPR & FP/SIMD)
    if (w & 0x3B00_0000) == 0x1800_0000 {
        let opc = (w >> 30) & 3;
        let target = va.wrapping_add(sign_ext_i64((w >> 5) & 0x7_FFFF, 19) << 2);
        let addr = MemAddr {
            seg: SegBase::None,
            abs_base: Some(target),
            base: None,
            index: None,
            index_ext: IndexExt::None,
            scale: 1,
            disp: 0,
        };
        if rd != 31 {
            match opc {
                0 => insts.push(IrInst::Load { dst: rd, addr, width: Width::B32, order: MemOrder::Tso }),
                1 => insts.push(IrInst::Load { dst: rd, addr, width: Width::B64, order: MemOrder::Tso }),
                2 => insts.push(IrInst::MovSx { dst: rd, src: Operand::Mem(addr), src_width: Width::B32, dst_width: Width::B64 }),
                _ => return Err(format!("unsupported GPR literal load opc={opc} at 0x{va:x}")),
            }
        }
        return Ok(());
    }
    if (w & 0x3B00_0000) == 0x1C00_0000 {
        let opc = (w >> 30) & 3;
        let target = va.wrapping_add(sign_ext_i64((w >> 5) & 0x7_FFFF, 19) << 2);
        let elem = match opc {
            0 => SimdElem::F32,
            1 => SimdElem::F64,
            2 => SimdElem::Bits128,
            _ => return Err(format!("unsupported FP literal load opc={opc} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmMov {
            dst: rd,
            src: XmmSrc::Mem(MemAddr {
                seg: SegBase::None,
                abs_base: Some(target),
                base: None,
                index: None,
                index_ext: IndexExt::None,
                scale: 1,
                disp: 0,
            }),
            elem,
        });
        return Ok(());
    }

    // 17. Load/Store Pair GPR (LDP / STP) — mask 0x3E00_0000 checks bit 26 (V=0)
    if (w & 0x3E00_0000) == 0x2800_0000 {
        let mode = (w >> 23) & 3; // 1=post, 2=offset, 3=pre
        let is_load = ((w >> 22) & 1) != 0;
        let is_64 = ((w >> 30) & 2) != 0;
        let step = if is_64 { 8i32 } else { 4i32 };
        let imm7 = (w >> 15) & 0x7F;
        let off = (sign_ext_i64(imm7, 7) as i64 as i32) * step;
        let rt1 = rd;
        let rt2 = ra;
        let pw = if is_64 { Width::B64 } else { Width::B32 };
        if mode == 3 {
            // pre-index: base += off first
            let op = if off >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(off.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        let d1 = if mode == 2 { off } else { 0 };
        let d2 = d1 + step;
        if is_load {
            if rt1 == rn {
                // Guard aliasing: load rt2 before overwriting base rt1!
                if rt2 != 31 {
                    insts.push(IrInst::Load {
                        dst: rt2,
                        addr: mem_addr_base_disp(rn, d2),
                        width: pw,
                        order: MemOrder::Tso,
                    });
                }
                if rt1 != 31 {
                    insts.push(IrInst::Load {
                        dst: rt1,
                        addr: mem_addr_base_disp(rn, d1),
                        width: pw,
                        order: MemOrder::Tso,
                    });
                }
            } else {
                if rt1 != 31 {
                    insts.push(IrInst::Load {
                        dst: rt1,
                        addr: mem_addr_base_disp(rn, d1),
                        width: pw,
                        order: MemOrder::Tso,
                    });
                }
                if rt2 != 31 {
                    insts.push(IrInst::Load {
                        dst: rt2,
                        addr: mem_addr_base_disp(rn, d2),
                        width: pw,
                        order: MemOrder::Tso,
                    });
                }
            }
        } else {
            insts.push(IrInst::Store {
                addr: mem_addr_base_disp(rn, d1),
                src: read_gpr_or_zero(rt1),
                width: pw,
                order: MemOrder::Tso,
            });
            insts.push(IrInst::Store {
                addr: mem_addr_base_disp(rn, d2),
                src: read_gpr_or_zero(rt2),
                width: pw,
                order: MemOrder::Tso,
            });
        }
        if mode == 1 {
            // post-index: base += off after
            let op = if off >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(off.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        return Ok(());
    }

    // 17b. Load/Store Pair FP/SIMD (LDP / STP S/D/Q)
    if (w & 0x3E00_0000) == 0x2C00_0000 {
        let mode = (w >> 23) & 3; // 1=post, 2=offset, 3=pre
        let is_load = ((w >> 22) & 1) != 0;
        let opc = (w >> 30) & 3;
        let (elem, step) = match opc {
            0 => (SimdElem::F32, 4i32),
            1 => (SimdElem::F64, 8i32),
            2 => (SimdElem::Bits128, 16i32),
            _ => return Err(format!("unsupported FP LDP/STP opc={opc} at 0x{va:x}")),
        };
        let imm7 = (w >> 15) & 0x7F;
        let off = (sign_ext_i64(imm7, 7) as i64 as i32) * step;
        let vt1 = rd;
        let vt2 = ra;
        if mode == 3 {
            let op = if off >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(off.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        let d1 = if mode == 2 { off } else { 0 };
        let d2 = d1 + step;
        if is_load {
            insts.push(IrInst::XmmMov {
                dst: vt1,
                src: XmmSrc::Mem(mem_addr_base_disp(rn, d1)),
                elem,
            });
            insts.push(IrInst::XmmMov {
                dst: vt2,
                src: XmmSrc::Mem(mem_addr_base_disp(rn, d2)),
                elem,
            });
        } else {
            insts.push(IrInst::XmmStore {
                addr: mem_addr_base_disp(rn, d1),
                src: vt1,
                elem,
            });
            insts.push(IrInst::XmmStore {
                addr: mem_addr_base_disp(rn, d2),
                src: vt2,
                elem,
            });
        }
        if mode == 1 {
            let op = if off >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(off.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        return Ok(());
    }

    // 17c. Conditional compare (CCMP reg / imm)
    if (w & 0x7FE0_0C10) == 0x7A40_0000 || (w & 0x7FE0_0C10) == 0x7A40_0800 {
        let is_imm = ((w >> 11) & 1) != 0;
        let cond = (w >> 12) & 0xF;
        let cc = arm64_cond_to_cc(cond)
            .ok_or_else(|| format!("unsupported CCMP cond={cond} at 0x{va:x}"))?;
        let rhs = if is_imm {
            Operand::Imm(((w >> 16) & 0x1F) as u64)
        } else {
            read_gpr_or_zero(rm)
        };
        insts.push(IrInst::CondCmp {
            lhs: rn,
            rhs,
            nzcv: (w & 0xF) as u8,
            cc,
            width,
        });
        return Ok(());
    }

    // 18. LDAR / STLR
    if (w & 0x3FFF_FC00) == 0x08DF_FC00 {
        let size = (w >> 30) & 3;
        let lw = size_to_width(size);
        if rd != 31 {
            insts.push(IrInst::Load {
                dst: rd,
                addr: mem_addr_base_disp(rn, 0),
                width: lw,
                order: MemOrder::Acquire,
            });
        }
        return Ok(());
    }
    if (w & 0x3FFF_FC00) == 0x089F_FC00 {
        let size = (w >> 30) & 3;
        let sw = size_to_width(size);
        insts.push(IrInst::Store {
            addr: mem_addr_base_disp(rn, 0),
            src: read_gpr_or_zero(rd),
            width: sw,
            order: MemOrder::Release,
        });
        return Ok(());
    }

    // 19. GPR unsigned-offset LDR / STR / LDRB/H/SB/SH/SW
    if (w & 0x3F00_0000) == 0x3900_0000 {
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let mw = size_to_width(size);
        let disp = (((w >> 10) & 0xFFF) as i32) * (mw.bytes() as i32);
        emit_gpr_ldst(insts, rd, mem_addr_base_disp(rn, disp), mw, opc)?;
        return Ok(());
    }

    // 20. GPR unscaled LDUR / STUR, pre-index, post-index
    if (w & 0x3F20_0000) == 0x3800_0000 {
        let mode = (w >> 10) & 3; // 0=unscaled, 1=post, 3=pre
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let mw = size_to_width(size);
        let simm9 = sign_ext_i64((w >> 12) & 0x1FF, 9) as i64 as i32;
        match mode {
            0 => emit_gpr_ldst(insts, rd, mem_addr_base_disp(rn, simm9), mw, opc)?,
            1 => {
                if opc == 0 {
                    insts.push(IrInst::StorePostIdx {
                        base: rn,
                        src: read_gpr_or_zero(rd),
                        delta: simm9 as i16,
                        width: mw,
                    });
                } else if opc == 1 && rd != 31 {
                    insts.push(IrInst::LoadPostIdx {
                        dst: rd,
                        base: rn,
                        delta: simm9 as i16,
                        width: mw,
                    });
                } else {
                    emit_gpr_ldst(insts, rd, mem_addr_base_disp(rn, 0), mw, opc)?;
                    let op = if simm9 >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
                    insts.push(IrInst::Alu {
                        op,
                        dst: rn,
                        src: Operand::Imm(simm9.unsigned_abs() as u64),
                        width: Width::B64,
                        set_flags: false,
                    });
                }
            }
            3 => {
                let op = if simm9 >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
                insts.push(IrInst::Alu {
                    op,
                    dst: rn,
                    src: Operand::Imm(simm9.unsigned_abs() as u64),
                    width: Width::B64,
                    set_flags: false,
                });
                emit_gpr_ldst(insts, rd, mem_addr_base_disp(rn, 0), mw, opc)?;
            }
            _ => return Err(format!("unsupported GPR ld/st mode={mode} at 0x{va:x}")),
        }
        return Ok(());
    }

    // 21. GPR register-offset LDR / STR
    if (w & 0x3F20_0C00) == 0x3820_0800 {
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let option = (w >> 13) & 7;
        let index_ext = match option {
            2 => IndexExt::Uxtw,
            6 => IndexExt::Sxtw,
            3 | 7 => IndexExt::None,
            _ => return Err(format!("unsupported GPR ld/st reg option={option} at 0x{va:x}")),
        };
        let s_bit = ((w >> 12) & 1) != 0;
        let mw = size_to_width(size);
        let scale = if s_bit { mw.bytes() as u8 } else { 1 };
        let addr = MemAddr {
            seg: SegBase::None,
            abs_base: None,
            base: Some(rn),
            index: if rm == 31 { None } else { Some(rm) },
            index_ext,
            scale,
            disp: 0,
        };
        emit_gpr_ldst(insts, rd, addr, mw, opc)?;
        return Ok(());
    }

    // 22. FP/SIMD unsigned-offset LDR / STR (S / D / Q)
    if (w & 0x3F00_0000) == 0x3D00_0000 {
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let is_load = (opc & 1) != 0;
        let is_128 = (opc & 2) != 0;
        let (elem, bytes) = fp_elem_from_size_128(size, is_128)?;
        let disp = (((w >> 10) & 0xFFF) as i32) * bytes;
        let addr = mem_addr_base_disp(rn, disp);
        if is_load {
            insts.push(IrInst::XmmMov {
                dst: rd,
                src: XmmSrc::Mem(addr),
                elem,
            });
        } else {
            insts.push(IrInst::XmmStore { addr, src: rd, elem });
        }
        return Ok(());
    }

    // 23. FP/SIMD unscaled LDUR / STUR, pre/post-index
    if (w & 0x3F20_0000) == 0x3C00_0000 {
        let mode = (w >> 10) & 3;
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let is_load = (opc & 1) != 0;
        let is_128 = (opc & 2) != 0;
        let (elem, _) = fp_elem_from_size_128(size, is_128)?;
        let simm9 = sign_ext_i64((w >> 12) & 0x1FF, 9) as i64 as i32;
        let addr = if mode == 0 {
            mem_addr_base_disp(rn, simm9)
        } else {
            mem_addr_base_disp(rn, 0)
        };
        if mode == 3 {
            let op = if simm9 >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(simm9.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        if is_load {
            insts.push(IrInst::XmmMov {
                dst: rd,
                src: XmmSrc::Mem(addr),
                elem,
            });
        } else {
            insts.push(IrInst::XmmStore { addr, src: rd, elem });
        }
        if mode == 1 {
            let op = if simm9 >= 0 { AluBinOp::Add } else { AluBinOp::Sub };
            insts.push(IrInst::Alu {
                op,
                dst: rn,
                src: Operand::Imm(simm9.unsigned_abs() as u64),
                width: Width::B64,
                set_flags: false,
            });
        }
        return Ok(());
    }

    // 24. FP/SIMD register-offset LDR / STR
    if (w & 0x3F20_0C00) == 0x3C20_0800 {
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let option = (w >> 13) & 7;
        let index_ext = match option {
            2 => IndexExt::Uxtw,
            6 => IndexExt::Sxtw,
            3 | 7 => IndexExt::None,
            _ => return Err(format!("unsupported FP ld/st reg option={option} at 0x{va:x}")),
        };
        let is_load = (opc & 1) != 0;
        let is_128 = (opc & 2) != 0;
        let s_bit = ((w >> 12) & 1) != 0;
        let (elem, bytes) = fp_elem_from_size_128(size, is_128)?;
        let addr = MemAddr {
            seg: SegBase::None,
            abs_base: None,
            base: Some(rn),
            index: if rm == 31 { None } else { Some(rm) },
            index_ext,
            scale: if s_bit { bytes as u8 } else { 1 },
            disp: 0,
        };
        if is_load {
            insts.push(IrInst::XmmMov {
                dst: rd,
                src: XmmSrc::Mem(addr),
                elem,
            });
        } else {
            insts.push(IrInst::XmmStore { addr, src: rd, elem });
        }
        return Ok(());
    }

    // 25. Scalar FP FMUL/FDIV/FADD/FSUB (3-operand IR -> 1-ins VEX on AVX2, aliasing-safe SSE2)
    if (w & 0xFFA0_0C00) == 0x1E20_0800 {
        let op_code = (w >> 12) & 0xF;
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        let op = match op_code {
            0 => FpBinOp::Mul,
            1 => FpBinOp::Div,
            2 => FpBinOp::Add,
            3 => FpBinOp::Sub,
            _ => return Err(format!("unsupported scalar FP op={op_code} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmFpBin3 {
            op,
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem,
            packed: false,
        });
        return Ok(());
    }

    // 25b. Scalar FP FMADD/FMSUB (Sd/Dd)
    if (w & 0xFF20_0000) == 0x1F00_0000 {
        let ftype = (w >> 22) & 3;
        if ftype == 0 || ftype == 1 {
            let elem = if ftype == 1 {
                SimdElem::F64
            } else {
                SimdElem::F32
            };
            let negate_prod = ((w >> 15) & 1) != 0;
            let ra = ((w >> 10) & 31) as u8;
            insts.push(IrInst::XmmFma {
                dst: rd,
                acc: ra,
                lhs: rn,
                rhs: rm,
                elem,
                packed: false,
                negate_prod,
            });
            return Ok(());
        }
    }

    // 26. Scalar FP FSQRT / FMOV / FCVT
    if (w & 0xFFBF_FC00) == 0x1E21_C000 {
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        insts.push(IrInst::XmmSqrt {
            dst: rd,
            src: XmmSrc::Reg(rn),
            elem,
        });
        return Ok(());
    }
    if (w & 0xFFBF_FC00) == 0x1E20_4000 {
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        insts.push(IrInst::XmmMov {
            dst: rd,
            src: XmmSrc::Reg(rn),
            elem,
        });
        return Ok(());
    }
    if (w & 0xFFBF_FC00) == 0x1E20_2000 {
        // FCMP Vn, Vm
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        insts.push(IrInst::XmmCmp {
            lhs: rn,
            rhs: XmmSrc::Reg(rm),
            elem,
        });
        return Ok(());
    }
    if (w & 0x7FBF_FC00) == 0x1E22_0000 {
        // SCVTF Vd, Rn
        let is_f64 = ((w >> 22) & 1) != 0;
        insts.push(IrInst::CvtIntToFp {
            dst_xmm: rd,
            src_gpr: rn,
            int_width: width,
            fp_elem: if is_f64 { SimdElem::F64 } else { SimdElem::F32 },
        });
        return Ok(());
    }
    if (w & 0x7FBF_FC00) == 0x1E23_0000 {
        // UCVTF Vd, Rn
        let is_f64 = ((w >> 22) & 1) != 0;
        insts.push(IrInst::CvtIntToFpFixed {
            dst_xmm: rd,
            src_gpr: rn,
            int_width: width,
            fp_elem: if is_f64 { SimdElem::F64 } else { SimdElem::F32 },
            signed: false,
            fbits: 0,
        });
        return Ok(());
    }
    if (w & 0x7F3E_0000) == 0x1E02_0000 {
        // Fixed-point SCVTF / UCVTF Vd, Rn, #fbits
        let is_f64 = ((w >> 22) & 1) != 0;
        let signed = ((w >> 16) & 1) == 0;
        let scale = (w >> 10) & 0x3F;
        let fbits = 64u32.saturating_sub(scale) as u8;
        insts.push(IrInst::CvtIntToFpFixed {
            dst_xmm: rd,
            src_gpr: rn,
            int_width: width,
            fp_elem: if is_f64 { SimdElem::F64 } else { SimdElem::F32 },
            signed,
            fbits,
        });
        return Ok(());
    }
    if (w & 0x7FBF_FC00) == 0x1E38_0000 {
        // FCVTZS Rd, Vn
        let is_f64 = ((w >> 22) & 1) != 0;
        if rd != 31 {
            insts.push(IrInst::CvtFpToInt {
                dst_gpr: rd,
                src_xmm: rn,
                int_width: width,
                fp_elem: if is_f64 { SimdElem::F64 } else { SimdElem::F32 },
            });
        }
        return Ok(());
    }
    if w & 0xFFFF_FC00 == 0x1E62_4000 {
        insts.push(IrInst::CvtFpToFp {
            dst_xmm: rd,
            src_xmm: rn,
            from: SimdElem::F64,
            to: SimdElem::F32,
        });
        return Ok(());
    }
    if w & 0xFFFF_FC00 == 0x1E22_C000 {
        insts.push(IrInst::CvtFpToFp {
            dst_xmm: rd,
            src_xmm: rn,
            from: SimdElem::F32,
            to: SimdElem::F64,
        });
        return Ok(());
    }
    if (w & 0xFFFF_FC00) == 0x9E67_0000 || (w & 0xFFFF_FC00) == 0x1E27_0000 {
        let is_64 = (w >> 31) != 0;
        insts.push(IrInst::GprToXmm {
            dst_xmm: rd,
            src_gpr: rn,
            width: if is_64 { Width::B64 } else { Width::B32 },
        });
        return Ok(());
    }
    if (w & 0xFFFF_FC00) == 0x9E66_0000 || (w & 0xFFFF_FC00) == 0x1E26_0000 {
        let is_64 = (w >> 31) != 0;
        if rd != 31 {
            insts.push(IrInst::XmmToGpr {
                dst_gpr: rd,
                src_xmm: rn,
                width: if is_64 { Width::B64 } else { Width::B32 },
            });
        }
        return Ok(());
    }

    // 27. Packed 128-bit NEON (FADD/FSUB/FMUL/FDIV, ADD/SUB, AND/BIC/ORR/EOR, CMEQ #0, DUP, EXT, MOVI #0, LD1, USHLL, ADDP)
    // LD1R { Vt.T }, [Xn] / [Xn], #imm|Xm
    if (w & 0xBFFF_F000) == 0x0D40_C000 {
        let q = ((w >> 30) & 1) != 0;
        let size = (w >> 10) & 3;
        insts.push(IrInst::XmmLoadDup {
            dst: rd,
            addr: mem_addr_base_disp(rn, 0),
            elem: size_to_width(size),
            q,
        });
        return Ok(());
    }
    if (w & 0xBFE0_F000) == 0x0DC0_C000 {
        let q = ((w >> 30) & 1) != 0;
        let size = (w >> 10) & 3;
        insts.push(IrInst::XmmLoadDup {
            dst: rd,
            addr: mem_addr_base_disp(rn, 0),
            elem: size_to_width(size),
            q,
        });
        let inc = if rm == 31 {
            Operand::Imm(1u64 << size)
        } else {
            Operand::Reg(rm)
        };
        insts.push(IrInst::Alu {
            op: AluBinOp::Add,
            dst: rn,
            src: inc,
            width: Width::B64,
            set_flags: false,
        });
        return Ok(());
    }
    // LD1 { Vt.D }[lane], [Xn] / [Xn], #8|Xm
    if (w & 0xBFFF_FC00) == 0x0D40_8400 {
        let lane = ((w >> 30) & 1) as u8;
        insts.push(IrInst::XmmInsertLaneMem {
            dst: rd,
            addr: mem_addr_base_disp(rn, 0),
            lane,
            elem: SimdElem::F64,
        });
        return Ok(());
    }
    if (w & 0xBFE0_FC00) == 0x0DC0_8400 {
        let lane = ((w >> 30) & 1) as u8;
        insts.push(IrInst::XmmInsertLaneMem {
            dst: rd,
            addr: mem_addr_base_disp(rn, 0),
            lane,
            elem: SimdElem::F64,
        });
        let inc = if rm == 31 {
            Operand::Imm(8)
        } else {
            Operand::Reg(rm)
        };
        insts.push(IrInst::Alu {
            op: AluBinOp::Add,
            dst: rn,
            src: inc,
            width: Width::B64,
            set_flags: false,
        });
        return Ok(());
    }
    // ST1 { Vt.D }[lane], [Xn] / [Xn], #8|Xm
    if (w & 0xBFFF_FC00) == 0x0D00_8400 {
        let lane = ((w >> 30) & 1) as u8;
        insts.push(IrInst::XmmStoreLaneMem {
            addr: mem_addr_base_disp(rn, 0),
            src: rd,
            lane,
            elem: SimdElem::F64,
        });
        return Ok(());
    }
    if (w & 0xBFE0_FC00) == 0x0D80_8400 {
        let lane = ((w >> 30) & 1) as u8;
        insts.push(IrInst::XmmStoreLaneMem {
            addr: mem_addr_base_disp(rn, 0),
            src: rd,
            lane,
            elem: SimdElem::F64,
        });
        let inc = if rm == 31 {
            Operand::Imm(8)
        } else {
            Operand::Reg(rm)
        };
        insts.push(IrInst::Alu {
            op: AluBinOp::Add,
            dst: rn,
            src: inc,
            width: Width::B64,
            set_flags: false,
        });
        return Ok(());
    }
    // LD1 { Vt.S }[lane], [Xn]
    if (w & 0xBFFF_EC00) == 0x0D40_8000 {
        let lane = ((((w >> 30) & 1) << 1) | ((w >> 12) & 1)) as u8;
        insts.push(IrInst::XmmInsertLaneMem {
            dst: rd,
            addr: mem_addr_base_disp(rn, 0),
            lane,
            elem: SimdElem::F32,
        });
        return Ok(());
    }
    // Scalar DUP Sd/Dd, Vn[lane] (e.g. `mov s5, v1[1]`, `mov d31, v7[1]`)
    if (w & 0xFFE0_FC00) == 0x5E00_0400 {
        let imm5 = (w >> 16) & 0x1F;
        if (imm5 & 7) == 4 {
            let lane = (imm5 >> 3) & 3;
            insts.push(IrInst::XmmPshufd {
                dst: rd,
                src: XmmSrc::Reg(rn),
                imm8: (lane * 0x55) as u8,
            });
            return Ok(());
        } else if (imm5 & 15) == 8 {
            let lane = (imm5 >> 4) & 1;
            if lane == 0 {
                insts.push(IrInst::XmmMov {
                    dst: rd,
                    src: XmmSrc::Reg(rn),
                    elem: SimdElem::I64,
                });
            } else {
                insts.push(IrInst::XmmPshufd {
                    dst: rd,
                    src: XmmSrc::Reg(rn),
                    imm8: 0x4E,
                });
                insts.push(IrInst::XmmMov {
                    dst: rd,
                    src: XmmSrc::Reg(rd),
                    elem: SimdElem::I64,
                });
            }
            return Ok(());
        }
    }
    // INS Vd.D[0], Vn.D[0] / INS Vd.S[0], Vn.S[0]
    if (w & 0xFFFF_FC00) == 0x6E08_0400 {
        insts.push(IrInst::XmmMov {
            dst: rd,
            src: XmmSrc::Reg(rn),
            elem: SimdElem::F64,
        });
        return Ok(());
    }
    if (w & 0xFFFF_FC00) == 0x6E04_0400 {
        insts.push(IrInst::XmmMov {
            dst: rd,
            src: XmmSrc::Reg(rn),
            elem: SimdElem::I32,
        });
        return Ok(());
    }
    // General INS Vd.T[dst_lane], Vn.T[src_lane] (e.g. `mov.d v5[1], v6[0]`)
    if (w & 0xFFE0_8400) == 0x6E00_0400 {
        let imm5 = (w >> 16) & 0x1F;
        let imm4 = (w >> 11) & 0xF;
        let (elem, dst_lane, src_lane) = match imm5.trailing_zeros() {
            3 => (Width::B64, (imm5 >> 4) as u8, (imm4 >> 3) as u8),
            2 => (Width::B32, (imm5 >> 3) as u8, (imm4 >> 2) as u8),
            1 => (Width::B16, (imm5 >> 2) as u8, (imm4 >> 1) as u8),
            0 => (Width::B8, (imm5 >> 1) as u8, imm4 as u8),
            _ => return Err(format!("unsupported INS imm5={imm5} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmInsLane {
            dst: rd,
            src: rn,
            dst_lane,
            src_lane,
            elem,
        });
        return Ok(());
    }
    // USHLL / USHLL2 #0
    if (w & 0xBF87_FC00) == 0x2F00_A400 {
        let high = ((w >> 30) & 1) != 0;
        let immh = (w >> 19) & 0xF;
        let from_elem = match immh {
            1 => Width::B8,
            2 => Width::B16,
            4 => Width::B32,
            _ => return Err(format!("unsupported USHLL immh={immh} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmZeroExt {
            dst: rd,
            src: rn,
            from_elem,
            high,
        });
        return Ok(());
    }
    // ADDP Dd, Vn.2D
    if (w & 0xFFFF_FC00) == 0x5EF1_B800 {
        insts.push(IrInst::XmmPairAddU64 { dst: rd, src: rn });
        return Ok(());
    }
    // MOVI / MVNI / FMOV modified immediate (immh == 0)
    if (w & 0x9FF8_0400) == 0x0F00_0400 {
        let q = ((w >> 30) & 1) != 0;
        let op = ((w >> 29) & 1) != 0;
        let cmode = (w >> 12) & 0xF;
        let imm8 = ((((w >> 16) & 7) << 5) | ((w >> 5) & 0x1F)) as u8;
        let (lo, hi) = expand_advsimd_imm(q, op, cmode, imm8)
            .ok_or_else(|| format!("unsupported NEON MOVI/MVNI/FMOV 0x{w:08x} at 0x{va:x}"))?;
        insts.push(IrInst::XmmConst { dst: rd, lo, hi });
        return Ok(());
    }
    // SHRN / SHRN2 (MUST precede generic USHR/SSHR/SHL mask 0x0F00_0400!)
    if (w & 0xBF80_FC00) == 0x0F00_8400 {
        let high = ((w >> 30) & 1) != 0;
        let immh = (w >> 19) & 0xF;
        let imm7 = ((immh << 3) | ((w >> 16) & 7)) as u8;
        let (src_elem, shift) = match immh {
            4 => (Width::B64, 64u8.saturating_sub(imm7)),
            2 => (Width::B32, 32u8.saturating_sub(imm7)),
            1 => (Width::B16, 16u8.saturating_sub(imm7)),
            _ => return Err(format!("unsupported SHRN immh={immh} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmShiftRightNarrow {
            dst: rd,
            src: rn,
            src_elem,
            shift,
            high,
        });
        return Ok(());
    }
    // USHR / SSHR / SHL vector shift by immediate (immh != 0)
    if (w & 0x9F80_0400) == 0x0F00_0400 {
        let immh = (w >> 19) & 0xF;
        if immh != 0 {
            let u = ((w >> 29) & 1) != 0;
            let opc5 = (w >> 11) & 0x1F;
            let imm7 = ((immh << 3) | ((w >> 16) & 7)) as u8;
            let (elem_size, bits) = if (immh & 8) != 0 {
                (Width::B64, 64u8)
            } else if (immh & 4) != 0 {
                (Width::B32, 32u8)
            } else if (immh & 2) != 0 {
                (Width::B16, 16u8)
            } else {
                return Err(format!("unsupported NEON 8-bit shift 0x{w:08x} at 0x{va:x}"));
            };
            let (shift, left, arithmetic) = if opc5 == 0 {
                (bits.saturating_mul(2).saturating_sub(imm7), false, !u)
            } else if opc5 == 10 && !u {
                (imm7.saturating_sub(bits), true, false)
            } else {
                return Err(format!("unsupported NEON shift opc5={opc5} u={u} 0x{w:08x} at 0x{va:x}"));
            };
            if rd != rn {
                insts.push(IrInst::XmmMov {
                    dst: rd,
                    src: XmmSrc::Reg(rn),
                    elem: SimdElem::Bits128,
                });
            }
            insts.push(IrInst::XmmShiftImm {
                dst: rd,
                elem_size,
                shift,
                left,
                arithmetic,
            });
            return Ok(());
        }
    }
    // DUP Vd.T, Wn/Xn (both Q=0 and Q=1)
    if (w & 0xBFE0_FC00) == 0x0E00_0C00 {
        let q = ((w >> 30) & 1) != 0;
        let imm5 = (w >> 16) & 0x1F;
        let elem = match imm5.trailing_zeros() {
            0 => Width::B8,
            1 => Width::B16,
            2 => Width::B32,
            3 => Width::B64,
            _ => return Err(format!("unsupported DUP imm5={imm5} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmDupGpr {
            dst: rd,
            src: rn,
            elem,
            q,
        });
        return Ok(());
    }
    // MLA / MLS integer (.4H/.8H/.2S/.4S)
    if (w & 0x9F20_FC00) == 0x0E20_9400 {
        let q = ((w >> 30) & 1) != 0;
        let is_sub = ((w >> 29) & 1) != 0;
        let sz = (w >> 22) & 3;
        let elem = match sz {
            1 => Width::B16,
            2 => Width::B32,
            _ => return Err(format!("unsupported MLA/MLS sz={sz} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmIntMla {
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem,
            is_sub,
            q,
        });
        return Ok(());
    }
    // MUL integer vector (.8B/.16B/.4H/.8H/.2S/.4S)
    if (w & 0xBF20_FC00) == 0x0E20_9C00 {
        let q = ((w >> 30) & 1) != 0;
        let sz = (w >> 22) & 3;
        let elem = match sz {
            0 => Width::B8,
            1 => Width::B16,
            2 => Width::B32,
            _ => return Err(format!("unsupported vector MUL sz={sz} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmIntMul3 {
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem,
            q,
        });
        return Ok(());
    }
    // UMULL.4S / UMULL.2D / UMULL2.2D
    if (w & 0x9F20_FC00) == 0x0E20_C000 {
        let u = ((w >> 29) & 1) != 0;
        let sz = (w >> 22) & 3;
        if u && sz == 1 {
            insts.push(IrInst::XmmMulWidenU16 {
                dst: rd,
                lhs: rn,
                rhs: rm,
            });
            return Ok(());
        } else if u && sz == 2 {
            insts.push(IrInst::XmmMulWidenU32 {
                dst: rd,
                lhs: rn,
                rhs: rm,
                high: ((w >> 30) & 1) != 0,
            });
            return Ok(());
        }
    }
    // XTN.4H (sz=1)
    if (w & 0xBF3F_FC00) == 0x0E21_2800 {
        let sz = (w >> 22) & 3;
        if sz == 1 {
            insts.push(IrInst::XmmNarrowU32ToU16 { dst: rd, src: rn });
            return Ok(());
        }
    }
    // UADDW.4S (u=1, sz=1)
    if (w & 0x9F20_FC00) == 0x0E20_1000 {
        let u = ((w >> 29) & 1) != 0;
        let sz = (w >> 22) & 3;
        if u && sz == 1 {
            insts.push(IrInst::XmmAddWidenU16 {
                dst: rd,
                lhs: rn,
                rhs: rm,
            });
            return Ok(());
        }
    }
    // SCVTF / UCVTF vector (.2S/.4S/.2D)
    if (w & 0x9FBF_FC00) == 0x0E21_D800 {
        let q = ((w >> 30) & 1) != 0;
        let unsigned = ((w >> 29) & 1) != 0;
        let is_f64 = ((w >> 22) & 1) != 0;
        if !unsigned && !is_f64 && q {
            insts.push(IrInst::XmmCvtIntToFpPacked {
                dst: rd,
                src: XmmSrc::Reg(rn),
            });
        } else {
            insts.push(IrInst::XmmCvtIntVecToFp {
                dst: rd,
                src: rn,
                is_f64,
                unsigned,
                q,
            });
        }
        return Ok(());
    }
    // FSQRT vector (.2S/.4S/.2D)
    if (w & 0xBFBF_FC00) == 0x2EA1_F800 {
        let q = ((w >> 30) & 1) != 0;
        let is_f64 = ((w >> 22) & 1) != 0;
        insts.push(IrInst::XmmSqrtPacked {
            dst: rd,
            src: rn,
            elem: if is_f64 { SimdElem::F64 } else { SimdElem::F32 },
            q,
        });
        return Ok(());
    }
    // UMAXV / ADDV across vector
    if (w & 0xBF3F_FC00) == 0x2E30_A800 {
        let q = ((w >> 30) & 1) != 0;
        let elem_size = size_to_width((w >> 22) & 3);
        insts.push(IrInst::XmmReduce {
            op: VecReduceOp::Umax,
            dst: rd,
            src: rn,
            elem_size,
            q,
        });
        return Ok(());
    }
    if (w & 0xBF3F_FC00) == 0x0E31_B800 {
        let q = ((w >> 30) & 1) != 0;
        let elem_size = size_to_width((w >> 22) & 3);
        insts.push(IrInst::XmmReduce {
            op: VecReduceOp::Add,
            dst: rd,
            src: rn,
            elem_size,
            q,
        });
        return Ok(());
    }
    // REV64.16B (sz=0)
    if (w & 0xBF3F_FC00) == 0x0E20_0800 {
        let sz = (w >> 22) & 3;
        if sz == 0 {
            insts.push(IrInst::XmmRev64Bytes { dst: rd, src: rn });
            return Ok(());
        }
    }
    // TBL.16B (1..=4 regs)
    if (w & 0xBFE0_9C00) == 0x0E00_0000 {
        let nregs = (((w >> 13) & 3) + 1) as u8;
        insts.push(IrInst::XmmTbl {
            dst: rd,
            base_reg: rn,
            nregs,
            idx_reg: rm,
        });
        return Ok(());
    }
    // ZIP1 / ZIP2 / UZP1 / UZP2
    if (w & 0xBF20_8C00) == 0x0E00_0800 {
        let opc = (w >> 12) & 7;
        let op = match opc {
            1 => Some(VecPermOp::Uzp1),
            3 => Some(VecPermOp::Zip1),
            5 => Some(VecPermOp::Uzp2),
            7 => Some(VecPermOp::Zip2),
            _ => None,
        };
        if let Some(op) = op {
            let q = ((w >> 30) & 1) != 0;
            let elem_size = size_to_width((w >> 22) & 3);
            insts.push(IrInst::XmmPermute {
                op,
                dst: rd,
                lhs: rn,
                rhs: rm,
                elem_size,
                q,
            });
            return Ok(());
        }
    }
    // CMEQ Vd, Vn, Vm (vector register compare)
    if (w & 0xBF20_FC00) == 0x2E20_8C00 {
        let q = ((w >> 30) & 1) != 0;
        let elem_size = size_to_width((w >> 22) & 3);
        insts.push(IrInst::XmmCmpEq3 {
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem_size,
            q,
        });
        return Ok(());
    }
    // MVN / NOT Vd.T, Vn.T
    if (w & 0xBFFF_FC00) == 0x2E20_5800 {
        let q = ((w >> 30) & 1) != 0;
        insts.push(IrInst::XmmNot {
            dst: rd,
            src: rn,
            q,
        });
        return Ok(());
    }
    // CMEQ Vd, Vn, #0 (Q=0 or Q=1: .8B, .16B, .4S, etc.)
    if (w & 0xBF3F_FC00) == 0x0E20_9800 {
        let sz = (w >> 22) & 3;
        let elem_size = size_to_width(sz);
        insts.push(IrInst::XmmCmpEqZero {
            dst: rd,
            src: rn,
            elem_size,
        });
        return Ok(());
    }
    // EXT.16B Vd, Vn, Vn, #imm4
    if (w & 0xFFE0_8400) == 0x6E00_0000 && rn == rm {
        let imm4 = (w >> 11) & 0xF;
        let imm8 = match imm4 {
            0 => 0xE4,
            4 => 0x39,
            8 => 0x4E,
            12 => 0x93,
            _ => return Err(format!("unsupported NEON EXT imm4={imm4} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmPshufd {
            dst: rd,
            src: XmmSrc::Reg(rn),
            imm8,
        });
        return Ok(());
    }
    // BIC.8B/16B Vd, Vn, Vm (Vd = Vn & ~Vm -> XmmBit3 AndNot: (!lhs) & rhs)
    if (w & 0xBFE0_FC00) == 0x0E60_1C00 {
        let q = ((w >> 30) & 1) != 0;
        insts.push(IrInst::XmmBit3 {
            op: SimdBitOp::AndNot,
            dst: rd,
            lhs: rm,
            rhs: rn,
            q,
        });
        return Ok(());
    }
    // NEON FMLA/FMLS (.2S/.4S/.2D)
    if (w & 0xBF20_FC00) == 0x0E20_CC00 {
        let negate_prod = ((w >> 23) & 1) != 0;
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        insts.push(IrInst::XmmFma {
            dst: rd,
            acc: rd,
            lhs: rn,
            rhs: rm,
            elem,
            packed: true,
            negate_prod,
        });
        return Ok(());
    }
    if (w & 0xBFA0_FC00) == 0x0E20_D400
        || (w & 0xBFA0_FC00) == 0x0EA0_D400
        || (w & 0xBFA0_FC00) == 0x2E20_DC00
        || (w & 0xBFA0_FC00) == 0x2E20_FC00
    {
        let is_f64 = ((w >> 22) & 1) != 0;
        let elem = if is_f64 { SimdElem::F64 } else { SimdElem::F32 };
        let op = match w & 0xBFA0_FC00 {
            0x0E20_D400 => FpBinOp::Add,
            0x0EA0_D400 => FpBinOp::Sub,
            0x2E20_DC00 => FpBinOp::Mul,
            0x2E20_FC00 => FpBinOp::Div,
            _ => return Err(format!("unsupported NEON FP 0x{w:08x} at 0x{va:x}")),
        };
        insts.push(IrInst::XmmFpBin3 {
            op,
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem,
            packed: true,
        });
        return Ok(());
    }
    if (w & 0x9F20_FC00) == 0x0E20_8400 {
        let q = ((w >> 30) & 1) != 0;
        let is_sub = ((w >> 29) & 1) != 0;
        let sz = (w >> 22) & 3;
        let elem = match sz {
            0 => SimdElem::I8,
            1 => SimdElem::I16,
            2 => SimdElem::I32,
            _ => SimdElem::I64,
        };
        insts.push(IrInst::XmmIntBin3 {
            dst: rd,
            lhs: rn,
            rhs: rm,
            elem,
            is_sub,
            q,
        });
        return Ok(());
    }
    if (w & 0xBFE0_FC00) == 0x0EA0_1C00 {
        let q = ((w >> 30) & 1) != 0;
        // ORR.8B/16B (MOV Vd.16B, Vn.16B / Vd.8B, Vn.8B when rn == rm)
        if rn == rm {
            insts.push(IrInst::XmmMov {
                dst: rd,
                src: XmmSrc::Reg(rn),
                elem: if q { SimdElem::Bits128 } else { SimdElem::I64 },
            });
        } else {
            insts.push(IrInst::XmmBit3 {
                op: SimdBitOp::Or,
                dst: rd,
                lhs: rn,
                rhs: rm,
                q,
            });
        }
        return Ok(());
    }
    if (w & 0xBFE0_FC00) == 0x0E20_1C00 {
        let q = ((w >> 30) & 1) != 0;
        insts.push(IrInst::XmmBit3 {
            op: SimdBitOp::And,
            dst: rd,
            lhs: rn,
            rhs: rm,
            q,
        });
        return Ok(());
    }
    if (w & 0xBFE0_FC00) == 0x2E20_1C00 {
        let q = ((w >> 30) & 1) != 0;
        insts.push(IrInst::XmmBit3 {
            op: SimdBitOp::Xor,
            dst: rd,
            lhs: rn,
            rhs: rm,
            q,
        });
        return Ok(());
    }

    Err(format!("unsupported ARM64 instruction 0x{w:08x} at 0x{va:x}"))
}

fn expand_advsimd_imm(q: bool, op: bool, cmode: u32, imm8: u8) -> Option<(u64, u64)> {
    let i = imm8 as u64;
    let (lo, hi) = match (op, cmode) {
        (false, 0 | 2 | 4 | 6) => {
            let v = (imm8 as u32) << (cmode * 4);
            let p = (v as u64) | ((v as u64) << 32);
            (p, if q { p } else { 0 })
        }
        (false, 8 | 10) => {
            let h = (imm8 as u16) << ((cmode - 8) * 4);
            let p = (h as u64) | ((h as u64) << 16) | ((h as u64) << 32) | ((h as u64) << 48);
            (p, if q { p } else { 0 })
        }
        (false, 12 | 13) => {
            let fill = if cmode == 12 { 0xFFu32 } else { 0xFFFFu32 };
            let sh = if cmode == 12 { 8 } else { 16 };
            let v = ((imm8 as u32) << sh) | fill;
            let p = (v as u64) | ((v as u64) << 32);
            (p, if q { p } else { 0 })
        }
        (false, 14) => {
            let p = i * 0x0101_0101_0101_0101;
            (p, if q { p } else { 0 })
        }
        (true, 0 | 2 | 4 | 6) => {
            let v = !((imm8 as u32) << (cmode * 4));
            let p = (v as u64) | ((v as u64) << 32);
            (p, if q { p } else { 0 })
        }
        (true, 8 | 10) => {
            let h = !((imm8 as u16) << ((cmode - 8) * 4));
            let p = (h as u64) | ((h as u64) << 16) | ((h as u64) << 32) | ((h as u64) << 48);
            (p, if q { p } else { 0 })
        }
        (true, 12 | 13) => {
            let fill = if cmode == 12 { 0xFFu32 } else { 0xFFFFu32 };
            let sh = if cmode == 12 { 8 } else { 16 };
            let v = !(((imm8 as u32) << sh) | fill);
            let p = (v as u64) | ((v as u64) << 32);
            (p, if q { p } else { 0 })
        }
        (true, 14) => {
            let mut v = 0u64;
            for b in 0..8 {
                if ((imm8 >> b) & 1) != 0 {
                    v |= 0xFFu64 << (b * 8);
                }
            }
            (v, if q { v } else { 0 })
        }
        (false, 15) => {
            // FMOV .2S/.4S 8-bit FP immediate
            let a = (imm8 >> 7) as u32;
            let b = ((imm8 >> 6) & 1) as u32;
            let cd = ((imm8 >> 4) & 3) as u32;
            let efgh = (imm8 & 0xF) as u32;
            let exp = ((1 - b) << 7) | ((if b != 0 { 0x1F } else { 0 }) << 2) | cd;
            let f = (a << 31) | (exp << 23) | (efgh << 19);
            let p = (f as u64) | ((f as u64) << 32);
            (p, if q { p } else { 0 })
        }
        (true, 15) => {
            // FMOV .2D 8-bit FP immediate
            let a = (imm8 >> 7) as u64;
            let b = ((imm8 >> 6) & 1) as u64;
            let cd = ((imm8 >> 4) & 3) as u64;
            let efgh = (imm8 & 0xF) as u64;
            let exp = ((1 - b) << 10) | ((if b != 0 { 0xFF } else { 0 }) << 2) | cd;
            let d = (a << 63) | (exp << 52) | (efgh << 48);
            (d, if q { d } else { 0 })
        }
        _ => return None,
    };
    Some((lo, hi))
}

fn size_to_width(size: u32) -> Width {
    match size & 3 {
        0 => Width::B8,
        1 => Width::B16,
        2 => Width::B32,
        _ => Width::B64,
    }
}

fn fp_elem_from_size_128(size: u32, is_128: bool) -> Result<(SimdElem, i32), String> {
    if is_128 && size == 0 {
        Ok((SimdElem::Bits128, 16))
    } else if !is_128 && size == 2 {
        Ok((SimdElem::F32, 4))
    } else if !is_128 && size == 3 {
        Ok((SimdElem::F64, 8))
    } else {
        Err(format!("unsupported FP load/store size={size} is_128={is_128}"))
    }
}

fn emit_gpr_ldst(
    insts: &mut Vec<IrInst>,
    rt: u8,
    addr: MemAddr,
    mw: Width,
    opc: u32,
) -> Result<(), String> {
    match opc {
        0 => {
            insts.push(IrInst::Store {
                addr,
                src: read_gpr_or_zero(rt),
                width: mw,
                order: MemOrder::Tso,
            });
        }
        1 => {
            if rt != 31 {
                if matches!(mw, Width::B8 | Width::B16) {
                    insts.push(IrInst::MovZx {
                        dst: rt,
                        src: Operand::Mem(addr),
                        src_width: mw,
                    });
                } else {
                    insts.push(IrInst::Load {
                        dst: rt,
                        addr,
                        width: mw,
                        order: MemOrder::Tso,
                    });
                }
            }
        }
        2 => {
            // LDRSW (size==2) or LDRSB/LDRSH -> 64-bit sign extend
            if rt != 31 {
                insts.push(IrInst::MovSx {
                    dst: rt,
                    src: Operand::Mem(addr),
                    src_width: mw,
                    dst_width: Width::B64,
                });
            }
        }
        3 => {
            // LDRSB/LDRSH -> 32-bit sign extend
            if rt != 31 {
                insts.push(IrInst::MovSx {
                    dst: rt,
                    src: Operand::Mem(addr),
                    src_width: mw,
                    dst_width: Width::B32,
                });
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[allow(dead_code)]
fn _keep_sp_const() -> u8 {
    ARM64_REG_SP
}
