//! `x86_64` and `i386` frontend powered by `iced-x86`.
//!
//! Performs BFS discovery of reachable basic blocks inside the code buffer so
//! forward and backward branches (hot loops) stay inside one multi-block `IrRegion`.
//! External `CALL`/`JMP` and indirect branches exit via `DirectBranchExt` /
//! `IndirectBranch` and chain cleanly through the inline ARM64 IBC.

use crate::frontend::GuestFrontend;
use crate::ir::{
    AluBinOp, BasicBlock, CondCode, FpBinOp, GuestArch, IrInst, IrRegion, MemAddr, MemOrder,
    Operand, SegBase, SimdBitOp, SimdElem, Terminator, Width, XmmSrc,
};
use crate::state::{
    EXIT_HALT, EXIT_INT, EXIT_SYSCALL, EXIT_UNIMPL, REG_RAX, REG_RBP, REG_RBX, REG_RCX, REG_RDX,
    REG_RSP,
};
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub struct X86Frontend;

impl GuestFrontend for X86Frontend {
    fn lift_region(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<IrRegion, String> {
        Ok(self.lift_region_with_opts(code, base_va, entry_va, arch, false)?.0)
    }
}

impl X86Frontend {
    pub fn lift_region_with_opts(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
        enable_inline: bool,
    ) -> Result<(IrRegion, usize), String> {
        let mut inlined_calls = 0usize;
        let bitness = match arch {
            GuestArch::X86_64 => 64,
            GuestArch::I386 => 32,
            GuestArch::Arm64 => return Err("X86Frontend does not lift ARM64".to_string()),
        };
        let end_va = base_va + code.len() as u64;
        if entry_va < base_va || entry_va >= end_va {
            return Err(format!(
                "entry_va 0x{entry_va:x} outside code range [0x{base_va:x}, 0x{end_va:x})"
            ));
        }

        // Pass 1: Discover basic block leader addresses via BFS.
        struct SwitchMeta {
            idx_reg: u8,
            idx_is_32: bool,
            base_reg: u8,
            tmp_reg: u8,
            movsxd_va: u64,
            target_vas: Vec<u64>,
        }
        let mut leaders = BTreeSet::new();
        let mut work = VecDeque::new();
        leaders.insert(entry_va);
        work.push_back(entry_va);

        let mut decoded_at: BTreeMap<u64, Instruction> = BTreeMap::new();
        let mut incoming_edges: BTreeMap<u64, usize> = BTreeMap::new();
        incoming_edges.insert(entry_va, 1);
        let mut bound_hints: BTreeMap<u64, (u8, bool, usize)> = BTreeMap::new();
        let mut switch_tables: BTreeMap<u64, SwitchMeta> = BTreeMap::new();

        while let Some(bb_start) = work.pop_front() {
            if bb_start < base_va || bb_start >= end_va {
                continue;
            }
            let mut va = bb_start;
            let mut prev_cmp: Option<(u8, bool, u64)> = None;
            let mut bb_insts: Vec<(u64, Instruction)> = Vec::new();
            while va >= base_va && va < end_va {
                let off = (va - base_va) as usize;
                let mut dec = Decoder::with_ip(bitness, &code[off..], va, DecoderOptions::NONE);
                let inst = dec.decode();
                if inst.is_invalid() {
                    decoded_at.insert(va, inst);
                    break;
                }
                let next_va = inst.next_ip();
                let mnemonic = inst.mnemonic();
                decoded_at.insert(va, inst);
                bb_insts.push((va, inst));

                if mnemonic_to_cc(mnemonic).is_some() {
                    let target = inst.near_branch_target();
                    if target >= base_va && target < end_va {
                        *incoming_edges.entry(target).or_insert(0) += 1;
                        if leaders.insert(target) {
                            work.push_back(target);
                        }
                    }
                    if next_va >= base_va && next_va < end_va {
                        *incoming_edges.entry(next_va).or_insert(0) += 1;
                        if bitness == 64 && matches!(mnemonic, Mnemonic::Ja | Mnemonic::Jae) {
                            if let Some((idx_reg, idx_is_32, imm)) = prev_cmp {
                                let count = if mnemonic == Mnemonic::Ja {
                                    imm.saturating_add(1)
                                } else {
                                    imm
                                };
                                if (2..=256).contains(&count) {
                                    bound_hints.insert(next_va, (idx_reg, idx_is_32, count as usize));
                                }
                            }
                        }
                        if leaders.insert(next_va) {
                            work.push_back(next_va);
                        }
                    }
                    break;
                }
                match mnemonic {
                    Mnemonic::Jmp => {
                        if is_near_branch(inst.op_kind(0)) {
                            let target = inst.near_branch_target();
                            if target >= base_va && target < end_va {
                                *incoming_edges.entry(target).or_insert(0) += 1;
                                if leaders.insert(target) {
                                    work.push_back(target);
                                }
                            }
                        } else if bitness == 64 && inst.op_kind(0) == OpKind::Register {
                            if let Some(&(idx_reg, idx_is_32, count)) = bound_hints.get(&bb_start) {
                                if let Some((base_reg, tmp_reg, movsxd_va, target_vas)) =
                                    try_match_pic_switch_table(
                                        &bb_insts,
                                        code,
                                        base_va,
                                        end_va,
                                        va,
                                        idx_reg,
                                        idx_is_32,
                                        count,
                                    )
                                {
                                    for &t in &target_vas {
                                        *incoming_edges.entry(t).or_insert(0) += 1;
                                        if leaders.insert(t) {
                                            work.push_back(t);
                                        }
                                    }
                                    switch_tables.insert(
                                        bb_start,
                                        SwitchMeta {
                                            idx_reg,
                                            idx_is_32,
                                            base_reg,
                                            tmp_reg,
                                            movsxd_va,
                                            target_vas,
                                        },
                                    );
                                }
                            }
                        }
                        break;
                    }
                    // Keep CALL targets as separate regions for IBC / BL shadow RAS,
                    // except safe small leaf helpers when inlining is enabled.
                    Mnemonic::Call => {
                        if enable_inline && is_near_branch(inst.op_kind(0)) {
                            let target = inst.near_branch_target();
                            if is_safe_leaf_callee(code, base_va, end_va, target, bitness) {
                                prev_cmp = None;
                                va = next_va;
                                if leaders.contains(&va) {
                                    *incoming_edges.entry(va).or_insert(0) += 1;
                                    break;
                                }
                                continue;
                            }
                        }
                        if (is_near_branch(inst.op_kind(0))
                            || matches!(inst.op_kind(0), OpKind::Register | OpKind::Memory))
                            && next_va >= base_va
                            && next_va < end_va
                        {
                            // Skip dead zero-padding (e.g. `00 00 00` between `_start` and `.plt`
                            // after noreturn `call exit@plt`) or invalid bytes so Pass 2 cleanly
                            // falls back to `Push(ret_va) + DirectBranchExt/IndirectBranch`.
                            let next_off = (next_va - base_va) as usize;
                            let looks_like_zero_pad = next_off + 2 <= code.len()
                                && code[next_off] == 0x00
                                && code[next_off + 1] == 0x00;
                            let next_decodable = !looks_like_zero_pad && {
                                let mut d = Decoder::with_ip(
                                    bitness,
                                    &code[next_off..],
                                    next_va,
                                    DecoderOptions::NONE,
                                );
                                !d.decode().is_invalid()
                            };
                            if next_decodable {
                                *incoming_edges.entry(next_va).or_insert(0) += 1;
                                if leaders.insert(next_va) {
                                    work.push_back(next_va);
                                }
                            }
                        }
                        break;
                    }
                    Mnemonic::Ret
                    | Mnemonic::Syscall
                    | Mnemonic::Int
                    | Mnemonic::Hlt
                    | Mnemonic::Ud2
                    | Mnemonic::Int3 => {
                        break;
                    }
                    Mnemonic::Cmp => {
                        prev_cmp = if bitness == 64
                            && inst.op_kind(0) == OpKind::Register
                            && matches!(
                                inst.op_kind(1),
                                OpKind::Immediate8
                                    | OpKind::Immediate8to32
                                    | OpKind::Immediate32
                                    | OpKind::Immediate8to64
                                    | OpKind::Immediate32to64
                            )
                        {
                            let r = inst.op_register(0);
                            let rw = reg_width(r);
                            let imm = inst.immediate(1);
                            if matches!(rw, Width::B32 | Width::B64) && imm <= 255 {
                                reg_index(r).ok().map(|idx| (idx, rw == Width::B32, imm))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        va = next_va;
                        if leaders.contains(&va) {
                            *incoming_edges.entry(va).or_insert(0) += 1;
                            break;
                        }
                    }
                    Mnemonic::Nop | Mnemonic::Endbr64 | Mnemonic::Endbr32 | Mnemonic::Fnop => {
                        va = next_va;
                        if leaders.contains(&va) {
                            *incoming_edges.entry(va).or_insert(0) += 1;
                            break;
                        }
                    }
                    _ => {
                        prev_cmp = None;
                        va = next_va;
                        if leaders.contains(&va) {
                            *incoming_edges.entry(va).or_insert(0) += 1;
                            break;
                        }
                    }
                }
            }
        }

        // Assign stable block IDs with entry_va always as bb0.
        let mut sorted: Vec<u64> = leaders.into_iter().collect();
        sorted.sort();
        if let Some(pos) = sorted.iter().position(|&v| v == entry_va) {
            sorted.remove(pos);
            sorted.insert(0, entry_va);
        }
        let va_to_id: BTreeMap<u64, usize> =
            sorted.iter().enumerate().map(|(i, &va)| (va, i)).collect();

        // Pass 2: Lift each discovered basic block into IrInst + Terminator.
        let ptr_w = if bitness == 64 { Width::B64 } else { Width::B32 };
        let mut blocks = Vec::with_capacity(sorted.len());
        for (id, &start_va) in sorted.iter().enumerate() {
            let mut insts = Vec::new();
            let term: Terminator;
            let mut va = start_va;
            let active_switch = switch_tables
                .get(&start_va)
                .filter(|_| incoming_edges.get(&start_va).copied().unwrap_or(0) == 1);
            loop {
                if let Some(sm) = active_switch {
                    if va == sm.movsxd_va {
                        let resolved: Option<Vec<usize>> = sm
                            .target_vas
                            .iter()
                            .map(|t| va_to_id.get(t).copied())
                            .collect();
                        if let Some(targets) = resolved {
                            term = Terminator::SwitchTable {
                                idx_reg: sm.idx_reg,
                                idx_is_32: sm.idx_is_32,
                                base_reg: sm.base_reg,
                                tmp_reg: sm.tmp_reg,
                                targets,
                            };
                            break;
                        }
                    }
                }
                let Some(inst) = decoded_at.get(&va) else {
                    term = Terminator::Exit {
                        next_rip: va,
                        reason: EXIT_UNIMPL,
                    };
                    break;
                };
                if inst.is_invalid() {
                    term = Terminator::Exit {
                        next_rip: va,
                        reason: EXIT_UNIMPL,
                    };
                    break;
                }
                insts.push(IrInst::GuestPc(va));
                let next_va = inst.next_ip();
                let m = inst.mnemonic();

                if let Some(cc) = mnemonic_to_cc(m) {
                    let target_va = inst.near_branch_target();
                    let target_bb = va_to_id.get(&target_va).copied();
                    let fall_bb = va_to_id.get(&next_va).copied();
                    term = match (target_bb, fall_bb) {
                        (Some(t), Some(f)) => Terminator::CondBranch {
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

                if let Some(cc) = cmov_to_cc(m) {
                    let dst = reg_index(inst.op_register(0))?;
                    let width = reg_width(inst.op_register(0));
                    let src = extract_operand_or_mem(inst, 1, width)?;
                    insts.push(IrInst::CMov {
                        cc,
                        dst,
                        src,
                        width,
                    });
                    va = next_va;
                    if let Some(&next_bb) = va_to_id.get(&va) {
                        term = Terminator::Branch { target: next_bb };
                        break;
                    }
                    continue;
                }

                if let Some(cc) = setcc_to_cc(m) {
                    let dst = reg_index(inst.op_register(0))?;
                    insts.push(IrInst::SetCc { cc, dst });
                    va = next_va;
                    if let Some(&next_bb) = va_to_id.get(&va) {
                        term = Terminator::Branch { target: next_bb };
                        break;
                    }
                    continue;
                }

                match m {
                    Mnemonic::Nop | Mnemonic::Endbr64 | Mnemonic::Endbr32 | Mnemonic::Fnop => {
                        insts.push(IrInst::Nop)
                    }
                    Mnemonic::Mov => lift_mov(inst, &mut insts)?,
                    Mnemonic::Movzx => {
                        let dst = reg_index(inst.op_register(0))?;
                        if inst.op_kind(1) == OpKind::Register {
                            if let Some(base) = high_byte_base_reg(inst.op_register(1)) {
                                insts.push(IrInst::Alu3 {
                                    op: AluBinOp::Shr,
                                    dst,
                                    lhs: base,
                                    rhs: Operand::Imm(8),
                                    width: Width::B32,
                                    set_flags: false,
                                });
                                insts.push(IrInst::MovZx {
                                    dst,
                                    src: Operand::Reg(dst),
                                    src_width: Width::B8,
                                });
                                va = next_va;
                                if let Some(&next_bb) = va_to_id.get(&va) {
                                    term = Terminator::Branch { target: next_bb };
                                    break;
                                }
                                continue;
                            }
                        }
                        let src_width = if inst.op_kind(1) == OpKind::Memory {
                            mem_width(inst)
                        } else {
                            reg_width(inst.op_register(1))
                        };
                        let src = extract_operand_or_mem(inst, 1, src_width)?;
                        insts.push(IrInst::MovZx {
                            dst,
                            src,
                            src_width,
                        });
                    }
                    Mnemonic::Movsx | Mnemonic::Movsxd => {
                        let dst = reg_index(inst.op_register(0))?;
                        let dst_width = reg_width(inst.op_register(0));
                        if inst.op_kind(1) == OpKind::Register {
                            if let Some(base) = high_byte_base_reg(inst.op_register(1)) {
                                insts.push(IrInst::Alu3 {
                                    op: AluBinOp::Shr,
                                    dst,
                                    lhs: base,
                                    rhs: Operand::Imm(8),
                                    width: Width::B32,
                                    set_flags: false,
                                });
                                insts.push(IrInst::MovSx {
                                    dst,
                                    src: Operand::Reg(dst),
                                    src_width: Width::B8,
                                    dst_width,
                                });
                                va = next_va;
                                if let Some(&next_bb) = va_to_id.get(&va) {
                                    term = Terminator::Branch { target: next_bb };
                                    break;
                                }
                                continue;
                            }
                        }
                        let src_width = if inst.op_kind(1) == OpKind::Memory {
                            mem_width(inst)
                        } else {
                            reg_width(inst.op_register(1))
                        };
                        let src = extract_operand_or_mem(inst, 1, src_width)?;
                        insts.push(IrInst::MovSx {
                            dst,
                            src,
                            src_width,
                            dst_width,
                        });
                    }
                    Mnemonic::Cdqe => {
                        insts.push(IrInst::MovSx {
                            dst: REG_RAX,
                            src: Operand::Reg(REG_RAX),
                            src_width: Width::B32,
                            dst_width: Width::B64,
                        });
                    }
                    Mnemonic::Cdq => insts.push(IrInst::SignExtendA { width: Width::B32 }),
                    Mnemonic::Cqo => insts.push(IrInst::SignExtendA { width: Width::B64 }),
                    Mnemonic::Lea => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        let addr = extract_mem_addr(inst)?;
                        insts.push(IrInst::Lea { dst, addr, width });
                    }
                    Mnemonic::Add => lift_alu(inst, AluBinOp::Add, &mut insts, true)?,
                    Mnemonic::Sub => lift_alu(inst, AluBinOp::Sub, &mut insts, true)?,
                    Mnemonic::Adc => {
                        if inst.op_kind(0) == OpKind::Register {
                            let dst = reg_index(inst.op_register(0))?;
                            let width = reg_width(inst.op_register(0));
                            let src = extract_operand_or_mem(inst, 1, width)?;
                            insts.push(IrInst::Adc {
                                dst,
                                src,
                                width,
                                set_flags: true,
                            });
                        } else {
                            return Err(format!("unsupported ADC memory dst at 0x{va:x}"));
                        }
                    }
                    Mnemonic::Sbb => {
                        if inst.op_kind(0) == OpKind::Register {
                            let dst = reg_index(inst.op_register(0))?;
                            let width = reg_width(inst.op_register(0));
                            let src = extract_operand_or_mem(inst, 1, width)?;
                            insts.push(IrInst::Sbb {
                                dst,
                                src,
                                width,
                                set_flags: true,
                            });
                        } else {
                            return Err(format!("unsupported SBB memory dst at 0x{va:x}"));
                        }
                    }
                    Mnemonic::Bswap => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        insts.push(IrInst::Bswap { dst, width });
                    }
                    Mnemonic::Mul => {
                        let width = if inst.op_kind(0) == OpKind::Memory {
                            mem_width(inst)
                        } else {
                            reg_width(inst.op_register(0))
                        };
                        let src = extract_operand_or_mem(inst, 0, width)?;
                        insts.push(IrInst::MulWide {
                            src,
                            width,
                            signed: false,
                        });
                    }
                    Mnemonic::Imul => lift_imul(inst, &mut insts)?,
                    Mnemonic::And => lift_alu(inst, AluBinOp::And, &mut insts, true)?,
                    Mnemonic::Or => lift_alu(inst, AluBinOp::Or, &mut insts, true)?,
                    Mnemonic::Xor => lift_alu(inst, AluBinOp::Xor, &mut insts, true)?,
                    Mnemonic::Shl | Mnemonic::Sal => lift_alu(inst, AluBinOp::Shl, &mut insts, true)?,
                    Mnemonic::Shr => lift_alu(inst, AluBinOp::Shr, &mut insts, true)?,
                    Mnemonic::Sar => lift_alu(inst, AluBinOp::Sar, &mut insts, true)?,
                    Mnemonic::Neg => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        insts.push(IrInst::Neg {
                            dst,
                            width,
                            set_flags: true,
                        });
                    }
                    Mnemonic::Not => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        insts.push(IrInst::Not { dst, width });
                    }
                    Mnemonic::Div | Mnemonic::Idiv => {
                        let width = match inst.op_kind(0) {
                            OpKind::Register => reg_width(inst.op_register(0)),
                            OpKind::Memory => mem_width(inst),
                            _ => ptr_w,
                        };
                        let src = extract_operand_or_mem(inst, 0, width)?;
                        insts.push(IrInst::Div {
                            src,
                            width,
                            signed: m == Mnemonic::Idiv,
                        });
                    }
                    Mnemonic::Xchg => {
                        let a = reg_index(inst.op_register(0))?;
                        let b = reg_index(inst.op_register(1))?;
                        let width = reg_width(inst.op_register(0));
                        insts.push(IrInst::Xchg { a, b, width });
                    }
                    Mnemonic::Inc => {
                        if inst.op_kind(0) == OpKind::Memory {
                            let dst_mem = extract_mem_addr(inst)?;
                            let width = mem_width(inst);
                            insts.push(IrInst::AluMem {
                                op: AluBinOp::Add,
                                dst_mem,
                                src: Operand::Imm(1),
                                width,
                                set_flags: true,
                                order: MemOrder::Tso,
                            });
                        } else {
                            let dst = reg_index(inst.op_register(0))?;
                            let width = reg_width(inst.op_register(0));
                            insts.push(IrInst::Alu {
                                op: AluBinOp::Add,
                                dst,
                                src: Operand::Imm(1),
                                width,
                                set_flags: true,
                            });
                        }
                    }
                    Mnemonic::Dec => {
                        if inst.op_kind(0) == OpKind::Memory {
                            let dst_mem = extract_mem_addr(inst)?;
                            let width = mem_width(inst);
                            insts.push(IrInst::AluMem {
                                op: AluBinOp::Sub,
                                dst_mem,
                                src: Operand::Imm(1),
                                width,
                                set_flags: true,
                                order: MemOrder::Tso,
                            });
                        } else {
                            let dst = reg_index(inst.op_register(0))?;
                            let width = reg_width(inst.op_register(0));
                            insts.push(IrInst::Alu {
                                op: AluBinOp::Sub,
                                dst,
                                src: Operand::Imm(1),
                                width,
                                set_flags: true,
                            });
                        }
                    }
                    Mnemonic::Cmp => {
                        let width = match inst.op_kind(0) {
                            OpKind::Register => reg_width(inst.op_register(0)),
                            OpKind::Memory => mem_width(inst),
                            _ => return Err(format!("unsupported CMP lhs at 0x{va:x}")),
                        };
                        match inst.op_kind(0) {
                            OpKind::Register => {
                                let lhs = reg_index(inst.op_register(0))?;
                                let rhs = extract_operand_or_mem(inst, 1, width)?;
                                insts.push(IrInst::Cmp { lhs, rhs, width });
                            }
                            OpKind::Memory => {
                                let lhs_mem = extract_mem_addr(inst)?;
                                let rhs = extract_operand(inst, 1, width)?;
                                insts.push(IrInst::CmpMem {
                                    lhs_mem,
                                    rhs,
                                    width,
                                    order: MemOrder::Tso,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                    Mnemonic::Test => {
                        match inst.op_kind(0) {
                            OpKind::Register => {
                                let lhs = reg_index(inst.op_register(0))?;
                                let width = reg_width(inst.op_register(0));
                                let rhs = extract_operand_or_mem(inst, 1, width)?;
                                insts.push(IrInst::Test { lhs, rhs, width });
                            }
                            OpKind::Memory => {
                                let lhs_mem = extract_mem_addr(inst)?;
                                let width = mem_width(inst);
                                let rhs = extract_operand(inst, 1, width)?;
                                insts.push(IrInst::TestMem {
                                    lhs_mem,
                                    rhs,
                                    width,
                                    order: MemOrder::Tso,
                                });
                            }
                            _ => return Err(format!("unsupported TEST lhs at 0x{va:x}")),
                        }
                    }
                    Mnemonic::Push => {
                        let src = extract_operand_or_mem(inst, 0, ptr_w)?;
                        insts.push(IrInst::Push { src, width: ptr_w });
                    }
                    Mnemonic::Pop => {
                        let dst = reg_index(inst.op_register(0))?;
                        insts.push(IrInst::Pop { dst, width: ptr_w });
                    }
                    Mnemonic::Leave => {
                        insts.push(IrInst::Mov {
                            dst: REG_RSP,
                            src: Operand::Reg(REG_RBP),
                            width: ptr_w,
                        });
                        insts.push(IrInst::Pop {
                            dst: REG_RBP,
                            width: ptr_w,
                        });
                    }
                    Mnemonic::Jmp => {
                        if is_near_branch(inst.op_kind(0)) {
                            let target_va = inst.near_branch_target();
                            if let Some(&tbb) = va_to_id.get(&target_va) {
                                term = Terminator::Branch { target: tbb };
                            } else {
                                term = Terminator::DirectBranchExt { target_va };
                            }
                        } else if inst.op_kind(0) == OpKind::Register {
                            let reg = reg_index(inst.op_register(0))?;
                            term = Terminator::IndirectBranch { reg };
                        } else if inst.op_kind(0) == OpKind::Memory {
                            let addr = extract_mem_addr(inst)?;
                            term = Terminator::IndirectMemBranch { addr };
                        } else {
                            term = Terminator::Exit {
                                next_rip: va,
                                reason: EXIT_UNIMPL,
                            };
                        }
                        break;
                    }
                    Mnemonic::Call => {
                        if enable_inline && is_near_branch(inst.op_kind(0)) {
                            let target_va = inst.near_branch_target();
                            if let Some(leaf_insts) =
                                try_lift_leaf_callee(code, base_va, end_va, target_va, bitness, ptr_w)
                            {
                                insts.extend(leaf_insts);
                                inlined_calls += 1;
                                va = next_va;
                                if let Some(&next_bb) = va_to_id.get(&va) {
                                    term = Terminator::Branch { target: next_bb };
                                    break;
                                }
                                continue;
                            }
                        }
                        if is_near_branch(inst.op_kind(0)) {
                            if let Some(&fall_bb) = va_to_id.get(&next_va) {
                                term = Terminator::DirectCallExt {
                                    target_va: inst.near_branch_target(),
                                    ret_va: next_va,
                                    fallthrough: fall_bb,
                                };
                                break;
                            }
                        } else if inst.op_kind(0) == OpKind::Register {
                            if let Some(&fall_bb) = va_to_id.get(&next_va) {
                                let reg = reg_index(inst.op_register(0))?;
                                term = Terminator::IndirectCallExt {
                                    reg,
                                    ret_va: next_va,
                                    fallthrough: fall_bb,
                                };
                                break;
                            }
                        } else if inst.op_kind(0) == OpKind::Memory {
                            if let Some(&fall_bb) = va_to_id.get(&next_va) {
                                let addr = extract_mem_addr(inst)?;
                                term = Terminator::IndirectMemCallExt {
                                    addr,
                                    ret_va: next_va,
                                    fallthrough: fall_bb,
                                };
                                break;
                            }
                        }
                        insts.push(IrInst::Push {
                            src: Operand::Imm(next_va),
                            width: ptr_w,
                        });
                        if is_near_branch(inst.op_kind(0)) {
                            term = Terminator::DirectBranchExt {
                                target_va: inst.near_branch_target(),
                            };
                        } else if inst.op_kind(0) == OpKind::Register {
                            let reg = reg_index(inst.op_register(0))?;
                            term = Terminator::IndirectBranch { reg };
                        } else if inst.op_kind(0) == OpKind::Memory {
                            let addr = extract_mem_addr(inst)?;
                            term = Terminator::IndirectMemBranch { addr };
                        } else {
                            term = Terminator::Exit {
                                next_rip: va,
                                reason: EXIT_UNIMPL,
                            };
                        }
                        break;
                    }
                    Mnemonic::Ret => {
                        term = Terminator::Return;
                        break;
                    }
                    Mnemonic::Syscall => {
                        insts.push(IrInst::Syscall { next_rip: next_va });
                        term = Terminator::Exit {
                            next_rip: next_va,
                            reason: EXIT_SYSCALL,
                        };
                        break;
                    }
                    Mnemonic::Int => {
                        let vec = inst.immediate8();
                        insts.push(IrInst::Int {
                            vec,
                            next_rip: next_va,
                        });
                        term = Terminator::Exit {
                            next_rip: next_va,
                            reason: EXIT_INT,
                        };
                        break;
                    }
                    Mnemonic::Hlt | Mnemonic::Ud2 | Mnemonic::Int3 => {
                        term = Terminator::Exit {
                            next_rip: va,
                            reason: EXIT_HALT,
                        };
                        break;
                    }
                    // --- Atomics, Fences, String ops, BitScan, Rotate ---
                    Mnemonic::Cmpxchg => {
                        let addr = extract_mem_addr(inst)?;
                        let width = mem_width(inst);
                        let src_reg = reg_index(inst.op_register(1))?;
                        insts.push(IrInst::AtomicCmpXchg {
                            addr,
                            src_reg,
                            width,
                        });
                    }
                    Mnemonic::Xadd => {
                        let addr = extract_mem_addr(inst)?;
                        let width = mem_width(inst);
                        let src_reg = reg_index(inst.op_register(1))?;
                        insts.push(IrInst::AtomicXadd {
                            addr,
                            src_reg,
                            width,
                        });
                    }
                    Mnemonic::Mfence | Mnemonic::Lfence | Mnemonic::Sfence => {
                        insts.push(IrInst::Fence);
                    }
                    Mnemonic::Pause => insts.push(IrInst::Nop),
                    Mnemonic::Movsb => insts.push(IrInst::RepMovs { elem_size: Width::B8 }),
                    Mnemonic::Movsw => insts.push(IrInst::RepMovs { elem_size: Width::B16 }),
                    Mnemonic::Movsq => insts.push(IrInst::RepMovs { elem_size: Width::B64 }),
                    Mnemonic::Stosb => insts.push(IrInst::RepStos { elem_size: Width::B8 }),
                    Mnemonic::Stosw => insts.push(IrInst::RepStos { elem_size: Width::B16 }),
                    Mnemonic::Stosd => insts.push(IrInst::RepStos { elem_size: Width::B32 }),
                    Mnemonic::Stosq => insts.push(IrInst::RepStos { elem_size: Width::B64 }),
                    Mnemonic::Bsf | Mnemonic::Bsr | Mnemonic::Tzcnt | Mnemonic::Lzcnt => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        let src = extract_operand_or_mem(inst, 1, width)?;
                        insts.push(IrInst::BitScan {
                            dst,
                            src,
                            width,
                            reverse: matches!(m, Mnemonic::Bsr | Mnemonic::Lzcnt),
                            count_zeros: matches!(m, Mnemonic::Tzcnt | Mnemonic::Lzcnt),
                        });
                    }
                    Mnemonic::Rol | Mnemonic::Ror => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        let count = extract_operand(inst, 1, width)?;
                        insts.push(IrInst::Rotate {
                            dst,
                            count,
                            width,
                            left: m == Mnemonic::Rol,
                        });
                    }
                    // --- SSE / SSE2 scalar FP & 128-bit SIMD ---
                    Mnemonic::Movsd if inst.op_kind(0) == OpKind::MemoryESDI => {
                        insts.push(IrInst::RepMovs { elem_size: Width::B32 });
                    }
                    Mnemonic::Movsd => lift_xmm_mov(inst, SimdElem::F64, &mut insts)?,
                    Mnemonic::Movss => lift_xmm_mov(inst, SimdElem::F32, &mut insts)?,
                    Mnemonic::Movaps
                    | Mnemonic::Movups
                    | Mnemonic::Movapd
                    | Mnemonic::Movupd
                    | Mnemonic::Movdqa
                    | Mnemonic::Movdqu => lift_xmm_mov(inst, SimdElem::Bits128, &mut insts)?,
                    Mnemonic::Movq => {
                        if inst.op_kind(0) == OpKind::Register && inst.op_kind(1) == OpKind::Register {
                            let r0 = inst.op_register(0);
                            let r1 = inst.op_register(1);
                            if is_xmm_reg(r0) && is_xmm_reg(r1) {
                                insts.push(IrInst::XmmMov {
                                    dst: xmm_index(r0)?,
                                    src: XmmSrc::Reg(xmm_index(r1)?),
                                    elem: SimdElem::I64,
                                });
                            } else if is_xmm_reg(r0) {
                                insts.push(IrInst::GprToXmm {
                                    dst_xmm: xmm_index(r0)?,
                                    src_gpr: reg_index(r1)?,
                                    width: Width::B64,
                                });
                            } else {
                                insts.push(IrInst::XmmToGpr {
                                    dst_gpr: reg_index(r0)?,
                                    src_xmm: xmm_index(r1)?,
                                    width: Width::B64,
                                });
                            }
                        } else {
                            lift_xmm_mov(inst, SimdElem::I64, &mut insts)?;
                        }
                    }
                    Mnemonic::Movd => {
                        if inst.op_kind(0) == OpKind::Memory {
                            let addr = extract_mem_addr(inst)?;
                            let src = xmm_index(inst.op_register(1))?;
                            insts.push(IrInst::XmmStore {
                                addr,
                                src,
                                elem: SimdElem::I32,
                            });
                        } else if inst.op_kind(1) == OpKind::Memory {
                            let dst = xmm_index(inst.op_register(0))?;
                            let addr = extract_mem_addr(inst)?;
                            insts.push(IrInst::XmmMov {
                                dst,
                                src: XmmSrc::Mem(addr),
                                elem: SimdElem::I32,
                            });
                        } else {
                            let r0 = inst.op_register(0);
                            let r1 = inst.op_register(1);
                            if is_xmm_reg(r0) {
                                insts.push(IrInst::GprToXmm {
                                    dst_xmm: xmm_index(r0)?,
                                    src_gpr: reg_index(r1)?,
                                    width: Width::B32,
                                });
                            } else {
                                insts.push(IrInst::XmmToGpr {
                                    dst_gpr: reg_index(r0)?,
                                    src_xmm: xmm_index(r1)?,
                                    width: Width::B32,
                                });
                            }
                        }
                    }
                    Mnemonic::Addsd => lift_xmm_fp(inst, FpBinOp::Add, SimdElem::F64, false, &mut insts)?,
                    Mnemonic::Subsd => lift_xmm_fp(inst, FpBinOp::Sub, SimdElem::F64, false, &mut insts)?,
                    Mnemonic::Mulsd => lift_xmm_fp(inst, FpBinOp::Mul, SimdElem::F64, false, &mut insts)?,
                    Mnemonic::Divsd => lift_xmm_fp(inst, FpBinOp::Div, SimdElem::F64, false, &mut insts)?,
                    Mnemonic::Addss => lift_xmm_fp(inst, FpBinOp::Add, SimdElem::F32, false, &mut insts)?,
                    Mnemonic::Subss => lift_xmm_fp(inst, FpBinOp::Sub, SimdElem::F32, false, &mut insts)?,
                    Mnemonic::Mulss => lift_xmm_fp(inst, FpBinOp::Mul, SimdElem::F32, false, &mut insts)?,
                    Mnemonic::Divss => lift_xmm_fp(inst, FpBinOp::Div, SimdElem::F32, false, &mut insts)?,
                    Mnemonic::Addps => lift_xmm_fp(inst, FpBinOp::Add, SimdElem::F32, true, &mut insts)?,
                    Mnemonic::Subps => lift_xmm_fp(inst, FpBinOp::Sub, SimdElem::F32, true, &mut insts)?,
                    Mnemonic::Mulps => lift_xmm_fp(inst, FpBinOp::Mul, SimdElem::F32, true, &mut insts)?,
                    Mnemonic::Divps => lift_xmm_fp(inst, FpBinOp::Div, SimdElem::F32, true, &mut insts)?,
                    Mnemonic::Addpd => lift_xmm_fp(inst, FpBinOp::Add, SimdElem::F64, true, &mut insts)?,
                    Mnemonic::Subpd => lift_xmm_fp(inst, FpBinOp::Sub, SimdElem::F64, true, &mut insts)?,
                    Mnemonic::Mulpd => lift_xmm_fp(inst, FpBinOp::Mul, SimdElem::F64, true, &mut insts)?,
                    Mnemonic::Divpd => lift_xmm_fp(inst, FpBinOp::Div, SimdElem::F64, true, &mut insts)?,
                    Mnemonic::Sqrtsd => {
                        let dst = xmm_index(inst.op_register(0))?;
                        let src = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmSqrt { dst, src, elem: SimdElem::F64 });
                    }
                    Mnemonic::Sqrtss => {
                        let dst = xmm_index(inst.op_register(0))?;
                        let src = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmSqrt { dst, src, elem: SimdElem::F32 });
                    }
                    Mnemonic::Sqrtpd => {
                        let dst = xmm_index(inst.op_register(0))?;
                        let src = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmSqrtP { dst, src, elem: SimdElem::F64 });
                    }
                    Mnemonic::Sqrtps => {
                        let dst = xmm_index(inst.op_register(0))?;
                        let src = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmSqrtP { dst, src, elem: SimdElem::F32 });
                    }
                    Mnemonic::Psrldq => {
                        if inst.op_kind(1) == OpKind::Immediate8 {
                            insts.push(IrInst::XmmShiftBytesRight {
                                dst: xmm_index(inst.op_register(0))?,
                                bytes: inst.immediate8(),
                            });
                        } else {
                            return Err(format!("unsupported non-immediate Psrldq at 0x{va:x}"));
                        }
                    }
                    Mnemonic::Pmaxub => insts.push(IrInst::XmmUmaxB {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Pmuludq => insts.push(IrInst::XmmMulUdq {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Ucomisd | Mnemonic::Comisd => {
                        let lhs = xmm_index(inst.op_register(0))?;
                        let rhs = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmCmp { lhs, rhs, elem: SimdElem::F64 });
                    }
                    Mnemonic::Ucomiss | Mnemonic::Comiss => {
                        let lhs = xmm_index(inst.op_register(0))?;
                        let rhs = extract_xmm_src(inst, 1)?;
                        insts.push(IrInst::XmmCmp { lhs, rhs, elem: SimdElem::F32 });
                    }
                    Mnemonic::Cvtdq2ps => insts.push(IrInst::XmmCvtIntToFpPacked {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Paddb => lift_xmm_int(inst, SimdElem::I8, false, &mut insts)?,
                    Mnemonic::Psubb => lift_xmm_int(inst, SimdElem::I8, true, &mut insts)?,
                    Mnemonic::Paddw => lift_xmm_int(inst, SimdElem::I16, false, &mut insts)?,
                    Mnemonic::Psubw => lift_xmm_int(inst, SimdElem::I16, true, &mut insts)?,
                    Mnemonic::Paddd => lift_xmm_int(inst, SimdElem::I32, false, &mut insts)?,
                    Mnemonic::Psubd => lift_xmm_int(inst, SimdElem::I32, true, &mut insts)?,
                    Mnemonic::Paddq => lift_xmm_int(inst, SimdElem::I64, false, &mut insts)?,
                    Mnemonic::Psubq => lift_xmm_int(inst, SimdElem::I64, true, &mut insts)?,
                    Mnemonic::Pslld
                    | Mnemonic::Psrld
                    | Mnemonic::Psrad
                    | Mnemonic::Psllw
                    | Mnemonic::Psrlw
                    | Mnemonic::Psraw
                    | Mnemonic::Psllq
                    | Mnemonic::Psrlq => {
                        let (elem_size, left, arithmetic) = match m {
                            Mnemonic::Psllw => (Width::B16, true, false),
                            Mnemonic::Psrlw => (Width::B16, false, false),
                            Mnemonic::Psraw => (Width::B16, false, true),
                            Mnemonic::Pslld => (Width::B32, true, false),
                            Mnemonic::Psrld => (Width::B32, false, false),
                            Mnemonic::Psrad => (Width::B32, false, true),
                            Mnemonic::Psllq => (Width::B64, true, false),
                            Mnemonic::Psrlq => (Width::B64, false, false),
                            _ => unreachable!(),
                        };
                        if inst.op_kind(1) == OpKind::Immediate8 {
                            insts.push(IrInst::XmmShiftImm {
                                dst: xmm_index(inst.op_register(0))?,
                                elem_size,
                                shift: inst.immediate8(),
                                left,
                                arithmetic,
                            });
                        } else {
                            insts.push(IrInst::XmmShiftReg {
                                dst: xmm_index(inst.op_register(0))?,
                                count: extract_xmm_src(inst, 1)?,
                                elem_size,
                                left,
                                arithmetic,
                            });
                        }
                    }
                    Mnemonic::Packuswb => insts.push(IrInst::XmmPackUsWb {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Pmullw => insts.push(IrInst::XmmMulW {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        high_unsigned: false,
                    }),
                    Mnemonic::Pmulhuw => insts.push(IrInst::XmmMulW {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        high_unsigned: true,
                    }),
                    Mnemonic::Pshuflw => insts.push(IrInst::XmmPshufw {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        imm8: inst.immediate8(),
                        high: false,
                    }),
                    Mnemonic::Pshufhw => insts.push(IrInst::XmmPshufw {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        imm8: inst.immediate8(),
                        high: true,
                    }),
                    Mnemonic::Pshufd => {
                        let dst = xmm_index(inst.op_register(0))?;
                        let src = extract_xmm_src(inst, 1)?;
                        let imm8 = inst.immediate8();
                        insts.push(IrInst::XmmPshufd { dst, src, imm8 });
                    }
                    Mnemonic::Pcmpeqb => insts.push(IrInst::XmmCmpEq {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B8,
                    }),
                    Mnemonic::Pcmpeqw => insts.push(IrInst::XmmCmpEq {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B16,
                    }),
                    Mnemonic::Pcmpeqd => insts.push(IrInst::XmmCmpEq {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B32,
                    }),
                    Mnemonic::Punpcklbw => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B8,
                        high: false,
                    }),
                    Mnemonic::Punpcklwd => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B16,
                        high: false,
                    }),
                    Mnemonic::Punpckldq => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B32,
                        high: false,
                    }),
                    Mnemonic::Punpcklqdq | Mnemonic::Unpcklpd => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B64,
                        high: false,
                    }),
                    Mnemonic::Punpckhbw => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B8,
                        high: true,
                    }),
                    Mnemonic::Punpckhwd => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B16,
                        high: true,
                    }),
                    Mnemonic::Punpckhdq => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B32,
                        high: true,
                    }),
                    Mnemonic::Punpckhqdq | Mnemonic::Unpckhpd => insts.push(IrInst::XmmUnpack {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B64,
                        high: true,
                    }),
                    Mnemonic::Bt => {
                        let width = if inst.op_kind(0) == OpKind::Register {
                            reg_width(inst.op_register(0))
                        } else {
                            mem_width(inst)
                        };
                        let src = extract_operand_or_mem(inst, 0, width)?;
                        let bit = extract_operand(inst, 1, width)?;
                        insts.push(IrInst::BitTest { src, bit, width });
                    }
                    Mnemonic::Cvtdq2pd => {
                        insts.push(IrInst::XmmCvtI32ToF64 {
                            dst: xmm_index(inst.op_register(0))?,
                            src: extract_xmm_src(inst, 1)?,
                        });
                    }
                    Mnemonic::Pmovmskb => {
                        insts.push(IrInst::XmmMovMaskB {
                            dst_gpr: reg_index(inst.op_register(0))?,
                            src_xmm: xmm_index(inst.op_register(1))?,
                        });
                    }
                    Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd => {
                        lift_xmm_bit(inst, SimdBitOp::Xor, &mut insts)?
                    }
                    Mnemonic::Pand | Mnemonic::Andps | Mnemonic::Andpd => {
                        lift_xmm_bit(inst, SimdBitOp::And, &mut insts)?
                    }
                    Mnemonic::Pandn => lift_xmm_bit(inst, SimdBitOp::AndNot, &mut insts)?,
                    Mnemonic::Por | Mnemonic::Orps | Mnemonic::Orpd => {
                        lift_xmm_bit(inst, SimdBitOp::Or, &mut insts)?
                    }
                    Mnemonic::Cvtsi2sd => insts.push(IrInst::CvtIntToFp {
                        dst_xmm: xmm_index(inst.op_register(0))?,
                        src_gpr: reg_index(inst.op_register(1))?,
                        int_width: reg_width(inst.op_register(1)),
                        fp_elem: SimdElem::F64,
                    }),
                    Mnemonic::Cvtsi2ss => insts.push(IrInst::CvtIntToFp {
                        dst_xmm: xmm_index(inst.op_register(0))?,
                        src_gpr: reg_index(inst.op_register(1))?,
                        int_width: reg_width(inst.op_register(1)),
                        fp_elem: SimdElem::F32,
                    }),
                    Mnemonic::Cvttsd2si => {
                        let dst_gpr = reg_index(inst.op_register(0))?;
                        let int_width = reg_width(inst.op_register(0));
                        if inst.op_kind(1) == OpKind::Memory {
                            insts.push(IrInst::CvtFpMemToInt {
                                dst_gpr,
                                src_mem: extract_mem_addr(inst)?,
                                int_width,
                                fp_elem: SimdElem::F64,
                            });
                        } else {
                            insts.push(IrInst::CvtFpToInt {
                                dst_gpr,
                                src_xmm: xmm_index(inst.op_register(1))?,
                                int_width,
                                fp_elem: SimdElem::F64,
                            });
                        }
                    }
                    Mnemonic::Cvttss2si => {
                        let dst_gpr = reg_index(inst.op_register(0))?;
                        let int_width = reg_width(inst.op_register(0));
                        if inst.op_kind(1) == OpKind::Memory {
                            insts.push(IrInst::CvtFpMemToInt {
                                dst_gpr,
                                src_mem: extract_mem_addr(inst)?,
                                int_width,
                                fp_elem: SimdElem::F32,
                            });
                        } else {
                            insts.push(IrInst::CvtFpToInt {
                                dst_gpr,
                                src_xmm: xmm_index(inst.op_register(1))?,
                                int_width,
                                fp_elem: SimdElem::F32,
                            });
                        }
                    }
                    Mnemonic::Cvtsd2ss => insts.push(IrInst::CvtFpToFp {
                        dst_xmm: xmm_index(inst.op_register(0))?,
                        src_xmm: xmm_index(inst.op_register(1))?,
                        from: SimdElem::F64,
                        to: SimdElem::F32,
                    }),
                    Mnemonic::Cvtss2sd => insts.push(IrInst::CvtFpToFp {
                        dst_xmm: xmm_index(inst.op_register(0))?,
                        src_xmm: xmm_index(inst.op_register(1))?,
                        from: SimdElem::F32,
                        to: SimdElem::F64,
                    }),
                    _ => {
                        return Err(format!("unsupported x86 mnemonic {m:?} at 0x{va:x}"));
                    }
                }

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

        Ok((
            IrRegion {
                arch,
                entry_va,
                blocks,
            },
            inlined_calls,
        ))
    }
}

fn is_safe_leaf_callee(code: &[u8], base_va: u64, end_va: u64, target_va: u64, bitness: u32) -> bool {
    let ptr_w = if bitness == 64 { Width::B64 } else { Width::B32 };
    try_lift_leaf_callee(code, base_va, end_va, target_va, bitness, ptr_w).is_some()
}

fn try_lift_leaf_callee(
    code: &[u8],
    base_va: u64,
    end_va: u64,
    target_va: u64,
    bitness: u32,
    _ptr_w: Width,
) -> Option<Vec<IrInst>> {
    if target_va < base_va || target_va >= end_va {
        return None;
    }
    let mut va = target_va;
    let mut out = Vec::new();
    for _ in 0..24 {
        if va < base_va || va >= end_va {
            return None;
        }
        let off = (va - base_va) as usize;
        let mut dec = Decoder::with_ip(bitness, &code[off..], va, DecoderOptions::NONE);
        let inst = dec.decode();
        if inst.is_invalid() {
            return None;
        }
        let m = inst.mnemonic();
        if m == Mnemonic::Ret {
            return Some(out);
        }
        if mnemonic_to_cc(m).is_some()
            || matches!(
                m,
                Mnemonic::Call
                    | Mnemonic::Jmp
                    | Mnemonic::Push
                    | Mnemonic::Pop
                    | Mnemonic::Leave
                    | Mnemonic::Syscall
                    | Mnemonic::Int
                    | Mnemonic::Hlt
                    | Mnemonic::Ud2
            )
        {
            return None;
        }
        // Reject leaf helpers that write RSP.
        if inst.op_count() > 0 && inst.op_kind(0) == OpKind::Register {
            if matches!(inst.op_register(0), Register::RSP | Register::ESP) {
                return None;
            }
        }
        let before_len = out.len();
        out.push(IrInst::GuestPc(va));
        let ok = match m {
            Mnemonic::Nop | Mnemonic::Endbr64 | Mnemonic::Endbr32 | Mnemonic::Fnop => true,
            Mnemonic::Mov => lift_mov(&inst, &mut out).is_ok(),
            Mnemonic::Add => lift_alu(&inst, AluBinOp::Add, &mut out, true).is_ok(),
            Mnemonic::Sub => lift_alu(&inst, AluBinOp::Sub, &mut out, true).is_ok(),
            Mnemonic::Imul => lift_imul(&inst, &mut out).is_ok(),
            Mnemonic::And => lift_alu(&inst, AluBinOp::And, &mut out, true).is_ok(),
            Mnemonic::Or => lift_alu(&inst, AluBinOp::Or, &mut out, true).is_ok(),
            Mnemonic::Xor => lift_alu(&inst, AluBinOp::Xor, &mut out, true).is_ok(),
            Mnemonic::Shl | Mnemonic::Sal => lift_alu(&inst, AluBinOp::Shl, &mut out, true).is_ok(),
            Mnemonic::Shr => lift_alu(&inst, AluBinOp::Shr, &mut out, true).is_ok(),
            Mnemonic::Sar => lift_alu(&inst, AluBinOp::Sar, &mut out, true).is_ok(),
            Mnemonic::Lea => {
                if let (Ok(dst), Ok(addr)) = (reg_index(inst.op_register(0)), extract_mem_addr(&inst)) {
                    out.push(IrInst::Lea {
                        dst,
                        addr,
                        width: reg_width(inst.op_register(0)),
                    });
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if !ok {
            out.truncate(before_len);
            return None;
        }
        va = inst.next_ip();
    }
    None
}

fn is_near_branch(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
    )
}

fn lift_mov(inst: &Instruction, insts: &mut Vec<IrInst>) -> Result<(), String> {
    let k0 = inst.op_kind(0);
    let k1 = inst.op_kind(1);
    match (k0, k1) {
        (OpKind::Register, OpKind::Register) => {
            let dst = reg_index(inst.op_register(0))?;
            let src = reg_index(inst.op_register(1))?;
            let width = reg_width(inst.op_register(0));
            insts.push(IrInst::Mov {
                dst,
                src: Operand::Reg(src),
                width,
            });
        }
        (OpKind::Register, OpKind::Memory) => {
            let dst = reg_index(inst.op_register(0))?;
            let width = reg_width(inst.op_register(0));
            let addr = extract_mem_addr(inst)?;
            insts.push(IrInst::Load {
                dst,
                addr,
                width,
                order: MemOrder::Tso,
            });
        }
        (OpKind::Register, _) => {
            let dst = reg_index(inst.op_register(0))?;
            let width = reg_width(inst.op_register(0));
            let src = extract_operand(inst, 1, width)?;
            insts.push(IrInst::Mov { dst, src, width });
        }
        (OpKind::Memory, _) => {
            let addr = extract_mem_addr(inst)?;
            if k1 == OpKind::Register {
                if let Some(src_base) = high_byte_base_reg(inst.op_register(1)) {
                    insts.push(IrInst::StoreHighByte {
                        addr,
                        src_base,
                        order: MemOrder::Tso,
                    });
                    return Ok(());
                }
            }
            let width = mem_width(inst);
            let src = extract_operand(inst, 1, width)?;
            insts.push(IrInst::Store {
                addr,
                src,
                width,
                order: MemOrder::Tso,
            });
        }
        _ => return Err(format!("unsupported MOV form: {k0:?}, {k1:?}")),
    }
    Ok(())
}

fn lift_alu(
    inst: &Instruction,
    op: AluBinOp,
    insts: &mut Vec<IrInst>,
    set_flags: bool,
) -> Result<(), String> {
    if inst.op_kind(0) == OpKind::Memory {
        let dst_mem = extract_mem_addr(inst)?;
        let width = mem_width(inst);
        let src = extract_operand(inst, 1, width)?;
        insts.push(IrInst::AluMem {
            op,
            dst_mem,
            src,
            width,
            set_flags,
            order: MemOrder::Tso,
        });
        return Ok(());
    }
    let dst = reg_index(inst.op_register(0))?;
    let width = reg_width(inst.op_register(0));
    let src = extract_operand_or_mem(inst, 1, width)?;
    insts.push(IrInst::Alu {
        op,
        dst,
        src,
        width,
        set_flags,
    });
    Ok(())
}

fn lift_imul(inst: &Instruction, insts: &mut Vec<IrInst>) -> Result<(), String> {
    match inst.op_count() {
        1 => {
            let width = if inst.op_kind(0) == OpKind::Memory {
                mem_width(inst)
            } else {
                reg_width(inst.op_register(0))
            };
            let src = extract_operand_or_mem(inst, 0, width)?;
            insts.push(IrInst::MulWide {
                src,
                width,
                signed: true,
            });
            Ok(())
        }
        2 => lift_alu(inst, AluBinOp::Mul, insts, true),
        3 => {
            // imul dst, src, imm
            let dst = reg_index(inst.op_register(0))?;
            let width = reg_width(inst.op_register(0));
            let src = extract_operand_or_mem(inst, 1, width)?;
            let imm = extract_operand(inst, 2, width)?;
            if let Operand::Reg(lhs) = src {
                insts.push(IrInst::Alu3 {
                    op: AluBinOp::Mul,
                    dst,
                    lhs,
                    rhs: imm,
                    width,
                    set_flags: true,
                });
            } else {
                insts.push(IrInst::Mov { dst, src, width });
                insts.push(IrInst::Alu {
                    op: AluBinOp::Mul,
                    dst,
                    src: imm,
                    width,
                    set_flags: true,
                });
            }
            Ok(())
        }
        c => Err(format!("unsupported IMUL operand count {c}")),
    }
}

fn extract_mem_addr(inst: &Instruction) -> Result<MemAddr, String> {
    let seg = match inst.segment_prefix() {
        Register::FS => SegBase::Fs,
        Register::GS => SegBase::Gs,
        _ => SegBase::None,
    };
    if inst.memory_base() == Register::RIP || inst.memory_base() == Register::EIP {
        return Ok(MemAddr {
            seg,
            abs_base: Some(inst.ip_rel_memory_address()),
            base: None,
            index: None,
            index_ext: crate::ir::IndexExt::None,
            scale: 1,
            disp: 0,
        });
    }
    let base = if inst.memory_base() == Register::None {
        None
    } else {
        Some(reg_index(inst.memory_base())?)
    };
    let index = if inst.memory_index() == Register::None {
        None
    } else {
        Some(reg_index(inst.memory_index())?)
    };
    let scale = inst.memory_index_scale() as u8;
    let disp = inst.memory_displacement64() as i32;
    Ok(MemAddr {
        seg,
        abs_base: None,
        base,
        index,
        index_ext: crate::ir::IndexExt::None,
        scale,
        disp,
    })
}

fn extract_operand_or_mem(inst: &Instruction, idx: u32, width: Width) -> Result<Operand, String> {
    if inst.op_kind(idx) == OpKind::Memory {
        Ok(Operand::Mem(extract_mem_addr(inst)?))
    } else {
        extract_operand(inst, idx, width)
    }
}

fn extract_operand(inst: &Instruction, idx: u32, width: Width) -> Result<Operand, String> {
    match inst.op_kind(idx) {
        OpKind::Register => Ok(Operand::Reg(reg_index(inst.op_register(idx))?)),
        OpKind::Immediate8 => Ok(Operand::Imm(inst.immediate8() as u64)),
        OpKind::Immediate8to16 => Ok(Operand::Imm(inst.immediate8to16() as i64 as u64)),
        OpKind::Immediate8to32 => Ok(Operand::Imm(inst.immediate8to32() as i64 as u64)),
        OpKind::Immediate8to64 => Ok(Operand::Imm(inst.immediate8to64() as u64)),
        OpKind::Immediate16 => Ok(Operand::Imm(inst.immediate16() as u64)),
        OpKind::Immediate32 => Ok(Operand::Imm(inst.immediate32() as u64)),
        OpKind::Immediate32to64 => Ok(Operand::Imm(inst.immediate32to64() as u64)),
        OpKind::Immediate64 => Ok(Operand::Imm(inst.immediate64())),
        k => Err(format!("unsupported operand kind {k:?} (width={width:?})")),
    }
}

fn mem_width(inst: &Instruction) -> Width {
    use iced_x86::MemorySize::*;
    match inst.memory_size() {
        UInt8 | Int8 => Width::B8,
        UInt16 | Int16 => Width::B16,
        UInt32 | Int32 | Float32 => Width::B32,
        _ => Width::B64,
    }
}

fn mnemonic_to_cc(m: Mnemonic) -> Option<CondCode> {
    match m {
        Mnemonic::Je => Some(CondCode::E),
        Mnemonic::Jne => Some(CondCode::Ne),
        Mnemonic::Jl => Some(CondCode::L),
        Mnemonic::Jle => Some(CondCode::Le),
        Mnemonic::Jg => Some(CondCode::G),
        Mnemonic::Jge => Some(CondCode::Ge),
        Mnemonic::Jb => Some(CondCode::B),
        Mnemonic::Jbe => Some(CondCode::Be),
        Mnemonic::Ja => Some(CondCode::A),
        Mnemonic::Jae => Some(CondCode::Ae),
        Mnemonic::Js => Some(CondCode::S),
        Mnemonic::Jns => Some(CondCode::Ns),
        _ => None,
    }
}

fn cmov_to_cc(m: Mnemonic) -> Option<CondCode> {
    match m {
        Mnemonic::Cmove => Some(CondCode::E),
        Mnemonic::Cmovne => Some(CondCode::Ne),
        Mnemonic::Cmovl => Some(CondCode::L),
        Mnemonic::Cmovle => Some(CondCode::Le),
        Mnemonic::Cmovg => Some(CondCode::G),
        Mnemonic::Cmovge => Some(CondCode::Ge),
        Mnemonic::Cmovb => Some(CondCode::B),
        Mnemonic::Cmovbe => Some(CondCode::Be),
        Mnemonic::Cmova => Some(CondCode::A),
        Mnemonic::Cmovae => Some(CondCode::Ae),
        Mnemonic::Cmovs => Some(CondCode::S),
        Mnemonic::Cmovns => Some(CondCode::Ns),
        _ => None,
    }
}

fn setcc_to_cc(m: Mnemonic) -> Option<CondCode> {
    match m {
        Mnemonic::Sete => Some(CondCode::E),
        Mnemonic::Setne => Some(CondCode::Ne),
        Mnemonic::Setl => Some(CondCode::L),
        Mnemonic::Setle => Some(CondCode::Le),
        Mnemonic::Setg => Some(CondCode::G),
        Mnemonic::Setge => Some(CondCode::Ge),
        Mnemonic::Setb => Some(CondCode::B),
        Mnemonic::Setbe => Some(CondCode::Be),
        Mnemonic::Seta => Some(CondCode::A),
        Mnemonic::Setae => Some(CondCode::Ae),
        Mnemonic::Sets => Some(CondCode::S),
        Mnemonic::Setns => Some(CondCode::Ns),
        _ => None,
    }
}

pub fn high_byte_base_reg(r: Register) -> Option<u8> {
    match r {
        Register::AH => Some(REG_RAX),
        Register::CH => Some(REG_RCX),
        Register::DH => Some(REG_RDX),
        Register::BH => Some(REG_RBX),
        _ => None,
    }
}

fn try_match_pic_switch_table(
    bb_insts: &[(u64, Instruction)],
    code: &[u8],
    base_va: u64,
    end_va: u64,
    jmp_va: u64,
    idx_reg: u8,
    idx_is_32: bool,
    count: usize,
) -> Option<(u8, u8, u64, Vec<u64>)> {
    let _ = idx_is_32;
    let non_nops: Vec<(u64, Instruction)> = bb_insts
        .iter()
        .copied()
        .filter(|(_, i)| {
            !matches!(
                i.mnemonic(),
                Mnemonic::Nop | Mnemonic::Endbr64 | Mnemonic::Endbr32 | Mnemonic::Fnop
            )
        })
        .collect();
    if non_nops.len() < 4 {
        return None;
    }
    let split = non_nops.len() - 4;
    // Ensure no earlier instruction in this block writes idx_reg.
    for (_, inst) in &non_nops[..split] {
        if inst.op_count() > 0 && inst.op_kind(0) == OpKind::Register {
            if let Ok(r) = reg_index(inst.op_register(0)) {
                if r == idx_reg && inst.mnemonic() != Mnemonic::Cmp && inst.mnemonic() != Mnemonic::Test {
                    return None;
                }
            }
        }
    }
    let (_, lea) = non_nops[split];
    let (movsxd_va, movsxd) = non_nops[split + 1];
    let (_, add) = non_nops[split + 2];
    let (_, jmp) = non_nops[split + 3];

    if lea.mnemonic() != Mnemonic::Lea
        || lea.op_kind(0) != OpKind::Register
        || reg_width(lea.op_register(0)) != Width::B64
        || !lea.is_ip_rel_memory_operand()
    {
        return None;
    }
    let base_enum = lea.op_register(0);
    let base_reg = reg_index(base_enum).ok()?;
    let table_va = lea.ip_rel_memory_address();

    if movsxd.mnemonic() != Mnemonic::Movsxd
        || movsxd.op_kind(0) != OpKind::Register
        || reg_width(movsxd.op_register(0)) != Width::B64
        || movsxd.op_kind(1) != OpKind::Memory
        || movsxd.segment_prefix() != Register::None
        || movsxd.memory_base() != base_enum
        || movsxd.memory_index_scale() != 4
        || movsxd.memory_displacement64() != 0
    {
        return None;
    }
    let mem_idx_reg = reg_index(movsxd.memory_index()).ok()?;
    if mem_idx_reg != idx_reg {
        return None;
    }
    let tmp_enum = movsxd.op_register(0);
    let tmp_reg = reg_index(tmp_enum).ok()?;

    if add.mnemonic() != Mnemonic::Add
        || add.op_kind(0) != OpKind::Register
        || add.op_kind(1) != OpKind::Register
        || add.op_register(0) != tmp_enum
        || add.op_register(1) != base_enum
    {
        return None;
    }
    if jmp.mnemonic() != Mnemonic::Jmp
        || jmp.op_kind(0) != OpKind::Register
        || jmp.op_register(0) != tmp_enum
    {
        return None;
    }

    if table_va < base_va {
        return None;
    }
    let tbl_off = (table_va - base_va) as usize;
    let tbl_end = tbl_off.checked_add(count.checked_mul(4)?)?;
    if tbl_end > code.len() {
        return None;
    }
    let mut target_vas = Vec::with_capacity(count);
    for i in 0..count {
        let off = tbl_off + i * 4;
        let rel = i32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]) as i64;
        let target_va = table_va.wrapping_add(rel as u64);
        if target_va < base_va || target_va >= end_va {
            return None;
        }
        if (target_va as i128 - jmp_va as i128).abs() > 0x10_0000 {
            return None;
        }
        let toff = (target_va - base_va) as usize;
        let mut dec = Decoder::with_ip(64, &code[toff..], target_va, DecoderOptions::NONE);
        if dec.decode().is_invalid() {
            return None;
        }
        target_vas.push(target_va);
    }
    Some((base_reg, tmp_reg, movsxd_va, target_vas))
}

fn reg_index(r: Register) -> Result<u8, String> {
    use Register::*;
    let idx = match r {
        AL | AX | EAX | RAX => 0,
        CL | CX | ECX | RCX => 1,
        DL | DX | EDX | RDX => 2,
        BL | BX | EBX | RBX => 3,
        SPL | SP | ESP | RSP => 4,
        BPL | BP | EBP | RBP => 5,
        SIL | SI | ESI | RSI => 6,
        DIL | DI | EDI | RDI => 7,
        R8L | R8W | R8D | R8 => 8,
        R9L | R9W | R9D | R9 => 9,
        R10L | R10W | R10D | R10 => 10,
        R11L | R11W | R11D | R11 => 11,
        R12L | R12W | R12D | R12 => 12,
        R13L | R13W | R13D | R13 => 13,
        R14L | R14W | R14D | R14 => 14,
        R15L | R15W | R15D | R15 => 15,
        _ => return Err(format!("unsupported register {r:?}")),
    };
    Ok(idx)
}

fn reg_width(r: Register) -> Width {
    use Register::*;
    match r {
        AL | CL | DL | BL | SPL | BPL | SIL | DIL | R8L | R9L | R10L | R11L | R12L | R13L
        | R14L | R15L | AH | CH | DH | BH => Width::B8,
        AX | CX | DX | BX | SP | BP | SI | DI | R8W | R9W | R10W | R11W | R12W | R13W | R14W
        | R15W => Width::B16,
        EAX | ECX | EDX | EBX | ESP | EBP | ESI | EDI | R8D | R9D | R10D | R11D | R12D | R13D
        | R14D | R15D => Width::B32,
        _ => Width::B64,
    }
}

fn is_xmm_reg(r: Register) -> bool {
    xmm_index(r).is_ok()
}

fn xmm_index(r: Register) -> Result<u8, String> {
    use Register::*;
    let idx = match r {
        XMM0 => 0,
        XMM1 => 1,
        XMM2 => 2,
        XMM3 => 3,
        XMM4 => 4,
        XMM5 => 5,
        XMM6 => 6,
        XMM7 => 7,
        XMM8 => 8,
        XMM9 => 9,
        XMM10 => 10,
        XMM11 => 11,
        XMM12 => 12,
        XMM13 => 13,
        XMM14 => 14,
        XMM15 => 15,
        _ => return Err(format!("unsupported XMM register {r:?}")),
    };
    Ok(idx)
}

fn extract_xmm_src(inst: &Instruction, idx: u32) -> Result<XmmSrc, String> {
    if inst.op_kind(idx) == OpKind::Memory {
        Ok(XmmSrc::Mem(extract_mem_addr(inst)?))
    } else {
        Ok(XmmSrc::Reg(xmm_index(inst.op_register(idx))?))
    }
}

fn lift_xmm_mov(inst: &Instruction, elem: SimdElem, insts: &mut Vec<IrInst>) -> Result<(), String> {
    if inst.op_kind(0) == OpKind::Memory {
        let addr = extract_mem_addr(inst)?;
        let src = xmm_index(inst.op_register(1))?;
        insts.push(IrInst::XmmStore { addr, src, elem });
    } else {
        let dst = xmm_index(inst.op_register(0))?;
        let src = extract_xmm_src(inst, 1)?;
        insts.push(IrInst::XmmMov { dst, src, elem });
    }
    Ok(())
}

fn lift_xmm_fp(
    inst: &Instruction,
    op: FpBinOp,
    elem: SimdElem,
    packed: bool,
    insts: &mut Vec<IrInst>,
) -> Result<(), String> {
    let dst = xmm_index(inst.op_register(0))?;
    let src = extract_xmm_src(inst, 1)?;
    insts.push(IrInst::XmmFpBin {
        op,
        dst,
        src,
        elem,
        packed,
    });
    Ok(())
}

fn lift_xmm_int(
    inst: &Instruction,
    elem: SimdElem,
    is_sub: bool,
    insts: &mut Vec<IrInst>,
) -> Result<(), String> {
    let dst = xmm_index(inst.op_register(0))?;
    let src = extract_xmm_src(inst, 1)?;
    insts.push(IrInst::XmmIntBin {
        dst,
        src,
        elem,
        is_sub,
    });
    Ok(())
}

fn lift_xmm_bit(
    inst: &Instruction,
    op: SimdBitOp,
    insts: &mut Vec<IrInst>,
) -> Result<(), String> {
    let dst = xmm_index(inst.op_register(0))?;
    let src = extract_xmm_src(inst, 1)?;
    insts.push(IrInst::XmmBit { op, dst, src });
    Ok(())
}
