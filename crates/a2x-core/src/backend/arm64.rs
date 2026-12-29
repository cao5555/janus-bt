//! Hand-crafted ARM64 backend with 1:1 pinned x86 register allocation (zero spill).
//!
//! ABI of emitted entry point:
//!   `extern "C" fn(state: *mut CpuState)`
//!
//! Register assignment:
//! - `X0..X15` : Guest `RAX..R15` (pinned for the entire region!)
//! - `X16`     : Scratch 0
//! - `X17`     : Scratch 1
//! - `X19`     : `CpuState*` (callee-saved)
//! - `X20`     : Scratch 2 / `exit_imm` (callee-saved)
//! - `X29/X30` : Frame pointer / Link register

use crate::backend::{CompiledCode, HostBackend};
use crate::caps::TargetCaps;
use crate::ir::{
    AluBinOp, CondCode, IrInst, IrRegion, MemAddr, MemOrder, Operand, SideTableEntry, Terminator,
    Width,
};
use crate::state::{EXIT_INT, EXIT_RETURN, EXIT_SYSCALL, OFF_EXIT_IMM, OFF_EXIT_REASON, OFF_RIP, REG_RSP};

const SCR0: u32 = 16;
const SCR1: u32 = 17;
const STATE_PTR: u32 = 19;
const SCR2: u32 = 20;
const XZR: u32 = 31;
const SP: u32 = 31;

enum FixupKind {
    B,
    BCond(u32),
}

struct Fixup {
    word_idx: usize,
    target_bb: usize,
    kind: FixupKind,
}

struct EpilogueFixup {
    word_idx: usize,
}

pub struct Arm64Backend;

impl HostBackend for Arm64Backend {
    fn compile(&self, region: &IrRegion, caps: TargetCaps) -> Result<CompiledCode, String> {
        let mut em = Emitter {
            words: Vec::with_capacity(256),
            side_table: Vec::new(),
            tso_plain_loads: 0,
            ordered_loads: 0,
        };

        // --- Prologue: save X29/X30, X19/X20, move CpuState* to X19, load X0..X15 ---
        em.emit(stp_pre(29, 30, SP, -32));
        em.emit(stp_off(19, 20, SP, 16));
        em.emit(mov_reg(true, STATE_PTR, 0));
        for pair in 0..8 {
            let r = (pair * 2) as u32;
            em.emit(ldp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
        }

        let mut bb_offsets = vec![0usize; region.blocks.len()];
        let mut fixups: Vec<Fixup> = Vec::new();
        let mut epi_fixups: Vec<EpilogueFixup> = Vec::new();

        for (idx, bb) in region.blocks.iter().enumerate() {
            bb_offsets[idx] = em.words.len();

            for inst in &bb.insts {
                match *inst {
                    IrInst::GuestPc(va) => {
                        em.side_table.push(SideTableEntry {
                            host_offset: (em.words.len() * 4) as u32,
                            guest_pc: va,
                        });
                    }
                    IrInst::Nop => em.emit(0xD503_201F),
                    IrInst::Mov { dst, src, width } => {
                        let d = dst as u32;
                        let is64 = width.is_64();
                        match src {
                            Operand::Reg(s) => {
                                if width == Width::B8 || width == Width::B16 {
                                    // Preserve upper bits of wider register for 8/16-bit MOV?
                                    // Use BFX/mask cleanly for Phase 1.
                                    let mask = if width == Width::B8 { 0xFFu64 } else { 0xFFFFu64 };
                                    em.emit_mov_imm64(SCR0, mask);
                                    em.emit(bic_reg(true, d, d, SCR0));
                                    em.emit(and_reg(true, SCR1, s as u32, SCR0));
                                    em.emit(orr_reg(true, d, d, SCR1));
                                } else {
                                    em.emit(mov_reg(is64, d, s as u32));
                                }
                            }
                            Operand::Imm(imm) => {
                                if is64 {
                                    em.emit_mov_imm64(d, imm);
                                } else if width == Width::B32 {
                                    em.emit_mov_imm32(d, imm as u32);
                                } else {
                                    let mask = if width == Width::B8 { 0xFFu64 } else { 0xFFFFu64 };
                                    em.emit_mov_imm64(SCR0, mask);
                                    em.emit(bic_reg(true, d, d, SCR0));
                                    em.emit_mov_imm32(SCR1, (imm & mask) as u32);
                                    em.emit(orr_reg(true, d, d, SCR1));
                                }
                            }
                        }
                    }
                    IrInst::MovZx { dst, src, src_width } => {
                        let d = dst as u32;
                        let s = src as u32;
                        match src_width {
                            Width::B8 => em.emit(ubfm(false, d, s, 0, 7)),
                            Width::B16 => em.emit(ubfm(false, d, s, 0, 15)),
                            Width::B32 => em.emit(mov_reg(false, d, s)),
                            Width::B64 => em.emit(mov_reg(true, d, s)),
                        }
                    }
                    IrInst::Lea { dst, addr, width } => {
                        em.emit_addr(SCR0, addr);
                        em.emit(mov_reg(width.is_64(), dst as u32, SCR0));
                    }
                    IrInst::Alu {
                        op,
                        dst,
                        src,
                        width,
                        set_flags,
                    } => {
                        let d = dst as u32;
                        let is64 = width.is_64();
                        // Fast path: ADD/SUB reg, imm12 when imm fits in 0..=4095
                        if let Operand::Imm(imm) = src {
                            if imm <= 0xFFF && matches!(op, AluBinOp::Add | AluBinOp::Sub) {
                                let ins = match op {
                                    AluBinOp::Add => add_imm12(is64, set_flags, d, d, imm as u32),
                                    AluBinOp::Sub => sub_imm12(is64, set_flags, d, d, imm as u32),
                                    _ => unreachable!(),
                                };
                                em.emit(ins);
                                continue;
                            }
                        }
                        let rhs = match src {
                            Operand::Reg(r) => r as u32,
                            Operand::Imm(imm) => {
                                if is64 {
                                    em.emit_mov_imm64(SCR0, imm);
                                } else {
                                    em.emit_mov_imm32(SCR0, imm as u32);
                                }
                                SCR0
                            }
                        };
                        let ins = match op {
                            AluBinOp::Add => add_reg(is64, set_flags, d, d, rhs),
                            AluBinOp::Sub => sub_reg(is64, set_flags, d, d, rhs),
                            AluBinOp::Mul => mul_reg(is64, d, d, rhs),
                            AluBinOp::And => {
                                if set_flags {
                                    ands_reg(is64, d, d, rhs)
                                } else {
                                    and_reg(is64, d, d, rhs)
                                }
                            }
                            AluBinOp::Or => orr_reg(is64, d, d, rhs),
                            AluBinOp::Xor => eor_reg(is64, d, d, rhs),
                            AluBinOp::Shl => lslv_reg(is64, d, d, rhs),
                            AluBinOp::Shr => lsrv_reg(is64, d, d, rhs),
                            AluBinOp::Sar => asrv_reg(is64, d, d, rhs),
                        };
                        em.emit(ins);
                        // For XOR/OR on ARM64, update NZ flags if still live after DFE.
                        if set_flags && matches!(op, AluBinOp::Or | AluBinOp::Xor) {
                            em.emit(ands_reg(is64, XZR, d, d));
                        }
                    }
                    IrInst::Cmp { lhs, rhs, width } => {
                        let is64 = width.is_64();
                        let l = lhs as u32;
                        if let Operand::Imm(imm) = rhs {
                            if imm <= 0xFFF {
                                em.emit(sub_imm12(is64, true, XZR, l, imm as u32));
                                continue;
                            }
                        }
                        let r = match rhs {
                            Operand::Reg(rg) => rg as u32,
                            Operand::Imm(imm) => {
                                if is64 {
                                    em.emit_mov_imm64(SCR0, imm);
                                } else {
                                    em.emit_mov_imm32(SCR0, imm as u32);
                                }
                                SCR0
                            }
                        };
                        em.emit(sub_reg(is64, true, XZR, l, r));
                    }
                    IrInst::Test { lhs, rhs, width } => {
                        let is64 = width.is_64();
                        let l = lhs as u32;
                        let r = match rhs {
                            Operand::Reg(rg) => rg as u32,
                            Operand::Imm(imm) => {
                                if is64 {
                                    em.emit_mov_imm64(SCR0, imm);
                                } else {
                                    em.emit_mov_imm32(SCR0, imm as u32);
                                }
                                SCR0
                            }
                        };
                        em.emit(ands_reg(is64, XZR, l, r));
                    }
                    IrInst::Load {
                        dst,
                        addr,
                        width,
                        order,
                    } => {
                        em.emit_addr(SCR0, addr);
                        let use_acquire = match order {
                            MemOrder::Acquire | MemOrder::SeqCst => true,
                            MemOrder::Tso => !caps.has_tso,
                            MemOrder::Relaxed | MemOrder::Release => false,
                        };
                        if use_acquire {
                            em.ordered_loads += 1;
                            em.emit(ldar(width, dst as u32, SCR0));
                        } else {
                            em.tso_plain_loads += 1;
                            em.emit(ldr_uimm0(width, dst as u32, SCR0));
                        }
                    }
                    IrInst::Store {
                        addr,
                        src,
                        width,
                        order,
                    } => {
                        em.emit_addr(SCR0, addr);
                        let val_reg = match src {
                            Operand::Reg(r) => r as u32,
                            Operand::Imm(imm) => {
                                if width.is_64() {
                                    em.emit_mov_imm64(SCR1, imm);
                                } else {
                                    em.emit_mov_imm32(SCR1, imm as u32);
                                }
                                SCR1
                            }
                        };
                        let use_release = match order {
                            MemOrder::Release | MemOrder::SeqCst => true,
                            MemOrder::Tso => !caps.has_tso,
                            MemOrder::Relaxed | MemOrder::Acquire => false,
                        };
                        if use_release {
                            em.emit(stlr(width, val_reg, SCR0));
                        } else {
                            em.emit(str_uimm0(width, val_reg, SCR0));
                        }
                    }
                    IrInst::Push { src, width } => {
                        let rsp = REG_RSP as u32;
                        let sz = width.bytes();
                        em.emit(sub_imm12(true, false, rsp, rsp, sz));
                        let val_reg = match src {
                            Operand::Reg(r) => r as u32,
                            Operand::Imm(imm) => {
                                em.emit_mov_imm64(SCR0, imm);
                                SCR0
                            }
                        };
                        em.emit(str_uimm0(width, val_reg, rsp));
                    }
                    IrInst::Pop { dst, width } => {
                        let rsp = REG_RSP as u32;
                        let sz = width.bytes();
                        em.emit(ldr_uimm0(width, dst as u32, rsp));
                        em.emit(add_imm12(true, false, rsp, rsp, sz));
                    }
                    IrInst::Syscall { next_rip } => {
                        em.emit_mov_imm64(SCR0, next_rip);
                        em.emit_mov_imm32(SCR1, EXIT_SYSCALL);
                        em.emit_mov_imm32(SCR2, 0);
                    }
                    IrInst::Int { vec, next_rip } => {
                        em.emit_mov_imm64(SCR0, next_rip);
                        em.emit_mov_imm32(SCR1, EXIT_INT);
                        em.emit_mov_imm32(SCR2, vec as u32);
                    }
                }
            }

            // Emit block terminator.
            match bb.term {
                Terminator::Branch { target } => {
                    if target != idx + 1 {
                        let wi = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wi,
                            target_bb: target,
                            kind: FixupKind::B,
                        });
                    }
                }
                Terminator::CondBranch {
                    cc,
                    target,
                    fallthrough,
                } => {
                    let wi = em.words.len();
                    em.emit(0x5400_0000);
                    fixups.push(Fixup {
                        word_idx: wi,
                        target_bb: target,
                        kind: FixupKind::BCond(cc_to_arm64(cc)),
                    });
                    if fallthrough != idx + 1 {
                        let wf = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wf,
                            target_bb: fallthrough,
                            kind: FixupKind::B,
                        });
                    }
                }
                Terminator::Return => {
                    em.emit_mov_imm64(SCR0, 0);
                    em.emit_mov_imm32(SCR1, EXIT_RETURN);
                    em.emit_mov_imm32(SCR2, 0);
                    let wi = em.words.len();
                    em.emit(0x1400_0000);
                    epi_fixups.push(EpilogueFixup { word_idx: wi });
                }
                Terminator::Exit { next_rip, reason } => {
                    if reason != EXIT_SYSCALL && reason != EXIT_INT {
                        em.emit_mov_imm64(SCR0, next_rip);
                        em.emit_mov_imm32(SCR1, reason);
                        em.emit_mov_imm32(SCR2, 0);
                    }
                    let wi = em.words.len();
                    em.emit(0x1400_0000);
                    epi_fixups.push(EpilogueFixup { word_idx: wi });
                }
            }
        }

        // --- Shared Epilogue ---
        let epi_off = em.words.len();
        for pair in 0..8 {
            let r = (pair * 2) as u32;
            em.emit(stp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
        }
        em.emit(str_uimm(Width::B64, SCR0, STATE_PTR, OFF_RIP));
        em.emit(str_uimm(Width::B32, SCR1, STATE_PTR, OFF_EXIT_REASON));
        em.emit(str_uimm(Width::B32, SCR2, STATE_PTR, OFF_EXIT_IMM));
        em.emit(ldp_off(19, 20, SP, 16));
        em.emit(ldp_post(29, 30, SP, 32));
        em.emit(0xD65F_03C0); // RET

        // --- Branch Fixup Pass ---
        for fx in fixups {
            let dst = bb_offsets[fx.target_bb] as isize;
            let rel = dst - fx.word_idx as isize;
            em.words[fx.word_idx] = match fx.kind {
                FixupKind::B => 0x1400_0000 | ((rel as u32) & 0x03FF_FFFF),
                FixupKind::BCond(cond) => 0x5400_0000 | (((rel as u32) & 0x0007_FFFF) << 5) | cond,
            };
        }
        for ef in epi_fixups {
            let rel = epi_off as isize - ef.word_idx as isize;
            em.words[ef.word_idx] = 0x1400_0000 | ((rel as u32) & 0x03FF_FFFF);
        }

        let mut code = Vec::with_capacity(em.words.len() * 4);
        for w in em.words {
            code.extend_from_slice(&w.to_le_bytes());
        }

        Ok(CompiledCode {
            code,
            side_table: em.side_table,
            tso_plain_loads: em.tso_plain_loads,
            ordered_loads: em.ordered_loads,
        })
    }
}

struct Emitter {
    words: Vec<u32>,
    side_table: Vec<SideTableEntry>,
    tso_plain_loads: usize,
    ordered_loads: usize,
}

impl Emitter {
    fn emit(&mut self, ins: u32) {
        self.words.push(ins);
    }

    fn emit_mov_imm32(&mut self, rd: u32, val: u32) {
        self.emit(movz(false, rd, (val & 0xFFFF) as u16, 0));
        let hi = (val >> 16) as u16;
        if hi != 0 {
            self.emit(movk(false, rd, hi, 1));
        }
    }

    fn emit_mov_imm64(&mut self, rd: u32, val: u64) {
        let lo = (val & 0xFFFF) as u16;
        self.emit(movz(true, rd, lo, 0));
        for hw in 1..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u16;
            if chunk != 0 {
                self.emit(movk(true, rd, chunk, hw));
            }
        }
    }

    fn emit_addr(&mut self, dst: u32, addr: MemAddr) {
        match addr.base {
            Some(b) => self.emit(mov_reg(true, dst, b as u32)),
            None => self.emit(movz(true, dst, 0, 0)),
        }
        if let Some(idx) = addr.index {
            let sh = match addr.scale {
                2 => 1,
                4 => 2,
                8 => 3,
                _ => 0,
            };
            self.emit(add_reg_lsl(true, dst, dst, idx as u32, sh));
        }
        if addr.disp > 0 && addr.disp <= 0xFFF {
            self.emit(add_imm12(true, false, dst, dst, addr.disp as u32));
        } else if addr.disp < 0 && (-addr.disp) <= 0xFFF {
            self.emit(sub_imm12(true, false, dst, dst, (-addr.disp) as u32));
        } else if addr.disp != 0 {
            self.emit_mov_imm64(SCR2, addr.disp as i64 as u64);
            self.emit(add_reg(true, false, dst, dst, SCR2));
        }
    }
}

fn cc_to_arm64(cc: CondCode) -> u32 {
    match cc {
        CondCode::E => 0,
        CondCode::Ne => 1,
        CondCode::Ae => 2,
        CondCode::B => 3,
        CondCode::A => 8,
        CondCode::Be => 9,
        CondCode::Ge => 10,
        CondCode::L => 11,
        CondCode::G => 12,
        CondCode::Le => 13,
    }
}

// --- ARM64 encoding helpers ---

fn sf(is64: bool) -> u32 {
    (is64 as u32) << 31
}

fn size_bits(w: Width) -> u32 {
    match w {
        Width::B8 => 0,
        Width::B16 => 1,
        Width::B32 => 2,
        Width::B64 => 3,
    }
}

fn movz(is64: bool, rd: u32, imm16: u16, hw: u32) -> u32 {
    sf(is64) | 0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}

fn movk(is64: bool, rd: u32, imm16: u16, hw: u32) -> u32 {
    sf(is64) | 0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}

fn mov_reg(is64: bool, rd: u32, rm: u32) -> u32 {
    sf(is64) | 0x2A00_03E0 | (rm << 16) | rd
}

fn add_reg(is64: bool, s: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x0B00_0000 | (rm << 16) | (rn << 5) | rd
}

fn add_reg_lsl(is64: bool, rd: u32, rn: u32, rm: u32, shift: u32) -> u32 {
    sf(is64) | 0x0B00_0000 | (rm << 16) | (shift << 10) | (rn << 5) | rd
}

fn add_imm12(is64: bool, s: bool, rd: u32, rn: u32, imm12: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x1100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}

fn sub_reg(is64: bool, s: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x4B00_0000 | (rm << 16) | (rn << 5) | rd
}

fn sub_imm12(is64: bool, s: bool, rd: u32, rn: u32, imm12: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x5100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}

fn mul_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1B00_7C00 | (rm << 16) | (rn << 5) | rd
}

fn and_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x0A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn ands_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x6A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn bic_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x0A20_0000 | (rm << 16) | (rn << 5) | rd
}

fn orr_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x2A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn eor_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x4A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn lslv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_2000 | (rm << 16) | (rn << 5) | rd
}

fn lsrv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_2400 | (rm << 16) | (rn << 5) | rd
}

fn asrv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_2800 | (rm << 16) | (rn << 5) | rd
}

fn ubfm(is64: bool, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    sf(is64) | ((is64 as u32) << 22) | 0x5300_0000 | (immr << 16) | (imms << 10) | (rn << 5) | rd
}

fn ldr_uimm0(w: Width, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x3940_0000 | (rn << 5) | rt
}

fn str_uimm0(w: Width, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x3900_0000 | (rn << 5) | rt
}

fn str_uimm(w: Width, rt: u32, rn: u32, byte_off: u32) -> u32 {
    let scaled = byte_off / w.bytes();
    (size_bits(w) << 30) | 0x3900_0000 | ((scaled & 0xFFF) << 10) | (rn << 5) | rt
}

fn ldar(w: Width, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x08DF_FC00 | (rn << 5) | rt
}

fn stlr(w: Width, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x089F_FC00 | (rn << 5) | rt
}

fn stp_pre(rt1: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xA980_0000 | ((((imm / 8) as u32) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1
}

fn ldp_post(rt1: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xA8C0_0000 | ((((imm / 8) as u32) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1
}

fn stp_off(rt1: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xA900_0000 | ((((imm / 8) as u32) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1
}

fn ldp_off(rt1: u32, rt2: u32, rn: u32, imm: i32) -> u32 {
    0xA940_0000 | ((((imm / 8) as u32) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1
}
