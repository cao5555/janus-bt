//! `x86_64` and `i386` frontend powered by `iced-x86`.
//!
//! Performs BFS discovery of reachable basic blocks inside the code buffer so
//! forward and backward branches (hot loops) stay inside one multi-block `IrRegion`.

use crate::frontend::GuestFrontend;
use crate::ir::{
    AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, MemAddr, MemOrder, Operand,
    Terminator, Width,
};
use crate::state::{EXIT_HALT, EXIT_INT, EXIT_SYSCALL, EXIT_UNIMPL, REG_RSP};
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub struct X86Frontend;

impl GuestFrontend for X86Frontend {
    fn lift_region(&self, code: &[u8], base_va: u64, entry_va: u64, arch: GuestArch) -> Result<IrRegion, String> {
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
        let mut leaders = BTreeSet::new();
        let mut work = VecDeque::new();
        leaders.insert(entry_va);
        work.push_back(entry_va);

        let mut decoded_at: BTreeMap<u64, Instruction> = BTreeMap::new();

        while let Some(bb_start) = work.pop_front() {
            if bb_start < base_va || bb_start >= end_va {
                continue;
            }
            let mut va = bb_start;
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

                if let Some(_cc) = mnemonic_to_cc(mnemonic) {
                    let target = inst.near_branch_target();
                    if target >= base_va && target < end_va && leaders.insert(target) {
                        work.push_back(target);
                    }
                    if next_va >= base_va && next_va < end_va && leaders.insert(next_va) {
                        work.push_back(next_va);
                    }
                    break;
                }
                match mnemonic {
                    Mnemonic::Jmp => {
                        if inst.op_kind(0) == OpKind::NearBranch64
                            || inst.op_kind(0) == OpKind::NearBranch32
                            || inst.op_kind(0) == OpKind::NearBranch16
                        {
                            let target = inst.near_branch_target();
                            if target >= base_va && target < end_va && leaders.insert(target) {
                                work.push_back(target);
                            }
                        }
                        break;
                    }
                    Mnemonic::Ret
                    | Mnemonic::Syscall
                    | Mnemonic::Int
                    | Mnemonic::Hlt
                    | Mnemonic::Ud2 => {
                        break;
                    }
                    _ => {
                        va = next_va;
                        if leaders.contains(&va) {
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
        let mut blocks = Vec::with_capacity(sorted.len());
        for (id, &start_va) in sorted.iter().enumerate() {
            let mut insts = Vec::new();
            let term: Terminator;
            let mut va = start_va;
            loop {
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

                match m {
                    Mnemonic::Nop => insts.push(IrInst::Nop),
                    Mnemonic::Mov => lift_mov(inst, &mut insts, bitness)?,
                    Mnemonic::Movzx => {
                        let dst = reg_index(inst.op_register(0))?;
                        let src = reg_index(inst.op_register(1))?;
                        let src_width = reg_width(inst.op_register(1));
                        insts.push(IrInst::MovZx { dst, src, src_width });
                    }
                    Mnemonic::Lea => {
                        let dst = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        let addr = extract_mem_addr(inst)?;
                        insts.push(IrInst::Lea { dst, addr, width });
                    }
                    Mnemonic::Add => lift_alu(inst, AluBinOp::Add, &mut insts, true)?,
                    Mnemonic::Sub => lift_alu(inst, AluBinOp::Sub, &mut insts, true)?,
                    Mnemonic::Imul if inst.op_count() == 2 => {
                        lift_alu(inst, AluBinOp::Mul, &mut insts, true)?
                    }
                    Mnemonic::And => lift_alu(inst, AluBinOp::And, &mut insts, true)?,
                    Mnemonic::Or => lift_alu(inst, AluBinOp::Or, &mut insts, true)?,
                    Mnemonic::Xor => lift_alu(inst, AluBinOp::Xor, &mut insts, true)?,
                    Mnemonic::Shl | Mnemonic::Sal => lift_alu(inst, AluBinOp::Shl, &mut insts, true)?,
                    Mnemonic::Shr => lift_alu(inst, AluBinOp::Shr, &mut insts, true)?,
                    Mnemonic::Sar => lift_alu(inst, AluBinOp::Sar, &mut insts, true)?,
                    Mnemonic::Inc => {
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
                    Mnemonic::Dec => {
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
                    Mnemonic::Cmp => {
                        let (lhs, width) = match inst.op_kind(0) {
                            OpKind::Register => {
                                (reg_index(inst.op_register(0))?, reg_width(inst.op_register(0)))
                            }
                            _ => return Err(format!("unsupported CMP lhs at 0x{va:x}")),
                        };
                        let rhs = extract_operand(inst, 1, width)?;
                        insts.push(IrInst::Cmp { lhs, rhs, width });
                    }
                    Mnemonic::Test => {
                        let lhs = reg_index(inst.op_register(0))?;
                        let width = reg_width(inst.op_register(0));
                        let rhs = extract_operand(inst, 1, width)?;
                        insts.push(IrInst::Test { lhs, rhs, width });
                    }
                    Mnemonic::Push => {
                        let w = if bitness == 64 { Width::B64 } else { Width::B32 };
                        let src = extract_operand(inst, 0, w)?;
                        insts.push(IrInst::Push { src, width: w });
                    }
                    Mnemonic::Pop => {
                        let w = if bitness == 64 { Width::B64 } else { Width::B32 };
                        let dst = reg_index(inst.op_register(0))?;
                        insts.push(IrInst::Pop { dst, width: w });
                    }
                    Mnemonic::Jmp => {
                        let target_va = inst.near_branch_target();
                        if let Some(&tbb) = va_to_id.get(&target_va) {
                            term = Terminator::Branch { target: tbb };
                        } else {
                            term = Terminator::Exit {
                                next_rip: target_va,
                                reason: EXIT_UNIMPL,
                            };
                        }
                        break;
                    }
                    Mnemonic::Call => {
                        let w = if bitness == 64 { Width::B64 } else { Width::B32 };
                        insts.push(IrInst::Push {
                            src: Operand::Imm(next_va),
                            width: w,
                        });
                        // Direct call exits region for Phase 1 runtime dispatch.
                        let _ = REG_RSP;
                        term = Terminator::Exit {
                            next_rip: inst.near_branch_target(),
                            reason: EXIT_UNIMPL,
                        };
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
                    Mnemonic::Hlt | Mnemonic::Ud2 => {
                        term = Terminator::Exit {
                            next_rip: va,
                            reason: EXIT_HALT,
                        };
                        break;
                    }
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

        Ok(IrRegion {
            arch,
            entry_va,
            blocks,
        })
    }
}

fn lift_mov(inst: &Instruction, insts: &mut Vec<IrInst>, _bitness: u32) -> Result<(), String> {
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
        (OpKind::Register, _) if k1 != OpKind::Memory => {
            let dst = reg_index(inst.op_register(0))?;
            let width = reg_width(inst.op_register(0));
            let src = extract_operand(inst, 1, width)?;
            insts.push(IrInst::Mov { dst, src, width });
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
        (OpKind::Memory, _) => {
            let addr = extract_mem_addr(inst)?;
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
    let dst = reg_index(inst.op_register(0))?;
    let width = reg_width(inst.op_register(0));
    let src = extract_operand(inst, 1, width)?;
    insts.push(IrInst::Alu {
        op,
        dst,
        src,
        width,
        set_flags,
    });
    Ok(())
}

fn extract_mem_addr(inst: &Instruction) -> Result<MemAddr, String> {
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
        base,
        index,
        scale,
        disp,
    })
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
        _ => None,
    }
}

pub fn reg_index(r: Register) -> Result<u8, String> {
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
