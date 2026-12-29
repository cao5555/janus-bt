//! Optimizer passes operating on guest-agnostic `IrRegion`.
//!
//! Currently implements Dead Flag Elimination (DFE) using backward CFG liveness
//! analysis so ALU ops whose condition flags are overwritten before any `CondBranch`
//! or region exit stop computing NZCV flags.

use crate::ir::{AluBinOp, IrInst, IrRegion, Terminator};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptStats {
    pub flags_before: usize,
    pub flags_eliminated: usize,
}

pub fn optimize_region(region: &mut IrRegion, enable_dfe: bool) -> OptStats {
    if !enable_dfe {
        let mut before = 0;
        for b in &region.blocks {
            for inst in &b.insts {
                if let IrInst::Alu { set_flags: true, .. } = inst {
                    before += 1;
                }
            }
        }
        return OptStats {
            flags_before: before,
            flags_eliminated: 0,
        };
    }
    dead_flag_elimination(region)
}

fn dead_flag_elimination(region: &mut IrRegion) -> OptStats {
    let n = region.blocks.len();
    let mut live_in = vec![false; n];
    let mut live_out = vec![false; n];

    // Fixed-point backward liveness over the CFG for NZCV flags.
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let b = &region.blocks[i];
            let mut out = match b.term {
                Terminator::Branch { target } => live_in[target],
                Terminator::CondBranch { target, fallthrough, .. } => {
                    // CondBranch directly reads flags.
                    let _ = (live_in[target], live_in[fallthrough]);
                    true
                }
                Terminator::Return | Terminator::Exit { .. } => true,
            };
            live_out[i] = out;
            for inst in b.insts.iter().rev() {
                match inst {
                    IrInst::Cmp { .. } | IrInst::Test { .. } => out = false,
                    IrInst::Alu { op, .. } if op_clobbers_flags(*op) => out = false,
                    IrInst::Syscall { .. } | IrInst::Int { .. } => out = true,
                    _ => {}
                }
            }
            if live_in[i] != out {
                live_in[i] = out;
                changed = true;
            }
        }
    }

    let mut before = 0;
    let mut eliminated = 0;

    for i in 0..n {
        let b = &mut region.blocks[i];
        let mut live = match b.term {
            Terminator::Branch { target } => live_in[target],
            Terminator::CondBranch { .. } => true,
            Terminator::Return | Terminator::Exit { .. } => true,
        };
        for inst in b.insts.iter_mut().rev() {
            match inst {
                IrInst::Cmp { .. } | IrInst::Test { .. } => {
                    live = false;
                }
                IrInst::Alu { op, set_flags, .. } => {
                    if *set_flags {
                        before += 1;
                        if !live {
                            *set_flags = false;
                            eliminated += 1;
                        }
                    }
                    if op_clobbers_flags(*op) {
                        live = false;
                    }
                }
                IrInst::Syscall { .. } | IrInst::Int { .. } => {
                    live = true;
                }
                _ => {}
            }
        }
    }

    OptStats {
        flags_before: before,
        flags_eliminated: eliminated,
    }
}

fn op_clobbers_flags(op: AluBinOp) -> bool {
    matches!(
        op,
        AluBinOp::Add
            | AluBinOp::Sub
            | AluBinOp::And
            | AluBinOp::Or
            | AluBinOp::Xor
            | AluBinOp::Shl
            | AluBinOp::Shr
            | AluBinOp::Sar
    )
}
