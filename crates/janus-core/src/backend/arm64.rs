//! Hand-crafted ARM64 backend with 1:1 pinned x86 register allocation (zero spill)
//! and an inline Indirect Branch Cache (IBC) chaining `CALL`/`RET`/indirect jumps
//! directly between compiled region bodies with zero prologue/epilogue overhead.
//!
//! ABI of emitted entry point:
//!   `extern "C" fn(state: *mut CpuState)`
//!
//! Register assignment:
//! - `X0..X15` : Guest `RAX..R15` (pinned for the entire region!)
//! - `X16`     : Scratch 0 (`target_rip` on exit/IBC)
//! - `X17`     : Scratch 1 (`exit_reason` on exit)
//! - `X19`     : `CpuState*` (callee-saved)
//! - `X20`     : Scratch 2 (`exit_imm` on exit)
//! - `X21`     : Scratch 3 (for memory-ALU / div / cmov)
//! - `X29/X30` : Frame pointer / Link register

use crate::backend::{AotReloc, AotRelocKind, CompileOpts, CompiledCode, DirectPatchSite, HostBackend, PicSite};
use crate::caps::TargetCaps;
use crate::ir::{
    AluBinOp, BitModOp, CondCode, FpBinOp, GuestArch, IndexExt, IrInst, IrRegion, MemAddr,
    MemOrder, Operand, SegBase, SideTableEntry, SimdBitOp, SimdElem, Terminator, Width, XmmSrc,
};
use crate::state::{
    EXIT_BRANCH, EXIT_INT, EXIT_PIC_MISS, EXIT_RETURN, EXIT_SYSCALL, OFF_CALL_IBC_PTR,
    OFF_EXIT_IMM, OFF_EXIT_REASON, OFF_FS_BASE, OFF_GS_BASE, OFF_IBC_HITS, OFF_IBC_PTR,
    OFF_PIC_SITE_PTR, OFF_RIP, OFF_XMM, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP,
};

const SCR0: u32 = 16;
const SCR1: u32 = 17;
const STATE_PTR: u32 = 19;
const SCR2: u32 = 20;
const SCR3: u32 = 21;
const CALL_IBC_REG: u32 = 23;
const XZR: u32 = 31;
const SP: u32 = 31;

/// Exact byte offset right after prologue where `X0..X15`, `Q0..Q15`, `X19`, `X22=0`, `X23..X28`, and `X29=SP` are initialized.
/// 16-byte aligned (`32 * 4 = 128`) so every `body_ptr()` in `JitArena` is 16B aligned.
pub const BODY_ENTRY_OFFSET: usize = 32 * 4;

struct Fixup {
    word_idx: usize,
    src_bb: usize,
    target_bb: usize,
    kind: FixupKind,
}

struct LabelFixup {
    word_idx: usize,
    kind: FixupKind,
}

struct CallSlowStub {
    target_va: u64,
    wi_patch: usize,
}

struct PicColdStub {
    slot_word_idx: usize,
    slot_num: u32,
    is_call: bool,
    promote_slot0_word_idx: Option<usize>,
}

/// Emit a dual-entry, minimal-spill, direct-ABI ARM64 trampoline for hot SysV x86_64 C/`libm` thunks.
///
/// Returns `(code_bytes, tail_entry_byte_offset)`:
/// - Offset `0` (`call_ptr`, `is_call == true` / `call_ibc`): zero guest-stack load, zero `CMP X22`,
///   returns straight to caller via hardware `RET`.
/// - Offset `tail_entry_off` (`tail_ptr`, `is_call == false` / `ibc`): pops `ret_va` from `[X4], #8`,
///   verifies `X22`, and unwinds to `slow_exit` on shadow-RAS mismatch.
pub fn emit_arm64_fast_thunk_trampoline(kind: crate::runtime::FastThunkKind) -> (Vec<u8>, usize) {
    use crate::runtime::FastThunkKind;
    let mut words = Vec::with_capacity(96);
    let emit_compact_mov64 = |words: &mut Vec<u32>, rd: u32, val: u64| {
        let hws = [
            (val & 0xFFFF) as u16,
            ((val >> 16) & 0xFFFF) as u16,
            ((val >> 32) & 0xFFFF) as u16,
            ((val >> 48) & 0xFFFF) as u16,
        ];
        if let Some(first) = hws.iter().position(|&c| c != 0) {
            words.push(movz(true, rd, hws[first], first as u32));
            for (hw, &c) in hws.iter().enumerate() {
                if hw != first && c != 0 {
                    words.push(movk(true, rd, c, hw as u32));
                }
            }
        } else {
            words.push(movz(true, rd, 0, 0));
        }
    };

    let emit_fast_body = |words: &mut Vec<u32>| match kind {
        FastThunkKind::InlineSqrtF64
        | FastThunkKind::InlineSqrtF32
        | FastThunkKind::InlineFloorF64
        | FastThunkKind::InlineCeilF64 => {
            let op = match kind {
                FastThunkKind::InlineSqrtF64 => 0x1E61_C000u32,  // fsqrt d0, d0
                FastThunkKind::InlineSqrtF32 => 0x1E21_C000u32,  // fsqrt s0, s0
                FastThunkKind::InlineFloorF64 => 0x1E65_4000u32, // frintm d0, d0
                FastThunkKind::InlineCeilF64 => 0x1E64_C000u32,  // frintp d0, d0
                _ => unreachable!(),
            };
            words.push(op);
            words.push(ldr_uimm(Width::B64, SCR0, STATE_PTR, crate::state::OFF_NATIVE_THUNK_HITS));
            words.push(add_imm12(true, false, SCR0, SCR0, 1));
            words.push(str_uimm(Width::B64, SCR0, STATE_PTR, crate::state::OFF_NATIVE_THUNK_HITS));
        }
        FastThunkKind::DirectFp1F64(p)
        | FastThunkKind::DirectFp2F64(p)
        | FastThunkKind::DirectFp1F32(p)
        | FastThunkKind::DirectFp2F32(p)
        | FastThunkKind::DirectSysVInt3(p) => {
            words.push(stp_pre(22, 30, SP, -80));
            words.push(stp_off(3, 4, SP, 16));
            words.push(stp_off(5, 12, SP, 32));
            words.push(stp_off(13, 14, SP, 48));
            words.push(str_uimm(Width::B64, 15, SP, 64));
            if matches!(kind, FastThunkKind::DirectSysVInt3(_)) {
                words.push(mov_reg(true, 0, 7)); // X0 = RDI
                words.push(mov_reg(true, 1, 6)); // X1 = RSI (X2 = RDX already)
            }
            emit_compact_mov64(words, SCR0, p as u64);
            words.push(0xD63F_0000 | (SCR0 << 5)); // BLR X16
            words.push(ldr_uimm(Width::B64, SCR0, STATE_PTR, crate::state::OFF_NATIVE_THUNK_HITS));
            words.push(add_imm12(true, false, SCR0, SCR0, 1));
            words.push(str_uimm(Width::B64, SCR0, STATE_PTR, crate::state::OFF_NATIVE_THUNK_HITS));
            words.push(ldr_uimm(Width::B64, 15, SP, 64));
            words.push(ldp_off(13, 14, SP, 48));
            words.push(ldp_off(5, 12, SP, 32));
            words.push(ldp_off(3, 4, SP, 16));
            words.push(ldp_post(22, 30, SP, 80));
        }
    };

    // Call entry (offset 0): zero guest-stack load, zero X22 compare, direct hardware RET.
    emit_fast_body(&mut words);
    words.push(0xD65F_03C0); // ret

    // Tail entry (`tail_entry_off`): pops guest `ret_va`, checks X22, falls through to `slow_exit`.
    let tail_entry_off = words.len() * 4;
    emit_fast_body(&mut words);
    words.push(ldr_post_idx(Width::B64, SCR0, REG_RSP as u32, 8));
    words.push(sub_reg(true, true, XZR, SCR0, 22));
    words.push(0x5400_0041); // b.ne +8 -> slow_exit
    words.push(0xD65F_03C0); // ret

    // slow_exit: sync full guest state (X0..X15 + Q0..Q15) and unwind cleanly to Rust runtime.
    for pair in 0..8 {
        let r = (pair * 2) as u32;
        words.push(stp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
    }
    for qp in 0..8u32 {
        words.push(stp_q_off(qp * 2, qp * 2 + 1, STATE_PTR, (OFF_XMM + qp * 32) as i32));
    }
    words.push(str_uimm(Width::B64, SCR0, STATE_PTR, OFF_RIP));
    words.push(movz(false, SCR1, EXIT_BRANCH as u16, 0));
    words.push(str_uimm(Width::B32, SCR1, STATE_PTR, OFF_EXIT_REASON));
    words.push(str_uimm(Width::B32, XZR, STATE_PTR, OFF_EXIT_IMM));
    words.push(add_imm12(true, false, SP, 29, 0));
    for qp in 0..4u32 {
        words.push(ldp_q_off(8 + qp * 2, 9 + qp * 2, SP, (96 + qp * 32) as i32));
    }
    words.push(ldp_off(27, 28, SP, 80));
    words.push(ldp_off(25, 26, SP, 64));
    words.push(ldp_off(23, 24, SP, 48));
    words.push(ldp_off(21, 22, SP, 32));
    words.push(ldp_off(19, 20, SP, 16));
    words.push(ldp_post(29, 30, SP, 224));
    words.push(0xD65F_03C0); // RET

    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    (out, tail_entry_off)
}

/// Emit a dual-entry ARM64 trampoline that invokes an x86_64 SysV `NativeThunkFn`
/// directly from `MAP_JIT` without tearing down the caller's prologue/epilogue.
///
/// Returns `(code_bytes, tail_entry_byte_offset = 4)`:
/// - Offset `0` (`call_ptr`): pushes guest `X22` (`ret_va`) to `[RSP-8]` for SysV stack arg ABI,
///   then falls into offset `4`.
/// - Offset `4` (`tail_ptr`): saves guest `X0..X15` + `Q0..Q15`, calls `helper(state, thunk_fn_ptr)`,
///   reloads guest state, pops guest `ret_va`, and uses hardware `RET` when `ret_va == X22`.
pub fn emit_arm64_thunk_trampoline(thunk_fn_ptr: usize, helper_ptr: usize) -> (Vec<u8>, usize) {
    let mut words = Vec::with_capacity(80);
    let emit_mov64 = |words: &mut Vec<u32>, rd: u32, val: u64| {
        words.push(movz(true, rd, (val & 0xFFFF) as u16, 0));
        words.push(movk(true, rd, ((val >> 16) & 0xFFFF) as u16, 1));
        words.push(movk(true, rd, ((val >> 32) & 0xFFFF) as u16, 2));
        words.push(movk(true, rd, ((val >> 48) & 0xFFFF) as u16, 3));
    };
    // Call entry (offset 0): materialize guest ret_va on stack for generic thunks (stack args / exit).
    words.push(str_pre_idx(Width::B64, 22, REG_RSP as u32, -8));
    // Tail entry (offset 4): caller / IBC already pushed guest ret_va.
    let tail_entry_off = words.len() * 4;
    words.push(stp_pre(22, 30, SP, -16));
    for pair in 0..8 {
        let r = (pair * 2) as u32;
        words.push(stp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
    }
    for qp in 0..8u32 {
        words.push(stp_q_off(qp * 2, qp * 2 + 1, STATE_PTR, (OFF_XMM + qp * 32) as i32));
    }
    words.push(mov_reg(true, 0, STATE_PTR));
    emit_mov64(&mut words, 1, thunk_fn_ptr as u64);
    emit_mov64(&mut words, SCR0, helper_ptr as u64);
    words.push(0xD63F_0000 | (SCR0 << 5)); // BLR X16 -> invoke_native_thunk_fast(state, thunk_ptr)
    for qp in 0..8u32 {
        words.push(ldp_q_off(qp * 2, qp * 2 + 1, STATE_PTR, (OFF_XMM + qp * 32) as i32));
    }
    for pair in 0..8 {
        let r = (pair * 2) as u32;
        words.push(ldp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
    }
    words.push(ldp_post(22, 30, SP, 16));
    words.push(ldr_post_idx(Width::B64, SCR0, REG_RSP as u32, 8));
    words.push(sub_reg(true, true, XZR, SCR0, 22)); // cmp x16, x22
    words.push(0x5400_0041); // b.ne +8 (skip RET -> slow_exit)
    words.push(0xD65F_03C0); // RET (hardware ARM64 RAS!)
    // slow_exit: persist updated RSP + popped rip and unwind cleanly to Rust runtime.
    words.push(str_uimm(Width::B64, REG_RSP as u32, STATE_PTR, (REG_RSP as u32) * 8));
    words.push(str_uimm(Width::B64, SCR0, STATE_PTR, OFF_RIP));
    words.push(movz(false, SCR1, EXIT_BRANCH as u16, 0));
    words.push(str_uimm(Width::B32, SCR1, STATE_PTR, OFF_EXIT_REASON));
    words.push(str_uimm(Width::B32, XZR, STATE_PTR, OFF_EXIT_IMM));
    words.push(add_imm12(true, false, SP, 29, 0));
    for qp in 0..4u32 {
        words.push(ldp_q_off(8 + qp * 2, 9 + qp * 2, SP, (96 + qp * 32) as i32));
    }
    words.push(ldp_off(27, 28, SP, 80));
    words.push(ldp_off(25, 26, SP, 64));
    words.push(ldp_off(23, 24, SP, 48));
    words.push(ldp_off(21, 22, SP, 32));
    words.push(ldp_off(19, 20, SP, 16));
    words.push(ldp_post(29, 30, SP, 224));
    words.push(0xD65F_03C0); // RET
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    (out, tail_entry_off)
}

struct SwitchTableEmit {
    adr_word_idx: usize,
    targets: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagUse {
    Dead,
    EqOnly,
    UnsignedEq,
    All,
}

fn merge_flag_use_cc(cur: FlagUse, cc: CondCode) -> FlagUse {
    let need = match cc {
        CondCode::E | CondCode::Ne => FlagUse::EqOnly,
        CondCode::B | CondCode::Be | CondCode::A | CondCode::Ae => FlagUse::UnsignedEq,
        _ => FlagUse::All,
    };
    match (cur, need) {
        (FlagUse::All, _) | (_, FlagUse::All) => FlagUse::All,
        (FlagUse::UnsignedEq, _) | (_, FlagUse::UnsignedEq) => FlagUse::UnsignedEq,
        (FlagUse::EqOnly, _) | (_, FlagUse::EqOnly) => FlagUse::EqOnly,
        (FlagUse::Dead, FlagUse::Dead) => FlagUse::Dead,
    }
}

fn compute_xmm_live_out(region: &IrRegion) -> Vec<u16> {
    let n = region.blocks.len();
    let mut use_m = vec![0u16; n];
    let mut kill_m = vec![0u16; n];
    let mut has_barrier = vec![false; n];
    for (i, bb) in region.blocks.iter().enumerate() {
        let mut live = 0u16;
        let mut killed = 0u16;
        let mut bar = false;
        for inst in bb.insts.iter().rev() {
            let (rm, _wm, full, barrier) = crate::opt::inst_xmm_rw(inst);
            if barrier {
                bar = true;
                live = 0xFFFF;
                killed = 0;
            } else {
                live = (live & !full) | rm;
                killed = (killed & !rm) | full;
            }
        }
        use_m[i] = live;
        kill_m[i] = killed;
        has_barrier[i] = bar;
    }
    let mut live_in = vec![0u16; n];
    let mut live_out = vec![0u16; n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut out = 0u16;
            match &region.blocks[i].term {
                Terminator::Branch { target } => {
                    if *target < n {
                        out |= live_in[*target];
                    } else {
                        out = 0xFFFF;
                    }
                }
                Terminator::CondBranch {
                    target,
                    fallthrough,
                    ..
                }
                | Terminator::CbzBranch {
                    target,
                    fallthrough,
                    ..
                } => {
                    if *target < n {
                        out |= live_in[*target];
                    } else {
                        out = 0xFFFF;
                    }
                    if *fallthrough < n {
                        out |= live_in[*fallthrough];
                    } else {
                        out = 0xFFFF;
                    }
                }
                Terminator::SwitchTable { targets, .. } => {
                    for &t in targets {
                        if t < n {
                            out |= live_in[t];
                        } else {
                            out = 0xFFFF;
                        }
                    }
                }
                _ => out = 0xFFFF,
            }
            let inp = if has_barrier[i] {
                0xFFFF
            } else {
                (out & !kill_m[i]) | use_m[i]
            };
            if out != live_out[i] || inp != live_in[i] {
                live_out[i] = out;
                live_in[i] = inp;
                changed = true;
            }
        }
    }
    live_out
}

fn xmm_reg_dead_after(bb: &crate::ir::BasicBlock, after_bi: usize, reg: u8, live_out: u16) -> bool {
    if reg >= 16 {
        return false;
    }
    let rb = 1u16 << reg;
    for inst in &bb.insts[(after_bi + 1)..] {
        let (rm, _wm, full, barrier) = crate::opt::inst_xmm_rw(inst);
        if barrier || (rm & rb) != 0 {
            return false;
        }
        if (full & rb) != 0 {
            return true;
        }
    }
    (live_out & rb) == 0
}

fn compute_flags_live_out(region: &IrRegion) -> Vec<bool> {
    let n = region.blocks.len();
    let mut live_in = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let b = &region.blocks[i];
            let mut out = match b.term {
                Terminator::Branch { target } => live_in[target],
                Terminator::CbzBranch {
                    target,
                    fallthrough,
                    ..
                } => live_in[target] || live_in[fallthrough],
                Terminator::SwitchTable { ref targets, .. } => targets.iter().any(|&t| live_in[t]),
                Terminator::CondBranch { .. }
                | Terminator::DirectBranchExt { .. }
                | Terminator::DirectCallExt { .. }
                | Terminator::IndirectCallExt { .. }
                | Terminator::IndirectMemCallExt { .. }
                | Terminator::IndirectBranch { .. }
                | Terminator::IndirectMemBranch { .. }
                | Terminator::Exit { .. } => true,
                Terminator::Return | Terminator::Arm64Return { .. } => false,
            };
            for inst in b.insts.iter().rev() {
                match inst {
                    IrInst::CMov { .. }
                    | IrInst::SetCc { .. }
                    | IrInst::SetCcMem { .. }
                    | IrInst::CondSelect { .. }
                    | IrInst::CondCmp { .. }
                    | IrInst::Adc { .. }
                    | IrInst::Sbb { .. }
                    | IrInst::Syscall { .. }
                    | IrInst::Int { .. } => out = true,
                    IrInst::Cmp { .. }
                    | IrInst::CmpMem { .. }
                    | IrInst::Test { .. }
                    | IrInst::TestMem { .. }
                    | IrInst::BitTest { .. }
                    | IrInst::BitTestMod { .. }
                    | IrInst::XmmCmp { .. }
                    | IrInst::AtomicCmpXchg { .. }
                    | IrInst::AtomicXadd { .. }
                    | IrInst::BitScan { .. }
                    | IrInst::Neg { .. } => out = false,
                    IrInst::Alu { op, .. }
                    | IrInst::Alu3 { op, .. }
                    | IrInst::Alu3Ext { op, .. }
                    | IrInst::Alu3Shifted { op, .. }
                    | IrInst::AluMem { op, .. }
                        if matches!(
                            op,
                            AluBinOp::Add
                                | AluBinOp::Sub
                                | AluBinOp::And
                                | AluBinOp::Or
                                | AluBinOp::Xor
                                | AluBinOp::Shl
                                | AluBinOp::Shr
                                | AluBinOp::Sar
                        ) =>
                    {
                        out = false;
                    }
                    _ => {}
                }
            }
            if live_in[i] != out {
                live_in[i] = out;
                changed = true;
            }
        }
    }
    let mut live_out = vec![false; n];
    for i in 0..n {
        live_out[i] = match region.blocks[i].term {
            Terminator::Branch { target } => live_in[target],
            Terminator::CbzBranch {
                target,
                fallthrough,
                ..
            } => live_in[target] || live_in[fallthrough],
            Terminator::SwitchTable { ref targets, .. } => targets.iter().any(|&t| live_in[t]),
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            } => live_in[target] || live_in[fallthrough],
            Terminator::Return | Terminator::Arm64Return { .. } => false,
            _ => true,
        };
    }
    live_out
}

fn flag_use_after(
    bb: &crate::ir::BasicBlock,
    inst_idx: usize,
    flags_live_out: bool,
) -> FlagUse {
    let mut use_kind = FlagUse::Dead;
    for inst in &bb.insts[(inst_idx + 1)..] {
        match *inst {
            IrInst::GuestPc(_) | IrInst::Nop => continue,
            IrInst::CMov { cc, .. }
            | IrInst::SetCc { cc, .. }
            | IrInst::SetCcMem { cc, .. }
            | IrInst::CondSelect { cc, .. } => {
                use_kind = merge_flag_use_cc(use_kind, cc);
                if use_kind == FlagUse::All {
                    return FlagUse::All;
                }
            }
            IrInst::Adc { .. }
            | IrInst::Sbb { .. }
            | IrInst::CondCmp { .. }
            | IrInst::Syscall { .. }
            | IrInst::Int { .. } => return FlagUse::All,
            IrInst::Cmp { .. }
            | IrInst::CmpMem { .. }
            | IrInst::Test { .. }
            | IrInst::TestMem { .. }
            | IrInst::BitTest { .. }
            | IrInst::BitTestMod { .. }
            | IrInst::XmmCmp { .. }
            | IrInst::AtomicCmpXchg { .. }
            | IrInst::AtomicXadd { .. }
            | IrInst::BitScan { .. }
            | IrInst::Neg { set_flags: true, .. }
            | IrInst::Alu { set_flags: true, .. }
            | IrInst::Alu3 { set_flags: true, .. }
            | IrInst::Alu3Shifted { set_flags: true, .. }
            | IrInst::Alu3Ext { set_flags: true, .. }
            | IrInst::AluMem { set_flags: true, .. } => return use_kind,
            _ => {}
        }
    }
    match bb.term {
        Terminator::CondBranch { cc, .. } => {
            if flags_live_out {
                FlagUse::All
            } else {
                merge_flag_use_cc(use_kind, cc)
            }
        }
        Terminator::Branch { .. }
        | Terminator::CbzBranch { .. }
        | Terminator::SwitchTable { .. } => {
            if flags_live_out {
                FlagUse::All
            } else {
                use_kind
            }
        }
        _ => FlagUse::All,
    }
}

fn update_zext_masks(inst: &IrInst, z8: &mut u16, z16: &mut u16) {
    let old_z8 = *z8;
    let old_z16 = *z16;
    let written = inst_written_gpr_mask(inst);
    *z8 &= !written;
    *z16 &= !written;
    match *inst {
        IrInst::MovZx {
            dst,
            src_width: Width::B8,
            ..
        }
        | IrInst::Load {
            dst,
            width: Width::B8,
            ..
        } if dst < 16 => {
            let b = 1u16 << dst;
            *z8 |= b;
            *z16 |= b;
        }
        IrInst::MovZx {
            dst,
            src_width: Width::B16,
            ..
        }
        | IrInst::Load {
            dst,
            width: Width::B16,
            ..
        } if dst < 16 => {
            *z16 |= 1u16 << dst;
        }
        IrInst::Mov {
            dst,
            src: Operand::Imm(v),
            width: Width::B32 | Width::B64,
        }
        | IrInst::Alu {
            op: AluBinOp::And,
            dst,
            src: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        } if dst < 16 => {
            let b = 1u16 << dst;
            if v <= 0xFF {
                *z8 |= b;
                *z16 |= b;
            } else if v <= 0xFFFF {
                *z16 |= b;
            }
        }
        IrInst::Alu {
            dst,
            width: Width::B8,
            ..
        }
        | IrInst::Mov {
            dst,
            width: Width::B8,
            ..
        } if dst < 16 => {
            let b = 1u16 << dst;
            *z8 |= old_z8 & b;
            *z16 |= old_z16 & b;
        }
        IrInst::Alu {
            dst,
            width: Width::B16,
            ..
        }
        | IrInst::Mov {
            dst,
            width: Width::B16,
            ..
        } if dst < 16 => {
            *z16 |= old_z16 & (1u16 << dst);
        }
        _ => {}
    }
}

pub(crate) fn encode_arm64_bitmask_imm(is64: bool, val: u64) -> Option<(u32, u32, u32)> {
    let v = if is64 {
        if val == 0 || val == u64::MAX {
            return None;
        }
        val
    } else {
        let v32 = val & 0xFFFF_FFFF;
        if v32 == 0 || v32 == 0xFFFF_FFFF {
            return None;
        }
        v32 | (v32 << 32)
    };
    let sizes: &[u32] = if is64 {
        &[2, 4, 8, 16, 32, 64]
    } else {
        &[2, 4, 8, 16, 32]
    };
    for &size in sizes {
        if v.rotate_right(size) != v {
            continue;
        }
        let mask = if size == 64 {
            u64::MAX
        } else {
            (1u64 << size) - 1
        };
        let elem = v & mask;
        if elem == 0 || elem == mask {
            return None;
        }
        let ones = elem.count_ones();
        let target = (1u64 << ones) - 1;
        let r = if (elem & 1) == 0 {
            elem.trailing_zeros()
        } else {
            let inv = (!elem) & mask;
            let tz = inv.trailing_zeros();
            let r_raw = tz + (inv >> tz).trailing_ones();
            if r_raw == size { 0 } else { r_raw }
        };
        if r >= size {
            return None;
        }
        let rotated = if r == 0 {
            elem
        } else if size == 64 {
            elem.rotate_right(r)
        } else {
            ((elem >> r) | (elem << (size - r))) & mask
        };
        if rotated != target {
            return None;
        }
        let immr = (size - r) % size;
        let n = if size == 64 { 1 } else { 0 };
        let imms = if size == 64 {
            ones - 1
        } else {
            ((!(size * 2 - 1)) & 0x3F) | (ones - 1)
        };
        return Some((n, immr, imms));
    }
    None
}

fn logical_imm(is64: bool, opc: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    sf(is64) | (opc << 29) | 0x1200_0000 | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
}

fn movn(is64: bool, rd: u32, imm16: u16, hw: u32) -> u32 {
    sf(is64) | 0x1280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}

fn is_single_insn_mov_imm(is64: bool, val: u64) -> bool {
    if !is64 {
        let v = val as u32;
        let lo = (v & 0xFFFF) as u16;
        let hi = (v >> 16) as u16;
        hi == 0 || lo == 0 || hi == 0xFFFF || lo == 0xFFFF
    } else {
        let mut non_zero = 0u32;
        let mut non_ones = 0u32;
        for hw in 0..4u32 {
            let c = ((val >> (hw * 16)) & 0xFFFF) as u16;
            if c != 0 {
                non_zero += 1;
            }
            if c != 0xFFFF {
                non_ones += 1;
            }
        }
        non_zero <= 1 || non_ones <= 1
    }
}

fn block_clobbers_hoist(bb: &crate::ir::BasicBlock) -> bool {
    matches!(
        bb.term,
        Terminator::DirectCallExt { .. }
            | Terminator::IndirectCallExt { .. }
            | Terminator::IndirectMemCallExt { .. }
    )
        || bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::Syscall { .. }
                    | IrInst::Int { .. }
                    | IrInst::RepMovs { .. }
                    | IrInst::RepStos { .. }
                    | IrInst::VecSumU64Loop { .. }
                    | IrInst::StridedStoreLoop { .. }
                    | IrInst::XmmFillLoop { .. }
            )
        })
}

fn collect_hoist_const_cand(inst: &IrInst) -> Option<u64> {
    match *inst {
        IrInst::Store {
            src: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        }
        | IrInst::Mov {
            src: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        } => {
            let is64 = matches!(
                *inst,
                IrInst::Store {
                    width: Width::B64,
                    ..
                } | IrInst::Mov {
                    width: Width::B64,
                    ..
                }
            );
            if !is_single_insn_mov_imm(is64, v) {
                Some(v)
            } else {
                None
            }
        }
        IrInst::Cmp {
            rhs: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        }
        | IrInst::CmpMem {
            rhs: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        } => {
            let is64 = matches!(
                *inst,
                IrInst::Cmp {
                    width: Width::B64,
                    ..
                } | IrInst::CmpMem {
                    width: Width::B64,
                    ..
                }
            );
            if !(v <= 0xFFF || (v <= 0xFFF_000 && (v & 0xFFF) == 0))
                && !is_single_insn_mov_imm(is64, v)
            {
                Some(v)
            } else {
                None
            }
        }
        IrInst::Alu {
            op,
            src: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        }
        | IrInst::Alu3 {
            op,
            rhs: Operand::Imm(v),
            width: Width::B32 | Width::B64,
            ..
        } => {
            let is64 = matches!(
                *inst,
                IrInst::Alu {
                    width: Width::B64,
                    ..
                } | IrInst::Alu3 {
                    width: Width::B64,
                    ..
                }
            );
            if matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar) {
                return None;
            }
            if matches!(op, AluBinOp::Add | AluBinOp::Sub)
                && (v <= 0xFFF || (v <= 0xFFF_000 && (v & 0xFFF) == 0))
            {
                return None;
            }
            if matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor)
                && encode_arm64_bitmask_imm(is64, v).is_some()
            {
                return None;
            }
            if !is_single_insn_mov_imm(is64, v) {
                Some(v)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn self_loop_would_hoist(bb: &crate::ir::BasicBlock, caps: TargetCaps) -> bool {
    if bb.insts.iter().any(block_inst_is_barrier) {
        return false;
    }
    if bb.insts.iter().any(|i| collect_hoist_const_cand(i).is_some()) {
        return true;
    }
    if !caps.has_tso {
        return false;
    }
    let written_mask: u16 = bb
        .insts
        .iter()
        .fold(0u16, |m, inst| m | inst_written_gpr_mask(inst));
    bb.insts.iter().any(|inst| {
        let addr_w = match *inst {
            IrInst::Load {
                addr,
                width,
                order: MemOrder::Tso | MemOrder::Relaxed,
                ..
            }
            | IrInst::Store {
                addr,
                width,
                order: MemOrder::Tso | MemOrder::Relaxed,
                ..
            }
            | IrInst::Alu {
                src: Operand::Mem(addr),
                width,
                ..
            }
            | IrInst::Alu3 {
                rhs: Operand::Mem(addr),
                width,
                ..
            }
            | IrInst::Mov {
                src: Operand::Mem(addr),
                width,
                ..
            }
            | IrInst::MovZx {
                src: Operand::Mem(addr),
                src_width: width,
                ..
            }
            | IrInst::Cmp {
                rhs: Operand::Mem(addr),
                width,
                ..
            } => Some((addr, width)),
            _ => None,
        };
        if let Some((addr, width)) = addr_w {
            if addr.seg == SegBase::None
                && addr.abs_base.is_none()
                && addr.disp != 0
                && (-4095..=4095).contains(&addr.disp)
            {
                if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                    let b_inv = (addr.scale == 1 || addr.scale as u32 == width.bytes())
                        && (base as usize) < 16
                        && (idx as usize) < 16
                        && (written_mask & (1u16 << base)) == 0
                        && (written_mask & (1u16 << idx)) != 0;
                    let i_inv = addr.scale == 1
                        && (base as usize) < 16
                        && (idx as usize) < 16
                        && (written_mask & (1u16 << idx)) == 0
                        && (written_mask & (1u16 << base)) != 0;
                    return b_inv || i_inv;
                }
            }
        }
        false
    })
}

fn block_inst_is_barrier(i: &IrInst) -> bool {
    matches!(
        i,
        IrInst::Syscall { .. }
            | IrInst::Int { .. }
            | IrInst::RepMovs { .. }
            | IrInst::RepStos { .. }
            | IrInst::VecSumU64Loop { .. }
            | IrInst::StridedStoreLoop { .. }
            | IrInst::XmmFillLoop { .. }
    )
}

/// Computes multi-block natural-loop LICM constant hoisting into `X23..X26`.
/// Returns `(preheader_hoists, block_loop_hoists)` indexed by block ID.
fn compute_multiblock_licm(
    region: &IrRegion,
    caps: TargetCaps,
) -> (Vec<Vec<(u64, u32)>>, Vec<Vec<(u64, u32)>>) {
    let n = region.blocks.len();
    let mut preheader_hoists: Vec<Vec<(u64, u32)>> = vec![Vec::new(); n];
    let mut block_loop_hoists: Vec<Vec<(u64, u32)>> = vec![Vec::new(); n];
    if n < 2 || n > 128 {
        return (preheader_hoists, block_loop_hoists);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut add_edge = |u: usize, v: usize| {
        if v < n && !succs[u].contains(&v) {
            succs[u].push(v);
            preds[v].push(u);
        }
    };
    for (i, bb) in region.blocks.iter().enumerate() {
        match bb.term {
            Terminator::Branch { target } => add_edge(i, target),
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            }
            | Terminator::CbzBranch {
                target,
                fallthrough,
                ..
            } => {
                add_edge(i, target);
                add_edge(i, fallthrough);
            }
            Terminator::SwitchTable { ref targets, .. } => {
                for &t in targets {
                    add_edge(i, t);
                }
            }
            Terminator::DirectCallExt { fallthrough, .. }
            | Terminator::IndirectCallExt { fallthrough, .. }
            | Terminator::IndirectMemCallExt { fallthrough, .. } => add_edge(i, fallthrough),
            _ => {}
        }
    }

    // Reachability from entry block 0.
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }

    // Dominators via iterative bitset dataflow.
    let all_mask: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let mut dom = vec![0u128; n];
    dom[0] = 1u128;
    for i in 1..n {
        if reachable[i] {
            dom[i] = all_mask;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for i in 1..n {
            if !reachable[i] {
                continue;
            }
            let mut inter = all_mask;
            let mut any = false;
            for &p in &preds[i] {
                if reachable[p] {
                    inter &= dom[p];
                    any = true;
                }
            }
            if any {
                let new_d = inter | (1u128 << i);
                if new_d != dom[i] {
                    dom[i] = new_d;
                    changed = true;
                }
            }
        }
    }

    let clobbers: Vec<bool> = region.blocks.iter().map(block_clobbers_hoist).collect();
    let self_hoists: Vec<bool> = region
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| {
            matches!(
                bb.term,
                Terminator::CondBranch { target, .. } | Terminator::CbzBranch { target, .. }
                    if target == i
            ) && self_loop_would_hoist(bb, caps)
        })
        .collect();

    // Collect natural loops keyed by header.
    let mut header_masks = vec![0u128; n];
    for b in 0..n {
        if !reachable[b] {
            continue;
        }
        for &h in &succs[b] {
            if h != b && (dom[b] & (1u128 << h)) != 0 {
                let mut lmask = 1u128 << h;
                if (lmask & (1u128 << b)) == 0 {
                    lmask |= 1u128 << b;
                    let mut rstack = vec![b];
                    while let Some(u) = rstack.pop() {
                        for &p in &preds[u] {
                            if reachable[p] && (lmask & (1u128 << p)) == 0 {
                                lmask |= 1u128 << p;
                                rstack.push(p);
                            }
                        }
                    }
                }
                header_masks[h] |= lmask;
            }
        }
    }

    let mut loops: Vec<(usize, u128)> = header_masks
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m != 0)
        .map(|(h, &m)| (h, m))
        .collect();
    // Outermost first (largest block count), tie-break by smaller header ID.
    loops.sort_by(|a, b| b.1.count_ones().cmp(&a.1.count_ones()).then_with(|| a.0.cmp(&b.0)));

    const HOIST_REGS: [u32; 3] = [24, 25, 26];
    let mut claimed = 0u128;
    for (h, lmask) in loops {
        if h == 0 || (claimed & lmask) != 0 {
            continue;
        }
        let mut bad = false;
        let mut m = lmask;
        while m != 0 {
            let u = m.trailing_zeros() as usize;
            m &= m - 1;
            if clobbers[u] || self_hoists[u] {
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }
        let out_preds: Vec<usize> = preds[h]
            .iter()
            .copied()
            .filter(|&p| reachable[p] && (lmask & (1u128 << p)) == 0)
            .collect();
        if out_preds.len() != 1 {
            continue;
        }
        let pre = out_preds[0];
        if (claimed & (1u128 << pre)) != 0
            || self_hoists[pre]
            || matches!(
                region.blocks[pre].term,
                Terminator::DirectCallExt { .. }
                    | Terminator::IndirectCallExt { .. }
                    | Terminator::IndirectMemCallExt { .. }
            )
        {
            continue;
        }
        let mut seen: Vec<u64> = Vec::with_capacity(4);
        let mut m2 = lmask;
        while m2 != 0 && seen.len() < HOIST_REGS.len() {
            let u = m2.trailing_zeros() as usize;
            m2 &= m2 - 1;
            for inst in &region.blocks[u].insts {
                if seen.len() >= HOIST_REGS.len() {
                    break;
                }
                if let Some(v) = collect_hoist_const_cand(inst) {
                    if !seen.contains(&v) {
                        seen.push(v);
                    }
                }
            }
        }
        if seen.is_empty() {
            continue;
        }
        let entries: Vec<(u64, u32)> = seen
            .into_iter()
            .enumerate()
            .map(|(i, v)| (v, HOIST_REGS[i]))
            .collect();
        claimed |= lmask | (1u128 << pre);
        preheader_hoists[pre] = entries.clone();
        let mut m3 = lmask;
        while m3 != 0 {
            let u = m3.trailing_zeros() as usize;
            m3 &= m3 - 1;
            block_loop_hoists[u] = entries.clone();
        }
    }
    (preheader_hoists, block_loop_hoists)
}

fn is_pure_rsp_leaf(region: &IrRegion) -> bool {
    if region.arch != GuestArch::X86_64
        || region.blocks.is_empty()
        || region.blocks.len() > 8
    {
        return false;
    }
    let total_insts: usize = region.blocks.iter().map(|b| b.insts.len()).sum();
    if total_insts > 48 {
        return false;
    }
    let mut has_ret = false;
    let addr_ok = |a: &MemAddr| {
        a.base != Some(REG_RSP) && a.index != Some(REG_RSP) && a.abs_base.is_none()
    };
    let op_ok = |op: &Operand| match op {
        Operand::Reg(r) => *r != REG_RSP,
        Operand::Mem(a) => addr_ok(a),
        Operand::Imm(_) => true,
    };
    for bb in &region.blocks {
        match bb.term {
            Terminator::Return => has_ret = true,
            Terminator::Branch { .. }
            | Terminator::CondBranch { .. }
            | Terminator::CbzBranch { .. } => {}
            _ => return false,
        }
        let ok = bb.insts.iter().all(|inst| match inst {
            IrInst::Nop | IrInst::GuestPc(_) => true,
            IrInst::Mov { dst, src, .. }
            | IrInst::MovZx { dst, src, .. }
            | IrInst::MovSx { dst, src, .. } => *dst != REG_RSP && op_ok(src),
            IrInst::Lea { dst, addr, .. } | IrInst::Load { dst, addr, .. } => {
                *dst != REG_RSP && addr_ok(addr)
            }
            IrInst::Store { addr, src, .. }
            | IrInst::AluMem {
                dst_mem: addr, src, ..
            } => addr_ok(addr) && op_ok(src),
            IrInst::StoreHighByte { addr, src_base, .. } => {
                addr_ok(addr) && *src_base != REG_RSP
            }
            IrInst::CmpMem { lhs_mem, rhs, .. } | IrInst::TestMem { lhs_mem, rhs, .. } => {
                addr_ok(lhs_mem) && op_ok(rhs)
            }
            IrInst::Alu { dst, src, .. } => *dst != REG_RSP && op_ok(src),
            IrInst::Alu3 { dst, lhs, rhs, .. } => {
                *dst != REG_RSP && *lhs != REG_RSP && op_ok(rhs)
            }
            IrInst::Alu3Ext { dst, lhs, rhs, .. }
            | IrInst::Alu3Shifted { dst, lhs, rhs, .. } => {
                *dst != REG_RSP && *lhs != REG_RSP && *rhs != REG_RSP
            }
            IrInst::Madd {
                dst,
                mul_lhs,
                mul_rhs,
                addend,
                ..
            } => *dst != REG_RSP && *mul_lhs != REG_RSP && *mul_rhs != REG_RSP && *addend != REG_RSP,
            IrInst::Msub {
                dst,
                mul_lhs,
                mul_rhs,
                minuend,
                ..
            } => *dst != REG_RSP && *mul_lhs != REG_RSP && *mul_rhs != REG_RSP && *minuend != REG_RSP,
            IrInst::CondSelect {
                dst, t_reg, f_reg, ..
            } => *dst != REG_RSP && *t_reg != REG_RSP && *f_reg != REG_RSP,
            IrInst::Neg { dst, .. } | IrInst::Not { dst, .. } | IrInst::Bswap { dst, .. } => {
                *dst != REG_RSP
            }
            IrInst::CMov { dst, src, .. } => *dst != REG_RSP && op_ok(src),
            IrInst::SetCc { dst, .. } => *dst != REG_RSP,
            IrInst::Cmp { lhs, rhs, .. } | IrInst::Test { lhs, rhs, .. } => {
                *lhs != REG_RSP && op_ok(rhs)
            }
            IrInst::BitScan { dst, src, .. } => *dst != REG_RSP && op_ok(src),
            IrInst::Rotate { dst, count, .. } => *dst != REG_RSP && op_ok(count),
            IrInst::Rotate3 { dst, src, .. } => *dst != REG_RSP && *src != REG_RSP,
            _ => false,
        });
        if !ok {
            return false;
        }
    }
    has_ret
}

pub struct Arm64Backend;

impl HostBackend for Arm64Backend {
    fn compile(&self, region: &IrRegion, caps: TargetCaps) -> Result<CompiledCode, String> {
        self.compile_with_opts(
            region,
            CompileOpts {
                caps,
                count_ibc_hits: true,
                enable_sched: true,
                enable_pic: false,
                reloc_range: None,
            },
        )
    }
}

impl Arm64Backend {
    pub fn compile_with_opts(&self, region: &IrRegion, opts: CompileOpts) -> Result<CompiledCode, String> {
        let caps = opts.caps;
        let mut em = Emitter {
            words: Vec::with_capacity(320),
            side_table: Vec::new(),
            patch_sites: Vec::new(),
            pic_sites: Vec::new(),
            reloc_range: opts.reloc_range,
            relocs: Vec::new(),
            hoisted_consts: Vec::new(),
            hoisted_base_disps: Vec::new(),
            hoisted_perm_tbls: Vec::new(),
            perm_tbl_v21: None,
            ea_cache: None,
            neg_base_cache: None,
            vscr_cursor: 0,
            tso_plain_loads: 0,
            ordered_loads: 0,
            addr_modes_fused: 0,
            imm_shifts_emitted: 0,
            licm_consts_hoisted: 0,
            ea_cse_hits: 0,
            arm64_insts_reordered: 0,
        };

        // --- Prologue (32 words = 128 bytes = BODY_ENTRY_OFFSET, 16B aligned) ---
        em.emit(stp_pre(29, 30, SP, -224));
        em.emit(add_imm12(true, false, 29, SP, 0)); // mov x29, sp (host shadow-RAS frame base)
        em.emit(stp_off(19, 20, SP, 16));
        em.emit(stp_off(21, 22, SP, 32));
        em.emit(stp_off(23, 24, SP, 48));
        em.emit(stp_off(25, 26, SP, 64));
        em.emit(stp_off(27, 28, SP, 80));
        for qp in 0..4u32 {
            em.emit(stp_q_off(8 + qp * 2, 9 + qp * 2, SP, (96 + qp * 32) as i32));
        }
        em.emit(mov_reg(true, STATE_PTR, 0));
        em.emit(movz(true, 22, 0, 0)); // x22 = 0 (no pending BL shadow frame)
        for pair in 0..8 {
            let r = (pair * 2) as u32;
            em.emit(ldp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
        }
        for qp in 0..8u32 {
            em.emit(ldp_q_off(qp * 2, qp * 2 + 1, STATE_PTR, (OFF_XMM + qp * 32) as i32));
        }
        let ptr_w = if region.arch == GuestArch::I386 {
            Width::B32
        } else {
            Width::B64
        };
        // Dual-entry prologue tail:
        // - Pin `X23 = state.call_ibc_ptr` once per region entry (zero L1 load per indirect call!).
        // - `BODY_ENTRY_OFFSET - 4` (`call_body_ptr` when non-leaf): pushes `X22` (`ret_va`) to `[RSP]`.
        // - `BODY_ENTRY_OFFSET` (`body_ptr`): skips push (caller / IBC already pushed `ret_va`).
        em.emit(ldr_uimm(Width::B64, CALL_IBC_REG, STATE_PTR, OFF_CALL_IBC_PTR));
        em.emit(0x1400_0002); // B +8 -> BODY_ENTRY_OFFSET (skip word 31)
        em.emit(str_pre_idx(
            ptr_w,
            22,
            REG_RSP as u32,
            -(ptr_w.bytes() as i16),
        ));
        debug_assert_eq!(em.words.len() * 4, BODY_ENTRY_OFFSET);

        // Hoist shadow-RAS (x22, x30) save/restore to ONCE per region entry/exit
        // (only for regions containing a DirectCallExt; leaf regions pay 0 overhead).
        let mut call_ret_vas: Vec<u64> = Vec::new();
        for bb in &region.blocks {
            match bb.term {
                Terminator::DirectCallExt { ret_va, .. }
                | Terminator::IndirectCallExt { ret_va, .. }
                | Terminator::IndirectMemCallExt { ret_va, .. } => call_ret_vas.push(ret_va),
                _ => {}
            }
        }
        let has_direct_calls = !call_ret_vas.is_empty();
        let hoisted_ret_va: Option<u64> = if call_ret_vas.len() == 1 {
            Some(call_ret_vas[0])
        } else {
            None
        };
        if has_direct_calls {
            // Guard host shadow stack depth (< 64 KiB = 4096 nested calls) once per entry.
            em.emit(add_imm12(true, false, SCR1, SP, 0));    // mov x17, sp
            em.emit(sub_reg(true, false, SCR1, 29, SCR1));   // x17 = x29 - sp
            em.emit(tbz(SCR1, 16, 3));                       // if depth < 64 KiB, skip unwind
            em.emit(add_imm12(true, false, SP, 29, 0));      // depth >= 64 KiB: unwind host SP safely
            em.emit(movz(true, 22, 0, 0));                   // clear x22 -> stale callers fall back to IBC
            em.emit(stp_pre(22, 30, SP, -16));               // save caller's (x22, x30) once
            if let Some(rva) = hoisted_ret_va {
                // Single-call-site region: hoist X22 = ret_va out of loop!
                em.emit_mov_imm64(22, rva);
            }
        }

        // Hoist up to 8 unique XmmPermBytes lookup tables into V24..V31 for call/syscall-free regions
        // (skip if the region uses V24..V31 via XmmPackF64/XmmExtractF64Hi).
        let region_can_hoist_tbl = !has_direct_calls
            && !region.blocks.iter().any(|bb| {
                bb.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::Syscall { .. }
                            | IrInst::Int { .. }
                            | IrInst::XmmPackF64 { .. }
                            | IrInst::XmmExtractF64Hi { .. }
                    )
                })
            });
        if region_can_hoist_tbl {
            let mut seen_tbls: Vec<[u8; 16]> = Vec::with_capacity(8);
            for bb in &region.blocks {
                for inst in &bb.insts {
                    if let IrInst::XmmPermBytes { tbl, .. } = *inst {
                        if seen_tbls.len() < 8 && !seen_tbls.contains(&tbl) {
                            seen_tbls.push(tbl);
                        }
                    }
                }
            }
            for (slot, tbl) in seen_tbls.into_iter().enumerate() {
                let vreg = 24 + slot as u32;
                em.emit_load_xmm_const16(vreg, tbl);
                em.hoisted_perm_tbls.push((tbl, vreg));
            }
        }

        let flags_live_out = compute_flags_live_out(region);
        let xmm_live_out = compute_xmm_live_out(region);
        let allow_tbz = region.blocks.iter().map(|b| b.insts.len()).sum::<usize>() < 1500;
        let (preheader_hoists, block_loop_hoists) = compute_multiblock_licm(region, caps);
        let mut bb_offsets = vec![0usize; region.blocks.len()];
        let mut bb_loop_body = vec![0usize; region.blocks.len()];
        let mut fixups: Vec<Fixup> = Vec::new();
        let mut epi_fixups: Vec<LabelFixup> = Vec::new();
        let mut ibc_fixups: Vec<LabelFixup> = Vec::new();
        let mut ibc_miss_fixups: Vec<LabelFixup> = Vec::new();
        let mut call_ibc_miss_fixups: Vec<LabelFixup> = Vec::new();
        let mut ras_miss_fixups: Vec<LabelFixup> = Vec::new();
        let mut call_slow_stubs: Vec<CallSlowStub> = Vec::new();
        let mut pic_cold_stubs: Vec<PicColdStub> = Vec::new();
        let mut switch_tables: Vec<SwitchTableEmit> = Vec::new();
        let mut ret_compat_fixups: Vec<LabelFixup> = Vec::new();
        let body_start_w = em.words.len();
        let mut leaf_ret_sites: Vec<usize> = Vec::new();

        for (idx, bb) in region.blocks.iter().enumerate() {
            bb_offsets[idx] = em.words.len();
            em.hoisted_consts.clear();
            em.hoisted_base_disps.clear();
            em.perm_tbl_v21 = None;
            em.ea_cache = None;
            em.neg_base_cache = None;
            em.vscr_cursor = 0;

            // Stambha-style LICM: hoist up to 4 loop-invariant immediates into X23..X26 for self-loops.
            let is_self_loop = matches!(
                bb.term,
                Terminator::CondBranch { target, .. } | Terminator::CbzBranch { target, .. }
                    if target == idx
            ) && !bb.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Syscall { .. }
                        | IrInst::Int { .. }
                        | IrInst::RepMovs { .. }
                        | IrInst::RepStos { .. }
                        | IrInst::VecSumU64Loop { .. }
                        | IrInst::XmmFillLoop { .. }
                )
            });
            if is_self_loop {
                const HOIST_REGS: [u32; 3] = [24, 25, 26];
                let mut seen: Vec<u64> = Vec::with_capacity(3);
                for inst in &bb.insts {
                    if seen.len() >= HOIST_REGS.len() {
                        break;
                    }
                    let cand = match *inst {
                        IrInst::Store {
                            src: Operand::Imm(v),
                            ..
                        } => Some(v),
                        IrInst::Cmp {
                            rhs: Operand::Imm(v),
                            width: Width::B32 | Width::B64,
                            ..
                        } if v > 0xFFF => Some(v),
                        IrInst::Alu {
                            op,
                            src: Operand::Imm(v),
                            width: Width::B32 | Width::B64,
                            ..
                        } if !(matches!(op, AluBinOp::Add | AluBinOp::Sub)
                            && v <= 0xFFF_000
                            && (v & 0xFFF) == 0)
                            && !(matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor)
                                && encode_arm64_bitmask_imm(
                                    matches!(
                                        inst,
                                        IrInst::Alu {
                                            width: Width::B64,
                                            ..
                                        }
                                    ),
                                    v,
                                )
                                .is_some())
                            && (v > 0xFFF
                                || !matches!(
                                    op,
                                    AluBinOp::Add
                                        | AluBinOp::Sub
                                        | AluBinOp::Shl
                                        | AluBinOp::Shr
                                        | AluBinOp::Sar
                                )) =>
                        {
                            Some(v)
                        }
                        _ => None,
                    };
                    if let Some(v) = cand {
                        if !seen.contains(&v) {
                            seen.push(v);
                        }
                    }
                }
                for (slot, val) in seen.into_iter().enumerate() {
                    let r = HOIST_REGS[slot];
                    em.emit_mov_imm64(r, val);
                    em.hoisted_consts.push((val, r));
                    em.licm_consts_hoisted += 1;
                }
                // Hoist loop-invariant `base + disp` (or `idx + disp` when scale==1) for indexed TSO loads/stores/mem-ALUs.
                let mut slot = em.hoisted_consts.len();
                if caps.has_tso && slot < HOIST_REGS.len() {
                    let written_mask: u16 = bb
                        .insts
                        .iter()
                        .fold(0u16, |m, inst| m | inst_written_gpr_mask(inst));
                    for inst in &bb.insts {
                        if slot >= HOIST_REGS.len() {
                            break;
                        }
                        let addr_w = match *inst {
                            IrInst::Load {
                                addr,
                                width,
                                order: MemOrder::Tso | MemOrder::Relaxed,
                                ..
                            }
                            | IrInst::Store {
                                addr,
                                width,
                                order: MemOrder::Tso | MemOrder::Relaxed,
                                ..
                            }
                            | IrInst::Alu {
                                src: Operand::Mem(addr),
                                width,
                                ..
                            }
                            | IrInst::Alu3 {
                                rhs: Operand::Mem(addr),
                                width,
                                ..
                            }
                            | IrInst::Mov {
                                src: Operand::Mem(addr),
                                width,
                                ..
                            }
                            | IrInst::MovZx {
                                src: Operand::Mem(addr),
                                src_width: width,
                                ..
                            }
                            | IrInst::Cmp {
                                rhs: Operand::Mem(addr),
                                width,
                                ..
                            } => Some((addr, width)),
                            _ => None,
                        };
                        if let Some((addr, width)) = addr_w {
                            if addr.seg == SegBase::None
                                && addr.abs_base.is_none()
                                && addr.disp != 0
                                && (-4095..=4095).contains(&addr.disp)
                            {
                                if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                                    let inv = if (addr.scale == 1
                                        || addr.scale as u32 == width.bytes())
                                        && (base as usize) < 16
                                        && (idx as usize) < 16
                                        && (written_mask & (1u16 << base)) == 0
                                        && (written_mask & (1u16 << idx)) != 0
                                    {
                                        Some(base)
                                    } else if addr.scale == 1
                                        && (base as usize) < 16
                                        && (idx as usize) < 16
                                        && (written_mask & (1u16 << idx)) == 0
                                        && (written_mask & (1u16 << base)) != 0
                                    {
                                        Some(idx)
                                    } else {
                                        None
                                    };
                                    if let Some(inv_r) = inv {
                                        if !em
                                            .hoisted_base_disps
                                            .iter()
                                            .any(|&(b, d, _)| b == inv_r && d == addr.disp)
                                        {
                                            let r = HOIST_REGS[slot];
                                            slot += 1;
                                            if addr.disp > 0 {
                                                em.emit(add_imm12(
                                                    true,
                                                    false,
                                                    r,
                                                    inv_r as u32,
                                                    addr.disp as u32,
                                                ));
                                            } else {
                                                em.emit(sub_imm12(
                                                    true,
                                                    false,
                                                    r,
                                                    inv_r as u32,
                                                    (-addr.disp) as u32,
                                                ));
                                            }
                                            em.hoisted_base_disps.push((inv_r, addr.disp, r));
                                            em.licm_consts_hoisted += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if !block_loop_hoists[idx].is_empty() {
                em.hoisted_consts = block_loop_hoists[idx].clone();
            }
            bb_loop_body[idx] = em.words.len();
            let relocs_before_bb = em.relocs.len();

            let mut cf_inverted = true;
            let mut pending_inval_mask: u16 = 0;
            let mut zext8_mask: u16 = 0;
            let mut zext16_mask: u16 = 0;
            let mut zext_applied_up_to: usize = 0;
            let mut pending_tbz: Option<(u32, u8)> = None;
            let mut skip_inst = vec![false; bb.insts.len()];
            let mut fused_umlal: Vec<Option<(u8, u8)>> = vec![None; bb.insts.len()];
            let mut fused_umull: Vec<Option<(u8, u8)>> = vec![None; bb.insts.len()];
            // Fuse `pshufd $(0xF5|0x31|0xB1|0xDD), s, tmp; pmuludq s, tmp [; ...; paddq tmp, acc]`
            // into native NEON `UZP1 + UZP2 + UMLAL/UMULL` (the XXH3 / 64-bit lo*hi idiom).
            {
                let n_inst = bb.insts.len();
                let mut i = 0usize;
                while i < n_inst {
                    if skip_inst[i] {
                        i += 1;
                        continue;
                    }
                    if let IrInst::XmmPshufd {
                        dst,
                        src: XmmSrc::Reg(s_reg),
                        imm8,
                    } = bb.insts[i]
                    {
                        if dst < 16
                            && s_reg < 16
                            && s_reg != dst
                            && (imm8 & 0x03) == 1
                            && ((imm8 >> 4) & 0x03) == 3
                        {
                            let tmp_bit = 1u16 << dst;
                            let s_bit = 1u16 << s_reg;
                            let mut mul_bi = None;
                            for k in (i + 1)..n_inst {
                                if matches!(bb.insts[k], IrInst::GuestPc(_) | IrInst::Nop) {
                                    continue;
                                }
                                if matches!(
                                    bb.insts[k],
                                    IrInst::XmmMulUdq {
                                        dst: md,
                                        src: XmmSrc::Reg(ms),
                                    } if md == dst && ms == s_reg
                                ) {
                                    mul_bi = Some(k);
                                }
                                break;
                            }
                            if let Some(mk) = mul_bi {
                                let mut did_umlal = None;
                                for k in (mk + 1)..n_inst {
                                    if skip_inst[k]
                                        || matches!(bb.insts[k], IrInst::GuestPc(_) | IrInst::Nop)
                                    {
                                        continue;
                                    }
                                    if let IrInst::XmmIntBin {
                                        dst: acc,
                                        src: XmmSrc::Reg(add_src),
                                        elem: SimdElem::I64,
                                        is_sub: false,
                                    } = bb.insts[k]
                                    {
                                        if add_src == dst && acc != dst && acc < 16 {
                                            if xmm_reg_dead_after(
                                                bb,
                                                k,
                                                dst,
                                                xmm_live_out[idx],
                                            ) {
                                                did_umlal = Some((k, acc));
                                            }
                                            break;
                                        }
                                    }
                                    let (rm, wm, _full, barrier) =
                                        crate::opt::inst_xmm_rw(&bb.insts[k]);
                                    if barrier
                                        || (rm & tmp_bit) != 0
                                        || (wm & tmp_bit) != 0
                                        || (wm & s_bit) != 0
                                    {
                                        break;
                                    }
                                }
                                skip_inst[i] = true;
                                if let Some((ak, acc)) = did_umlal {
                                    skip_inst[mk] = true;
                                    fused_umlal[ak] = Some((acc, s_reg));
                                } else {
                                    fused_umull[mk] = Some((dst, s_reg));
                                }
                                i = mk + 1;
                                continue;
                            }
                        }
                    }
                    i += 1;
                }
            }

            let mut bi = 0usize;
            while bi < bb.insts.len() {
                let cur_bi = bi;
                while zext_applied_up_to < cur_bi {
                    update_zext_masks(&bb.insts[zext_applied_up_to], &mut zext8_mask, &mut zext16_mask);
                    zext_applied_up_to += 1;
                }
                bi += 1;
                if skip_inst[cur_bi] {
                    continue;
                }
                if let Some((acc, s_reg)) = fused_umlal[cur_bi] {
                    let s = s_reg as u32;
                    let a = acc as u32;
                    em.perm_tbl_v21 = None;
                    em.emit(0x4E80_1800 | (s << 16) | (s << 5) | 20); // UZP1 V20.4S, Vs.4S, Vs.4S
                    em.emit(0x4E80_5800 | (s << 16) | (s << 5) | 21); // UZP2 V21.4S, Vs.4S, Vs.4S
                    em.emit(0x2EA0_8000 | (21 << 16) | (20 << 5) | a); // UMLAL Va.2D, V20.2S, V21.2S
                    continue;
                }
                if let Some((dst_reg, s_reg)) = fused_umull[cur_bi] {
                    let s = s_reg as u32;
                    let d = dst_reg as u32;
                    em.perm_tbl_v21 = None;
                    em.emit(0x4E80_1800 | (s << 16) | (s << 5) | 20); // UZP1 V20.4S, Vs.4S, Vs.4S
                    em.emit(0x4E80_5800 | (s << 16) | (s << 5) | 21); // UZP2 V21.4S, Vs.4S, Vs.4S
                    em.emit(0x2EA0_C000 | (21 << 16) | (20 << 5) | d); // UMULL Vd.2D, V20.2S, V21.2S
                    continue;
                }
                let inst = &bb.insts[cur_bi];
                if pending_inval_mask != 0 {
                    if let Some((b, i, _)) = em.ea_cache {
                        if (pending_inval_mask & ((1u16 << b) | (1u16 << i))) != 0 {
                            em.ea_cache = None;
                        }
                    }
                    if let Some((b, _)) = em.neg_base_cache {
                        if (pending_inval_mask & (1u16 << b)) != 0 {
                            em.neg_base_cache = None;
                        }
                    }
                }
                pending_inval_mask = inst_written_gpr_mask(inst);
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
                                    em.emit(bfi(true, d, s as u32, width.bytes() * 8));
                                } else {
                                    em.emit(mov_reg(is64, d, s as u32));
                                }
                            }
                            Operand::Imm(imm) => {
                                if matches!(width, Width::B32 | Width::B64) {
                                    if let Some(&(_, hr)) =
                                        em.hoisted_consts.iter().find(|&&(v, _)| v == imm)
                                    {
                                        em.emit(mov_reg(is64, d, hr));
                                        continue;
                                    }
                                }
                                if is64 {
                                    em.emit_mov_imm64(d, imm);
                                } else if width == Width::B32 {
                                    em.emit_mov_imm32(d, imm as u32);
                                } else {
                                    em.emit_mov_imm32(SCR0, imm as u32);
                                    em.emit(bfi(true, d, SCR0, width.bytes() * 8));
                                }
                            }
                            Operand::Mem(addr) => {
                                em.emit_addr(SCR0, addr);
                                em.emit_load_from(d, SCR0, width, MemOrder::Tso, caps);
                            }
                        }
                    }
                    IrInst::MovZx { dst, src, src_width } => {
                        let d = dst as u32;
                        match src {
                            Operand::Mem(addr) => {
                                em.emit_load_mem(d, addr, src_width, MemOrder::Tso, caps);
                            }
                            Operand::Reg(s) => {
                                if dst == s && dst < 16 {
                                    if (src_width == Width::B8 && (zext8_mask & (1u16 << dst)) != 0)
                                        || (src_width == Width::B16
                                            && (zext16_mask & (1u16 << dst)) != 0)
                                    {
                                        continue;
                                    }
                                }
                                let s = s as u32;
                                match src_width {
                                    Width::B8 => em.emit(ubfm(false, d, s, 0, 7)),
                                    Width::B16 => em.emit(ubfm(false, d, s, 0, 15)),
                                    Width::B32 => em.emit(mov_reg(false, d, s)),
                                    Width::B64 => em.emit(mov_reg(true, d, s)),
                                }
                            }
                            Operand::Imm(imm) => {
                                em.emit_mov_imm64(d, imm);
                            }
                        }
                    }
                    IrInst::MovSx {
                        dst,
                        src,
                        src_width,
                        dst_width,
                    } => {
                        let d = dst as u32;
                        let is64 = dst_width.is_64();
                        let s = match src {
                            Operand::Mem(addr) => {
                                if src_width == Width::B32
                                    && is64
                                    && em.emit_load_mem_sw(d, addr, MemOrder::Tso, caps)
                                {
                                    continue;
                                }
                                em.emit_load_mem(d, addr, src_width, MemOrder::Tso, caps);
                                d
                            }
                            Operand::Reg(r) => r as u32,
                            Operand::Imm(imm) => {
                                em.emit_mov_imm64(d, imm);
                                d
                            }
                        };
                        match src_width {
                            Width::B8 => em.emit(sbfm(is64, d, s, 0, 7)),
                            Width::B16 => em.emit(sbfm(is64, d, s, 0, 15)),
                            Width::B32 if is64 => em.emit(sbfm(true, d, s, 0, 31)),
                            Width::B32 => em.emit(mov_reg(false, d, s)),
                            Width::B64 => em.emit(mov_reg(true, d, s)),
                        }
                    }
                    IrInst::Lea { dst, addr, width } => {
                        let is64 = width.is_64();
                        let d = dst as u32;
                        if addr.seg == SegBase::None && addr.abs_base.is_none() {
                            let sh = match addr.scale {
                                2 => 1,
                                4 => 2,
                                8 => 3,
                                _ => 0,
                            };
                            match (addr.base, addr.index, addr.disp) {
                                (Some(b), Some(idx), 0) => {
                                    em.emit(add_reg_lsl(is64, d, b as u32, idx as u32, sh));
                                    continue;
                                }
                                (Some(b), Some(idx), disp) if (-0xFFF..=0xFFF).contains(&disp) => {
                                    em.emit(add_reg_lsl(is64, d, b as u32, idx as u32, sh));
                                    if disp > 0 {
                                        em.emit(add_imm12(is64, false, d, d, disp as u32));
                                    } else {
                                        em.emit(sub_imm12(is64, false, d, d, (-disp) as u32));
                                    }
                                    continue;
                                }
                                (Some(b), None, disp) if (-0xFFF..=0xFFF).contains(&disp) => {
                                    if disp > 0 {
                                        em.emit(add_imm12(is64, false, d, b as u32, disp as u32));
                                    } else if disp < 0 {
                                        em.emit(sub_imm12(is64, false, d, b as u32, (-disp) as u32));
                                    } else {
                                        em.emit(mov_reg(is64, d, b as u32));
                                    }
                                    continue;
                                }
                                _ => {}
                            }
                        }
                        em.emit_addr(SCR0, addr);
                        em.emit(mov_reg(is64, d, SCR0));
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
                        if matches!(width, Width::B8 | Width::B16) {
                            let bits = width.bytes() * 8;
                            if !set_flags
                                && matches!(
                                    op,
                                    AluBinOp::Add
                                        | AluBinOp::Sub
                                        | AluBinOp::And
                                        | AluBinOp::Or
                                        | AluBinOp::Xor
                                )
                            {
                                let mask = (1u64 << bits) - 1;
                                if let Operand::Imm(v) = src {
                                    let imm = (v & mask) as u32;
                                    if matches!(op, AluBinOp::Add | AluBinOp::Sub) && imm <= 0xFFF {
                                        let ins = if op == AluBinOp::Add {
                                            add_imm12(false, false, SCR1, d, imm)
                                        } else {
                                            sub_imm12(false, false, SCR1, d, imm)
                                        };
                                        em.emit(ins);
                                        em.emit(bfi(true, d, SCR1, bits));
                                        continue;
                                    }
                                    if matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor) {
                                        if let Some((n, immr, imms)) =
                                            encode_arm64_bitmask_imm(false, imm as u64)
                                        {
                                            let opc = match op {
                                                AluBinOp::And => 0,
                                                AluBinOp::Or => 1,
                                                AluBinOp::Xor => 2,
                                                _ => unreachable!(),
                                            };
                                            em.emit(logical_imm(false, opc, SCR1, d, n, immr, imms));
                                            em.emit(bfi(true, d, SCR1, bits));
                                            continue;
                                        }
                                    }
                                    em.emit_mov_imm32(SCR0, imm);
                                    em.emit_alu(op, false, false, SCR1, d, SCR0);
                                    em.emit(bfi(true, d, SCR1, bits));
                                    continue;
                                }
                                let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                                em.emit_alu(op, false, false, SCR1, d, rhs);
                                em.emit(bfi(true, d, SCR1, bits));
                                continue;
                            }
                            let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                            em.emit(ubfm(false, SCR2, d, 0, bits - 1));
                            em.emit(ubfm(false, SCR0, rhs, 0, bits - 1));
                            em.emit_alu(op, false, false, SCR1, SCR2, SCR0);
                            em.emit(bfi(true, d, SCR1, bits));
                            if set_flags {
                                let sh = 32 - bits;
                                match op {
                                    AluBinOp::Add => {
                                        em.emit(ubfm(false, SCR2, SCR2, 32 - sh, 31 - sh));
                                        em.emit(ubfm(false, SCR0, SCR0, 32 - sh, 31 - sh));
                                        em.emit(add_reg(false, true, XZR, SCR2, SCR0));
                                        cf_inverted = false;
                                    }
                                    AluBinOp::Sub => {
                                        em.emit(ubfm(false, SCR2, SCR2, 32 - sh, 31 - sh));
                                        em.emit(ubfm(false, SCR0, SCR0, 32 - sh, 31 - sh));
                                        em.emit(sub_reg(false, true, XZR, SCR2, SCR0));
                                        cf_inverted = true;
                                    }
                                    AluBinOp::And
                                    | AluBinOp::Or
                                    | AluBinOp::Xor
                                    | AluBinOp::Shl
                                    | AluBinOp::Shr
                                    | AluBinOp::Sar => {
                                        em.emit(ubfm(false, SCR2, SCR1, 32 - sh, 31 - sh));
                                        em.emit(ands_reg(false, XZR, SCR2, SCR2));
                                        cf_inverted = false;
                                    }
                                    _ => {}
                                }
                            }
                            continue;
                        }
                        if op == AluBinOp::Xor && !set_flags && src == Operand::Reg(dst) {
                            em.emit(movz(is64, d, 0, 0));
                            continue;
                        }
                        if let Operand::Imm(imm) = src {
                            if imm <= 0xFFF && matches!(op, AluBinOp::Add | AluBinOp::Sub) {
                                let ins = match op {
                                    AluBinOp::Add => add_imm12(is64, set_flags, d, d, imm as u32),
                                    AluBinOp::Sub => sub_imm12(is64, set_flags, d, d, imm as u32),
                                    _ => unreachable!(),
                                };
                                em.emit(ins);
                                if set_flags {
                                    cf_inverted = op == AluBinOp::Sub;
                                }
                                continue;
                            }
                            if imm <= 0xFFF_000
                                && (imm & 0xFFF) == 0
                                && matches!(op, AluBinOp::Add | AluBinOp::Sub)
                            {
                                let shifted = (imm >> 12) as u32;
                                let ins = match op {
                                    AluBinOp::Add => {
                                        add_imm12(is64, set_flags, d, d, shifted) | (1 << 22)
                                    }
                                    AluBinOp::Sub => {
                                        sub_imm12(is64, set_flags, d, d, shifted) | (1 << 22)
                                    }
                                    _ => unreachable!(),
                                };
                                em.emit(ins);
                                if set_flags {
                                    cf_inverted = op == AluBinOp::Sub;
                                }
                                continue;
                            }
                            // 1-instruction immediate shift folding via UBFM / SBFM (and ANDS XZR for live N/Z).
                            if matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar) {
                                let bits = if is64 { 64u32 } else { 32u32 };
                                let s = (imm as u32) & (bits - 1);
                                if s != 0 {
                                    let ins = match op {
                                        AluBinOp::Shl => ubfm(is64, d, d, bits - s, bits - 1 - s),
                                        AluBinOp::Shr => ubfm(is64, d, d, s, bits - 1),
                                        AluBinOp::Sar => sbfm(is64, d, d, s, bits - 1),
                                        _ => unreachable!(),
                                    };
                                    em.imm_shifts_emitted += 1;
                                    em.emit(ins);
                                    if set_flags {
                                        em.emit(ands_reg(is64, XZR, d, d));
                                        cf_inverted = false;
                                    }
                                    continue;
                                } else if !set_flags {
                                    continue;
                                }
                            }
                            if matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor)
                                && (!set_flags || op == AluBinOp::And)
                            {
                                if let Some((n, immr, imms)) = encode_arm64_bitmask_imm(is64, imm) {
                                    let opc = match (op, set_flags) {
                                        (AluBinOp::And, false) => 0,
                                        (AluBinOp::Or, false) => 1,
                                        (AluBinOp::Xor, false) => 2,
                                        (AluBinOp::And, true) => 3,
                                        _ => unreachable!(),
                                    };
                                    em.emit(logical_imm(is64, opc, d, d, n, immr, imms));
                                    if set_flags {
                                        cf_inverted = false;
                                    }
                                    continue;
                                }
                            }
                        }
                        let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        em.emit_alu(op, is64, set_flags, d, d, rhs);
                        if set_flags {
                            match op {
                                AluBinOp::Sub => cf_inverted = true,
                                AluBinOp::Add | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor => {
                                    cf_inverted = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    IrInst::Alu3 {
                        op,
                        dst,
                        lhs,
                        rhs,
                        width,
                        set_flags,
                    } => {
                        let d = dst as u32;
                        let l = lhs as u32;
                        let is64 = width.is_64();
                        if let Operand::Imm(imm) = rhs {
                            if matches!(op, AluBinOp::Add | AluBinOp::Sub) {
                                if imm <= 0xFFF {
                                    let ins = match op {
                                        AluBinOp::Add => add_imm12(is64, set_flags, d, l, imm as u32),
                                        AluBinOp::Sub => sub_imm12(is64, set_flags, d, l, imm as u32),
                                        _ => unreachable!(),
                                    };
                                    em.emit(ins);
                                    if set_flags {
                                        cf_inverted = op == AluBinOp::Sub;
                                    }
                                    continue;
                                } else if imm <= 0xFFF_000 && (imm & 0xFFF) == 0 {
                                    let shifted = (imm >> 12) as u32;
                                    let ins = match op {
                                        AluBinOp::Add => add_imm12(is64, set_flags, d, l, shifted) | (1 << 22),
                                        AluBinOp::Sub => sub_imm12(is64, set_flags, d, l, shifted) | (1 << 22),
                                        _ => unreachable!(),
                                    };
                                    em.emit(ins);
                                    if set_flags {
                                        cf_inverted = op == AluBinOp::Sub;
                                    }
                                    continue;
                                }
                            }
                            if !set_flags && matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar) {
                                let bits = if is64 { 64u32 } else { 32u32 };
                                let s = (imm as u32) & (bits - 1);
                                if s == 0 {
                                    em.emit(mov_reg(is64, d, l));
                                } else {
                                    let ins = match op {
                                        AluBinOp::Shl => ubfm(is64, d, l, bits - s, bits - 1 - s),
                                        AluBinOp::Shr => ubfm(is64, d, l, s, bits - 1),
                                        AluBinOp::Sar => sbfm(is64, d, l, s, bits - 1),
                                        _ => unreachable!(),
                                    };
                                    em.imm_shifts_emitted += 1;
                                    em.emit(ins);
                                }
                                continue;
                            }
                            if matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor)
                                && (!set_flags || op == AluBinOp::And)
                            {
                                if let Some((n, immr, imms)) = encode_arm64_bitmask_imm(is64, imm) {
                                    let opc = match (op, set_flags) {
                                        (AluBinOp::And, false) => 0,
                                        (AluBinOp::Or, false) => 1,
                                        (AluBinOp::Xor, false) => 2,
                                        (AluBinOp::And, true) => 3,
                                        _ => unreachable!(),
                                    };
                                    em.emit(logical_imm(is64, opc, d, l, n, immr, imms));
                                    if set_flags {
                                        cf_inverted = false;
                                    }
                                    continue;
                                }
                            }
                        }
                        let r = em.load_operand(SCR0, rhs, width, MemOrder::Tso, caps);
                        em.emit_alu(op, is64, set_flags, d, l, r);
                        if set_flags {
                            match op {
                                AluBinOp::Sub => cf_inverted = true,
                                AluBinOp::Add | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor => {
                                    cf_inverted = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    IrInst::Alu3Shifted {
                        op,
                        dst,
                        lhs,
                        rhs,
                        shift,
                        shift_amt,
                        invert_rhs,
                        width,
                        set_flags,
                    } => {
                        let is64 = width.is_64();
                        let bits = if is64 { 64u32 } else { 32u32 };
                        let r_in = if rhs == 31 { XZR } else { rhs as u32 };
                        let l_in = if lhs == 31 { XZR } else { lhs as u32 };
                        let d = if dst == 31 { XZR } else { dst as u32 };
                        let s = (shift_amt as u32) & (bits - 1);
                        let sh_bits = match shift {
                            crate::ir::ShiftKind::Lsl => 0u32,
                            crate::ir::ShiftKind::Lsr => 1u32,
                            crate::ir::ShiftKind::Asr => 2u32,
                            crate::ir::ShiftKind::Ror => 3u32,
                        };
                        // Native 1-instruction ARM64 logical shifted-register (AND/ORR/EOR/ANDS/BIC/ORN/EON/BICS).
                        if matches!(op, AluBinOp::And | AluBinOp::Or | AluBinOp::Xor)
                            && (!set_flags || op == AluBinOp::And)
                        {
                            let opc = match (op, set_flags) {
                                (AluBinOp::And, false) => 0b00u32,
                                (AluBinOp::Or, false) => 0b01u32,
                                (AluBinOp::Xor, false) => 0b10u32,
                                (AluBinOp::And, true) => 0b11u32,
                                _ => unreachable!(),
                            };
                            em.emit(
                                sf(is64)
                                    | (opc << 29)
                                    | 0x0A00_0000
                                    | (sh_bits << 22)
                                    | ((invert_rhs as u32) << 21)
                                    | (r_in << 16)
                                    | (s << 10)
                                    | (l_in << 5)
                                    | d,
                            );
                            if s != 0 {
                                em.imm_shifts_emitted += 1;
                            }
                            if set_flags {
                                cf_inverted = false;
                            }
                            continue;
                        }
                        // Native 1-instruction ARM64 add/sub shifted-register (LSL/LSR/ASR only).
                        if matches!(op, AluBinOp::Add | AluBinOp::Sub)
                            && !invert_rhs
                            && shift != crate::ir::ShiftKind::Ror
                        {
                            let base = if op == AluBinOp::Add {
                                0x0B00_0000u32
                            } else {
                                0x4B00_0000u32
                            };
                            em.emit(
                                sf(is64)
                                    | ((set_flags as u32) << 29)
                                    | base
                                    | (sh_bits << 22)
                                    | (r_in << 16)
                                    | (s << 10)
                                    | (l_in << 5)
                                    | d,
                            );
                            if s != 0 {
                                em.imm_shifts_emitted += 1;
                            }
                            if set_flags {
                                cf_inverted = op == AluBinOp::Sub;
                            }
                            continue;
                        }
                        let mut r = r_in;
                        if s != 0 {
                            let ins = match shift {
                                crate::ir::ShiftKind::Lsl => ubfm(is64, SCR0, r_in, bits - s, bits - 1 - s),
                                crate::ir::ShiftKind::Lsr => ubfm(is64, SCR0, r_in, s, bits - 1),
                                crate::ir::ShiftKind::Asr => sbfm(is64, SCR0, r_in, s, bits - 1),
                                crate::ir::ShiftKind::Ror => extr(is64, SCR0, r_in, r_in, s),
                            };
                            em.emit(ins);
                            r = SCR0;
                        }
                        if invert_rhs {
                            em.emit(orn_reg(is64, SCR0, XZR, r));
                            r = SCR0;
                        }
                        em.emit_alu(op, is64, set_flags, d, l_in, r);
                        if set_flags {
                            match op {
                                AluBinOp::Sub => cf_inverted = true,
                                AluBinOp::Add | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor => {
                                    cf_inverted = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    IrInst::CondSelect {
                        dst,
                        t_reg,
                        f_reg,
                        cc,
                        width,
                        f_op,
                    } => {
                        let is64 = width.is_64();
                        let d = if dst == 31 { XZR } else { dst as u32 };
                        let t = if t_reg == 31 { XZR } else { t_reg as u32 };
                        let f = if f_reg == 31 { XZR } else { f_reg as u32 };
                        let arm_cc = cc_to_arm64(cc);
                        let opc = match f_op {
                            crate::ir::CondSelOp::Plain => 0x1A80_0000,
                            crate::ir::CondSelOp::Inc => 0x1A80_0400,
                            crate::ir::CondSelOp::Inv => 0x5A80_0000,
                            crate::ir::CondSelOp::Neg => 0x5A80_0400,
                        };
                        em.emit(sf(is64) | opc | (f << 16) | (arm_cc << 12) | (t << 5) | d);
                    }
                    IrInst::Msub {
                        dst,
                        mul_lhs,
                        mul_rhs,
                        minuend,
                        width,
                    } => {
                        em.emit(msub_reg(
                            width.is_64(),
                            dst as u32,
                            mul_lhs as u32,
                            mul_rhs as u32,
                            minuend as u32,
                        ));
                    }
                    IrInst::MulHigh {
                        dst,
                        lhs,
                        rhs,
                        signed,
                    } => {
                        let op = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 };
                        em.emit(op | ((rhs as u32) << 16) | ((lhs as u32) << 5) | (dst as u32));
                    }
                    IrInst::Div3 {
                        dst,
                        lhs,
                        rhs,
                        width,
                        signed,
                    } => {
                        let is64 = width.is_64();
                        em.emit(if signed {
                            sdiv_reg(is64, dst as u32, lhs as u32, rhs as u32)
                        } else {
                            udiv_reg(is64, dst as u32, lhs as u32, rhs as u32)
                        });
                    }
                    IrInst::XmmCmpEqZero {
                        dst,
                        src,
                        elem_size,
                    } => {
                        em.emit(
                            0x4E20_9800
                                | (size_bits(elem_size) << 22)
                                | ((src as u32) << 5)
                                | (dst as u32),
                        );
                    }
                    IrInst::CondCmp {
                        lhs,
                        rhs,
                        nzcv,
                        cc,
                        width,
                    } => {
                        let is64 = width.is_64();
                        let l = if lhs == 31 { XZR } else { lhs as u32 };
                        let r = em.load_operand(SCR0, rhs, width, MemOrder::Tso, caps);
                        em.emit(
                            sf(is64)
                                | 0x7A40_0000
                                | (r << 16)
                                | (cc_to_arm64(cc) << 12)
                                | (l << 5)
                                | (nzcv as u32 & 0xF),
                        );
                        cf_inverted = true;
                    }
                    IrInst::XmmInsertLaneMem {
                        dst, addr, lane, ..
                    } => {
                        em.emit_addr(SCR0, addr);
                        let q = ((lane >> 1) & 1) as u32;
                        let s_bit = (lane & 1) as u32;
                        em.emit(
                            0x0D40_8000
                                | (q << 30)
                                | (s_bit << 12)
                                | (SCR0 << 5)
                                | (dst as u32),
                        );
                    }
                    IrInst::XmmZeroExt {
                        dst,
                        src,
                        from_elem,
                        high,
                    } => {
                        let immh = match from_elem {
                            Width::B8 => 1u32,
                            Width::B16 => 2u32,
                            _ => 4u32,
                        };
                        em.emit(
                            ((high as u32) << 30)
                                | 0x2F00_A400
                                | (immh << 19)
                                | ((src as u32) << 5)
                                | (dst as u32),
                        );
                    }
                    IrInst::XmmPairAddU64 { dst, src } => {
                        em.emit(0x5EF1_B800 | ((src as u32) << 5) | (dst as u32));
                    }
                    IrInst::Alu3Ext { .. }
                    | IrInst::MulWidenAdd { .. }
                    | IrInst::CvtIntToFpFixed { .. }
                    | IrInst::XmmIntBin3 { .. }
                    | IrInst::XmmBit3 { .. }
                    | IrInst::XmmNot { .. }
                    | IrInst::XmmCmpEq3 { .. }
                    | IrInst::XmmPermute { .. }
                    | IrInst::XmmReduce { .. }
                    | IrInst::XmmIntMul3 { .. }
                    | IrInst::XmmMulWidenU32 { .. }
                    | IrInst::XmmShiftRightNarrow { .. }
                    | IrInst::XmmCvtIntVecToFp { .. }
                    | IrInst::XmmSqrtPacked { .. }
                    | IrInst::XmmLoadDup { .. }
                    | IrInst::XmmStoreLaneMem { .. }
                    | IrInst::XmmInsLane { .. }
                    | IrInst::XmmFma { .. }
                    | IrInst::XmmConst { .. }
                    | IrInst::XmmDupGpr { .. }
                    | IrInst::XmmIntMla { .. }
                    | IrInst::XmmMulWidenU16 { .. }
                    | IrInst::XmmNarrowU32ToU16 { .. }
                    | IrInst::XmmAddWidenU16 { .. }
                    | IrInst::XmmRev64Bytes { .. }
                    | IrInst::XmmExt { .. }
                    | IrInst::XmmTbl { .. } => {
                        return Err("ARM64-frontend SIMD IR is handled by X86_64Backend".to_string());
                    }
                    IrInst::ReadSysReg { dst, sys } => {
                        let off = match sys {
                            crate::ir::SysReg::TpidrEl0 => crate::state::OFF_TPIDR_EL0,
                            crate::ir::SysReg::TpidrroEl0 => crate::state::OFF_TPIDRRO_EL0,
                        };
                        em.emit(ldr_uimm(Width::B64, dst as u32, STATE_PTR, off));
                    }
                    IrInst::AluMem {
                        op,
                        dst_mem,
                        src,
                        width,
                        set_flags,
                        order,
                    } => {
                        let is64 = width.is_64();
                        let bytes = width.bytes() as i32;
                        let plain_order = matches!(order, MemOrder::Relaxed)
                            || (matches!(order, MemOrder::Tso) && caps.has_tso);
                        let fast_base_disp = if plain_order
                            && dst_mem.seg == SegBase::None
                            && dst_mem.abs_base.is_none()
                            && dst_mem.index.is_none()
                        {
                            dst_mem.base.filter(|_| {
                                dst_mem.disp >= 0
                                    && dst_mem.disp % bytes == 0
                                    && (dst_mem.disp / bytes) <= 4095
                            })
                        } else {
                            None
                        };
                        if let Some(base) = fast_base_disp {
                            em.tso_plain_loads += 1;
                            em.addr_modes_fused += 1;
                            em.emit(ldr_uimm(width, SCR1, base as u32, dst_mem.disp as u32));
                            match (op, src) {
                                (AluBinOp::Add, Operand::Imm(k)) if k <= 4095 => {
                                    em.emit(add_imm12(is64, set_flags, SCR1, SCR1, k as u32));
                                }
                                (AluBinOp::Sub, Operand::Imm(k)) if k <= 4095 => {
                                    em.emit(sub_imm12(is64, set_flags, SCR1, SCR1, k as u32));
                                }
                                _ => {
                                    let rhs = em.load_operand(SCR0, src, width, order, caps);
                                    em.emit_alu(op, is64, set_flags, SCR1, SCR1, rhs);
                                }
                            }
                            em.emit(str_uimm(width, SCR1, base as u32, dst_mem.disp as u32));
                        } else {
                            em.emit_addr(SCR3, dst_mem);
                            em.emit_load_from(SCR1, SCR3, width, order, caps);
                            let rhs = em.load_operand(SCR0, src, width, order, caps);
                            em.emit_alu(op, is64, set_flags, SCR1, SCR1, rhs);
                            em.emit_store_to(SCR1, SCR3, width, order, caps);
                        }
                        if set_flags {
                            match op {
                                AluBinOp::Sub => cf_inverted = true,
                                AluBinOp::Add | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor => {
                                    cf_inverted = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    IrInst::Neg {
                        dst,
                        width,
                        set_flags,
                    } => {
                        let d = dst as u32;
                        em.emit(sub_reg(width.is_64(), set_flags, d, XZR, d));
                        if set_flags {
                            cf_inverted = true;
                        }
                    }
                    IrInst::Not { dst, width } => {
                        let d = dst as u32;
                        em.emit(orn_reg(width.is_64(), d, XZR, d));
                    }
                    IrInst::CMov {
                        cc,
                        dst,
                        src,
                        width,
                    } => {
                        let d = dst as u32;
                        let is64 = width.is_64();
                        let eff_cf_inverted = cf_inverted || region.arch == GuestArch::Arm64;
                        if !eff_cf_inverted && matches!(cc, CondCode::A | CondCode::Be) {
                            let (n, immr, imms) = encode_arm64_bitmask_imm(true, 1u64 << 29).unwrap();
                            em.emit(0xD53B_4200 | SCR2); // MRS SCR2, NZCV
                            em.emit(logical_imm(true, 2, SCR2, SCR2, n, immr, imms)); // EOR SCR2, SCR2, #(1<<29)
                            em.emit(0xD51B_4200 | SCR2); // MSR NZCV, SCR2
                            cf_inverted = true;
                        }
                        let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        let arm_cc = cc_to_arm64_cf(cc, cf_inverted || region.arch == GuestArch::Arm64);
                        em.emit(csel(is64, d, rhs, d, arm_cc));
                    }
                    IrInst::SetCcMem { cc, dst_mem } => {
                        let eff_cf_inverted = cf_inverted || region.arch == GuestArch::Arm64;
                        if !eff_cf_inverted && matches!(cc, CondCode::A | CondCode::Be) {
                            let (n, immr, imms) = encode_arm64_bitmask_imm(true, 1u64 << 29).unwrap();
                            em.emit(0xD53B_4200 | SCR2); // MRS SCR2, NZCV
                            em.emit(logical_imm(true, 2, SCR2, SCR2, n, immr, imms));
                            em.emit(0xD51B_4200 | SCR2); // MSR NZCV, SCR2
                            cf_inverted = true;
                        }
                        let arm_cc = cc_to_arm64_cf(cc, cf_inverted || region.arch == GuestArch::Arm64);
                        em.emit(cset(false, SCR0, arm_cc));
                        em.emit_addr(SCR3, dst_mem);
                        em.emit(str_uimm0(Width::B8, SCR0, SCR3));
                    }
                    IrInst::RotateMem {
                        dst_mem,
                        count,
                        width,
                        left,
                    } => {
                        em.emit_addr(SCR3, dst_mem);
                        em.emit(ldr_uimm0(width, SCR2, SCR3));
                        let bits = width.bytes() * 8;
                        match width {
                            Width::B32 | Width::B64 => {
                                let is64 = width.is_64();
                                if let Operand::Imm(k) = count {
                                    let m = (k as u32) & (bits - 1);
                                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                                    if rot != 0 {
                                        em.emit(extr(is64, SCR2, SCR2, SCR2, rot));
                                    }
                                } else {
                                    let cnt = em.load_operand(SCR0, count, width, MemOrder::Tso, caps);
                                    if left {
                                        em.emit(sub_reg(is64, false, SCR1, XZR, cnt));
                                        em.emit(rorv_reg(is64, SCR2, SCR2, SCR1));
                                    } else {
                                        em.emit(rorv_reg(is64, SCR2, SCR2, cnt));
                                    }
                                }
                            }
                            Width::B8 | Width::B16 => {
                                let mask_imms = if width == Width::B8 { 2u32 } else { 3u32 }; // 7 or 15
                                if let Operand::Imm(k) = count {
                                    let m = (k as u32) & (bits - 1);
                                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                                    if rot != 0 {
                                        // Duplicate low byte/halfword and extract rotated slice via UBFM.
                                        em.emit(0x2A00_0000 | (SCR2 << 16) | (bits << 10) | (SCR2 << 5) | SCR1); // ORR W17, W20, W20, LSL #bits
                                        em.emit(ubfm(false, SCR2, SCR1, rot, rot + bits - 1));
                                    }
                                } else {
                                    let cnt = em.load_operand(SCR0, count, width, MemOrder::Tso, caps);
                                    if left {
                                        em.emit(sub_reg(false, false, SCR0, XZR, cnt));
                                    } else if cnt != SCR0 {
                                        em.emit(mov_reg(false, SCR0, cnt));
                                    }
                                    em.emit(0x1200_0000 | (mask_imms << 10) | (SCR0 << 5) | SCR0); // AND W16, W16, #(bits-1)
                                    em.emit(0x2A00_0000 | (SCR2 << 16) | (bits << 10) | (SCR2 << 5) | SCR1); // ORR W17, W20, W20, LSL #bits
                                    em.emit(0x1AC0_2400 | (SCR0 << 16) | (SCR1 << 5) | SCR2); // LSRV W20, W17, W16
                                }
                            }
                        }
                        em.emit(str_uimm0(width, SCR2, SCR3));
                    }
                    IrInst::SetCc { cc, dst } => {
                        let d = dst as u32;
                        let eff_cf_inverted = cf_inverted || region.arch == GuestArch::Arm64;
                        if !eff_cf_inverted && matches!(cc, CondCode::A | CondCode::Be) {
                            let (n, immr, imms) = encode_arm64_bitmask_imm(true, 1u64 << 29).unwrap();
                            em.emit(0xD53B_4200 | SCR2); // MRS SCR2, NZCV
                            em.emit(logical_imm(true, 2, SCR2, SCR2, n, immr, imms)); // EOR SCR2, SCR2, #(1<<29)
                            em.emit(0xD51B_4200 | SCR2); // MSR NZCV, SCR2
                            cf_inverted = true;
                        }
                        let arm_cc = cc_to_arm64_cf(cc, cf_inverted || region.arch == GuestArch::Arm64);
                        em.emit(cset(false, SCR0, arm_cc));
                        em.emit(bfi(true, d, SCR0, 8));
                    }
                    IrInst::Div { src, width, signed } => {
                        let rax = REG_RAX as u32;
                        let rdx = REG_RDX as u32;
                        let divisor = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        match width {
                            Width::B8 => {
                                // 8-bit x86 DIV/IDIV: AX / src8 -> AL = quot, AH = rem.
                                if signed {
                                    em.emit(sbfm(false, SCR2, rax, 0, 15));
                                    em.emit(sbfm(false, SCR0, divisor, 0, 7));
                                    em.emit(sdiv_reg(false, SCR1, SCR2, SCR0));
                                } else {
                                    em.emit(ubfm(false, SCR2, rax, 0, 15));
                                    em.emit(ubfm(false, SCR0, divisor, 0, 7));
                                    em.emit(udiv_reg(false, SCR1, SCR2, SCR0));
                                }
                                em.emit(msub_reg(false, SCR2, SCR1, SCR0, SCR2));
                                em.emit(ubfm(false, SCR1, SCR1, 0, 7));
                                em.emit(0x2A00_2000 | (SCR2 << 16) | (SCR1 << 5) | SCR1); // ORR W17, W17, W18, LSL #8
                                em.emit(bfi(true, rax, SCR1, 16));
                            }
                            Width::B16 => {
                                // 16-bit x86 DIV/IDIV: DX:AX / src16 -> AX = quot, DX = rem.
                                em.emit(ubfm(false, SCR2, rax, 0, 15));
                                em.emit(0x2A00_4000 | (rdx << 16) | (SCR2 << 5) | SCR2); // ORR W18, W18, W2, LSL #16
                                if signed {
                                    em.emit(sbfm(false, SCR0, divisor, 0, 15));
                                    em.emit(sdiv_reg(false, SCR1, SCR2, SCR0));
                                } else {
                                    em.emit(ubfm(false, SCR0, divisor, 0, 15));
                                    em.emit(udiv_reg(false, SCR1, SCR2, SCR0));
                                }
                                em.emit(msub_reg(false, SCR2, SCR1, SCR0, SCR2));
                                em.emit(bfi(true, rax, SCR1, 16));
                                em.emit(bfi(true, rdx, SCR2, 16));
                            }
                            Width::B32 => {
                                // 32-bit x86 DIV/IDIV: EDX:EAX / src32 -> EAX = quot, EDX = rem.
                                em.emit(ubfm(true, SCR2, rax, 0, 31));
                                em.emit(0xAA00_8000 | (rdx << 16) | (SCR2 << 5) | SCR2); // ORR X18, X18, X2, LSL #32
                                if signed {
                                    em.emit(sbfm(true, SCR0, divisor, 0, 31));
                                    em.emit(sdiv_reg(true, SCR1, SCR2, SCR0));
                                } else {
                                    em.emit(ubfm(true, SCR0, divisor, 0, 31));
                                    em.emit(udiv_reg(true, SCR1, SCR2, SCR0));
                                }
                                em.emit(msub_reg(true, SCR2, SCR1, SCR0, SCR2));
                                em.emit(mov_reg(false, rax, SCR1));
                                em.emit(mov_reg(false, rdx, SCR2));
                            }
                            Width::B64 => {
                                let q = if signed {
                                    sdiv_reg(true, SCR1, rax, divisor)
                                } else {
                                    udiv_reg(true, SCR1, rax, divisor)
                                };
                                em.emit(q);
                                em.emit(msub_reg(true, SCR2, SCR1, divisor, rax));
                                em.emit(mov_reg(true, rax, SCR1));
                                em.emit(mov_reg(true, rdx, SCR2));
                            }
                        }
                    }
                    IrInst::MulWide { src, width, signed } => {
                        let is64 = width.is_64();
                        let rax = REG_RAX as u32;
                        let rdx = REG_RDX as u32;
                        let mut rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        if rhs == rax || rhs == rdx {
                            em.emit(mov_reg(is64, SCR0, rhs));
                            rhs = SCR0;
                        }
                        if is64 {
                            let mulh = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 };
                            em.emit(mulh | (rhs << 16) | (rax << 5) | rdx);
                            em.emit(mul_reg(true, rax, rax, rhs));
                        } else {
                            let mull = if signed { 0x9B20_7C00 } else { 0x9BA0_7C00 };
                            em.emit(mull | (rhs << 16) | (rax << 5) | SCR1);
                            em.emit(mov_reg(false, rax, SCR1));
                            em.emit(ubfm(true, rdx, SCR1, 32, 63));
                        }
                    }
                    IrInst::SignExtendA { width } => {
                        let rax = REG_RAX as u32;
                        let rdx = REG_RDX as u32;
                        if width.is_64() {
                            em.emit_mov_imm32(SCR0, 63);
                            em.emit(asrv_reg(true, rdx, rax, SCR0));
                        } else {
                            em.emit_mov_imm32(SCR0, 31);
                            em.emit(asrv_reg(false, rdx, rax, SCR0));
                        }
                    }
                    IrInst::Xchg { a, b, width } => {
                        let is64 = width.is_64();
                        em.emit(mov_reg(is64, SCR0, a as u32));
                        em.emit(mov_reg(is64, a as u32, b as u32));
                        em.emit(mov_reg(is64, b as u32, SCR0));
                    }
                    IrInst::Cmp { lhs, rhs, width } => {
                        let is64 = width.is_64();
                        let l = lhs as u32;
                        if matches!(width, Width::B32 | Width::B64) {
                            if let Operand::Imm(imm) = rhs {
                                if imm <= 0xFFF {
                                    em.emit(sub_imm12(is64, true, XZR, l, imm as u32));
                                    cf_inverted = true;
                                    continue;
                                } else if imm <= 0xFFF_000 && (imm & 0xFFF) == 0 {
                                    em.emit(
                                        sub_imm12(is64, true, XZR, l, (imm >> 12) as u32)
                                            | (1 << 22),
                                    );
                                    cf_inverted = true;
                                    continue;
                                }
                            }
                        } else {
                            let use_k = flag_use_after(bb, cur_bi, flags_live_out[idx]);
                            if matches!(use_k, FlagUse::Dead | FlagUse::EqOnly | FlagUse::UnsignedEq) {
                                let bits = width.bytes() * 8;
                                let mask = (1u64 << bits) - 1;
                                let zmask = if width == Width::B8 { zext8_mask } else { zext16_mask };
                                let lr = if lhs < 16 && (zmask & (1u16 << lhs)) != 0 {
                                    l
                                } else {
                                    em.emit(ubfm(false, SCR2, l, 0, bits - 1));
                                    SCR2
                                };
                                match rhs {
                                    Operand::Imm(v) => {
                                        let imm = (v & mask) as u32;
                                        if imm <= 0xFFF {
                                            em.emit(sub_imm12(false, true, XZR, lr, imm));
                                        } else {
                                            em.emit_mov_imm32(SCR0, imm);
                                            em.emit(sub_reg(false, true, XZR, lr, SCR0));
                                        }
                                    }
                                    Operand::Mem(addr) => {
                                        em.emit_load_mem(SCR0, addr, width, MemOrder::Tso, caps);
                                        em.emit(sub_reg(false, true, XZR, lr, SCR0));
                                    }
                                    Operand::Reg(r) => {
                                        let rr = if r < 16 && (zmask & (1u16 << r)) != 0 {
                                            r as u32
                                        } else {
                                            em.emit(ubfm(false, SCR0, r as u32, 0, bits - 1));
                                            SCR0
                                        };
                                        em.emit(sub_reg(false, true, XZR, lr, rr));
                                    }
                                }
                                cf_inverted = true;
                                continue;
                            }
                        }
                        let r = em.load_operand(SCR0, rhs, width, MemOrder::Tso, caps);
                        em.emit_cmp_width(l, r, width);
                        cf_inverted = true;
                    }
                    IrInst::CmpMem {
                        lhs_mem,
                        rhs,
                        width,
                        order,
                    } => {
                        em.emit_load_mem(SCR3, lhs_mem, width, order, caps);
                        if matches!(width, Width::B32 | Width::B64) {
                            let is64 = width.is_64();
                            if let Operand::Imm(imm) = rhs {
                                if imm <= 0xFFF {
                                    em.emit(sub_imm12(is64, true, XZR, SCR3, imm as u32));
                                    cf_inverted = true;
                                    continue;
                                } else if imm <= 0xFFF_000 && (imm & 0xFFF) == 0 {
                                    em.emit(
                                        sub_imm12(is64, true, XZR, SCR3, (imm >> 12) as u32)
                                            | (1 << 22),
                                    );
                                    cf_inverted = true;
                                    continue;
                                }
                            }
                        } else if matches!(width, Width::B8 | Width::B16) {
                            let use_k = flag_use_after(bb, cur_bi, flags_live_out[idx]);
                            if matches!(use_k, FlagUse::Dead | FlagUse::EqOnly | FlagUse::UnsignedEq) {
                                let bits = width.bytes() * 8;
                                let mask = (1u64 << bits) - 1;
                                let zmask = if width == Width::B8 { zext8_mask } else { zext16_mask };
                                match rhs {
                                    Operand::Imm(v) => {
                                        let imm = (v & mask) as u32;
                                        if imm <= 0xFFF {
                                            em.emit(sub_imm12(false, true, XZR, SCR3, imm));
                                        } else {
                                            em.emit_mov_imm32(SCR0, imm);
                                            em.emit(sub_reg(false, true, XZR, SCR3, SCR0));
                                        }
                                    }
                                    Operand::Mem(addr) => {
                                        em.emit_load_mem(SCR0, addr, width, order, caps);
                                        em.emit(sub_reg(false, true, XZR, SCR3, SCR0));
                                    }
                                    Operand::Reg(r) => {
                                        let rr = if r < 16 && (zmask & (1u16 << r)) != 0 {
                                            r as u32
                                        } else {
                                            em.emit(ubfm(false, SCR0, r as u32, 0, bits - 1));
                                            SCR0
                                        };
                                        em.emit(sub_reg(false, true, XZR, SCR3, rr));
                                    }
                                }
                                cf_inverted = true;
                                continue;
                            }
                        }
                        let r = em.load_operand(SCR0, rhs, width, order, caps);
                        em.emit_cmp_width(SCR3, r, width);
                        cf_inverted = true;
                    }
                    IrInst::Test { lhs, rhs, width } => {
                        let l = lhs as u32;
                        if matches!(width, Width::B32 | Width::B64) {
                            if rhs == Operand::Reg(lhs)
                                && allow_tbz
                                && !flags_live_out[idx]
                                && bb.insts[(cur_bi + 1)..]
                                    .iter()
                                    .all(|i| matches!(i, IrInst::GuestPc(_)))
                                && matches!(
                                    bb.term,
                                    Terminator::CondBranch {
                                        cc: CondCode::S | CondCode::Ns,
                                        ..
                                    }
                                )
                            {
                                let bit = if width.is_64() { 63u8 } else { 31u8 };
                                pending_tbz = Some((l, bit));
                                continue;
                            }
                            if let Operand::Imm(imm) = rhs {
                                if let Some((n, immr, imms)) =
                                    encode_arm64_bitmask_imm(width.is_64(), imm)
                                {
                                    em.emit(logical_imm(width.is_64(), 3, XZR, l, n, immr, imms));
                                    cf_inverted = false;
                                    continue;
                                }
                            }
                        } else {
                            let use_k = flag_use_after(bb, cur_bi, flags_live_out[idx]);
                            if matches!(use_k, FlagUse::Dead | FlagUse::EqOnly) {
                                let bits = width.bytes() * 8;
                                let mask = (1u64 << bits) - 1;
                                if rhs == Operand::Reg(lhs) {
                                    let imm_word = if width == Width::B8 {
                                        0x7200_1C1Fu32
                                    } else {
                                        0x7200_3C1Fu32
                                    };
                                    em.emit(imm_word | (l << 5));
                                    cf_inverted = false;
                                    continue;
                                }
                                if let Operand::Imm(v) = rhs {
                                    let imm = v & mask;
                                    if imm == 0 {
                                        em.emit(ands_reg(false, XZR, XZR, XZR));
                                        cf_inverted = false;
                                        continue;
                                    }
                                    if let Some((n, immr, imms)) =
                                        encode_arm64_bitmask_imm(false, imm)
                                    {
                                        em.emit(logical_imm(false, 3, XZR, l, n, immr, imms));
                                        cf_inverted = false;
                                        continue;
                                    }
                                }
                            }
                        }
                        let r = em.load_operand(SCR0, rhs, width, MemOrder::Tso, caps);
                        em.emit_test_width(l, r, width);
                        cf_inverted = false;
                    }
                    IrInst::TestMem {
                        lhs_mem,
                        rhs,
                        width,
                        order,
                    } => {
                        em.emit_load_mem(SCR3, lhs_mem, width, order, caps);
                        if matches!(width, Width::B32 | Width::B64) {
                            if let Operand::Imm(imm) = rhs {
                                if let Some((n, immr, imms)) =
                                    encode_arm64_bitmask_imm(width.is_64(), imm)
                                {
                                    em.emit(logical_imm(
                                        width.is_64(),
                                        3,
                                        XZR,
                                        SCR3,
                                        n,
                                        immr,
                                        imms,
                                    ));
                                    cf_inverted = false;
                                    continue;
                                }
                            }
                        } else {
                            let use_k = flag_use_after(bb, cur_bi, flags_live_out[idx]);
                            if matches!(use_k, FlagUse::Dead | FlagUse::EqOnly) {
                                let bits = width.bytes() * 8;
                                let mask = (1u64 << bits) - 1;
                                if let Operand::Imm(v) = rhs {
                                    let imm = v & mask;
                                    if imm == 0 {
                                        em.emit(ands_reg(false, XZR, XZR, XZR));
                                        cf_inverted = false;
                                        continue;
                                    }
                                    if let Some((n, immr, imms)) =
                                        encode_arm64_bitmask_imm(false, imm)
                                    {
                                        em.emit(logical_imm(false, 3, XZR, SCR3, n, immr, imms));
                                        cf_inverted = false;
                                        continue;
                                    }
                                }
                                let r = em.load_operand(SCR0, rhs, width, order, caps);
                                em.emit(ands_reg(false, XZR, SCR3, r));
                                cf_inverted = false;
                                continue;
                            }
                        }
                        let r = em.load_operand(SCR0, rhs, width, order, caps);
                        em.emit_test_width(SCR3, r, width);
                        cf_inverted = false;
                    }
                    IrInst::BitTest { src, bit, width } => {
                        let is64 = width.is_64();
                        let bits = if is64 { 64u32 } else { 32u32 };
                        let can_tbz = allow_tbz
                            && !flags_live_out[idx]
                            && bb.insts[(cur_bi + 1)..]
                                .iter()
                                .all(|i| matches!(i, IrInst::GuestPc(_)))
                            && matches!(
                                bb.term,
                                Terminator::CondBranch {
                                    cc: CondCode::B | CondCode::Ae,
                                    ..
                                }
                            );
                        let s = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        if can_tbz {
                            if let Operand::Imm(k) = bit {
                                let m = ((k as u32) & (bits - 1)) as u8;
                                pending_tbz = Some((s, m));
                            } else {
                                let b = em.load_operand(SCR1, bit, width, MemOrder::Tso, caps);
                                em.emit(sf(is64) | 0x1AC0_2400 | (b << 16) | (s << 5) | SCR0); // LSRV
                                pending_tbz = Some((SCR0, 0));
                            }
                            continue;
                        }
                        if let Operand::Imm(k) = bit {
                            let m = (k as u32) & (bits - 1);
                            em.emit(ubfm(is64, SCR0, s, m, m));
                        } else {
                            let b = em.load_operand(SCR1, bit, width, MemOrder::Tso, caps);
                            em.emit(sf(is64) | 0x1AC0_2400 | (b << 16) | (s << 5) | SCR0); // LSRV
                            em.emit(
                                sf(is64)
                                    | ((is64 as u32) << 22)
                                    | 0x1200_0000
                                    | (SCR0 << 5)
                                    | SCR0,
                            ); // AND SCR0, SCR0, #1
                        }
                        em.emit(sub_reg(is64, true, XZR, XZR, SCR0));
                        cf_inverted = true;
                    }
                    IrInst::BitTestMod {
                        dst,
                        bit,
                        width,
                        op,
                    } => {
                        let is64 = width.is_64();
                        let bits = width.bytes() * 8;
                        let log2_bytes = width.bytes().trailing_zeros();
                        let log2_bits = bits.trailing_zeros();
                        let apply_mod = |em: &mut Emitter, target_r: u32, cur_r: u32, mask_r: u32| {
                            match op {
                                BitModOp::Set => em.emit(orr_reg(is64, target_r, cur_r, mask_r)),
                                BitModOp::Reset => {
                                    // BIC Rd, Rn, Rm = sf | 0x0A20_0000 | (Rm << 16) | (Rn << 5) | Rd
                                    em.emit(
                                        sf(is64)
                                            | 0x0A20_0000
                                            | (mask_r << 16)
                                            | (cur_r << 5)
                                            | target_r,
                                    );
                                }
                                BitModOp::Complement => em.emit(eor_reg(is64, target_r, cur_r, mask_r)),
                            }
                        };
                        match dst {
                            Operand::Reg(d_idx) => {
                                let d = d_idx as u32;
                                if let Operand::Imm(k) = bit {
                                    let m = (k as u32) & (bits - 1);
                                    em.emit(ubfm(is64, SCR0, d, m, m));
                                    let imm_mask = 1u64 << m;
                                    if is64 {
                                        em.emit_mov_imm64(SCR1, imm_mask);
                                    } else {
                                        em.emit_mov_imm32(SCR1, imm_mask as u32);
                                    }
                                } else {
                                    let b = em.load_operand(SCR2, bit, width, MemOrder::Tso, caps);
                                    if width == Width::B16 {
                                        em.emit(ubfm(false, SCR2, b, 0, 3));
                                        em.emit(0x1AC0_2400 | (SCR2 << 16) | (d << 5) | SCR0); // LSRV W
                                        em.emit(0x1200_0000 | (SCR0 << 5) | SCR0); // AND W, #1
                                        em.emit(movz(false, SCR1, 1, 0));
                                        em.emit(0x1AC0_2000 | (SCR2 << 16) | (SCR1 << 5) | SCR1); // LSLV W
                                    } else {
                                        em.emit(sf(is64) | 0x1AC0_2400 | (b << 16) | (d << 5) | SCR0); // LSRV
                                        em.emit(
                                            sf(is64)
                                                | ((is64 as u32) << 22)
                                                | 0x1200_0000
                                                | (SCR0 << 5)
                                                | SCR0,
                                        ); // AND SCR0, SCR0, #1
                                        em.emit(movz(is64, SCR1, 1, 0));
                                        em.emit(sf(is64) | 0x1AC0_2000 | (b << 16) | (SCR1 << 5) | SCR1); // LSLV
                                    }
                                }
                                if width == Width::B16 {
                                    apply_mod(&mut em, SCR1, d, SCR1);
                                    em.emit(bfi(true, d, SCR1, 16));
                                } else {
                                    apply_mod(&mut em, d, d, SCR1);
                                }
                                em.emit(sub_reg(is64, true, XZR, XZR, SCR0));
                                cf_inverted = true;
                            }
                            Operand::Mem(addr) => {
                                em.emit_addr(SCR3, addr);
                                if let Operand::Imm(k) = bit {
                                    let m = (k as u32) & (bits - 1);
                                    em.emit(ldr_uimm0(width, SCR2, SCR3));
                                    em.emit(ubfm(is64, SCR0, SCR2, m, m));
                                    let imm_mask = 1u64 << m;
                                    if is64 {
                                        em.emit_mov_imm64(SCR1, imm_mask);
                                    } else {
                                        em.emit_mov_imm32(SCR1, imm_mask as u32);
                                    }
                                    apply_mod(&mut em, SCR2, SCR2, SCR1);
                                    em.emit(str_uimm0(width, SCR2, SCR3));
                                } else if let Operand::Reg(b_idx) = bit {
                                    let b = b_idx as u32;
                                    // Signed bit index selects word offset = (bit >> log2_bits) << log2_bytes.
                                    if !is64 {
                                        em.emit(sbfm(true, SCR0, b, 0, bits - 1));
                                        em.emit(sbfm(true, SCR0, SCR0, log2_bits, 63));
                                    } else {
                                        em.emit(sbfm(true, SCR0, b, log2_bits, 63));
                                    }
                                    em.emit(add_reg_lsl(true, SCR3, SCR3, SCR0, log2_bytes));
                                    em.emit(ldr_uimm0(width, SCR2, SCR3));
                                    if width == Width::B16 {
                                        em.emit(0x1200_0C00 | (b << 5) | SCR1); // AND W17, Wb, #0xF
                                        em.emit(movz(false, SCR0, 1, 0));
                                        em.emit(0x1AC0_2000 | (SCR1 << 16) | (SCR0 << 5) | SCR1); // LSLV W17, W16, W17
                                        em.emit(ands_reg(false, XZR, SCR2, SCR1));
                                        em.emit(cset(false, SCR0, 1 /* NE */));
                                    } else {
                                        em.emit(sf(is64) | 0x1AC0_2400 | (b << 16) | (SCR2 << 5) | SCR0); // LSRV
                                        em.emit(
                                            sf(is64)
                                                | ((is64 as u32) << 22)
                                                | 0x1200_0000
                                                | (SCR0 << 5)
                                                | SCR0,
                                        );
                                        em.emit(movz(is64, SCR1, 1, 0));
                                        em.emit(sf(is64) | 0x1AC0_2000 | (b << 16) | (SCR1 << 5) | SCR1); // LSLV
                                    }
                                    apply_mod(&mut em, SCR2, SCR2, SCR1);
                                    em.emit(str_uimm0(width, SCR2, SCR3));
                                }
                                em.emit(sub_reg(is64, true, XZR, XZR, SCR0));
                                cf_inverted = true;
                            }
                            Operand::Imm(_) => {}
                        }
                    }
                    IrInst::Adc {
                        dst,
                        src,
                        width,
                        set_flags,
                    } => {
                        let d = dst as u32;
                        let is64 = width.is_64();
                        if !cf_inverted {
                            let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                            em.emit(adc_reg(is64, set_flags, d, d, rhs));
                        } else if matches!(src, Operand::Imm(0)) && !set_flags {
                            // Fast 1-instruction ADC dst, 0 when C is inverted (C=0 means x86 CF=1).
                            em.emit(csinc(is64, d, d, d, 2 /* HS */));
                        } else {
                            em.emit(cset(is64, SCR2, 3 /* LO => x86 CF */));
                            let mut rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                            if rhs == d {
                                em.emit(mov_reg(is64, SCR0, rhs));
                                rhs = SCR0;
                            }
                            em.emit(add_reg(is64, false, d, d, SCR2));
                            em.emit(add_reg(is64, set_flags, d, d, rhs));
                        }
                        if set_flags {
                            cf_inverted = false;
                        }
                    }
                    IrInst::Sbb {
                        dst,
                        src,
                        width,
                        set_flags,
                    } => {
                        let d = dst as u32;
                        let is64 = width.is_64();
                        if cf_inverted {
                            let rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                            em.emit(sbc_reg(is64, set_flags, d, d, rhs));
                        } else {
                            em.emit(cset(is64, SCR2, 2 /* HS => x86 CF */));
                            let mut rhs = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                            if rhs == d {
                                em.emit(mov_reg(is64, SCR0, rhs));
                                rhs = SCR0;
                            }
                            em.emit(sub_reg(is64, false, d, d, SCR2));
                            em.emit(sub_reg(is64, set_flags, d, d, rhs));
                        }
                        if set_flags {
                            cf_inverted = true;
                        }
                    }
                    IrInst::Bswap { dst, width } => {
                        let d = dst as u32;
                        em.emit(if width.is_64() {
                            0xDAC0_0C00 | (d << 5) | d // REV Xd, Xd
                        } else {
                            0x5AC0_0800 | (d << 5) | d // REV Wd, Wd
                        });
                    }
                    IrInst::Load {
                        dst,
                        addr,
                        width,
                        order,
                    } => {
                        em.emit_load_mem(dst as u32, addr, width, order, caps);
                    }
                    IrInst::Store {
                        addr,
                        src,
                        width,
                        order,
                    } => {
                        let val_reg = em.load_operand(SCR1, src, width, order, caps);
                        em.emit_store_mem(val_reg, addr, width, order, caps);
                    }
                    IrInst::StoreHighByte {
                        addr,
                        src_base,
                        order,
                    } => {
                        em.emit(ubfm(false, SCR1, src_base as u32, 8, 15));
                        em.emit_store_mem(SCR1, addr, Width::B8, order, caps);
                    }
                    IrInst::LoadPostIdx {
                        dst,
                        base,
                        delta,
                        width,
                    } => {
                        em.tso_plain_loads += 1;
                        em.addr_modes_fused += 1;
                        em.emit(ldr_post_idx(width, dst as u32, base as u32, delta));
                    }
                    IrInst::StorePostIdx {
                        base,
                        src,
                        delta,
                        width,
                    } => {
                        let val_reg = em.load_operand(SCR1, src, width, MemOrder::Tso, caps);
                        em.addr_modes_fused += 1;
                        em.emit(str_post_idx(width, val_reg, base as u32, delta));
                    }
                    IrInst::Madd {
                        dst,
                        mul_lhs,
                        mul_rhs,
                        addend,
                        width,
                    } => {
                        em.emit(madd_reg(
                            width.is_64(),
                            dst as u32,
                            mul_lhs as u32,
                            mul_rhs as u32,
                            addend as u32,
                        ));
                    }
                    IrInst::VecSumU64Loop { acc, ptr, cnt, tmp } => {
                        // Auto-vectorized 8x u64 (64B/iter) NEON reduction using scratch V16..V23
                        // (never touching guest XMM registers V0..V15) + exact scalar tail.
                        let acc_r = acc as u32;
                        let ptr_r = ptr as u32;
                        let cnt_r = cnt as u32;
                        let tmp_r = tmp as u32;

                        em.tso_plain_loads += 4;

                        // Skip straight to scalar tail if cnt < 8.
                        em.emit(sub_imm12(true, true, XZR, cnt_r, 8)); // cmp cnt, #8
                        let wi_skip_vec = em.words.len();
                        em.emit(0x5400_0000); // b.lo scalar_tail

                        // Zero 4 independent 128-bit accumulators V18..V21 (8 x u64 lanes).
                        em.emit(neon_eor_16b(18, 18, 18));
                        em.emit(neon_eor_16b(19, 19, 19));
                        em.emit(neon_eor_16b(20, 20, 20));
                        em.emit(neon_eor_16b(21, 21, 21));

                        let vec_loop_off = em.words.len();
                        em.emit(ldp_q_off(16, 17, ptr_r, 0));
                        em.emit(ldp_q_off(22, 23, ptr_r, 32));
                        em.emit(neon_add_int(3, 18, 18, 16));
                        em.emit(neon_add_int(3, 19, 19, 17));
                        em.emit(neon_add_int(3, 20, 20, 22));
                        em.emit(neon_add_int(3, 21, 21, 23));
                        em.emit(add_imm12(true, false, ptr_r, ptr_r, 64));
                        em.emit(sub_imm12(true, false, cnt_r, cnt_r, 8));
                        em.emit(sub_imm12(true, true, XZR, cnt_r, 8)); // cmp cnt, #8
                        let wi_vec_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(2 /* HS */),
                            vec_loop_off as isize - wi_vec_back as isize,
                        ));

                        // Horizontal reduce: V18 += V19; V20 += V21; V18 += V20
                        em.emit(neon_add_int(3, 18, 18, 19));
                        em.emit(neon_add_int(3, 20, 20, 21));
                        em.emit(neon_add_int(3, 18, 18, 20));
                        em.emit(fmov_fp_to_gpr(true, SCR0, 18));
                        em.emit(umov_d1(SCR1, 18));
                        em.emit(add_reg(true, false, acc_r, acc_r, SCR0));
                        em.emit(add_reg(true, false, acc_r, acc_r, SCR1));
                        // Preserve architectural value of `tmp` (last loaded u64) and flags (Z=1 if cnt==0).
                        em.emit(ldur(Width::B64, tmp_r, ptr_r, -8));
                        em.emit(sub_imm12(true, true, XZR, cnt_r, 0));

                        let scalar_tail_off = em.words.len();
                        let wi_cbz_done = em.words.len();
                        em.emit(0xB400_0000); // cbz cnt, done
                        let tail_loop_off = em.words.len();
                        em.emit(ldr_post_idx(Width::B64, tmp_r, ptr_r, 8));
                        em.emit(add_reg(true, false, acc_r, acc_r, tmp_r));
                        em.emit(sub_imm12(true, true, cnt_r, cnt_r, 1));
                        let wi_tail_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            tail_loop_off as isize - wi_tail_back as isize,
                        ));

                        let done_off = em.words.len();
                        em.words[wi_skip_vec] = encode_branch(
                            FixupKind::BCond(3 /* LO */),
                            scalar_tail_off as isize - wi_skip_vec as isize,
                        );
                        em.words[wi_cbz_done] = encode_branch(
                            FixupKind::Cbz(cnt_r),
                            done_off as isize - wi_cbz_done as isize,
                        );
                    }
                    IrInst::StridedStoreLoop {
                        base,
                        idx,
                        stride,
                        val,
                        bound,
                        width,
                        inclusive,
                    } => {
                        em.ea_cache = None;
                        em.neg_base_cache = None;
                        let base_r = base as u32;
                        let idx_r = idx as u32;
                        let stride_r = stride as u32;
                        let val_r = em.load_operand(23, val, width, MemOrder::Tso, caps);
                        let bound_r = em.load_operand(24, bound, Width::B64, MemOrder::Tso, caps);

                        let loop_cc = if inclusive { 9 /* LS */ } else { 3 /* LO */ };
                        let exit_cc = if inclusive { 8 /* HI */ } else { 2 /* HS */ };

                        // Guard stride == 0 or stride >= 2^32 (prevents infinite loop / 8*stride overflow).
                        let wi_cbz = em.words.len();
                        em.emit(0xB400_0000); // cbz stride, tail

                        // Optional contiguous byte-fill fast path when stride == 1 && width == B8.
                        let wi_not_unit = if width == Width::B8 {
                            em.emit(sub_imm12(true, true, XZR, stride_r, 1));
                            let wi = em.words.len();
                            em.emit(0x5400_0000); // b.ne not_unit
                            em.emit(sub_reg(true, true, XZR, idx_r, bound_r));
                            let wi_u_skip = em.words.len();
                            em.emit(0x5400_0000); // b.<exit_cc> tail
                            em.emit(sub_reg(true, false, SCR0, bound_r, idx_r));
                            if inclusive {
                                em.emit(add_imm12(true, false, SCR0, SCR0, 1));
                            }
                            em.emit(sub_imm12(true, true, XZR, SCR0, 32));
                            let wi_u_small = em.words.len();
                            em.emit(0x5400_0000); // b.lo tail
                            em.emit(add_reg(true, false, SCR1, base_r, idx_r));
                            em.emit(ubfm(true, SCR2, SCR0, 5, 63)); // count = len / 32 (>= 1)
                            em.emit(dup_general(Width::B8, 16, val_r));
                            let u_loop_off = em.words.len();
                            em.emit(stp_q_off(16, 16, SCR1, 0));
                            em.emit(add_imm12(true, false, SCR1, SCR1, 32));
                            em.emit(sub_imm12(true, true, SCR2, SCR2, 1));
                            let wi_u_back = em.words.len();
                            em.emit(encode_branch(
                                FixupKind::BCond(1 /* NE */),
                                u_loop_off as isize - wi_u_back as isize,
                            ));
                            em.emit(sub_reg(true, false, idx_r, SCR1, base_r));
                            let wi_u_done = em.words.len();
                            em.emit(0x1400_0000); // b tail
                            Some((wi, wi_u_skip, wi_u_small, wi_u_done))
                        } else {
                            None
                        };

                        let not_unit_off = em.words.len();
                        em.emit(ubfm(true, SCR0, stride_r, 32, 63));
                        let wi_huge = em.words.len();
                        em.emit(0xB500_0000); // cbnz SCR0, tail

                        // Precompute 2*s (X25), 3*s (X26), 4*s (SCR3), 8*s (X28), 7*s (SCR0).
                        em.emit(ubfm(true, 25, stride_r, 63, 62));
                        em.emit(add_reg(true, false, 26, 25, stride_r));
                        em.emit(ubfm(true, SCR3, stride_r, 62, 61));
                        em.emit(ubfm(true, 28, stride_r, 61, 60));
                        em.emit(sub_reg(true, false, SCR0, 28, stride_r));

                        // limit = bound - 7*stride; skip fast loop if underflow / empty.
                        em.emit(sub_reg(true, true, SCR0, bound_r, SCR0));
                        let wi_underflow = em.words.len();
                        em.emit(0x5400_0000); // b.ls (excl) / b.lo (incl) tail
                        em.emit(add_reg(true, false, SCR1, base_r, idx_r));
                        em.emit(add_reg(true, false, SCR2, base_r, SCR0));
                        em.emit(add_reg(true, false, 27, SCR1, SCR3));
                        em.emit(sub_reg(true, true, XZR, SCR1, SCR2));
                        let wi_skip_fast = em.words.len();
                        em.emit(0x5400_0000); // b.hs (excl) / b.hi (incl) tail

                        // 12-instruction 8x-unrolled strided store fast loop.
                        let fast_off = em.words.len();
                        em.emit(str_uimm0(width, val_r, SCR1));
                        em.emit(str_reg_idx(width, val_r, SCR1, stride_r, false));
                        em.emit(str_reg_idx(width, val_r, SCR1, 25, false));
                        em.emit(str_reg_idx(width, val_r, SCR1, 26, false));
                        em.emit(str_uimm0(width, val_r, 27));
                        em.emit(str_reg_idx(width, val_r, 27, stride_r, false));
                        em.emit(str_reg_idx(width, val_r, 27, 25, false));
                        em.emit(str_reg_idx(width, val_r, 27, 26, false));
                        em.emit(add_reg(true, false, SCR1, SCR1, 28));
                        em.emit(add_reg(true, false, 27, 27, 28));
                        em.emit(sub_reg(true, true, XZR, SCR1, SCR2));
                        let wi_fast_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(loop_cc),
                            fast_off as isize - wi_fast_back as isize,
                        ));
                        // Sync architectural idx.
                        em.emit(sub_reg(true, false, idx_r, SCR1, base_r));

                        // Exact 1x scalar tail (0..7 remaining stores + exact final cmp flags).
                        let tail_off = em.words.len();
                        em.emit(sub_reg(true, true, XZR, idx_r, bound_r));
                        let wi_skip_tail = em.words.len();
                        em.emit(0x5400_0000); // b.hs (excl) / b.hi (incl) done
                        let tail_loop_off = em.words.len();
                        em.emit(str_reg_idx(width, val_r, base_r, idx_r, false));
                        em.emit(add_reg(true, false, idx_r, idx_r, stride_r));
                        em.emit(sub_reg(true, true, XZR, idx_r, bound_r));
                        let wi_tail_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(loop_cc),
                            tail_loop_off as isize - wi_tail_back as isize,
                        ));
                        let done_off = em.words.len();
                        if val_r == CALL_IBC_REG {
                            // Restore pinned `X23 = call_ibc_ptr` (does not alter NZCV flags).
                            em.emit(ldr_uimm(Width::B64, CALL_IBC_REG, STATE_PTR, OFF_CALL_IBC_PTR));
                        }

                        em.words[wi_cbz] = encode_branch(
                            FixupKind::Cbz(stride_r),
                            tail_off as isize - wi_cbz as isize,
                        );
                        if let Some((wi_nu, wi_u_skip, wi_u_small, wi_u_done)) = wi_not_unit {
                            em.words[wi_nu] = encode_branch(
                                FixupKind::BCond(1 /* NE */),
                                not_unit_off as isize - wi_nu as isize,
                            );
                            em.words[wi_u_skip] = encode_branch(
                                FixupKind::BCond(exit_cc),
                                tail_off as isize - wi_u_skip as isize,
                            );
                            em.words[wi_u_small] = encode_branch(
                                FixupKind::BCond(3 /* LO */),
                                tail_off as isize - wi_u_small as isize,
                            );
                            em.words[wi_u_done] = encode_branch(
                                FixupKind::B,
                                tail_off as isize - wi_u_done as isize,
                            );
                        }
                        em.words[wi_huge] = encode_branch(
                            FixupKind::CbzCond {
                                rn: SCR0,
                                is_nz: true,
                                is64: true,
                            },
                            tail_off as isize - wi_huge as isize,
                        );
                        em.words[wi_underflow] = encode_branch(
                            FixupKind::BCond(if inclusive { 3 /* LO */ } else { 9 /* LS */ }),
                            tail_off as isize - wi_underflow as isize,
                        );
                        em.words[wi_skip_fast] = encode_branch(
                            FixupKind::BCond(exit_cc),
                            tail_off as isize - wi_skip_fast as isize,
                        );
                        em.words[wi_skip_tail] = encode_branch(
                            FixupKind::BCond(exit_cc),
                            done_off as isize - wi_skip_tail as isize,
                        );
                        cf_inverted = true;
                    }
                    IrInst::XmmFillLoop {
                        base,
                        idx,
                        src_xmm,
                        start_disp,
                        step_bytes,
                        scale,
                        bound,
                    } => {
                        em.ea_cache = None;
                        em.neg_base_cache = None;
                        let base_r = base as u32;
                        let idx_r = idx as u32;
                        let src_v = src_xmm as u32;
                        let bound_r = em.load_operand(24, bound, Width::B64, MemOrder::Tso, caps);
                        let chunks = step_bytes / 16;
                        let scale_sh: u32 = match scale {
                            2 => 1,
                            4 => 2,
                            8 => 3,
                            _ => 0,
                        };
                        let step_elems = step_bytes >> scale_sh;

                        // diff_elems = bound - idx; if 0 or not multiple of step_elems -> slow_fallback.
                        em.emit(sub_reg(true, false, 25, bound_r, idx_r));
                        let wi_zero_diff = em.words.len();
                        em.emit(0xB400_0000); // cbz X25, slow_fallback
                        em.emit_mov_imm64(26, step_elems as u64);
                        em.emit(udiv_reg(true, SCR0, 25, 26));
                        em.emit(msub_reg(true, SCR0, SCR0, 26, 25));
                        let wi_mod = em.words.len();
                        em.emit(0xB500_0000); // cbnz SCR0, slow_fallback

                        // Convert diff_elems -> diff_bytes (guarding overflow when scale > 1).
                        let wi_scale_ovf = if scale_sh > 0 {
                            em.emit(ubfm(true, SCR0, 25, 64 - scale_sh, 63));
                            let wi = em.words.len();
                            em.emit(0xB500_0000); // cbnz SCR0, slow_fallback
                            em.emit(ubfm(true, 25, 25, 64 - scale_sh, 63 - scale_sh));
                            Some(wi)
                        } else {
                            None
                        };

                        // SCR1 = base + (idx << scale_sh) + start_disp; X27 = SCR1 + diff_bytes.
                        em.emit(add_reg_lsl(true, SCR1, base_r, idx_r, scale_sh));
                        if start_disp > 0 && start_disp <= 4095 {
                            em.emit(add_imm12(true, false, SCR1, SCR1, start_disp as u32));
                        } else if start_disp < 0 && start_disp >= -4095 {
                            em.emit(sub_imm12(true, false, SCR1, SCR1, (-start_disp) as u32));
                        } else if start_disp != 0 {
                            em.emit_mov_imm64(SCR0, start_disp as i64 as u64);
                            em.emit(add_reg(true, false, SCR1, SCR1, SCR0));
                        }
                        em.emit(add_reg(true, true, 27, SCR1, 25));
                        let wi_wrap = em.words.len();
                        em.emit(0x5400_0000); // b.cs slow_fallback (guard pointer wrap)

                        // Check zero-fill + diff >= 256 + DCZID_EL0 == 64B (DZP=0, BS=4).
                        em.emit(0x4E08_3C00 | (src_v << 5) | SCR0); // UMOV X16, Vsrc.D[0]
                        em.emit(0x4E18_3C00 | (src_v << 5) | SCR2); // UMOV X20, Vsrc.D[1]
                        em.emit(orr_reg(true, SCR0, SCR0, SCR2));
                        let wi_nz = em.words.len();
                        em.emit(0xB500_0000); // cbnz SCR0, stp_fill
                        em.emit(sub_imm12(true, true, XZR, 25, 256));
                        let wi_small = em.words.len();
                        em.emit(0x5400_0000); // b.lo stp_fill
                        em.emit(0xD53B_00E0 | SCR0); // MRS X16, DCZID_EL0
                        em.emit(0x9240_1000 | (SCR0 << 5) | SCR0); // AND X16, X16, #0x1F
                        em.emit(sub_imm12(true, true, XZR, SCR0, 4));
                        let wi_no_zva = em.words.len();
                        em.emit(0x5400_0000); // b.ne stp_fill

                        // --- DC ZVA 64B cache-line zeroing path (diff >= 256 guaranteed) ---
                        em.emit(stp_q_off(src_v, src_v, SCR1, 0));
                        em.emit(stp_q_off(src_v, src_v, SCR1, 32));
                        // Align SCR1 to next 64B boundary strictly inside (orig_ptr, orig_ptr+64].
                        em.emit(add_imm12(true, false, SCR1, SCR1, 64));
                        em.emit(ubfm(true, SCR1, SCR1, 6, 63)); // lsr #6
                        em.emit(ubfm(true, SCR1, SCR1, 58, 57)); // lsl #6

                        // 4x-unrolled 256B/iter DC ZVA loop.
                        em.emit(sub_imm12(true, false, 28, 27, 256));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_skip_zva256 = em.words.len();
                        em.emit(0x5400_0000); // b.hi zva64_check
                        let zva256_off = em.words.len();
                        em.emit(0xD50B_7420 | SCR1); // DC ZVA, X17
                        em.emit(add_imm12(true, false, SCR0, SCR1, 64));
                        em.emit(0xD50B_7420 | SCR0); // DC ZVA, X16
                        em.emit(add_imm12(true, false, SCR2, SCR1, 128));
                        em.emit(0xD50B_7420 | SCR2); // DC ZVA, X20
                        em.emit(add_imm12(true, false, SCR3, SCR1, 192));
                        em.emit(0xD50B_7420 | SCR3); // DC ZVA, X21
                        em.emit(add_imm12(true, false, SCR1, SCR1, 256));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_zva256_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(9 /* LS */),
                            zva256_off as isize - wi_zva256_back as isize,
                        ));

                        // 64B DC ZVA tail.
                        let zva64_check_off = em.words.len();
                        em.emit(sub_imm12(true, false, 28, 27, 64));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_skip_zva64 = em.words.len();
                        em.emit(0x5400_0000); // b.hi zva_end_tail
                        let zva64_off = em.words.len();
                        em.emit(0xD50B_7420 | SCR1); // DC ZVA, X17
                        em.emit(add_imm12(true, false, SCR1, SCR1, 64));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_zva64_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(9 /* LS */),
                            zva64_off as isize - wi_zva64_back as isize,
                        ));

                        let zva_end_tail_off = em.words.len();
                        em.emit(stp_q_off(src_v, src_v, 27, -64));
                        em.emit(stp_q_off(src_v, src_v, 27, -32));
                        let wi_zva_done = em.words.len();
                        em.emit(0x1400_0000); // b done_sync

                        // --- STP Q 64B/iter fallback path (non-zero, <256B, or non-64B DC ZVA) ---
                        let stp_fill_off = em.words.len();
                        em.emit(sub_imm12(true, false, 28, 27, 64));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_skip_stp64 = em.words.len();
                        em.emit(0x5400_0000); // b.hi stp_tail32
                        let stp64_off = em.words.len();
                        em.emit(stp_q_off(src_v, src_v, SCR1, 0));
                        em.emit(stp_q_off(src_v, src_v, SCR1, 32));
                        em.emit(add_imm12(true, false, SCR1, SCR1, 64));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_stp64_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(9 /* LS */),
                            stp64_off as isize - wi_stp64_back as isize,
                        ));
                        let stp_tail32_off = em.words.len();
                        em.emit(sub_imm12(true, false, 28, 27, 32));
                        em.emit(sub_reg(true, true, XZR, SCR1, 28));
                        let wi_skip_tail32 = em.words.len();
                        em.emit(0x5400_0000); // b.hi stp_tail16
                        em.emit(stp_q_off(src_v, src_v, SCR1, 0));
                        em.emit(add_imm12(true, false, SCR1, SCR1, 32));
                        let stp_tail16_off = em.words.len();
                        em.emit(sub_reg(true, true, XZR, SCR1, 27));
                        let wi_skip_tail16 = em.words.len();
                        em.emit(0x5400_0000); // b.hs done_sync
                        em.emit(str_fp(SimdElem::Bits128, src_v, SCR1));

                        let done_sync_off = em.words.len();
                        em.emit(mov_reg(true, idx_r, bound_r));
                        em.emit(sub_reg(true, true, XZR, idx_r, bound_r));
                        let wi_done_jmp = em.words.len();
                        em.emit(0x1400_0000); // b end_off

                        // --- Exact slow fallback for wrap / non-divisible / zero-diff ---
                        let slow_off = em.words.len();
                        em.emit(add_reg_lsl(true, SCR1, base_r, idx_r, scale_sh));
                        if start_disp > 0 && start_disp <= 4095 {
                            em.emit(add_imm12(true, false, SCR1, SCR1, start_disp as u32));
                        } else if start_disp < 0 && start_disp >= -4095 {
                            em.emit(sub_imm12(true, false, SCR1, SCR1, (-start_disp) as u32));
                        } else if start_disp != 0 {
                            em.emit_mov_imm64(SCR0, start_disp as i64 as u64);
                            em.emit(add_reg(true, false, SCR1, SCR1, SCR0));
                        }
                        em.emit_mov_imm32(SCR3, chunks);
                        let slow_inner_off = em.words.len();
                        em.emit(str_fp(SimdElem::Bits128, src_v, SCR1));
                        em.emit(add_imm12(true, false, SCR1, SCR1, 16));
                        em.emit(sub_imm12(true, true, SCR3, SCR3, 1));
                        let wi_slow_inner_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            slow_inner_off as isize - wi_slow_inner_back as isize,
                        ));
                        if step_elems <= 4095 {
                            em.emit(add_imm12(true, false, idx_r, idx_r, step_elems));
                        } else {
                            em.emit_mov_imm64(SCR0, step_elems as u64);
                            em.emit(add_reg(true, false, idx_r, idx_r, SCR0));
                        }
                        em.emit(sub_reg(true, true, XZR, idx_r, bound_r));
                        let wi_slow_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            slow_off as isize - wi_slow_back as isize,
                        ));
                        let end_off = em.words.len();

                        em.words[wi_zero_diff] = encode_branch(
                            FixupKind::Cbz(25),
                            slow_off as isize - wi_zero_diff as isize,
                        );
                        em.words[wi_mod] = encode_branch(
                            FixupKind::CbzCond {
                                rn: SCR0,
                                is_nz: true,
                                is64: true,
                            },
                            slow_off as isize - wi_mod as isize,
                        );
                        if let Some(wi) = wi_scale_ovf {
                            em.words[wi] = encode_branch(
                                FixupKind::CbzCond {
                                    rn: SCR0,
                                    is_nz: true,
                                    is64: true,
                                },
                                slow_off as isize - wi as isize,
                            );
                        }
                        em.words[wi_wrap] = encode_branch(
                            FixupKind::BCond(2 /* HS/CS */),
                            slow_off as isize - wi_wrap as isize,
                        );
                        em.words[wi_nz] = encode_branch(
                            FixupKind::CbzCond {
                                rn: SCR0,
                                is_nz: true,
                                is64: true,
                            },
                            stp_fill_off as isize - wi_nz as isize,
                        );
                        em.words[wi_small] = encode_branch(
                            FixupKind::BCond(3 /* LO */),
                            stp_fill_off as isize - wi_small as isize,
                        );
                        em.words[wi_no_zva] = encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            stp_fill_off as isize - wi_no_zva as isize,
                        );
                        em.words[wi_skip_zva256] = encode_branch(
                            FixupKind::BCond(8 /* HI */),
                            zva64_check_off as isize - wi_skip_zva256 as isize,
                        );
                        em.words[wi_skip_zva64] = encode_branch(
                            FixupKind::BCond(8 /* HI */),
                            zva_end_tail_off as isize - wi_skip_zva64 as isize,
                        );
                        em.words[wi_zva_done] = encode_branch(
                            FixupKind::B,
                            done_sync_off as isize - wi_zva_done as isize,
                        );
                        em.words[wi_skip_stp64] = encode_branch(
                            FixupKind::BCond(8 /* HI */),
                            stp_tail32_off as isize - wi_skip_stp64 as isize,
                        );
                        em.words[wi_skip_tail32] = encode_branch(
                            FixupKind::BCond(8 /* HI */),
                            stp_tail16_off as isize - wi_skip_tail32 as isize,
                        );
                        em.words[wi_skip_tail16] = encode_branch(
                            FixupKind::BCond(2 /* HS */),
                            done_sync_off as isize - wi_skip_tail16 as isize,
                        );
                        em.words[wi_done_jmp] = encode_branch(
                            FixupKind::B,
                            end_off as isize - wi_done_jmp as isize,
                        );
                        cf_inverted = true;
                    }
                    IrInst::Push { src, width } => {
                        let rsp = REG_RSP as u32;
                        if width == Width::B64 {
                            if let Operand::Reg(r1) = src {
                                if r1 != REG_RSP {
                                    let mut next_bi = cur_bi + 1;
                                    while next_bi < bb.insts.len()
                                        && matches!(bb.insts[next_bi], IrInst::GuestPc(_))
                                    {
                                        next_bi += 1;
                                    }
                                    if next_bi < bb.insts.len() {
                                        if let IrInst::Push {
                                            src: Operand::Reg(r2),
                                            width: Width::B64,
                                        } = bb.insts[next_bi]
                                        {
                                            if r2 != REG_RSP {
                                                em.emit(stp_pre(r2 as u32, r1 as u32, rsp, -16));
                                                for k in (cur_bi + 1)..next_bi {
                                                    if let IrInst::GuestPc(va) = bb.insts[k] {
                                                        em.side_table.push(SideTableEntry {
                                                            host_offset: (em.words.len() * 4) as u32,
                                                            guest_pc: va,
                                                        });
                                                    }
                                                }
                                                bi = next_bi + 1;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let sz = width.bytes() as i16;
                        let val_reg = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        let store_reg = if val_reg == rsp {
                            em.emit(mov_reg(true, SCR0, rsp));
                            SCR0
                        } else {
                            val_reg
                        };
                        em.emit(str_pre_idx(width, store_reg, rsp, -sz));
                    }
                    IrInst::Pop { dst, width } => {
                        let rsp = REG_RSP as u32;
                        let d = dst as u32;
                        if width == Width::B64 && dst != REG_RSP {
                            let mut next_bi = cur_bi + 1;
                            while next_bi < bb.insts.len()
                                && matches!(bb.insts[next_bi], IrInst::GuestPc(_))
                            {
                                next_bi += 1;
                            }
                            if next_bi < bb.insts.len() {
                                if let IrInst::Pop {
                                    dst: r2,
                                    width: Width::B64,
                                } = bb.insts[next_bi]
                                {
                                    if r2 != REG_RSP && r2 != dst {
                                        em.emit(ldp_post(d, r2 as u32, rsp, 16));
                                        if r2 < 16 {
                                            pending_inval_mask |= 1u16 << r2;
                                        }
                                        for k in (cur_bi + 1)..next_bi {
                                            if let IrInst::GuestPc(va) = bb.insts[k] {
                                                em.side_table.push(SideTableEntry {
                                                    host_offset: (em.words.len() * 4) as u32,
                                                    guest_pc: va,
                                                });
                                            }
                                        }
                                        bi = next_bi + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        if d == rsp {
                            em.emit(ldr_uimm0(width, rsp, rsp));
                        } else {
                            em.emit(ldr_post_idx(width, d, rsp, width.bytes() as i16));
                        }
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
                    IrInst::XmmMov { dst, src, elem } => {
                        let d = dst as u32;
                        match src {
                            XmmSrc::Reg(s) => {
                                let s = s as u32;
                                match elem {
                                    SimdElem::F64 => em.emit(ins_d0(d, s)),
                                    SimdElem::I64 => em.emit(0x1E60_4000 | (s << 5) | d), // FMOV Dd, Dn (zeroes hi64)
                                    SimdElem::F32 | SimdElem::I32 => em.emit(ins_s0(d, s)),
                                    SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => {
                                        em.emit(neon_orr_16b(d, s, s))
                                    }
                                }
                            }
                            XmmSrc::Mem(addr) => {
                                let bytes = match elem {
                                    SimdElem::F32 | SimdElem::I32 => 4i32,
                                    SimdElem::F64 | SimdElem::I64 => 8i32,
                                    SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 16i32,
                                };
                                let min_d = -64 * bytes;
                                let max_d = 63 * bytes;
                                if addr.seg == SegBase::None
                                    && addr.abs_base.is_none()
                                    && addr.base.is_some()
                                    && addr.disp % bytes == 0
                                    && (min_d..=max_d).contains(&addr.disp)
                                {
                                    let mut next_bi = cur_bi + 1;
                                    while next_bi < bb.insts.len()
                                        && matches!(bb.insts[next_bi], IrInst::GuestPc(_))
                                    {
                                        next_bi += 1;
                                    }
                                    if next_bi < bb.insts.len() {
                                        if let IrInst::XmmMov {
                                            dst: d2,
                                            src: XmmSrc::Mem(a2),
                                            elem: elem2,
                                        } = bb.insts[next_bi]
                                        {
                                            let bytes2 = match elem2 {
                                                SimdElem::F32 | SimdElem::I32 => 4i32,
                                                SimdElem::F64 | SimdElem::I64 => 8i32,
                                                SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 16i32,
                                            };
                                            if bytes2 == bytes
                                                && d2 != dst
                                                && a2.seg == SegBase::None
                                                && a2.abs_base.is_none()
                                                && a2.base == addr.base
                                                && a2.index == addr.index
                                                && a2.scale == addr.scale
                                                && a2.disp == addr.disp + bytes
                                            {
                                                let base = addr.base.unwrap();
                                                let rn = if let Some(idx) = addr.index {
                                                    let sh = match addr.scale {
                                                        2 => 1,
                                                        4 => 2,
                                                        8 => 3,
                                                        _ => 0,
                                                    };
                                                    if em.ea_cache == Some((base, idx, addr.scale)) {
                                                        em.ea_cse_hits += 1;
                                                    } else {
                                                        em.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                                                        em.ea_cache = Some((base, idx, addr.scale));
                                                    }
                                                    27u32
                                                } else {
                                                    base as u32
                                                };
                                                em.emit(ldp_fp_off(elem, d, d2 as u32, rn, addr.disp));
                                                em.addr_modes_fused += 2;
                                                for k in (cur_bi + 1)..next_bi {
                                                    if let IrInst::GuestPc(va) = bb.insts[k] {
                                                        em.side_table.push(SideTableEntry {
                                                            host_offset: (em.words.len() * 4) as u32,
                                                            guest_pc: va,
                                                        });
                                                    }
                                                }
                                                bi = next_bi + 1;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                em.emit_load_fp_mem(elem, d, addr);
                            }
                        }
                    }
                    IrInst::XmmStore { addr, src, elem } => {
                        if elem == SimdElem::Bits128
                            && addr.seg == SegBase::None
                            && addr.abs_base.is_none()
                            && addr.base.is_some()
                            && addr.disp % 16 == 0
                            && (-1024..=1008).contains(&addr.disp)
                        {
                            let mut next_bi = cur_bi + 1;
                            while next_bi < bb.insts.len()
                                && matches!(bb.insts[next_bi], IrInst::GuestPc(_))
                            {
                                next_bi += 1;
                            }
                            if next_bi < bb.insts.len() {
                                if let IrInst::XmmStore {
                                    addr: a2,
                                    src: s2,
                                    elem: SimdElem::Bits128,
                                } = bb.insts[next_bi]
                                {
                                    if a2.seg == SegBase::None
                                        && a2.abs_base.is_none()
                                        && a2.base == addr.base
                                        && a2.index == addr.index
                                        && a2.scale == addr.scale
                                        && a2.disp == addr.disp + 16
                                    {
                                        let base = addr.base.unwrap();
                                        let rn = if let Some(idx) = addr.index {
                                            let sh = match addr.scale {
                                                2 => 1,
                                                4 => 2,
                                                8 => 3,
                                                _ => 0,
                                            };
                                            if em.ea_cache == Some((base, idx, addr.scale)) {
                                                em.ea_cse_hits += 1;
                                            } else {
                                                em.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                                                em.ea_cache = Some((base, idx, addr.scale));
                                            }
                                            27u32
                                        } else {
                                            base as u32
                                        };
                                        em.emit(stp_q_off(src as u32, s2 as u32, rn, addr.disp));
                                        em.addr_modes_fused += 2;
                                        for k in (cur_bi + 1)..next_bi {
                                            if let IrInst::GuestPc(va) = bb.insts[k] {
                                                em.side_table.push(SideTableEntry {
                                                    host_offset: (em.words.len() * 4) as u32,
                                                    guest_pc: va,
                                                });
                                            }
                                        }
                                        bi = next_bi + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        em.emit_store_fp_mem(elem, src as u32, addr);
                    }
                    IrInst::XmmFpBin {
                        op,
                        dst,
                        src,
                        elem,
                        packed,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let load_elem = if packed { SimdElem::Bits128 } else { elem };
                        let rhs = em.load_xmm_src(vscr, src, load_elem);
                        let is_f64 = matches!(elem, SimdElem::F64);
                        if packed {
                            let ins = match op {
                                FpBinOp::Add => neon_fadd(is_f64, d, d, rhs),
                                FpBinOp::Sub => neon_fsub(is_f64, d, d, rhs),
                                FpBinOp::Mul => neon_fmul(is_f64, d, d, rhs),
                                FpBinOp::Div => neon_fdiv(is_f64, d, d, rhs),
                            };
                            em.emit(ins);
                        } else {
                            let ins = match op {
                                FpBinOp::Add => fp_add(is_f64, d, d, rhs),
                                FpBinOp::Sub => fp_sub(is_f64, d, d, rhs),
                                FpBinOp::Mul => fp_mul(is_f64, d, d, rhs),
                                FpBinOp::Div => fp_div(is_f64, d, d, rhs),
                            };
                            em.emit(ins);
                        }
                    }
                    IrInst::XmmFpBin3 {
                        op,
                        dst,
                        lhs,
                        rhs,
                        elem,
                        packed,
                    } => {
                        let d = dst as u32;
                        let l = lhs as u32;
                        let r = rhs as u32;
                        let is_f64 = matches!(elem, SimdElem::F64);
                        if packed {
                            let ins = match op {
                                FpBinOp::Add => neon_fadd(is_f64, d, l, r),
                                FpBinOp::Sub => neon_fsub(is_f64, d, l, r),
                                FpBinOp::Mul => neon_fmul(is_f64, d, l, r),
                                FpBinOp::Div => neon_fdiv(is_f64, d, l, r),
                            };
                            em.emit(ins);
                        } else {
                            let ins = match op {
                                FpBinOp::Add => fp_add(is_f64, d, l, r),
                                FpBinOp::Sub => fp_sub(is_f64, d, l, r),
                                FpBinOp::Mul => fp_mul(is_f64, d, l, r),
                                FpBinOp::Div => fp_div(is_f64, d, l, r),
                            };
                            em.emit(ins);
                        }
                    }
                    IrInst::XmmPackF64 { dst, lo, hi } => {
                        em.emit(neon_zip(3, false, dst as u32, lo as u32, hi as u32)); // ZIP1 Vd.2D, Vlo.2D, Vhi.2D
                    }
                    IrInst::XmmExtractF64Hi { dst, src } => {
                        em.emit(0x5E18_0400 | ((src as u32) << 5) | (dst as u32)); // DUP Dd, Vsrc.D[1]
                    }
                    IrInst::XmmPairAddF64 { dst, src } => {
                        em.emit(0x7E70_D800 | ((src as u32) << 5) | (dst as u32)); // FADDP Dd, Vsrc.2D
                    }
                    IrInst::XmmFpMulLaneF64 { dst, lhs, rhs, lane } => {
                        em.emit(
                            0x4FC0_9000
                                | ((rhs as u32) << 16)
                                | (((lane & 1) as u32) << 11)
                                | ((lhs as u32) << 5)
                                | (dst as u32),
                        ); // FMUL Vd.2D, Vlhs.2D, Vrhs.D[lane]
                    }
                    IrInst::XmmShiftBytesRight { dst, bytes } => {
                        let d = dst as u32;
                        if bytes >= 16 {
                            em.emit(0x6F00_E400 | d); // MOVI Vd.2D, #0
                        } else if bytes > 0 {
                            em.emit(0x6F00_E400 | 20); // MOVI V20.2D, #0
                            em.emit(neon_ext_16b(d, d, 20, bytes as u32));
                        }
                    }
                    IrInst::XmmShiftBytesLeft { dst, bytes } => {
                        let d = dst as u32;
                        if bytes >= 16 {
                            em.emit(0x6F00_E400 | d); // MOVI Vd.2D, #0
                        } else if bytes > 0 {
                            em.emit(0x6F00_E400 | 20); // MOVI V20.2D, #0
                            em.emit(neon_ext_16b(d, 20, d, (16 - bytes) as u32));
                        }
                    }
                    IrInst::XmmUmaxB { dst, src } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(0x6E20_6400 | (s << 16) | (d << 5) | d); // UMAX Vd.16B, Vd.16B, Vs.16B
                    }
                    IrInst::XmmMulUdq { dst, src } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.perm_tbl_v21 = None;
                        if d == s {
                            em.emit(0x4E80_1800 | (d << 16) | (d << 5) | 20); // UZP1 V20.4S, Vd.4S, Vd.4S
                            em.emit(0x2EA0_C000 | (20 << 16) | (20 << 5) | d); // UMULL Vd.2D, V20.2S, V20.2S
                        } else {
                            em.emit(0x4E80_1800 | (d << 16) | (d << 5) | 20); // UZP1 V20.4S, Vd.4S, Vd.4S -> [d0, d2, d0, d2]
                            em.emit(0x4E80_1800 | (s << 16) | (s << 5) | 21); // UZP1 V21.4S, Vs.4S, Vs.4S -> [s0, s2, s0, s2]
                            em.emit(0x2EA0_C000 | (21 << 16) | (20 << 5) | d); // UMULL Vd.2D, V20.2S, V21.2S
                        }
                    }
                    IrInst::XmmSqrtP { dst, src, elem } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        if matches!(elem, SimdElem::F64) {
                            em.emit(0x6EE1_F800 | (s << 5) | d); // FSQRT Vd.2D, Vs.2D
                        } else {
                            em.emit(0x6EA1_F800 | (s << 5) | d); // FSQRT Vd.4S, Vs.4S
                        }
                    }
                    IrInst::XmmSqrt { dst, src, elem } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let rhs = em.load_xmm_src(vscr, src, elem);
                        em.emit(fp_sqrt(matches!(elem, SimdElem::F64), d, rhs));
                    }
                    IrInst::XmmFpMinMax {
                        dst,
                        src,
                        elem,
                        is_max,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let rhs = em.load_xmm_src(vscr, src, elem);
                        let is_f64 = matches!(elem, SimdElem::F64);
                        let preserve_flags =
                            flag_use_after(bb, cur_bi, flags_live_out[idx]) != FlagUse::Dead;
                        if preserve_flags {
                            em.emit(0xD53B_4200 | SCR2); // MRS SCR2, NZCV
                        }
                        em.emit(fp_cmp(is_f64, d, rhs));
                        // Exact x86 semantics (`IF (DEST >/< SRC) DEST ELSE SRC`; returns SRC on NaN or ±0.0):
                        // ARM64 `GT` (12) is true iff ordered `>`, `MI` (4) is true iff ordered `<`.
                        let cond = if is_max { 12u32 } else { 4u32 };
                        em.emit(fp_csel(is_f64, d, d, rhs, cond));
                        if preserve_flags {
                            em.emit(0xD51B_4200 | SCR2); // MSR NZCV, SCR2
                        }
                    }
                    IrInst::XmmCmp { lhs, rhs, elem } => {
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, rhs, elem);
                        em.emit(fp_cmp(matches!(elem, SimdElem::F64), lhs as u32, r));
                        cf_inverted = true;
                    }
                    IrInst::XmmIntBin {
                        dst,
                        src,
                        elem,
                        is_sub,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        let sz = match elem {
                            SimdElem::I8 => 0u32,
                            SimdElem::I16 => 1u32,
                            SimdElem::I32 => 2u32,
                            SimdElem::I64 => 3u32,
                            _ => 2u32,
                        };
                        em.emit(if is_sub {
                            neon_sub_int(sz, d, d, r)
                        } else {
                            neon_add_int(sz, d, d, r)
                        });
                    }
                    IrInst::XmmBit { op, dst, src } => {
                        let d = dst as u32;
                        if op == SimdBitOp::Xor && matches!(src, XmmSrc::Reg(s) if s == dst) {
                            // MOVI Vd.2D, #0 breaks OOO false dependency chains (e.g. xorps xmm0, xmm0 in SGEMM).
                            em.emit(0x6F00_E400 | d);
                            continue;
                        }
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(match op {
                            SimdBitOp::And => neon_and_16b(d, d, r),
                            SimdBitOp::Or => neon_orr_16b(d, d, r),
                            SimdBitOp::Xor => neon_eor_16b(d, d, r),
                            SimdBitOp::AndNot => 0x4E60_1C00 | (d << 16) | (r << 5) | d, // BIC Vd.16B, Vr.16B, Vd.16B
                        });
                    }
                    IrInst::XmmPermBytes { dst, src, tbl } => {
                        let vreg = if let Some(&(_, r)) =
                            em.hoisted_perm_tbls.iter().find(|&&(t, _)| t == tbl)
                        {
                            r
                        } else {
                            if em.perm_tbl_v21 != Some(tbl) {
                                em.emit_load_xmm_const16(21, tbl);
                                em.perm_tbl_v21 = Some(tbl);
                            }
                            21
                        };
                        em.emit(0x4E00_0000 | (vreg << 16) | ((src as u32) << 5) | (dst as u32)); // TBL Vd.16B, {Vs.16B}, Vtbl.16B
                    }
                    IrInst::XmmPshufd { dst, src, imm8 } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        match imm8 {
                            0xE4 => {
                                if d != s {
                                    em.emit(neon_orr_16b(d, s, s));
                                }
                            }
                            0x00 => em.emit(neon_dup_lane_s(d, s, 0)),
                            0x55 => em.emit(neon_dup_lane_s(d, s, 1)),
                            0xAA => em.emit(neon_dup_lane_s(d, s, 2)),
                            0xFF => em.emit(neon_dup_lane_s(d, s, 3)),
                            0xEE => em.emit(neon_dup_lane_d(d, s, 1)),
                            0x44 => em.emit(neon_dup_lane_d(d, s, 0)),
                            0x4E => em.emit(neon_ext_16b(d, s, s, 8)),
                            0x39 => em.emit(neon_ext_16b(d, s, s, 4)),
                            0x93 => em.emit(neon_ext_16b(d, s, s, 12)),
                            0xB1 => em.emit(neon_rev64_4s(d, s)),
                            0xF5 => em.emit(0x4E80_6800 | (s << 16) | (s << 5) | d), // TRN2 Vd.4S, Vs.4S, Vs.4S ([1,1,3,3])
                            0xA0 => em.emit(0x4E80_2800 | (s << 16) | (s << 5) | d), // TRN1 Vd.4S, Vs.4S, Vs.4S ([0,0,2,2])
                            0x50 => em.emit(0x4E80_3800 | (s << 16) | (s << 5) | d), // ZIP1 Vd.4S, Vs.4S, Vs.4S ([0,0,1,1])
                            0xFA => em.emit(0x4E80_7800 | (s << 16) | (s << 5) | d), // ZIP2 Vd.4S, Vs.4S, Vs.4S ([2,2,3,3])
                            0x88 => em.emit(0x4E80_1800 | (s << 16) | (s << 5) | d), // UZP1 Vd.4S, Vs.4S, Vs.4S ([0,2,0,2])
                            0xDD => em.emit(0x4E80_5800 | (s << 16) | (s << 5) | d), // UZP2 Vd.4S, Vs.4S, Vs.4S ([1,3,1,3])
                            0x31 => {
                                // [1, 0, 3, 0]: REV64.4S gives [1,0,3,2], then patch lane 3 from s[0].
                                let tmp = if d == s { 20 } else { d };
                                em.emit(neon_rev64_4s(tmp, s));
                                em.emit(neon_ins_s(tmp, 3, s, 0));
                                if tmp != d {
                                    em.emit(neon_orr_16b(d, tmp, tmp));
                                }
                            }
                            0x1B => {
                                em.emit(neon_rev64_4s(d, s));
                                em.emit(neon_ext_16b(d, d, d, 8));
                            }
                            0xF6 => {
                                // [2, 1, 3, 3]: lane 1 and lane 3 stay in place; write lane 0 before lane 2 for d == s safety.
                                if d != s {
                                    em.emit(neon_orr_16b(d, s, s));
                                }
                                em.emit(neon_ins_s(d, 0, s, 2));
                                em.emit(neon_ins_s(d, 2, s, 3));
                            }
                            mask if d != s && (mask & 0x0F) == 0x04 => {
                                // Low 64 bits unchanged (e.g. 0xD4 = [0,1,1,3] in Sieve): ORR + only differing high lanes!
                                em.emit(neon_orr_16b(d, s, s));
                                for lane in 2..4u32 {
                                    let sel = ((mask >> (lane * 2)) & 3) as u32;
                                    if sel != lane {
                                        em.emit(neon_ins_s(d, lane, s, sel));
                                    }
                                }
                            }
                            mask => {
                                // Use V20 as temp so rotating V16..V19 scratch is never clobbered.
                                let tmp = if d == s { 20 } else { d };
                                for lane in 0..4u32 {
                                    let sel = ((mask >> (lane * 2)) & 3) as u32;
                                    em.emit(neon_ins_s(tmp, lane, s, sel));
                                }
                                if tmp != d {
                                    em.emit(neon_orr_16b(d, tmp, tmp));
                                }
                            }
                        }
                    }
                    IrInst::XmmCmpEq {
                        dst,
                        src,
                        elem_size,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(neon_cmeq(size_bits(elem_size), d, d, r));
                    }
                    IrInst::XmmCmpGt {
                        dst,
                        src,
                        elem_size,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(neon_cmgt(size_bits(elem_size), d, d, r));
                    }
                    IrInst::XmmUnpack {
                        dst,
                        src,
                        elem_size,
                        high,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(neon_zip(size_bits(elem_size), high, d, d, r));
                    }
                    IrInst::XmmCvtIntToFpPacked { dst, src } => {
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(0x4E21_D800 | (s << 5) | (dst as u32)); // SCVTF Vd.4S, Vs.4S
                    }
                    IrInst::XmmCvtI32ToF64 { dst, src } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::I64);
                        em.emit(0x0F20_A400 | (s << 5) | d); // SSHLL Vd.2D, Vs.2S, #0
                        em.emit(0x4E61_D800 | (d << 5) | d); // SCVTF Vd.2D, Vd.2D
                    }
                    IrInst::XmmMovMaskB { dst_gpr, src_xmm } => {
                        let d = dst_gpr as u32;
                        let s = src_xmm as u32;
                        em.emit_mov_imm64(SCR0, 0x8040_2010_0804_0201u64);
                        em.emit(0x4E08_0C00 | (SCR0 << 5) | 17); // DUP V17.2D, X16
                        em.emit(0x4F09_0400 | (s << 5) | 16); // SSHR V16.16B, Vs.16B, #7
                        em.emit(neon_and_16b(16, 16, 17));
                        for _ in 0..3 {
                            em.emit(0x4E20_BC00 | (16 << 16) | (16 << 5) | 16); // ADDP V16.16B
                        }
                        em.emit(0x0E02_3C00 | (16 << 5) | d); // UMOV Wd, V16.H[0]
                    }
                    IrInst::XmmShiftImm {
                        dst,
                        elem_size,
                        shift,
                        left,
                        arithmetic,
                    } => {
                        let d = dst as u32;
                        let elem_bits = elem_size.bytes() * 8;
                        if shift == 0 {
                            continue;
                        }
                        let sh = if (shift as u32) >= elem_bits {
                            if !arithmetic {
                                em.emit(neon_eor_16b(d, d, d));
                                continue;
                            }
                            elem_bits - 1
                        } else {
                            shift as u32
                        };
                        if left {
                            let imm = elem_bits + sh;
                            em.emit(0x4F00_5400 | (imm << 16) | (d << 5) | d); // SHL
                        } else if arithmetic {
                            let imm = 2 * elem_bits - sh;
                            em.emit(0x4F00_0400 | (imm << 16) | (d << 5) | d); // SSHR
                        } else {
                            let imm = 2 * elem_bits - sh;
                            em.emit(0x6F00_0400 | (imm << 16) | (d << 5) | d); // USHR
                        }
                    }
                    IrInst::XmmShiftReg {
                        dst,
                        count,
                        elem_size,
                        left,
                        arithmetic,
                    } => {
                        let d = dst as u32;
                        let elem_bits = elem_size.bytes() * 8;
                        let clamp_max = if arithmetic { elem_bits - 1 } else { elem_bits };
                        match count {
                            XmmSrc::Reg(s) => {
                                // UMOV X16, Vs.D[0]
                                em.emit(0x4E08_3C00 | ((s as u32) << 5) | SCR0);
                            }
                            XmmSrc::Mem(addr) => {
                                em.emit_load_mem(SCR0, addr, Width::B64, MemOrder::Tso, caps);
                            }
                        }
                        // Preserve NZCV (x86 SSE2 PSLL/PSRL/PSRA never modify EFLAGS).
                        em.emit(0xD53B_4200 | SCR2); // MRS X20, NZCV
                        em.emit(sub_imm12(true, true, XZR, SCR0, clamp_max)); // CMP X16, #clamp_max
                        em.emit(movz(true, SCR1, clamp_max as u16, 0));       // MOVZ X17, #clamp_max
                        em.emit(0x9A80_0000 | (SCR1 << 16) | (3 << 12) | (SCR0 << 5) | SCR0); // CSEL X16, X16, X17, LO
                        em.emit(0xD51B_4200 | SCR2); // MSR NZCV, X20
                        if !left {
                            em.emit(sub_reg(true, false, SCR0, XZR, SCR0)); // NEG X16, X16
                        }
                        em.emit(dup_general(elem_size, 17, SCR0)); // DUP V17.{8H/4S/2D}, X16
                        let size = match elem_size {
                            Width::B16 => 1u32,
                            Width::B32 => 2u32,
                            Width::B64 => 3u32,
                            Width::B8 => 0u32,
                        };
                        let u_bit = if arithmetic { 0u32 } else { 1u32 };
                        // USHL (u=1) / SSHL (u=0) Vd.{8H/4S/2D}, Vd, V17
                        em.emit(0x4E20_4400 | (u_bit << 29) | (size << 22) | (17 << 16) | (d << 5) | d);
                    }
                    IrInst::XmmPackUsWb { dst, src } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(0x2E21_2800 | (d << 5) | 20); // SQXTUN V20.8B, Vd.8H
                        em.emit(0x6E21_2800 | (r << 5) | 20); // SQXTUN2 V20.16B, Vr.8H
                        em.emit(neon_orr_16b(d, 20, 20));
                    }
                    IrInst::XmmMulW {
                        dst,
                        src,
                        high_unsigned,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let r = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        if !high_unsigned {
                            em.emit(0x4E60_9C00 | (r << 16) | (d << 5) | d); // MUL Vd.8H
                        } else {
                            em.emit(0x2E60_C000 | (r << 16) | (d << 5) | 20); // UMULL V20.4S
                            em.emit(0x6E60_C000 | (r << 16) | (d << 5) | 21); // UMULL2 V21.4S
                            em.emit(0x4E40_5800 | (21 << 16) | (20 << 5) | d); // UZP2 Vd.8H
                        }
                    }
                    IrInst::XmmPmaddwd { dst, src } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        em.emit(0x0E60_C000 | (s << 16) | (d << 5) | 16); // SMULL V16.4S, Vd.4H, Vs.4H
                        em.emit(0x4E60_C000 | (s << 16) | (d << 5) | 17); // SMULL2 V17.4S, Vd.8H, Vs.8H
                        em.emit(0x4EA0_BC00 | (17 << 16) | (16 << 5) | d); // ADDP Vd.4S, V16.4S, V17.4S
                    }
                    IrInst::XmmPackSsDw { dst, src } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        em.emit(0x0E61_4800 | (d << 5) | 16); // SQXTN V16.4H, Vd.4S
                        em.emit(0x4E61_4800 | (s << 5) | 16); // SQXTN2 V16.8H, Vs.4S
                        em.emit(neon_orr_16b(d, 16, 16));
                    }
                    IrInst::XmmPmulhw { dst, src } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        em.emit(0x0E60_C000 | (s << 16) | (d << 5) | 16); // SMULL V16.4S, Vd.4H, Vs.4H
                        em.emit(0x4E60_C000 | (s << 16) | (d << 5) | 17); // SMULL2 V17.4S, Vd.8H, Vs.8H
                        em.emit(0x0F10_8400 | (16 << 5) | d); // SHRN Vd.4H, V16.4S, #16
                        em.emit(0x4F10_8400 | (17 << 5) | d); // SHRN2 Vd.8H, V17.4S, #16
                    }
                    IrInst::XmmPinsrw { dst, src, imm8 } => {
                        let d = dst as u32;
                        let lane = (imm8 & 7) as u32;
                        let r = em.load_operand(SCR0, src, Width::B16, MemOrder::Tso, caps);
                        em.emit(0x4E02_1C00 | (lane << 18) | (r << 5) | d); // INS Vd.H[lane], Wr
                    }
                    IrInst::XmmPextrw {
                        dst_gpr,
                        src_xmm,
                        imm8,
                    } => {
                        let d = dst_gpr as u32;
                        let s = src_xmm as u32;
                        let lane = (imm8 & 7) as u32;
                        em.emit(0x0E02_3C00 | (lane << 18) | (s << 5) | d); // UMOV Wd, Vs.H[lane]
                    }
                    IrInst::XmmShufps { dst, src, imm8 } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        em.emit(neon_ins_s(16, 0, d, (imm8 & 3) as u32));
                        em.emit(neon_ins_s(16, 1, d, ((imm8 >> 2) & 3) as u32));
                        em.emit(neon_ins_s(16, 2, s, ((imm8 >> 4) & 3) as u32));
                        em.emit(neon_ins_s(16, 3, s, ((imm8 >> 6) & 3) as u32));
                        em.emit(neon_orr_16b(d, 16, 16));
                    }
                    IrInst::XmmCvttps2dq { dst, src } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        em.emit(0x4EA1_B800 | (s << 5) | d); // FCVTZS Vd.4S, Vs.4S
                    }
                    IrInst::XmmFpMinMaxP {
                        dst,
                        src,
                        elem,
                        is_max,
                    } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, SimdElem::Bits128);
                        let (lhs, rhs) = if is_max { (d, s) } else { (s, d) };
                        let fcmgt_base = if matches!(elem, SimdElem::F64) {
                            0x6EE0_E400u32
                        } else {
                            0x6EA0_E400u32
                        };
                        // V16 = ordered (d > s) for max or (d < s) for min; BSL picks d where true, else s (exact x86 NaN/±0.0).
                        em.emit(fcmgt_base | (rhs << 16) | (lhs << 5) | 16);
                        em.emit(0x6E60_1C00 | (s << 16) | (d << 5) | 16); // BSL V16.16B, Vd.16B, Vs.16B
                        em.emit(neon_orr_16b(d, 16, 16));
                    }
                    IrInst::XmmCmpScalar {
                        dst,
                        src,
                        elem,
                        pred,
                    } => {
                        let d = dst as u32;
                        let s = em.load_xmm_src(18, src, elem);
                        let is_f64 = matches!(elem, SimdElem::F64);
                        let (fcmeq, fcmgt, fcmge, ins0) = if is_f64 {
                            (0x5E60_E400u32, 0x7EE0_E400u32, 0x7E60_E400u32, 0x6E08_0600u32)
                        } else {
                            (0x5E20_E400u32, 0x7EA0_E400u32, 0x7E20_E400u32, 0x6E04_0600u32)
                        };
                        match pred & 7 {
                            0 => em.emit(fcmeq | (s << 16) | (d << 5) | 16), // EQ
                            1 => em.emit(fcmgt | (d << 16) | (s << 5) | 16), // LT (s > d)
                            2 => em.emit(fcmge | (d << 16) | (s << 5) | 16), // LE (s >= d)
                            3 => {
                                // UNORD: !(d == d && s == s)
                                em.emit(fcmeq | (d << 16) | (d << 5) | 16);
                                em.emit(fcmeq | (s << 16) | (s << 5) | 17);
                                em.emit(0x0E31_1E10); // AND V16.8B, V16.8B, V17.8B
                                em.emit(0x2E20_5A10); // NOT V16.8B, V16.8B
                            }
                            4 => {
                                // NEQ: !(d == s)
                                em.emit(fcmeq | (s << 16) | (d << 5) | 16);
                                em.emit(0x2E20_5A10); // NOT V16.8B, V16.8B
                            }
                            5 => {
                                // NLT: !(d < s)
                                em.emit(fcmgt | (d << 16) | (s << 5) | 16);
                                em.emit(0x2E20_5A10); // NOT V16.8B, V16.8B
                            }
                            6 => {
                                // NLE: !(d <= s)
                                em.emit(fcmge | (d << 16) | (s << 5) | 16);
                                em.emit(0x2E20_5A10); // NOT V16.8B, V16.8B
                            }
                            _ => {
                                // ORD: (d == d && s == s)
                                em.emit(fcmeq | (d << 16) | (d << 5) | 16);
                                em.emit(fcmeq | (s << 16) | (s << 5) | 17);
                                em.emit(0x0E31_1E10); // AND V16.8B, V16.8B, V17.8B
                            }
                        }
                        // Write only low scalar lane (zero NZCV clobber, preserves upper lanes!).
                        em.emit(ins0 | d);
                    }
                    IrInst::XmmPshufw {
                        dst,
                        src,
                        imm8,
                        high,
                    } => {
                        let d = dst as u32;
                        let vscr = em.next_vscr();
                        let s = em.load_xmm_src(vscr, src, SimdElem::Bits128);
                        em.emit(neon_orr_16b(20, s, s));
                        let base = if high { 4u32 } else { 0u32 };
                        for k in 0..4u32 {
                            let sel = ((imm8 >> (k * 2)) & 3) as u32;
                            em.emit(neon_ins_h(20, base + k, s, base + sel));
                        }
                        em.emit(neon_orr_16b(d, 20, 20));
                    }
                    IrInst::CvtIntToFp {
                        dst_xmm,
                        src_gpr,
                        int_width,
                        fp_elem,
                    } => {
                        em.emit(scvtf(
                            int_width.is_64(),
                            matches!(fp_elem, SimdElem::F64),
                            dst_xmm as u32,
                            src_gpr as u32,
                        ));
                    }
                    IrInst::CvtFpToInt {
                        dst_gpr,
                        src_xmm,
                        int_width,
                        fp_elem,
                    } => {
                        em.emit(fcvtzs(
                            int_width.is_64(),
                            matches!(fp_elem, SimdElem::F64),
                            dst_gpr as u32,
                            src_xmm as u32,
                        ));
                    }
                    IrInst::CvtIntMemToFp {
                        dst_xmm,
                        src_mem,
                        int_width,
                        fp_elem,
                    } => {
                        let s = em.load_operand(SCR0, Operand::Mem(src_mem), int_width, MemOrder::Tso, caps);
                        let is_f64 = matches!(fp_elem, SimdElem::F64);
                        em.emit(scvtf(int_width.is_64(), is_f64, 16, s));
                        let ins0 = if is_f64 { 0x6E08_0600u32 } else { 0x6E04_0600u32 };
                        em.emit(ins0 | (dst_xmm as u32));
                    }
                    IrInst::CvtFpMemToInt {
                        dst_gpr,
                        src_mem,
                        int_width,
                        fp_elem,
                    } => {
                        let s = em.load_xmm_src(16, XmmSrc::Mem(src_mem), fp_elem);
                        em.emit(fcvtzs(
                            int_width.is_64(),
                            matches!(fp_elem, SimdElem::F64),
                            dst_gpr as u32,
                            s,
                        ));
                    }
                    IrInst::CvtFpToFp {
                        dst_xmm,
                        src_xmm,
                        from,
                        to,
                    } => {
                        if from == SimdElem::F64 && to == SimdElem::F32 {
                            em.emit(fcvt_d_to_s(dst_xmm as u32, src_xmm as u32));
                        } else if from == SimdElem::F32 && to == SimdElem::F64 {
                            em.emit(fcvt_s_to_d(dst_xmm as u32, src_xmm as u32));
                        }
                    }
                    IrInst::GprToXmm {
                        dst_xmm,
                        src_gpr,
                        width,
                    } => {
                        em.emit(fmov_gpr_to_fp(width.is_64(), dst_xmm as u32, src_gpr as u32));
                    }
                    IrInst::XmmToGpr {
                        dst_gpr,
                        src_xmm,
                        width,
                    } => {
                        em.emit(fmov_fp_to_gpr(width.is_64(), dst_gpr as u32, src_xmm as u32));
                    }
                    IrInst::BitScan {
                        dst,
                        src,
                        width,
                        reverse,
                        count_zeros,
                    } => {
                        let is64 = width.is_64();
                        let d = dst as u32;
                        let s = em.load_operand(SCR0, src, width, MemOrder::Tso, caps);
                        if !reverse {
                            em.emit(rbit(is64, SCR1, s));
                            em.emit(clz(is64, d, SCR1));
                        } else if count_zeros {
                            em.emit(clz(is64, d, s));
                        } else {
                            // BSR; NOT -> CLZ; SUB #64/#32 when flags after BSR are dead.
                            let mut next_bi = cur_bi + 1;
                            while next_bi < bb.insts.len()
                                && matches!(bb.insts[next_bi], IrInst::GuestPc(_))
                            {
                                next_bi += 1;
                            }
                            if next_bi < bb.insts.len()
                                && flag_use_after(bb, cur_bi, flags_live_out[idx]) == FlagUse::Dead
                            {
                                if let IrInst::Not { dst: d2, width: w2 } = bb.insts[next_bi] {
                                    if d2 == dst
                                        && matches!(w2, Width::B32 | Width::B64)
                                        && w2.bytes() <= width.bytes()
                                    {
                                        em.emit(clz(is64, d, s));
                                        let sub_c = if is64 { 64u32 } else { 32u32 };
                                        em.emit(sub_imm12(w2.is_64(), false, d, d, sub_c));
                                        for k in (cur_bi + 1)..next_bi {
                                            if let IrInst::GuestPc(va) = bb.insts[k] {
                                                em.side_table.push(SideTableEntry {
                                                    host_offset: (em.words.len() * 4) as u32,
                                                    guest_pc: va,
                                                });
                                            }
                                        }
                                        bi = next_bi + 1;
                                        continue;
                                    }
                                }
                            }
                            // BSR: (bits - 1) - clz(src)
                            em.emit(clz(is64, SCR1, s));
                            em.emit_mov_imm32(SCR2, if is64 { 63 } else { 31 });
                            em.emit(sub_reg(is64, false, d, SCR2, SCR1));
                        }
                    }
                    IrInst::Rotate {
                        dst,
                        count,
                        width,
                        left,
                    } => {
                        let d = dst as u32;
                        let bits = width.bytes() * 8;
                        match width {
                            Width::B32 | Width::B64 => {
                                let is64 = width.is_64();
                                if let Operand::Imm(k) = count {
                                    let m = (k as u32) & (bits - 1);
                                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                                    if rot != 0 {
                                        em.emit(extr(is64, d, d, d, rot));
                                    }
                                    continue;
                                }
                                let cnt = em.load_operand(SCR0, count, width, MemOrder::Tso, caps);
                                if left {
                                    em.emit(sub_reg(is64, false, SCR1, XZR, cnt));
                                    em.emit(rorv_reg(is64, d, d, SCR1));
                                } else {
                                    em.emit(rorv_reg(is64, d, d, cnt));
                                }
                            }
                            Width::B8 | Width::B16 => {
                                // Zero-extend low byte/halfword, duplicate, rotate, and insert back preserving upper bits!
                                let mask_imms = if width == Width::B8 { 2u32 } else { 3u32 };
                                em.emit(ubfm(false, SCR2, d, 0, bits - 1));
                                if let Operand::Imm(k) = count {
                                    let m = (k as u32) & (bits - 1);
                                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                                    if rot != 0 {
                                        em.emit(0x2A00_0000 | (SCR2 << 16) | (bits << 10) | (SCR2 << 5) | SCR1);
                                        em.emit(ubfm(false, SCR2, SCR1, rot, rot + bits - 1));
                                        em.emit(bfi(true, d, SCR2, bits));
                                    }
                                } else {
                                    let cnt = em.load_operand(SCR0, count, width, MemOrder::Tso, caps);
                                    if left {
                                        em.emit(sub_reg(false, false, SCR0, XZR, cnt));
                                    } else if cnt != SCR0 {
                                        em.emit(mov_reg(false, SCR0, cnt));
                                    }
                                    em.emit(0x1200_0000 | (mask_imms << 10) | (SCR0 << 5) | SCR0);
                                    em.emit(0x2A00_0000 | (SCR2 << 16) | (bits << 10) | (SCR2 << 5) | SCR1);
                                    em.emit(0x1AC0_2400 | (SCR0 << 16) | (SCR1 << 5) | SCR2);
                                    em.emit(bfi(true, d, SCR2, bits));
                                }
                            }
                        }
                    }
                    IrInst::Rotate3 {
                        dst,
                        src,
                        count,
                        width,
                        left,
                    } => {
                        let is64 = width.is_64();
                        let d = dst as u32;
                        let s = src as u32;
                        let bits = if is64 { 64u32 } else { 32u32 };
                        let m = (count as u32) & (bits - 1);
                        let rot = if left { (bits - m) & (bits - 1) } else { m };
                        if rot == 0 {
                            em.emit(mov_reg(is64, d, s));
                        } else {
                            em.emit(extr(is64, d, s, s, rot));
                        }
                    }
                    IrInst::RepMovs { elem_size } => {
                        let rcx = REG_RCX as u32;
                        let rsi = REG_RSI as u32;
                        let rdi = REG_RDI as u32;
                        let step = elem_size.bytes();
                        let chunk_elems = 32 / step;

                        // Overlap guard: if 0 <= (rdi - rsi) < 32, fall back to scalar copy.
                        em.emit(sub_reg(true, false, SCR0, rdi, rsi));
                        em.emit(sub_imm12(true, true, XZR, SCR0, 32));
                        let wi_ovl = em.words.len();
                        em.emit(0x5400_0000); // b.lo scalar_loop

                        // Count guard: need at least 32 bytes for NEON fast loop.
                        em.emit(sub_imm12(true, true, XZR, rcx, chunk_elems));
                        let wi_small = em.words.len();
                        em.emit(0x5400_0000); // b.lo scalar_loop

                        // 32B/iter NEON copy using scratch V16, V17 (never touches guest V0..V15).
                        let neon_off = em.words.len();
                        em.emit(ldp_q_off(16, 17, rsi, 0));
                        em.emit(stp_q_off(16, 17, rdi, 0));
                        em.emit(add_imm12(true, false, rsi, rsi, 32));
                        em.emit(add_imm12(true, false, rdi, rdi, 32));
                        em.emit(sub_imm12(true, false, rcx, rcx, chunk_elems));
                        em.emit(sub_imm12(true, true, XZR, rcx, chunk_elems));
                        let wi_neon_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(2 /* HS */),
                            neon_off as isize - wi_neon_back as isize,
                        ));

                        let scalar_off = em.words.len();
                        let wi_cbz = em.words.len();
                        em.emit(0xB400_0000); // cbz rcx, done
                        let tail_off = em.words.len();
                        em.emit(ldr_post_idx(elem_size, SCR0, rsi, step as i16));
                        em.emit(str_post_idx(elem_size, SCR0, rdi, step as i16));
                        em.emit(sub_imm12(true, true, rcx, rcx, 1));
                        let wi_tail_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            tail_off as isize - wi_tail_back as isize,
                        ));
                        let done_off = em.words.len();

                        em.words[wi_ovl] = encode_branch(
                            FixupKind::BCond(3 /* LO */),
                            scalar_off as isize - wi_ovl as isize,
                        );
                        em.words[wi_small] = encode_branch(
                            FixupKind::BCond(3 /* LO */),
                            scalar_off as isize - wi_small as isize,
                        );
                        em.words[wi_cbz] = encode_branch(
                            FixupKind::Cbz(rcx),
                            done_off as isize - wi_cbz as isize,
                        );
                    }
                    IrInst::RepStos { elem_size } => {
                        let rax = REG_RAX as u32;
                        let rcx = REG_RCX as u32;
                        let rdi = REG_RDI as u32;
                        let step = elem_size.bytes();
                        let chunk_elems = 32 / step;

                        // Count guard: need at least 32 bytes for NEON fast fill.
                        em.emit(sub_imm12(true, true, XZR, rcx, chunk_elems));
                        let wi_small = em.words.len();
                        em.emit(0x5400_0000); // b.lo scalar_loop

                        // Broadcast low element of RAX across V16 (never touches guest V0..V15).
                        em.emit(dup_general(elem_size, 16, rax));
                        let neon_off = em.words.len();
                        em.emit(stp_q_off(16, 16, rdi, 0));
                        em.emit(add_imm12(true, false, rdi, rdi, 32));
                        em.emit(sub_imm12(true, false, rcx, rcx, chunk_elems));
                        em.emit(sub_imm12(true, true, XZR, rcx, chunk_elems));
                        let wi_neon_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(2 /* HS */),
                            neon_off as isize - wi_neon_back as isize,
                        ));

                        let scalar_off = em.words.len();
                        let wi_cbz = em.words.len();
                        em.emit(0xB400_0000); // cbz rcx, done
                        let tail_off = em.words.len();
                        em.emit(str_post_idx(elem_size, rax, rdi, step as i16));
                        em.emit(sub_imm12(true, true, rcx, rcx, 1));
                        let wi_tail_back = em.words.len();
                        em.emit(encode_branch(
                            FixupKind::BCond(1 /* NE */),
                            tail_off as isize - wi_tail_back as isize,
                        ));
                        let done_off = em.words.len();

                        em.words[wi_small] = encode_branch(
                            FixupKind::BCond(3 /* LO */),
                            scalar_off as isize - wi_small as isize,
                        );
                        em.words[wi_cbz] = encode_branch(
                            FixupKind::Cbz(rcx),
                            done_off as isize - wi_cbz as isize,
                        );
                    }
                    IrInst::AtomicCmpXchg {
                        addr,
                        src_reg,
                        width,
                    } => {
                        let is64 = width.is_64();
                        let rax = REG_RAX as u32;
                        em.emit_addr(SCR0, addr);
                        em.emit(mov_reg(is64, SCR1, rax));
                        em.emit(casal(width, SCR1, src_reg as u32, SCR0));
                        em.emit(sub_reg(is64, true, XZR, SCR1, rax)); // ZF=1 if equal
                        em.emit(mov_reg(is64, rax, SCR1));
                    }
                    IrInst::AtomicXadd {
                        addr,
                        src_reg,
                        width,
                    } => {
                        let is64 = width.is_64();
                        em.emit_addr(SCR0, addr);
                        em.emit(ldaddal(width, src_reg as u32, SCR1, SCR0));
                        em.emit(add_reg(is64, true, XZR, SCR1, src_reg as u32));
                        em.emit(mov_reg(is64, src_reg as u32, SCR1));
                    }
                    IrInst::Fence => {
                        em.emit(0xD503_3BBF); // DMB ISH
                    }
                }
            }

            if opts.enable_sched
                && em.relocs.len() == relocs_before_bb
                && !bb.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::VecSumU64Loop { .. }
                            | IrInst::StridedStoreLoop { .. }
                            | IrInst::XmmFillLoop { .. }
                            | IrInst::RepMovs { .. }
                            | IrInst::RepStos { .. }
                    )
                })
            {
                let start_w = bb_loop_body[idx];
                em.arm64_insts_reordered += crate::backend::arm64_sched::schedule_span(
                    &mut em.words[start_w..],
                    start_w,
                    &mut em.side_table,
                );
            }

            // Emit multi-block natural-loop LICM constants in preheader (MOVZ/MOVN/MOVK preserve NZCV).
            if !preheader_hoists[idx].is_empty() {
                for &(val, r) in &preheader_hoists[idx] {
                    if val <= u32::MAX as u64
                        && !em.reloc_range.is_some_and(|(lo, hi)| val >= lo && val < hi)
                    {
                        em.emit_mov_imm32(r, val as u32);
                    } else {
                        em.emit_mov_imm64(r, val);
                    }
                    em.licm_consts_hoisted += 1;
                }
            }

            match bb.term {
                Terminator::Branch { target } => {
                    if target != idx + 1 {
                        let wi = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wi,
                            src_bb: idx,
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
                    if let Some((rt, bit)) = pending_tbz {
                        let is_nz = matches!(cc, CondCode::B | CondCode::S);
                        if target == idx + 1 && fallthrough != idx + 1 {
                            let wi = em.words.len();
                            em.emit(0x3600_0000);
                            fixups.push(Fixup {
                                word_idx: wi,
                                src_bb: idx,
                                target_bb: fallthrough,
                                kind: FixupKind::TbzCond {
                                    rt,
                                    bit,
                                    is_nz: !is_nz,
                                },
                            });
                        } else {
                            let wi = em.words.len();
                            em.emit(0x3600_0000);
                            fixups.push(Fixup {
                                word_idx: wi,
                                src_bb: idx,
                                target_bb: target,
                                kind: FixupKind::TbzCond { rt, bit, is_nz },
                            });
                            if fallthrough != idx + 1 {
                                let wf = em.words.len();
                                em.emit(0x1400_0000);
                                fixups.push(Fixup {
                                    word_idx: wf,
                                    src_bb: idx,
                                    target_bb: fallthrough,
                                    kind: FixupKind::B,
                                });
                            }
                        }
                    } else {
                        let eff_cf_inverted = cf_inverted || region.arch == GuestArch::Arm64;
                        if !eff_cf_inverted && matches!(cc, CondCode::A | CondCode::Be) {
                            let (n, immr, imms) = encode_arm64_bitmask_imm(true, 1u64 << 29).unwrap();
                            em.emit(0xD53B_4200 | SCR2); // MRS SCR2, NZCV
                            em.emit(logical_imm(true, 2, SCR2, SCR2, n, immr, imms)); // EOR SCR2, SCR2, #(1<<29)
                            em.emit(0xD51B_4200 | SCR2); // MSR NZCV, SCR2
                            cf_inverted = true;
                        }
                        let arm_cc = cc_to_arm64_cf(cc, cf_inverted || region.arch == GuestArch::Arm64);
                        if target == idx + 1 && fallthrough != idx + 1 {
                            // Invert condition to avoid an extra unconditional branch.
                            let wi = em.words.len();
                            em.emit(0x5400_0000);
                            fixups.push(Fixup {
                                word_idx: wi,
                                src_bb: idx,
                                target_bb: fallthrough,
                                kind: FixupKind::BCond(arm_cc ^ 1),
                            });
                        } else {
                            let wi = em.words.len();
                            em.emit(0x5400_0000);
                            fixups.push(Fixup {
                                word_idx: wi,
                                src_bb: idx,
                                target_bb: target,
                                kind: FixupKind::BCond(arm_cc),
                            });
                            if fallthrough != idx + 1 {
                                let wf = em.words.len();
                                em.emit(0x1400_0000);
                                fixups.push(Fixup {
                                    word_idx: wf,
                                    src_bb: idx,
                                    target_bb: fallthrough,
                                    kind: FixupKind::B,
                                });
                            }
                        }
                    }
                }
                Terminator::CbzBranch {
                    reg,
                    is_nz,
                    is64,
                    target,
                    fallthrough,
                } => {
                    if target == idx + 1 && fallthrough != idx + 1 {
                        // Invert CBZ/CBNZ to avoid an extra unconditional branch.
                        let wi = em.words.len();
                        em.emit(0x3400_0000);
                        fixups.push(Fixup {
                            word_idx: wi,
                            src_bb: idx,
                            target_bb: fallthrough,
                            kind: FixupKind::CbzCond {
                                rn: reg as u32,
                                is_nz: !is_nz,
                                is64,
                            },
                        });
                    } else {
                        let wi = em.words.len();
                        em.emit(0x3400_0000);
                        fixups.push(Fixup {
                            word_idx: wi,
                            src_bb: idx,
                            target_bb: target,
                            kind: FixupKind::CbzCond {
                                rn: reg as u32,
                                is_nz,
                                is64,
                            },
                        });
                        if fallthrough != idx + 1 {
                            let wf = em.words.len();
                            em.emit(0x1400_0000);
                            fixups.push(Fixup {
                                word_idx: wf,
                                src_bb: idx,
                                target_bb: fallthrough,
                                kind: FixupKind::B,
                            });
                        }
                    }
                }
                Terminator::DirectBranchExt { target_va } => {
                    if has_direct_calls {
                        em.emit(ldp_post(22, 30, SP, 16));
                    }
                    // Patchable NOP slot: JitArena replaces this with `B target_body` in-place!
                    let patch_off = (em.words.len() * 4) as u32;
                    em.emit(0xD503_201F); // NOP
                    em.patch_sites.push(DirectPatchSite {
                        host_offset: patch_off,
                        target_va,
                        is_call: false,
                    });
                    em.emit_mov_imm64(SCR0, target_va);
                    let wi = em.words.len();
                    em.emit(0x1400_0000);
                    ibc_fixups.push(LabelFixup {
                        word_idx: wi,
                        kind: FixupKind::B,
                    });
                }
                Terminator::DirectCallExt {
                    target_va,
                    ret_va,
                    fallthrough,
                } => {
                    // Hot path: arm x22 only when not already hoisted at region entry.
                    // Zero guest-stack push here: callee `call_body_ptr` pushes on demand (or skips if pure leaf!).
                    if hoisted_ret_va != Some(ret_va) {
                        em.emit_mov_imm64(22, ret_va);
                    }
                    // Patchable call slot: initially `B slow_stub`; JitArena overwrites with `BL callee_call_body`.
                    let patch_off = (em.words.len() * 4) as u32;
                    let wi_patch = em.words.len();
                    em.emit(0x1400_0000);
                    em.patch_sites.push(DirectPatchSite {
                        host_offset: patch_off,
                        target_va,
                        is_call: true,
                    });
                    if fallthrough != idx + 1 {
                        let wf = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wf,
                            src_bb: idx,
                            target_bb: fallthrough,
                            kind: FixupKind::B,
                        });
                    }
                    call_slow_stubs.push(CallSlowStub {
                        target_va,
                        wi_patch,
                    });
                }
                Terminator::IndirectBranch { reg } => {
                    if has_direct_calls {
                        em.emit(ldp_post(22, 30, SP, 16));
                    }
                    em.emit(mov_reg(true, SCR0, reg as u32));
                    if opts.enable_pic {
                        em.pic_sites.push(PicSite {
                            host_offset: (em.words.len() * 4) as u32,
                        });
                        // 2-slot direct-branch PIC (each slot is 6 words = 24B, patched in-place).
                        for slot_num in 0..2u32 {
                            let s_wi = em.words.len();
                            em.emit(0x1400_0000); // B cold_pic_stub
                            for _ in 0..5 {
                                em.emit(0xD503_201F); // NOP
                            }
                            pic_cold_stubs.push(PicColdStub {
                                slot_word_idx: s_wi,
                                slot_num,
                                is_call: false,
                                promote_slot0_word_idx: None,
                            });
                        }
                    }
                    // Per-site inline IBC probe so each indirect branch gets its own BTB entry for `BR X17`.
                    em.emit(ldr_uimm(Width::B64, SCR1, STATE_PTR, OFF_IBC_PTR));
                    let wi_null = em.words.len();
                    em.emit(0xB400_0000); // cbz X17, ibc_miss
                    ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_null,
                        kind: FixupKind::Cbz(SCR1),
                    });
                    em.emit(ubfx64(SCR2, SCR0, 2, 14));
                    em.emit(add_reg_lsl(true, SCR1, SCR1, SCR2, 4));
                    em.emit(ldp_off(SCR2, SCR1, SCR1, 0));
                    em.emit(sub_reg(true, true, XZR, SCR2, SCR0));
                    let wi_miss = em.words.len();
                    em.emit(0x5400_0000); // b.ne ibc_miss
                    ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_miss,
                        kind: FixupKind::BCond(1 /* NE */),
                    });
                    if opts.count_ibc_hits {
                        em.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                        em.emit(add_imm12(true, false, SCR2, SCR2, 1));
                        em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                    }
                    em.emit(br_reg(SCR1));
                }
                Terminator::SwitchTable {
                    idx_reg,
                    idx_is_32,
                    base_reg,
                    tmp_reg,
                    ref targets,
                } => {
                    let base_r = base_reg as u32;
                    let tmp_r = tmp_reg as u32;
                    let idx_r = if tmp_reg == idx_reg {
                        em.emit(mov_reg(!idx_is_32, SCR2, idx_reg as u32));
                        SCR2
                    } else {
                        idx_reg as u32
                    };
                    let ldrsw_op = if idx_is_32 { 0xB8A0_5800u32 } else { 0xB8A0_7800u32 };
                    let adr_wi = em.words.len();
                    em.emit(0x1000_0000 | SCR0); // ADR X16, .Ljt (patched after epilogue)
                    em.emit(ldrsw_op | (idx_r << 16) | (SCR0 << 5) | SCR1); // LDRSW X17, [X16, idx, uxtw/lsl #2]
                    // Preserve exact architectural guest tmp_reg = *(i32*)(base + idx*4) + base.
                    if tmp_reg == base_reg {
                        em.emit(ldrsw_op | (idx_r << 16) | (base_r << 5) | SCR3);
                        em.emit(add_reg(true, false, tmp_r, SCR3, base_r));
                    } else {
                        em.emit(ldrsw_op | (idx_r << 16) | (base_r << 5) | tmp_r);
                        em.emit(add_reg(true, false, tmp_r, tmp_r, base_r));
                    }
                    em.emit(add_reg(true, false, SCR0, SCR0, SCR1));
                    em.emit(br_reg(SCR0));
                    switch_tables.push(SwitchTableEmit {
                        adr_word_idx: adr_wi,
                        targets: targets.clone(),
                    });
                }
                Terminator::IndirectCallExt {
                    reg,
                    ret_va,
                    fallthrough,
                } => {
                    em.emit(mov_reg(true, SCR0, reg as u32));
                    if hoisted_ret_va != Some(ret_va) {
                        em.emit_mov_imm64(22, ret_va);
                    }
                    if opts.enable_pic {
                        let slot0_wi = em.words.len();
                        em.pic_sites.push(PicSite {
                            host_offset: (slot0_wi * 4) as u32,
                        });
                        // 2-slot call-PIC (7 words = 28B each) + 1-word promote trigger -> O(1) call_ibc.
                        for slot_num in 0..2u32 {
                            let s_wi = em.words.len();
                            em.emit(0x1400_0000); // B cold_pic_stub
                            for _ in 0..5 {
                                em.emit(0xD503_201F); // NOP
                            }
                            let wf = em.words.len();
                            em.emit(0x1400_0000); // B fallthrough
                            fixups.push(Fixup {
                                word_idx: wf,
                                src_bb: idx,
                                target_bb: fallthrough,
                                kind: FixupKind::B,
                            });
                            pic_cold_stubs.push(PicColdStub {
                                slot_word_idx: s_wi,
                                slot_num,
                                is_call: true,
                                promote_slot0_word_idx: None,
                            });
                        }
                        let promote_wi = em.words.len();
                        em.emit(0x1400_0000); // B promote_cold_stub
                        pic_cold_stubs.push(PicColdStub {
                            slot_word_idx: promote_wi,
                            slot_num: 2,
                            is_call: true,
                            promote_slot0_word_idx: Some(slot0_wi),
                        });
                        debug_assert_eq!(em.words.len(), slot0_wi + 15);
                    }
                    // Per-site inline 16K Call-IBC probe (`leaf_bl_offset` / `call_body_ptr`) ending in `BLR X17`.
                    let wi_null = em.words.len();
                    em.emit(0xB400_0000);
                    call_ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_null,
                        kind: FixupKind::Cbz(CALL_IBC_REG),
                    });
                    em.emit(ubfx64(SCR2, SCR0, 2, 14));
                    em.emit(add_reg_lsl(true, SCR1, CALL_IBC_REG, SCR2, 4));
                    em.emit(ldp_off(SCR2, SCR1, SCR1, 0));
                    em.emit(sub_reg(true, true, XZR, SCR2, SCR0));
                    let wi_miss = em.words.len();
                    em.emit(0x5400_0000);
                    call_ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_miss,
                        kind: FixupKind::BCond(1 /* NE */),
                    });
                    if opts.count_ibc_hits {
                        em.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                        em.emit(add_imm12(true, false, SCR2, SCR2, 1));
                        em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                    }
                    em.emit(0xD63F_0000 | (SCR1 << 5)); // BLR X17
                    if fallthrough != idx + 1 {
                        let wf = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wf,
                            src_bb: idx,
                            target_bb: fallthrough,
                            kind: FixupKind::B,
                        });
                    }
                }
                Terminator::IndirectMemCallExt {
                    addr,
                    ret_va,
                    fallthrough,
                } => {
                    em.emit_addr(SCR0, addr);
                    em.emit(ldr_uimm0(ptr_w, SCR0, SCR0));
                    if hoisted_ret_va != Some(ret_va) {
                        em.emit_mov_imm64(22, ret_va);
                    }
                    if opts.enable_pic {
                        let slot0_wi = em.words.len();
                        em.pic_sites.push(PicSite {
                            host_offset: (slot0_wi * 4) as u32,
                        });
                        // 2-slot call-PIC (7 words = 28B each) + 1-word promote trigger -> O(1) call_ibc.
                        for slot_num in 0..2u32 {
                            let s_wi = em.words.len();
                            em.emit(0x1400_0000);
                            for _ in 0..5 {
                                em.emit(0xD503_201F);
                            }
                            let wf = em.words.len();
                            em.emit(0x1400_0000);
                            fixups.push(Fixup {
                                word_idx: wf,
                                src_bb: idx,
                                target_bb: fallthrough,
                                kind: FixupKind::B,
                            });
                            pic_cold_stubs.push(PicColdStub {
                                slot_word_idx: s_wi,
                                slot_num,
                                is_call: true,
                                promote_slot0_word_idx: None,
                            });
                        }
                        let promote_wi = em.words.len();
                        em.emit(0x1400_0000); // B promote_cold_stub
                        pic_cold_stubs.push(PicColdStub {
                            slot_word_idx: promote_wi,
                            slot_num: 2,
                            is_call: true,
                            promote_slot0_word_idx: Some(slot0_wi),
                        });
                        debug_assert_eq!(em.words.len(), slot0_wi + 15);
                    }
                    let wi_null = em.words.len();
                    em.emit(0xB400_0000);
                    call_ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_null,
                        kind: FixupKind::Cbz(CALL_IBC_REG),
                    });
                    em.emit(ubfx64(SCR2, SCR0, 2, 14));
                    em.emit(add_reg_lsl(true, SCR1, CALL_IBC_REG, SCR2, 4));
                    em.emit(ldp_off(SCR2, SCR1, SCR1, 0));
                    em.emit(sub_reg(true, true, XZR, SCR2, SCR0));
                    let wi_miss = em.words.len();
                    em.emit(0x5400_0000);
                    call_ibc_miss_fixups.push(LabelFixup {
                        word_idx: wi_miss,
                        kind: FixupKind::BCond(1 /* NE */),
                    });
                    if opts.count_ibc_hits {
                        em.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                        em.emit(add_imm12(true, false, SCR2, SCR2, 1));
                        em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                    }
                    em.emit(0xD63F_0000 | (SCR1 << 5)); // BLR X17
                    if fallthrough != idx + 1 {
                        let wf = em.words.len();
                        em.emit(0x1400_0000);
                        fixups.push(Fixup {
                            word_idx: wf,
                            src_bb: idx,
                            target_bb: fallthrough,
                            kind: FixupKind::B,
                        });
                    }
                }
                Terminator::IndirectMemBranch { addr } => {
                    if has_direct_calls {
                        em.emit(ldp_post(22, 30, SP, 16));
                    }
                    em.emit_addr(SCR0, addr);
                    em.emit(ldr_uimm0(ptr_w, SCR0, SCR0));
                    if opts.enable_pic {
                        em.pic_sites.push(PicSite {
                            host_offset: (em.words.len() * 4) as u32,
                        });
                        // 2-slot direct-branch PIC (each slot is 6 words = 24B, patched in-place).
                        for slot_num in 0..2u32 {
                            let s_wi = em.words.len();
                            em.emit(0x1400_0000); // B cold_pic_stub
                            for _ in 0..5 {
                                em.emit(0xD503_201F); // NOP
                            }
                            pic_cold_stubs.push(PicColdStub {
                                slot_word_idx: s_wi,
                                slot_num,
                                is_call: false,
                                promote_slot0_word_idx: None,
                            });
                        }
                        // Per-site inline IBC probe for megamorphic indirect mem-branches.
                        em.emit(ldr_uimm(Width::B64, SCR1, STATE_PTR, OFF_IBC_PTR));
                        let wi_null = em.words.len();
                        em.emit(0xB400_0000); // cbz X17, ibc_miss
                        ibc_miss_fixups.push(LabelFixup {
                            word_idx: wi_null,
                            kind: FixupKind::Cbz(SCR1),
                        });
                        em.emit(ubfx64(SCR2, SCR0, 2, 14));
                        em.emit(add_reg_lsl(true, SCR1, SCR1, SCR2, 4));
                        em.emit(ldp_off(SCR2, SCR1, SCR1, 0));
                        em.emit(sub_reg(true, true, XZR, SCR2, SCR0));
                        let wi_miss = em.words.len();
                        em.emit(0x5400_0000); // b.ne ibc_miss
                        ibc_miss_fixups.push(LabelFixup {
                            word_idx: wi_miss,
                            kind: FixupKind::BCond(1 /* NE */),
                        });
                        if opts.count_ibc_hits {
                            em.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                            em.emit(add_imm12(true, false, SCR2, SCR2, 1));
                            em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
                        }
                        em.emit(br_reg(SCR1));
                    } else {
                        let wi = em.words.len();
                        em.emit(0x1400_0000);
                        ibc_fixups.push(LabelFixup {
                            word_idx: wi,
                            kind: FixupKind::B,
                        });
                    }
                }
                Terminator::Return => {
                    if !has_direct_calls {
                        leaf_ret_sites.push(em.words.len());
                    }
                    if has_direct_calls {
                        em.emit(ldp_post(22, 30, SP, 16));
                    }
                    // Leaf-return compatibility when RSP == 0 (Phase 1 unit tests).
                    let wi_cbz = em.words.len();
                    em.emit(0xB400_0000);
                    ret_compat_fixups.push(LabelFixup {
                        word_idx: wi_cbz,
                        kind: FixupKind::Cbz(REG_RSP as u32),
                    });
                    // 1-instruction pop of guest return address.
                    em.emit(ldr_post_idx(ptr_w, SCR0, REG_RSP as u32, ptr_w.bytes() as i16));
                    // Hardware BL/RET shadow RAS fast path when guest ret_va == X22.
                    em.emit(sub_reg(true, true, XZR, SCR0, 22));
                    let wi_miss = em.words.len();
                    em.emit(0x5400_0000); // b.ne ras_miss
                    ras_miss_fixups.push(LabelFixup {
                        word_idx: wi_miss,
                        kind: FixupKind::BCond(1 /* NE */),
                    });
                    em.emit(0xD65F_03C0); // RET (ARM64 hardware Return Address Stack!)
                }
                Terminator::Arm64Return { reg } => {
                    if has_direct_calls {
                        em.emit(ldp_post(22, 30, SP, 16));
                    }
                    em.emit(mov_reg(true, SCR0, reg as u32));
                    em.emit_mov_imm32(SCR1, EXIT_RETURN);
                    em.emit_mov_imm32(SCR2, 0);
                    let wi = em.words.len();
                    em.emit(0x1400_0000);
                    epi_fixups.push(LabelFixup {
                        word_idx: wi,
                        kind: FixupKind::B,
                    });
                }
                Terminator::Exit { next_rip, reason } => {
                    if reason != EXIT_SYSCALL && reason != EXIT_INT {
                        em.emit_mov_imm64(SCR0, next_rip);
                        em.emit_mov_imm32(SCR1, reason);
                        em.emit_mov_imm32(SCR2, 0);
                    }
                    let wi = em.words.len();
                    em.emit(0x1400_0000);
                    epi_fixups.push(LabelFixup {
                        word_idx: wi,
                        kind: FixupKind::B,
                    });
                }
            }
        }

        let body_end_w = em.words.len();

        // --- Unpatched DirectCallExt Slow Stubs ---
        for stub in call_slow_stubs {
            let slow_stub_off = em.words.len();
            em.emit(str_pre_idx(
                ptr_w,
                22,
                REG_RSP as u32,
                -(ptr_w.bytes() as i16),
            ));
            em.emit(ldp_post(22, 30, SP, 16));
            em.emit_mov_imm64(SCR0, stub.target_va);
            let wi_to_ibc = em.words.len();
            em.emit(0x1400_0000);
            ibc_fixups.push(LabelFixup {
                word_idx: wi_to_ibc,
                kind: FixupKind::B,
            });
            em.words[stub.wi_patch] =
                encode_branch(FixupKind::B, slow_stub_off as isize - stub.wi_patch as isize);
        }

        // --- Unpatched PIC Cold Stubs & Call-PIC Polymorphic Promote Stubs ---
        for stub in pic_cold_stubs {
            let stub_off = em.words.len();
            em.words[stub.slot_word_idx] = encode_branch(
                FixupKind::B,
                stub_off as isize - stub.slot_word_idx as isize,
            );
            if stub.is_call {
                em.emit(str_pre_idx(
                    ptr_w,
                    22,
                    REG_RSP as u32,
                    -(ptr_w.bytes() as i16),
                ));
            }
            let target_adr_wi = stub.promote_slot0_word_idx.unwrap_or(stub.slot_word_idx);
            let adr_wi = em.words.len();
            let byte_off = (target_adr_wi as isize - adr_wi as isize) * 4;
            debug_assert!((-1_048_576..=1_048_575).contains(&byte_off));
            let imm = byte_off as u32;
            let immlo = imm & 3;
            let immhi = (imm >> 2) & 0x7FFFF;
            em.emit(0x1000_0000 | (immlo << 29) | (immhi << 5) | SCR2); // ADR X20, slot_start
            em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_PIC_SITE_PTR));
            em.emit_mov_imm32(SCR1, EXIT_PIC_MISS);
            let exit_imm = if stub.promote_slot0_word_idx.is_some() {
                0x300
            } else {
                stub.slot_num | ((stub.is_call as u32) << 8)
            };
            em.emit_mov_imm32(SCR2, exit_imm);
            let wi_epi = em.words.len();
            em.emit(0x1400_0000);
            epi_fixups.push(LabelFixup {
                word_idx: wi_epi,
                kind: FixupKind::B,
            });
        }

        // --- Shadow RAS Mismatch Recovery (unwind host frames -> IBC) ---
        let ras_miss_off = em.words.len();
        em.emit(add_imm12(true, false, SP, 29, 0)); // mov sp, x29
        em.emit(movz(true, 22, 0, 0)); // mov x22, #0

        // --- Inline Indirect Branch Cache (IBC) Lookup Stub ---
        let ibc_off = em.words.len();
        em.emit(ldr_uimm(Width::B64, SCR1, STATE_PTR, OFF_IBC_PTR));
        let wi_null_ibc = em.words.len();
        em.emit(0xB400_0000); // cbz X17, ibc_miss
        em.emit(ubfx64(SCR2, SCR0, 2, 14)); // slot = (rip >> 2) & 0x3FFF (16K IBC)
        em.emit(add_reg_lsl(true, SCR1, SCR1, SCR2, 4)); // entry = ibc + slot * 16
        em.emit(ldp_off(SCR2, SCR1, SCR1, 0)); // entry.guest_rip, entry.host_ptr
        em.emit(sub_reg(true, true, XZR, SCR2, SCR0)); // cmp entry.guest_rip, target
        let wi_miss_ibc = em.words.len();
        em.emit(0x5400_0000); // b.ne ibc_miss
        // IBC hit: optional counter + direct BR into target body_entry (zero writes when count_ibc_hits=false!).
        if opts.count_ibc_hits {
            em.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
            em.emit(add_imm12(true, false, SCR2, SCR2, 1));
            em.emit(str_uimm(Width::B64, SCR2, STATE_PTR, OFF_IBC_HITS));
        }
        em.emit(br_reg(SCR1));

        let call_ibc_miss_off = em.words.len();
        em.emit(str_pre_idx(
            ptr_w,
            22,
            REG_RSP as u32,
            -(ptr_w.bytes() as i16),
        ));
        let ibc_miss_off = em.words.len();
        em.emit_mov_imm32(SCR1, EXIT_BRANCH);
        em.emit_mov_imm32(SCR2, 0);
        let wi_miss_to_epi = em.words.len();
        em.emit(0x1400_0000);

        // --- Leaf-return compatibility stub ---
        let ret_compat_off = em.words.len();
        em.emit_mov_imm64(SCR0, 0);
        em.emit_mov_imm32(SCR1, EXIT_RETURN);
        em.emit_mov_imm32(SCR2, 0);

        // --- Shared Epilogue ---
        let epi_off = em.words.len();
        for pair in 0..8 {
            let r = (pair * 2) as u32;
            em.emit(stp_off(r, r + 1, STATE_PTR, (pair * 16) as i32));
        }
        for qp in 0..8u32 {
            em.emit(stp_q_off(qp * 2, qp * 2 + 1, STATE_PTR, (OFF_XMM + qp * 32) as i32));
        }
        em.emit(str_uimm(Width::B64, SCR0, STATE_PTR, OFF_RIP));
        em.emit(str_uimm(Width::B32, SCR1, STATE_PTR, OFF_EXIT_REASON));
        em.emit(str_uimm(Width::B32, SCR2, STATE_PTR, OFF_EXIT_IMM));
        em.emit(add_imm12(true, false, SP, 29, 0)); // unwind any unpopped shadow RAS frames
        for qp in 0..4u32 {
            em.emit(ldp_q_off(8 + qp * 2, 9 + qp * 2, SP, (96 + qp * 32) as i32));
        }
        em.emit(ldp_off(27, 28, SP, 80));
        em.emit(ldp_off(25, 26, SP, 64));
        em.emit(ldp_off(23, 24, SP, 48));
        em.emit(ldp_off(21, 22, SP, 32));
        em.emit(ldp_off(19, 20, SP, 16));
        em.emit(ldp_post(29, 30, SP, 224));
        em.emit(0xD65F_03C0); // RET

        // --- Emit Switch Jump Tables (4-byte relative offsets from table start) ---
        for st in &switch_tables {
            let tbl_word_off = em.words.len();
            let byte_off = (tbl_word_off as isize - st.adr_word_idx as isize) * 4;
            let imm = byte_off as u32;
            let immlo = imm & 3;
            let immhi = (imm >> 2) & 0x7FFFF;
            em.words[st.adr_word_idx] = 0x1000_0000 | (immlo << 29) | (immhi << 5) | SCR0;
            for &tbb in &st.targets {
                let rel_bytes = ((bb_offsets[tbb] as isize - tbl_word_off as isize) * 4) as i32;
                em.emit(rel_bytes as u32);
            }
        }

        // --- Fixup Pass ---
        for fx in fixups {
            let dst_word = if fx.src_bb == fx.target_bb {
                bb_loop_body[fx.target_bb]
            } else {
                bb_offsets[fx.target_bb]
            };
            let rel = dst_word as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in epi_fixups {
            let rel = epi_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in ibc_fixups {
            let rel = ibc_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in ibc_miss_fixups {
            let rel = ibc_miss_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in call_ibc_miss_fixups {
            let rel = call_ibc_miss_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in ras_miss_fixups {
            let rel = ras_miss_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        for fx in ret_compat_fixups {
            let rel = ret_compat_off as isize - fx.word_idx as isize;
            em.words[fx.word_idx] = encode_branch(fx.kind, rel);
        }
        em.words[wi_null_ibc] = encode_branch(FixupKind::Cbz(SCR1), ibc_miss_off as isize - wi_null_ibc as isize);
        em.words[wi_miss_ibc] = encode_branch(FixupKind::BCond(1 /* NE */), ibc_miss_off as isize - wi_miss_ibc as isize);
        em.words[wi_miss_to_epi] = encode_branch(FixupKind::B, epi_off as isize - wi_miss_to_epi as isize);

        // --- Multi-block / Memory Pure-RSP Leaf `BL` Fast Entry (zero guest-stack traffic!) ---
        // Emitted AFTER fixups so all internal PC-relative branches are already resolved.
        let mut leaf_bl_offset: Option<u32> = None;
        if is_pure_rsp_leaf(region)
            && em.relocs.is_empty()
            && !has_direct_calls
            && switch_tables.is_empty()
            && !leaf_ret_sites.is_empty()
        {
            while (em.words.len() * 4) % 16 != 0 {
                em.emit(0xD503_201F); // 16-byte align leaf fast entry
            }
            let copy_start = em.words.len();
            leaf_bl_offset = Some((copy_start * 4) as u32);
            for wi in body_start_w..body_end_w {
                em.emit(em.words[wi]);
            }
            for &ret_wi in &leaf_ret_sites {
                let dst_w = copy_start + (ret_wi - body_start_w);
                em.words[dst_w] = 0xD65F_03C0; // RET (zero RSP load/add, zero X22 compare!)
                for k in 1..5 {
                    if dst_w + k < em.words.len() {
                        em.words[dst_w + k] = 0xD503_201F; // NOP pad preserves internal offsets
                    }
                }
            }
        }

        let mut code = Vec::with_capacity(em.words.len() * 4);
        for w in em.words {
            code.extend_from_slice(&w.to_le_bytes());
        }

        Ok(CompiledCode {
            code,
            body_entry_offset: BODY_ENTRY_OFFSET,
            leaf_bl_offset,
            side_table: em.side_table,
            patch_sites: em.patch_sites,
            pic_sites: em.pic_sites,
            relocs: em.relocs,
            tso_plain_loads: em.tso_plain_loads,
            ordered_loads: em.ordered_loads,
            addr_modes_fused: em.addr_modes_fused,
            imm_shifts_emitted: em.imm_shifts_emitted,
            licm_consts_hoisted: em.licm_consts_hoisted,
            ea_cse_hits: em.ea_cse_hits,
            arm64_insts_reordered: em.arm64_insts_reordered,
            x64_regs_remapped: 0,
            vex_insts_emitted: 0,
        })
    }
}

enum FixupKind {
    B,
    BCond(u32),
    Cbz(u32),
    CbzCond { rn: u32, is_nz: bool, is64: bool },
    TbzCond { rt: u32, bit: u8, is_nz: bool },
}

fn encode_branch(kind: FixupKind, rel_words: isize) -> u32 {
    match kind {
        FixupKind::B => 0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF),
        FixupKind::BCond(cond) => 0x5400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | cond,
        FixupKind::Cbz(rn) => 0xB400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | rn,
        FixupKind::CbzCond { rn, is_nz, is64 } => {
            sf(is64) | 0x3400_0000 | ((is_nz as u32) << 24) | (((rel_words as u32) & 0x0007_FFFF) << 5) | rn
        }
        FixupKind::TbzCond { rt, bit, is_nz } => {
            debug_assert!((-8192..=8191).contains(&rel_words));
            let b5 = ((bit >> 5) & 1) as u32;
            let b40 = (bit & 0x1F) as u32;
            let op = if is_nz { 1u32 } else { 0u32 };
            (b5 << 31)
                | (0x36u32 << 24)
                | (op << 24)
                | (b40 << 19)
                | (((rel_words as u32) & 0x3FFF) << 5)
                | rt
        }
    }
}

struct Emitter {
    words: Vec<u32>,
    side_table: Vec<SideTableEntry>,
    patch_sites: Vec<DirectPatchSite>,
    pic_sites: Vec<PicSite>,
    reloc_range: Option<(u64, u64)>,
    relocs: Vec<AotReloc>,
    hoisted_consts: Vec<(u64, u32)>,
    hoisted_base_disps: Vec<(u8, i32, u32)>,
    hoisted_perm_tbls: Vec<([u8; 16], u32)>,
    perm_tbl_v21: Option<[u8; 16]>,
    ea_cache: Option<(u8, u8, u8)>,
    neg_base_cache: Option<(u8, i32)>,
    vscr_cursor: u32,
    tso_plain_loads: usize,
    ordered_loads: usize,
    addr_modes_fused: usize,
    imm_shifts_emitted: usize,
    licm_consts_hoisted: usize,
    ea_cse_hits: usize,
    arm64_insts_reordered: usize,
}

impl Emitter {
    fn next_vscr(&mut self) -> u32 {
        let r = 16 + (self.vscr_cursor & 3);
        self.vscr_cursor = self.vscr_cursor.wrapping_add(1);
        r
    }

    fn emit(&mut self, ins: u32) {
        self.words.push(ins);
    }

    fn emit_mov_imm32(&mut self, rd: u32, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = (val >> 16) as u16;
        if lo == 0 && hi != 0 {
            self.emit(movz(false, rd, hi, 1));
        } else if hi == 0xFFFF {
            self.emit(movn(false, rd, !lo, 0));
        } else if lo == 0xFFFF {
            self.emit(movn(false, rd, !hi, 1));
        } else {
            self.emit(movz(false, rd, lo, 0));
            if hi != 0 {
                self.emit(movk(false, rd, hi, 1));
            }
        }
    }

    fn emit_mov_imm64(&mut self, rd: u32, val: u64) {
        if let Some((lo, hi)) = self.reloc_range {
            if val >= lo && val < hi {
                let host_offset = (self.words.len() * 4) as u32;
                self.emit(movz(true, rd, (val & 0xFFFF) as u16, 0));
                self.emit(movk(true, rd, ((val >> 16) & 0xFFFF) as u16, 1));
                self.emit(movk(true, rd, ((val >> 32) & 0xFFFF) as u16, 2));
                self.emit(movk(true, rd, ((val >> 48) & 0xFFFF) as u16, 3));
                self.relocs.push(AotReloc {
                    host_offset,
                    addend: (val - lo) as i64,
                    kind: AotRelocKind::Arm64MovzMovk4,
                });
                return;
            }
        }
        let hws = [
            (val & 0xFFFF) as u16,
            ((val >> 16) & 0xFFFF) as u16,
            ((val >> 32) & 0xFFFF) as u16,
            ((val >> 48) & 0xFFFF) as u16,
        ];
        let zero_hws = hws.iter().filter(|&&c| c == 0).count();
        let ones_hws = hws.iter().filter(|&&c| c == 0xFFFF).count();
        if ones_hws > zero_hws {
            if let Some(first_hw) = hws.iter().position(|&c| c != 0xFFFF) {
                self.emit(movn(true, rd, !hws[first_hw], first_hw as u32));
                for (hw, &chunk) in hws.iter().enumerate() {
                    if hw != first_hw && chunk != 0xFFFF {
                        self.emit(movk(true, rd, chunk, hw as u32));
                    }
                }
            } else {
                self.emit(movn(true, rd, 0, 0));
            }
        } else if let Some(first_hw) = hws.iter().position(|&c| c != 0) {
            self.emit(movz(true, rd, hws[first_hw], first_hw as u32));
            for (hw, &chunk) in hws.iter().enumerate() {
                if hw != first_hw && chunk != 0 {
                    self.emit(movk(true, rd, chunk, hw as u32));
                }
            }
        } else {
            self.emit(movz(true, rd, 0, 0));
        }
    }

    fn emit_load_mem_sw(
        &mut self,
        dst: u32,
        addr: MemAddr,
        order: MemOrder,
        caps: TargetCaps,
    ) -> bool {
        let use_acquire = match order {
            MemOrder::Acquire | MemOrder::SeqCst => true,
            MemOrder::Tso => !caps.has_tso,
            MemOrder::Relaxed | MemOrder::Release => false,
        };
        if !use_acquire && addr.seg == SegBase::None && addr.abs_base.is_none() {
            if let (Some(base), None) = (addr.base, addr.index) {
                if addr.disp >= 0 && addr.disp % 4 == 0 && (addr.disp / 4) <= 4095 {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    self.emit(
                        0xB980_0000
                            | ((((addr.disp / 4) as u32) & 0xFFF) << 10)
                            | ((base as u32) << 5)
                            | dst,
                    );
                    return true;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    self.emit(
                        0xB880_0000
                            | (((addr.disp as u32) & 0x1FF) << 12)
                            | ((base as u32) << 5)
                            | dst,
                    );
                    return true;
                }
            }
            if let (Some(base), Some(idx), 0) = (addr.base, addr.index, addr.disp) {
                if addr.scale == 1 || addr.scale == 4 {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    let s_bit = (addr.scale == 4) as u32;
                    self.emit(
                        0xB8A0_6800
                            | (s_bit << 12)
                            | ((idx as u32) << 16)
                            | ((base as u32) << 5)
                            | dst,
                    );
                    return true;
                }
            }
        }
        false
    }

    fn emit_load_xmm_const16(&mut self, vd: u32, tbl: [u8; 16]) {
        let lo = u64::from_le_bytes(tbl[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(tbl[8..16].try_into().unwrap());
        self.emit_mov_imm64(SCR0, lo);
        self.emit(0x9E67_0000 | (SCR0 << 5) | vd); // FMOV Dd, X16
        self.emit_mov_imm64(SCR0, hi);
        self.emit(0x4E18_1C00 | (SCR0 << 5) | vd); // INS Vd.D[1], X16
    }

    fn emit_addr(&mut self, dst: u32, addr: MemAddr) {
        if let Some(abs) = addr.abs_base {
            self.emit_mov_imm64(dst, abs);
        } else {
            let sh = match addr.scale {
                2 => 1,
                4 => 2,
                8 => 3,
                _ => 0,
            };
            let mut disp_applied = false;
            match (addr.base, addr.index) {
                (Some(b), Some(idx)) => {
                    let idx_reg = match addr.index_ext {
                        IndexExt::None => idx as u32,
                        IndexExt::Uxtw => {
                            // UBFM Xd, Xn, #0, #31 (UXTW)
                            self.emit(0xD340_7C00 | ((idx as u32) << 5) | SCR2);
                            SCR2
                        }
                        IndexExt::Sxtw => {
                            // SBFM Xd, Xn, #0, #31 (SXTW)
                            self.emit(0x9340_7C00 | ((idx as u32) << 5) | SCR2);
                            SCR2
                        }
                    };
                    self.emit(add_reg_lsl(true, dst, b as u32, idx_reg, sh));
                }
                (Some(b), None) => {
                    if addr.disp > 0 && addr.disp <= 0xFFF {
                        self.emit(add_imm12(true, false, dst, b as u32, addr.disp as u32));
                        disp_applied = true;
                    } else if addr.disp < 0 && (-addr.disp) <= 0xFFF {
                        self.emit(sub_imm12(true, false, dst, b as u32, (-addr.disp) as u32));
                        disp_applied = true;
                    } else if dst != b as u32 {
                        self.emit(mov_reg(true, dst, b as u32));
                    }
                }
                (None, Some(idx)) => {
                    if sh == 0 {
                        if dst != idx as u32 {
                            self.emit(mov_reg(true, dst, idx as u32));
                        }
                    } else {
                        self.emit(ubfm(true, dst, idx as u32, 64 - sh, 63 - sh));
                    }
                }
                (None, None) => {
                    self.emit(movz(true, dst, 0, 0));
                }
            }
            if !disp_applied && addr.disp != 0 {
                if addr.disp > 0 && addr.disp <= 0xFFF {
                    self.emit(add_imm12(true, false, dst, dst, addr.disp as u32));
                } else if addr.disp < 0 && (-addr.disp) <= 0xFFF {
                    self.emit(sub_imm12(true, false, dst, dst, (-addr.disp) as u32));
                } else {
                    self.emit_mov_imm64(SCR2, addr.disp as i64 as u64);
                    self.emit(add_reg(true, false, dst, dst, SCR2));
                }
            }
        }
        match addr.seg {
            SegBase::Fs => {
                self.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_FS_BASE));
                self.emit(add_reg(true, false, dst, dst, SCR2));
            }
            SegBase::Gs => {
                self.emit(ldr_uimm(Width::B64, SCR2, STATE_PTR, OFF_GS_BASE));
                self.emit(add_reg(true, false, dst, dst, SCR2));
            }
            SegBase::None => {}
        }
    }

    fn load_operand(
        &mut self,
        scratch: u32,
        op: Operand,
        width: Width,
        order: MemOrder,
        caps: TargetCaps,
    ) -> u32 {
        match op {
            Operand::Reg(r) => r as u32,
            Operand::Imm(imm) => {
                if let Some(&(_, reg)) = self.hoisted_consts.iter().find(|&&(v, _)| v == imm) {
                    return reg;
                }
                if width.is_64() {
                    self.emit_mov_imm64(scratch, imm);
                } else {
                    self.emit_mov_imm32(scratch, imm as u32);
                }
                scratch
            }
            Operand::Mem(addr) => {
                self.emit_load_mem(scratch, addr, width, order, caps);
                scratch
            }
        }
    }

    fn emit_load_mem(&mut self, dst: u32, addr: MemAddr, width: Width, order: MemOrder, caps: TargetCaps) {
        let use_acquire = match order {
            MemOrder::Acquire | MemOrder::SeqCst => true,
            MemOrder::Tso => !caps.has_tso,
            MemOrder::Relaxed | MemOrder::Release => false,
        };
        if !use_acquire && addr.seg == SegBase::None && addr.abs_base.is_none() {
            let bytes = width.bytes() as i32;
            if let (Some(base), None) = (addr.base, addr.index) {
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    self.emit(ldr_uimm(width, dst, base as u32, addr.disp as u32));
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    self.emit(ldur(width, dst, base as u32, addr.disp));
                    return;
                }
                if addr.disp < -256 && addr.disp >= -4095 {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    if let Some((b, base_disp)) = self.neg_base_cache {
                        let delta = addr.disp - base_disp;
                        if b == base && delta >= 0 && delta % bytes == 0 && (delta / bytes) <= 4095 {
                            self.ea_cse_hits += 1;
                            self.emit(ldr_uimm(width, dst, 28, delta as u32));
                            return;
                        }
                    }
                    self.emit(sub_imm12(true, false, 28, base as u32, (-addr.disp) as u32));
                    self.neg_base_cache = Some((base, addr.disp));
                    self.emit(ldr_uimm(width, dst, 28, 0));
                    return;
                }
            }
            if let (Some(base), Some(idx), 0) = (addr.base, addr.index, addr.disp) {
                if addr.scale == 1 || addr.scale as u32 == width.bytes() {
                    let s_bit = addr.scale > 1 && addr.scale as u32 == width.bytes();
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    self.emit(ldr_reg_idx(width, dst, base as u32, idx as u32, s_bit));
                    return;
                }
            }
            if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                if addr.scale == 1 || addr.scale as u32 == width.bytes() {
                    if let Some(&(_, _, hr)) = self
                        .hoisted_base_disps
                        .iter()
                        .find(|&&(b, d, _)| b == base && d == addr.disp)
                    {
                        self.tso_plain_loads += 1;
                        self.addr_modes_fused += 1;
                        self.ea_cse_hits += 1;
                        self.emit(ldr_reg_idx(width, dst, hr, idx as u32, addr.scale > 1));
                        return;
                    }
                }
                if addr.scale == 1 {
                    if let Some(&(_, _, hr)) = self
                        .hoisted_base_disps
                        .iter()
                        .find(|&&(b, d, _)| b == idx && d == addr.disp)
                    {
                        self.tso_plain_loads += 1;
                        self.addr_modes_fused += 1;
                        self.ea_cse_hits += 1;
                        self.emit(ldr_reg_idx(width, dst, hr, base as u32, false));
                        return;
                    }
                }
                let sh = match addr.scale {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                };
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(ldr_uimm(width, dst, 27, addr.disp as u32));
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.tso_plain_loads += 1;
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(ldur(width, dst, 27, addr.disp));
                    return;
                }
            }
        }
        self.emit_addr(SCR0, addr);
        self.emit_load_from(dst, SCR0, width, order, caps);
    }

    fn emit_store_mem(&mut self, val_reg: u32, addr: MemAddr, width: Width, order: MemOrder, caps: TargetCaps) {
        let use_release = match order {
            MemOrder::Release | MemOrder::SeqCst => true,
            MemOrder::Tso => !caps.has_tso,
            MemOrder::Relaxed | MemOrder::Acquire => false,
        };
        if !use_release && addr.seg == SegBase::None && addr.abs_base.is_none() {
            let bytes = width.bytes() as i32;
            if let (Some(base), None) = (addr.base, addr.index) {
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    self.addr_modes_fused += 1;
                    self.emit(str_uimm(width, val_reg, base as u32, addr.disp as u32));
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    self.emit(stur(width, val_reg, base as u32, addr.disp));
                    return;
                }
                if addr.disp < -256 && addr.disp >= -4095 {
                    self.addr_modes_fused += 1;
                    if let Some((b, base_disp)) = self.neg_base_cache {
                        let delta = addr.disp - base_disp;
                        if b == base && delta >= 0 && delta % bytes == 0 && (delta / bytes) <= 4095 {
                            self.ea_cse_hits += 1;
                            self.emit(str_uimm(width, val_reg, 28, delta as u32));
                            return;
                        }
                    }
                    self.emit(sub_imm12(true, false, 28, base as u32, (-addr.disp) as u32));
                    self.neg_base_cache = Some((base, addr.disp));
                    self.emit(str_uimm(width, val_reg, 28, 0));
                    return;
                }
            }
            if let (Some(base), Some(idx), 0) = (addr.base, addr.index, addr.disp) {
                if addr.scale == 1 || addr.scale as u32 == width.bytes() {
                    let s_bit = addr.scale > 1 && addr.scale as u32 == width.bytes();
                    self.addr_modes_fused += 1;
                    self.emit(str_reg_idx(width, val_reg, base as u32, idx as u32, s_bit));
                    return;
                }
            }
            if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                if addr.scale == 1 || addr.scale as u32 == width.bytes() {
                    if let Some(&(_, _, hr)) = self
                        .hoisted_base_disps
                        .iter()
                        .find(|&&(b, d, _)| b == base && d == addr.disp)
                    {
                        self.addr_modes_fused += 1;
                        self.ea_cse_hits += 1;
                        self.emit(str_reg_idx(width, val_reg, hr, idx as u32, addr.scale > 1));
                        return;
                    }
                }
                if addr.scale == 1 {
                    if let Some(&(_, _, hr)) = self
                        .hoisted_base_disps
                        .iter()
                        .find(|&&(b, d, _)| b == idx && d == addr.disp)
                    {
                        self.addr_modes_fused += 1;
                        self.ea_cse_hits += 1;
                        self.emit(str_reg_idx(width, val_reg, hr, base as u32, false));
                        return;
                    }
                }
                let sh = match addr.scale {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                };
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(str_uimm(width, val_reg, 27, addr.disp as u32));
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(stur(width, val_reg, 27, addr.disp));
                    return;
                }
            }
        }
        self.emit_addr(SCR0, addr);
        self.emit_store_to(val_reg, SCR0, width, order, caps);
    }

    fn emit_load_from(&mut self, dst: u32, addr_reg: u32, width: Width, order: MemOrder, caps: TargetCaps) {
        let use_acquire = match order {
            MemOrder::Acquire | MemOrder::SeqCst => true,
            MemOrder::Tso => !caps.has_tso,
            MemOrder::Relaxed | MemOrder::Release => false,
        };
        if use_acquire {
            self.ordered_loads += 1;
            self.emit(ldar(width, dst, addr_reg));
        } else {
            self.tso_plain_loads += 1;
            self.emit(ldr_uimm0(width, dst, addr_reg));
        }
    }

    fn emit_store_to(&mut self, val_reg: u32, addr_reg: u32, width: Width, order: MemOrder, caps: TargetCaps) {
        let use_release = match order {
            MemOrder::Release | MemOrder::SeqCst => true,
            MemOrder::Tso => !caps.has_tso,
            MemOrder::Relaxed | MemOrder::Acquire => false,
        };
        if use_release {
            self.emit(stlr(width, val_reg, addr_reg));
        } else {
            self.emit(str_uimm0(width, val_reg, addr_reg));
        }
    }

    fn emit_alu(&mut self, op: AluBinOp, is64: bool, set_flags: bool, d: u32, l: u32, r: u32) {
        let ins = match op {
            AluBinOp::Add => add_reg(is64, set_flags, d, l, r),
            AluBinOp::Sub => sub_reg(is64, set_flags, d, l, r),
            AluBinOp::Mul => mul_reg(is64, d, l, r),
            AluBinOp::And => {
                if set_flags {
                    ands_reg(is64, d, l, r)
                } else {
                    and_reg(is64, d, l, r)
                }
            }
            AluBinOp::Or => orr_reg(is64, d, l, r),
            AluBinOp::Xor => eor_reg(is64, d, l, r),
            AluBinOp::Shl => lslv_reg(is64, d, l, r),
            AluBinOp::Shr => lsrv_reg(is64, d, l, r),
            AluBinOp::Sar => asrv_reg(is64, d, l, r),
        };
        self.emit(ins);
        if set_flags
            && matches!(
                op,
                AluBinOp::Or | AluBinOp::Xor | AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar
            )
        {
            self.emit(ands_reg(is64, XZR, d, d));
        }
    }

    fn emit_cmp_width(&mut self, lhs: u32, rhs: u32, width: Width) {
        match width {
            Width::B32 | Width::B64 => {
                self.emit(sub_reg(width.is_64(), true, XZR, lhs, rhs));
            }
            Width::B8 | Width::B16 => {
                let sh = 32 - width.bytes() * 8;
                self.emit(ubfm(false, SCR2, lhs, 32 - sh, 31 - sh));
                self.emit(ubfm(false, SCR0, rhs, 32 - sh, 31 - sh));
                self.emit(sub_reg(false, true, XZR, SCR2, SCR0));
            }
        }
    }

    fn emit_test_width(&mut self, lhs: u32, rhs: u32, width: Width) {
        match width {
            Width::B32 | Width::B64 => {
                self.emit(ands_reg(width.is_64(), XZR, lhs, rhs));
            }
            Width::B8 | Width::B16 => {
                let sh = 32 - width.bytes() * 8;
                self.emit(ubfm(false, SCR2, lhs, 32 - sh, 31 - sh));
                if lhs == rhs {
                    self.emit(ands_reg(false, XZR, SCR2, SCR2));
                } else {
                    self.emit(ubfm(false, SCR0, rhs, 32 - sh, 31 - sh));
                    self.emit(ands_reg(false, XZR, SCR2, SCR0));
                }
            }
        }
    }

    fn emit_load_fp_mem(&mut self, elem: SimdElem, vt: u32, addr: MemAddr) {
        let bytes = match elem {
            SimdElem::F32 | SimdElem::I32 => 4i32,
            SimdElem::F64 | SimdElem::I64 => 8i32,
            SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 16i32,
        };
        if addr.seg == SegBase::None && addr.abs_base.is_none() {
            let op_uimm = match elem {
                SimdElem::F32 | SimdElem::I32 => 0xBD40_0000,
                SimdElem::F64 | SimdElem::I64 => 0xFD40_0000,
                SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3DC0_0000,
            };
            if let (Some(base), None) = (addr.base, addr.index) {
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    let scaled = (addr.disp / bytes) as u32;
                    self.addr_modes_fused += 1;
                    self.emit(op_uimm | (scaled << 10) | ((base as u32) << 5) | vt);
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    self.emit(ldur_fp(elem, vt, base as u32, addr.disp));
                    return;
                }
                if addr.disp < -256 && addr.disp >= -4095 {
                    self.addr_modes_fused += 1;
                    if let Some((b, base_disp)) = self.neg_base_cache {
                        let delta = addr.disp - base_disp;
                        if b == base && delta >= 0 && delta % bytes == 0 && (delta / bytes) <= 4095 {
                            let scaled = (delta / bytes) as u32;
                            self.ea_cse_hits += 1;
                            self.emit(op_uimm | (scaled << 10) | (28 << 5) | vt);
                            return;
                        }
                    }
                    self.emit(sub_imm12(true, false, 28, base as u32, (-addr.disp) as u32));
                    self.neg_base_cache = Some((base, addr.disp));
                    self.emit(op_uimm | (28 << 5) | vt);
                    return;
                }
            }
            if let (Some(base), Some(idx), 0) = (addr.base, addr.index, addr.disp) {
                if addr.scale == 1 || addr.scale as i32 == bytes {
                    let s_bit = addr.scale > 1 && addr.scale as i32 == bytes;
                    let op = match elem {
                        SimdElem::F32 | SimdElem::I32 => 0xBC60_6800,
                        SimdElem::F64 | SimdElem::I64 => 0xFC60_6800,
                        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3CE0_6800,
                    };
                    self.addr_modes_fused += 1;
                    self.emit(
                        op | ((idx as u32) << 16) | ((s_bit as u32) << 12) | ((base as u32) << 5) | vt,
                    );
                    return;
                }
            }
            if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                let sh = match addr.scale {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                };
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    let scaled = (addr.disp / bytes) as u32;
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(op_uimm | (scaled << 10) | (27 << 5) | vt);
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(ldur_fp(elem, vt, 27, addr.disp));
                    return;
                }
            }
        }
        self.emit_addr(SCR0, addr);
        self.emit(ldr_fp(elem, vt, SCR0));
    }

    fn emit_store_fp_mem(&mut self, elem: SimdElem, vt: u32, addr: MemAddr) {
        let bytes = match elem {
            SimdElem::F32 | SimdElem::I32 => 4i32,
            SimdElem::F64 | SimdElem::I64 => 8i32,
            SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 16i32,
        };
        if addr.seg == SegBase::None && addr.abs_base.is_none() {
            let op_uimm = match elem {
                SimdElem::F32 | SimdElem::I32 => 0xBD00_0000,
                SimdElem::F64 | SimdElem::I64 => 0xFD00_0000,
                SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3D80_0000,
            };
            if let (Some(base), None) = (addr.base, addr.index) {
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    let scaled = (addr.disp / bytes) as u32;
                    self.addr_modes_fused += 1;
                    self.emit(op_uimm | (scaled << 10) | ((base as u32) << 5) | vt);
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    self.emit(stur_fp(elem, vt, base as u32, addr.disp));
                    return;
                }
                if addr.disp < -256 && addr.disp >= -4095 {
                    self.addr_modes_fused += 1;
                    if let Some((b, base_disp)) = self.neg_base_cache {
                        let delta = addr.disp - base_disp;
                        if b == base && delta >= 0 && delta % bytes == 0 && (delta / bytes) <= 4095 {
                            let scaled = (delta / bytes) as u32;
                            self.ea_cse_hits += 1;
                            self.emit(op_uimm | (scaled << 10) | (28 << 5) | vt);
                            return;
                        }
                    }
                    self.emit(sub_imm12(true, false, 28, base as u32, (-addr.disp) as u32));
                    self.neg_base_cache = Some((base, addr.disp));
                    self.emit(op_uimm | (28 << 5) | vt);
                    return;
                }
            }
            if let (Some(base), Some(idx), 0) = (addr.base, addr.index, addr.disp) {
                if addr.scale == 1 || addr.scale as i32 == bytes {
                    let s_bit = addr.scale > 1 && addr.scale as i32 == bytes;
                    let op = match elem {
                        SimdElem::F32 | SimdElem::I32 => 0xBC20_6800,
                        SimdElem::F64 | SimdElem::I64 => 0xFC20_6800,
                        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3CA0_6800,
                    };
                    self.addr_modes_fused += 1;
                    self.emit(
                        op | ((idx as u32) << 16) | ((s_bit as u32) << 12) | ((base as u32) << 5) | vt,
                    );
                    return;
                }
            }
            if let (Some(base), Some(idx)) = (addr.base, addr.index) {
                let sh = match addr.scale {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                };
                if addr.disp >= 0 && addr.disp % bytes == 0 && (addr.disp / bytes) <= 4095 {
                    let scaled = (addr.disp / bytes) as u32;
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(op_uimm | (scaled << 10) | (27 << 5) | vt);
                    return;
                }
                if (-256..=255).contains(&addr.disp) {
                    self.addr_modes_fused += 1;
                    if self.ea_cache == Some((base, idx, addr.scale)) {
                        self.ea_cse_hits += 1;
                    } else {
                        self.emit(add_reg_lsl(true, 27, base as u32, idx as u32, sh));
                        self.ea_cache = Some((base, idx, addr.scale));
                    }
                    self.emit(stur_fp(elem, vt, 27, addr.disp));
                    return;
                }
            }
        }
        self.emit_addr(SCR0, addr);
        self.emit(str_fp(elem, vt, SCR0));
    }

    fn load_xmm_src(&mut self, scratch: u32, src: XmmSrc, elem: SimdElem) -> u32 {
        match src {
            XmmSrc::Reg(r) => r as u32,
            XmmSrc::Mem(addr) => {
                self.emit_load_fp_mem(elem, scratch, addr);
                scratch
            }
        }
    }
}

fn cc_to_arm64_cf(cc: CondCode, cf_inverted: bool) -> u32 {
    if !cf_inverted {
        match cc {
            CondCode::B => return 2,  // HS (C == 1 means x86 CF == 1 after ADD/AND/OR/XOR)
            CondCode::Ae => return 3, // LO (C == 0 means x86 CF == 0 after ADD/AND/OR/XOR)
            _ => {}
        }
    }
    cc_to_arm64(cc)
}

fn cc_to_arm64(cc: CondCode) -> u32 {
    match cc {
        CondCode::E => 0,
        CondCode::Ne => 1,
        CondCode::Ae => 2,
        CondCode::B => 3,
        CondCode::S => 4,
        CondCode::Ns => 5,
        CondCode::O | CondCode::P => 6,
        CondCode::No | CondCode::Np => 7,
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

fn orn_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x2A20_0000 | (rm << 16) | (rn << 5) | rd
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

fn msub_reg(is64: bool, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    sf(is64) | 0x1B00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}

fn udiv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_0800 | (rm << 16) | (rn << 5) | rd
}

fn sdiv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_0C00 | (rm << 16) | (rn << 5) | rd
}

fn csel(is64: bool, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    sf(is64) | 0x1A80_0000 | (rm << 16) | (cond << 12) | (rn << 5) | rd
}

fn cset(is64: bool, rd: u32, cond: u32) -> u32 {
    sf(is64) | 0x1A9F_07E0 | ((cond ^ 1) << 12) | rd
}

fn and_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x0A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn ands_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x6A00_0000 | (rm << 16) | (rn << 5) | rd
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

fn ubfx64(rd: u32, rn: u32, lsb: u32, width: u32) -> u32 {
    0xD340_0000 | (lsb << 16) | ((lsb + width - 1) << 10) | (rn << 5) | rd
}

fn sbfm(is64: bool, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    sf(is64) | ((is64 as u32) << 22) | 0x1300_0000 | (immr << 16) | (imms << 10) | (rn << 5) | rd
}

fn br_reg(rn: u32) -> u32 {
    0xD61F_0000 | (rn << 5)
}

fn ldr_uimm0(w: Width, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x3940_0000 | (rn << 5) | rt
}

fn ldr_uimm(w: Width, rt: u32, rn: u32, byte_off: u32) -> u32 {
    let scaled = byte_off / w.bytes();
    (size_bits(w) << 30) | 0x3940_0000 | ((scaled & 0xFFF) << 10) | (rn << 5) | rt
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

// --- ARM64 FP / 128-bit NEON encoding helpers ---

fn stp_q_off(vt1: u32, vt2: u32, rn: u32, imm: i32) -> u32 {
    0xAD00_0000 | ((((imm / 16) as u32) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt1
}

fn ldp_q_off(vt1: u32, vt2: u32, rn: u32, imm: i32) -> u32 {
    0xAD40_0000 | ((((imm / 16) as u32) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt1
}

fn ldp_fp_off(elem: SimdElem, vt1: u32, vt2: u32, rn: u32, byte_disp: i32) -> u32 {
    match elem {
        SimdElem::F32 | SimdElem::I32 => {
            0x2D40_0000 | ((((byte_disp / 4) as u32) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt1
        }
        SimdElem::F64 | SimdElem::I64 => {
            0x6D40_0000 | ((((byte_disp / 8) as u32) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt1
        }
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => {
            ldp_q_off(vt1, vt2, rn, byte_disp)
        }
    }
}

fn ldr_fp(elem: SimdElem, vt: u32, rn: u32) -> u32 {
    let base = match elem {
        SimdElem::F32 | SimdElem::I32 => 0xBD40_0000,
        SimdElem::F64 | SimdElem::I64 => 0xFD40_0000,
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3DC0_0000,
    };
    base | (rn << 5) | vt
}

fn str_fp(elem: SimdElem, vt: u32, rn: u32) -> u32 {
    let base = match elem {
        SimdElem::F32 | SimdElem::I32 => 0xBD00_0000,
        SimdElem::F64 | SimdElem::I64 => 0xFD00_0000,
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3D80_0000,
    };
    base | (rn << 5) | vt
}

fn ldur_fp(elem: SimdElem, vt: u32, rn: u32, simm9: i32) -> u32 {
    let base = match elem {
        SimdElem::F32 | SimdElem::I32 => 0xBC40_0000,
        SimdElem::F64 | SimdElem::I64 => 0xFC40_0000,
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3CC0_0000,
    };
    base | (((simm9 as u32) & 0x1FF) << 12) | (rn << 5) | vt
}

fn stur_fp(elem: SimdElem, vt: u32, rn: u32, simm9: i32) -> u32 {
    let base = match elem {
        SimdElem::F32 | SimdElem::I32 => 0xBC00_0000,
        SimdElem::F64 | SimdElem::I64 => 0xFC00_0000,
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 0x3C80_0000,
    };
    base | (((simm9 as u32) & 0x1FF) << 12) | (rn << 5) | vt
}

fn ins_d0(vd: u32, vn: u32) -> u32 {
    0x6E08_0400 | (vn << 5) | vd
}

fn ins_s0(vd: u32, vn: u32) -> u32 {
    0x6E04_0400 | (vn << 5) | vd
}

fn fp_add(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x1E20_2800 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn fp_sub(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x1E20_3800 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn fp_mul(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x1E20_0800 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn fp_div(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x1E20_1800 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn fp_sqrt(is_f64: bool, vd: u32, vn: u32) -> u32 {
    0x1E21_C000 | ((is_f64 as u32) << 22) | (vn << 5) | vd
}

fn fp_cmp(is_f64: bool, vn: u32, vm: u32) -> u32 {
    0x1E20_2000 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5)
}

fn fp_csel(is_f64: bool, vd: u32, vn: u32, vm: u32, cond: u32) -> u32 {
    0x1E20_0C00 | ((is_f64 as u32) << 22) | (vm << 16) | (cond << 12) | (vn << 5) | vd
}

fn neon_fadd(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x4E20_D400 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_fsub(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x4EA0_D400 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_fmul(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x6E20_DC00 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_fdiv(is_f64: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    0x6E20_FC00 | ((is_f64 as u32) << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_add_int(sz: u32, vd: u32, vn: u32, vm: u32) -> u32 {
    0x4E20_8400 | (sz << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_sub_int(sz: u32, vd: u32, vn: u32, vm: u32) -> u32 {
    0x6E20_8400 | (sz << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_and_16b(vd: u32, vn: u32, vm: u32) -> u32 {
    0x4E20_1C00 | (vm << 16) | (vn << 5) | vd
}

fn neon_orr_16b(vd: u32, vn: u32, vm: u32) -> u32 {
    0x4EA0_1C00 | (vm << 16) | (vn << 5) | vd
}

fn neon_eor_16b(vd: u32, vn: u32, vm: u32) -> u32 {
    0x6E20_1C00 | (vm << 16) | (vn << 5) | vd
}

fn neon_cmeq(sz: u32, vd: u32, vn: u32, vm: u32) -> u32 {
    0x6E20_8C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_cmgt(sz: u32, vd: u32, vn: u32, vm: u32) -> u32 {
    0x4E20_3400 | (sz << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_zip(sz: u32, high: bool, vd: u32, vn: u32, vm: u32) -> u32 {
    let base = if high { 0x4E00_7800 } else { 0x4E00_3800 };
    base | (sz << 22) | (vm << 16) | (vn << 5) | vd
}

fn neon_dup_lane_s(vd: u32, vn: u32, lane: u32) -> u32 {
    let imm5 = ((lane & 3) << 3) | 4;
    0x4E00_0400 | (imm5 << 16) | (vn << 5) | vd
}

fn neon_dup_lane_d(vd: u32, vn: u32, lane: u32) -> u32 {
    let imm5 = ((lane & 1) << 4) | 8;
    0x4E00_0400 | (imm5 << 16) | (vn << 5) | vd
}

fn neon_ins_s(vd: u32, dst_lane: u32, vn: u32, src_lane: u32) -> u32 {
    let imm5 = ((dst_lane & 3) << 3) | 4;
    let imm4 = (src_lane & 3) << 2;
    0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd
}

fn neon_ins_h(vd: u32, dst_lane: u32, vn: u32, src_lane: u32) -> u32 {
    let imm5 = ((dst_lane & 7) << 2) | 2;
    let imm4 = (src_lane & 7) << 1;
    0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd
}

fn neon_ext_16b(vd: u32, vn: u32, vm: u32, imm4: u32) -> u32 {
    0x6E00_0000 | (vm << 16) | ((imm4 & 0xF) << 11) | (vn << 5) | vd
}

fn neon_rev64_4s(vd: u32, vn: u32) -> u32 {
    0x4EA0_0800 | (vn << 5) | vd
}

fn inst_written_gpr_mask(inst: &IrInst) -> u16 {
    let bit = |r: u8| if r < 16 { 1u16 << r } else { 0 };
    match *inst {
        IrInst::Mov { dst, .. }
        | IrInst::MovZx { dst, .. }
        | IrInst::MovSx { dst, .. }
        | IrInst::Lea { dst, .. }
        | IrInst::Alu { dst, .. }
        | IrInst::Alu3 { dst, .. }
        | IrInst::Alu3Shifted { dst, .. }
        | IrInst::CondSelect { dst, .. }
        | IrInst::Msub { dst, .. }
        | IrInst::MulHigh { dst, .. }
        | IrInst::Div3 { dst, .. }
        | IrInst::ReadSysReg { dst, .. }
        | IrInst::Neg { dst, .. }
        | IrInst::Not { dst, .. }
        | IrInst::CMov { dst, .. }
        | IrInst::SetCc { dst, .. }
        | IrInst::XmmPextrw { dst_gpr: dst, .. }
        | IrInst::Load { dst, .. }
        | IrInst::Adc { dst, .. }
        | IrInst::Sbb { dst, .. }
        | IrInst::Bswap { dst, .. }
        | IrInst::CvtFpToInt { dst_gpr: dst, .. }
        | IrInst::CvtFpMemToInt { dst_gpr: dst, .. }
        | IrInst::XmmToGpr { dst_gpr: dst, .. }
        | IrInst::XmmMovMaskB { dst_gpr: dst, .. }
        | IrInst::BitScan { dst, .. }
        | IrInst::Rotate { dst, .. }
        | IrInst::Rotate3 { dst, .. }
        | IrInst::Madd { dst, .. } => bit(dst),
        IrInst::BitTestMod {
            dst: Operand::Reg(d),
            ..
        } => bit(d),
        IrInst::Xchg { a, b, .. } => bit(a) | bit(b),
        IrInst::SignExtendA { .. } => bit(REG_RDX),
        IrInst::Push { .. } => bit(REG_RSP),
        IrInst::Pop { dst, .. } => bit(dst) | bit(REG_RSP),
        IrInst::LoadPostIdx { dst, base, .. } => bit(dst) | bit(base),
        IrInst::StorePostIdx { base, .. } => bit(base),
        IrInst::Div { .. }
        | IrInst::MulWide { .. }
        | IrInst::RepMovs { .. }
        | IrInst::RepStos { .. }
        | IrInst::VecSumU64Loop { .. }
        | IrInst::StridedStoreLoop { .. }
        | IrInst::XmmFillLoop { .. }
        | IrInst::Syscall { .. }
        | IrInst::Int { .. }
        | IrInst::AtomicCmpXchg { .. }
        | IrInst::AtomicXadd { .. } => 0xFFFF,
        _ => 0,
    }
}

fn bfi(is64: bool, rd: u32, rn: u32, width_bits: u32) -> u32 {
    sf(is64) | ((is64 as u32) << 22) | 0x3300_0000 | ((width_bits - 1) << 10) | (rn << 5) | rd
}

fn adc_reg(is64: bool, s: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x1A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn sbc_reg(is64: bool, s: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | ((s as u32) << 29) | 0x5A00_0000 | (rm << 16) | (rn << 5) | rd
}

fn csinc(is64: bool, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    sf(is64) | 0x1A80_0400 | (rm << 16) | (cond << 12) | (rn << 5) | rd
}

fn extr(is64: bool, rd: u32, rn: u32, rm: u32, lsb: u32) -> u32 {
    sf(is64) | ((is64 as u32) << 22) | 0x1380_0000 | (rm << 16) | ((lsb & 63) << 10) | (rn << 5) | rd
}

fn umov_d1(rd: u32, vn: u32) -> u32 {
    0x4E18_3C00 | (vn << 5) | rd
}

fn scvtf(is64_int: bool, is_f64: bool, vd: u32, rn: u32) -> u32 {
    sf(is64_int) | 0x1E22_0000 | ((is_f64 as u32) << 22) | (rn << 5) | vd
}

fn fcvtzs(is64_int: bool, is_f64: bool, rd: u32, vn: u32) -> u32 {
    sf(is64_int) | 0x1E38_0000 | ((is_f64 as u32) << 22) | (vn << 5) | rd
}

fn fcvt_d_to_s(vd: u32, vn: u32) -> u32 {
    0x1E62_4000 | (vn << 5) | vd
}

fn fcvt_s_to_d(vd: u32, vn: u32) -> u32 {
    0x1E22_C000 | (vn << 5) | vd
}

fn fmov_gpr_to_fp(is64: bool, vd: u32, rn: u32) -> u32 {
    if is64 {
        0x9E67_0000 | (rn << 5) | vd
    } else {
        0x1E27_0000 | (rn << 5) | vd
    }
}

fn fmov_fp_to_gpr(is64: bool, rd: u32, vn: u32) -> u32 {
    if is64 {
        0x9E66_0000 | (vn << 5) | rd
    } else {
        0x1E26_0000 | (vn << 5) | rd
    }
}

// --- Bit manipulation & ARMv8.1 LSE atomic helpers ---

fn clz(is64: bool, rd: u32, rn: u32) -> u32 {
    sf(is64) | 0x5AC0_1000 | (rn << 5) | rd
}

fn rbit(is64: bool, rd: u32, rn: u32) -> u32 {
    sf(is64) | 0x5AC0_0000 | (rn << 5) | rd
}

fn rorv_reg(is64: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    sf(is64) | 0x1AC0_2C00 | (rm << 16) | (rn << 5) | rd
}

fn casal(w: Width, rs: u32, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x08E0_FC00 | (rs << 16) | (rn << 5) | rt
}

fn ldaddal(w: Width, rs: u32, rt: u32, rn: u32) -> u32 {
    (size_bits(w) << 30) | 0x38E0_0000 | (rs << 16) | (rn << 5) | rt
}

fn ldur(w: Width, rt: u32, rn: u32, simm9: i32) -> u32 {
    (size_bits(w) << 30) | 0x3840_0000 | (((simm9 as u32) & 0x1FF) << 12) | (rn << 5) | rt
}

fn stur(w: Width, rt: u32, rn: u32, simm9: i32) -> u32 {
    (size_bits(w) << 30) | 0x3800_0000 | (((simm9 as u32) & 0x1FF) << 12) | (rn << 5) | rt
}

fn ldr_post_idx(w: Width, rt: u32, rn: u32, simm9: i16) -> u32 {
    (size_bits(w) << 30) | 0x3840_0400 | (((simm9 as i32 as u32) & 0x1FF) << 12) | (rn << 5) | rt
}

fn str_post_idx(w: Width, rt: u32, rn: u32, simm9: i16) -> u32 {
    (size_bits(w) << 30) | 0x3800_0400 | (((simm9 as i32 as u32) & 0x1FF) << 12) | (rn << 5) | rt
}

fn str_pre_idx(w: Width, rt: u32, rn: u32, simm9: i16) -> u32 {
    (size_bits(w) << 30) | 0x3800_0C00 | (((simm9 as i32 as u32) & 0x1FF) << 12) | (rn << 5) | rt
}

fn tbz(rt: u32, bit: u32, rel_words: isize) -> u32 {
    ((bit >> 5) << 31)
        | 0x3600_0000
        | ((bit & 0x1F) << 19)
        | (((rel_words as u32) & 0x3FFF) << 5)
        | rt
}

fn dup_general(elem: Width, vd: u32, rn: u32) -> u32 {
    let imm5 = match elem {
        Width::B8 => 1,
        Width::B16 => 2,
        Width::B32 => 4,
        Width::B64 => 8,
    };
    0x4E00_0C00 | (imm5 << 16) | (rn << 5) | vd
}

fn ldr_reg_idx(w: Width, rt: u32, rn: u32, rm: u32, scaled: bool) -> u32 {
    (size_bits(w) << 30) | 0x3860_6800 | (rm << 16) | ((scaled as u32) << 12) | (rn << 5) | rt
}

fn str_reg_idx(w: Width, rt: u32, rn: u32, rm: u32, scaled: bool) -> u32 {
    (size_bits(w) << 30) | 0x3820_6800 | (rm << 16) | ((scaled as u32) << 12) | (rn << 5) | rt
}

fn madd_reg(is64: bool, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    sf(is64) | 0x1B00_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
