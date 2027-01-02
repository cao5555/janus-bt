//! Portable `x86_64` host backend (`IrRegion -> x86_64` machine code) supporting
//! both **System V AMD64 ABI** (Linux/macOS) and **Microsoft x64 ABI** (Windows / `reimsgo`).
//!
//! ABI of emitted entry point:
//!   `extern "C" fn(state: *mut CpuState)`
//!   - SysV : `RDI = state`
//!   - Win64: `RCX = state`, preserves `XMM6..XMM15`
//!
//! Register allocation:
//! - `RBP (5)`       : `CpuState*` (callee-saved)
//! - `RAX/RCX/RDX`   : scratch registers
//! - `RSP (4)`       : host stack pointer (strictly reserved)
//! - Guest `0..=9`   : pinned to `RDI, RSI, RBX, R8..R14`
//! - Guest `31` (SP) : pinned to `R15` for `GuestArch::Arm64` (else guest `10 -> R15`)
//! - Other guest GPRs: spilled cleanly to `[RBP + arm64_reg_offset(r)]`
//! - Guest `V0..=V13`: pinned to `XMM0..=XMM13` (`XMM14/XMM15` scratch; `V14..=V31` in `[RBP + ...]`)

use crate::backend::{AotReloc, AotRelocKind, CompileOpts, CompiledCode, DirectPatchSite, HostBackend, PicSite, X86HostAbi};
use crate::caps::TargetCaps;
use crate::ir::{
    AluBinOp, CondCode, CondSelOp, FpBinOp, GuestArch, IndexExt, IrInst, IrRegion, MemAddr,
    MemOrder, Operand, SegBase, ShiftKind, SideTableEntry, SimdBitOp, SimdElem, SysReg, Terminator,
    VecPermOp, VecReduceOp, Width, XmmSrc,
};
use crate::state::{
    arm64_reg_offset, arm64_xmm_offset, EXIT_BRANCH, EXIT_PIC_MISS, EXIT_RETURN, IBC_MASK,
    OFF_EXIT_IMM, OFF_EXIT_REASON, OFF_FS_BASE, OFF_GS_BASE, OFF_IBC_HITS, OFF_IBC_PTR,
    OFF_PIC_SITE_PTR, OFF_RIP, OFF_TPIDRRO_EL0, OFF_TPIDR_EL0, OFF_X64_HOST_SP, REG_RAX, REG_RDX,
};

// Hardware x86_64 register indices
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5; // STATE_PTR
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

const XSCR0: u8 = 14;
const XSCR1: u8 = 15;

const PINNED_GPRS: [(u8, u8); 10] = [
    (0, RDI),
    (1, RSI),
    (2, RBX),
    (3, R8),
    (4, R9),
    (5, R10),
    (6, R11),
    (7, R12),
    (8, R13),
    (9, R14),
];

pub struct X86_64Backend;

/// Decode every byte of emitted x86_64 code using `iced-x86`, returning instruction count.
pub fn verify_x86_64_encoding(code: &[u8]) -> Result<usize, String> {
    use iced_x86::{Decoder, DecoderOptions};
    let mut dec = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut count = 0usize;
    while dec.can_decode() {
        let inst = dec.decode();
        if inst.is_invalid() {
            return Err(format!("invalid x86_64 instruction at offset 0x{:x}", inst.ip()));
        }
        count += 1;
    }
    if count == 0 {
        return Err("empty x86_64 code buffer".to_string());
    }
    Ok(count)
}

impl HostBackend for X86_64Backend {
    fn compile(&self, region: &IrRegion, caps: TargetCaps) -> Result<CompiledCode, String> {
        self.compile_with_abi(region, caps, X86HostAbi::host_default())
    }
}

struct Rel32Fixup {
    disp_off: usize,
    target_bb: usize,
}

struct LabelFixup {
    disp_off: usize,
}

struct X64CallSlowStub {
    target_va: u64,
    unpatched_disp: usize,
    depth_exceeded_disp: usize,
}

struct X64PicColdStub {
    slot_off: usize,
    jmp_disp_off: usize,
    slot_num: u32,
}

struct X64SwitchTableEmit {
    lea_disp_off: usize,
    targets: Vec<usize>,
}

/// Emit a self-contained x86_64 trampoline that invokes a `NativeThunkFn` directly from an
/// `ARM64 -> x86_64` `CALL rel32` site (`reimsgo` Win64 / SysV) without tearing down the
/// caller's prologue/epilogue.
pub fn emit_x64_arm64_thunk_trampoline(
    thunk_fn_ptr: usize,
    helper_ptr: usize,
    abi: X86HostAbi,
) -> Vec<u8> {
    let mut em = X64Emitter {
        code: Vec::with_capacity(256),
        side_table: Vec::new(),
        patch_sites: Vec::new(),
        pic_sites: Vec::new(),
        reloc_range: None,
        relocs: Vec::new(),
        is_arm64: true,
        arm64_cf_inverted: true,
        has_avx2: false,
        has_fma: false,
        gpr_map: [None; 32],
        xmm_map: [None; 32],
        remap: RegRemapPlan::default(),
        tso_plain_loads: 0,
        addr_modes_fused: 0,
        imm_shifts_emitted: 0,
        vex_insts_emitted: 0,
    };

    for &(g, h) in &PINNED_GPRS {
        em.mov_store_mr(Width::B64, RBP, arm64_reg_offset(g), h);
    }
    em.mov_store_mr(Width::B64, RBP, arm64_reg_offset(31), R15);
    for v in 0..14u8 {
        em.movups_store_mem(RBP, arm64_xmm_offset(v), v);
    }

    // Preserve host RSP in R12 (callee-saved in both SysV and Win64), align RSP to 16B.
    em.mov_rr(true, R12, RSP);
    em.emit_bytes(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    match abi {
        X86HostAbi::Win64 => {
            em.sub_r64_imm32(RSP, 32);
            em.mov_rr(true, RCX, RBP);
            em.mov_r_imm64(RDX, thunk_fn_ptr as u64);
        }
        X86HostAbi::SysV => {
            em.mov_rr(true, RDI, RBP);
            em.mov_r_imm64(RSI, thunk_fn_ptr as u64);
        }
    }
    em.mov_r_imm64(RAX, helper_ptr as u64);
    em.emit_bytes(&[0xFF, 0xD0]); // call rax -> invoke_native_thunk_fast(state, thunk_ptr)
    em.mov_rr(true, RSP, R12);

    for &(g, h) in &PINNED_GPRS {
        em.mov_load_rm(Width::B64, h, RBP, arm64_reg_offset(g));
    }
    em.mov_load_rm(Width::B64, R15, RBP, arm64_reg_offset(31));
    for v in 0..14u8 {
        em.movups_load_mem(v, RBP, arm64_xmm_offset(v));
    }

    // Fast return unless thunk requested EXIT_HALT (exit/abort/__stack_chk_fail).
    em.mov_load_rm(Width::B32, RAX, RBP, OFF_EXIT_REASON as i32);
    em.cmp_r64_imm32(RAX, crate::state::EXIT_HALT);
    let je_slow = em.jcc_rel32_placeholder(4 /* E */);
    em.emit_u8(0xC3); // ret (hardware x86_64 RAS!)

    // slow_exit: unwind to caller's saved host SP and return EXIT_HALT.
    let slow_off = em.code.len();
    let rel_jne = (slow_off as isize - (je_slow as isize + 4)) as i32;
    em.code[je_slow..je_slow + 4].copy_from_slice(&rel_jne.to_le_bytes());
    em.mov_load_rm(Width::B64, RAX, RBP, arm64_reg_offset(30));
    em.mov_store_mr(Width::B64, RBP, OFF_RIP as i32, RAX);
    em.mov_r_imm32(RCX, crate::state::EXIT_HALT);
    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_REASON as i32, RCX);
    em.mov_r_imm32(RDX, 0);
    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_IMM as i32, RDX);
    em.mov_load_rm(Width::B64, RSP, RBP, OFF_X64_HOST_SP as i32);
    match abi {
        X86HostAbi::SysV => {
            em.add_r64_imm32(RSP, 8);
            em.pop_r64(R15);
            em.pop_r64(R14);
            em.pop_r64(R13);
            em.pop_r64(R12);
            em.pop_r64(RBP);
            em.pop_r64(RBX);
        }
        X86HostAbi::Win64 => {
            for k in 0..10u8 {
                em.movups_load_mem(6 + k, RSP, (k as i32) * 16);
            }
            em.add_r64_imm32(RSP, 168);
            em.pop_r64(R15);
            em.pop_r64(R14);
            em.pop_r64(R13);
            em.pop_r64(R12);
            em.pop_r64(RSI);
            em.pop_r64(RDI);
            em.pop_r64(RBP);
            em.pop_r64(RBX);
        }
    }
    em.emit_u8(0xC3); // ret
    em.code
}

/// Encode a 19-byte x86_64 2-slot PIC entry (`mov rcx, guest_va; cmp rax, rcx; je target_body`).
pub fn encode_x64_pic_slot(
    slot_va: usize,
    guest_va: u64,
    target_body_va: usize,
) -> Option<[u8; 19]> {
    let rel = (target_body_va as isize) - ((slot_va as isize) + 19);
    let rel32 = i32::try_from(rel).ok()?;
    let mut b = [0u8; 19];
    b[0] = 0x48;
    b[1] = 0xB9; // movabs rcx, imm64
    b[2..10].copy_from_slice(&guest_va.to_le_bytes());
    b[10] = 0x48;
    b[11] = 0x39;
    b[12] = 0xC8; // cmp rax, rcx
    b[13] = 0x0F;
    b[14] = 0x84; // je rel32
    b[15..19].copy_from_slice(&rel32.to_le_bytes());
    Some(b)
}

/// Encode a 19-byte x86_64 PIC skip-slot (`jmp +19` followed by 17 NOPs) to permanently
/// bypass a slot whose target is a native thunk or out of rel32 branch range.
pub fn encode_x64_pic_skip_slot() -> [u8; 19] {
    let mut out = [0x90u8; 19];
    out[0] = 0xEB;
    out[1] = 0x11; // rel8 = +17 -> skips remaining 17 bytes to byte +19
    out
}

#[derive(Default)]
struct RegRemapPlan {
    gpr_remaps: Vec<(u8, u8, u8)>, // (canonical_u, hot_h, host_hr)
    xmm_remaps: Vec<(u8, u8, u8)>, // (canonical_u, hot_h, host_hx)
}

fn tally_addr(addr: MemAddr, gpr_uses: &mut [u32; 32], gpr_score: &mut [u32; 32], w: u32) {
    if let Some(b) = addr.base {
        if b < 32 {
            gpr_uses[b as usize] += 1;
            gpr_score[b as usize] += w;
        }
    }
    if let Some(i) = addr.index {
        if i < 32 {
            gpr_uses[i as usize] += 1;
            gpr_score[i as usize] += w;
        }
    }
}

fn tally_op(op: Operand, gpr_uses: &mut [u32; 32], gpr_score: &mut [u32; 32], w: u32) {
    match op {
        Operand::Reg(r) if r < 32 => {
            gpr_uses[r as usize] += 1;
            gpr_score[r as usize] += w;
        }
        Operand::Mem(a) => tally_addr(a, gpr_uses, gpr_score, w),
        _ => {}
    }
}

fn tally_xsrc(
    src: XmmSrc,
    gpr_uses: &mut [u32; 32],
    gpr_score: &mut [u32; 32],
    xmm_uses: &mut [u32; 32],
    xmm_score: &mut [u32; 32],
    w: u32,
) {
    match src {
        XmmSrc::Reg(v) if v < 32 => {
            xmm_uses[v as usize] += 1;
            xmm_score[v as usize] += w;
        }
        XmmSrc::Mem(a) => tally_addr(a, gpr_uses, gpr_score, w),
        _ => {}
    }
}

fn compute_remap_plan(region: &IrRegion) -> RegRemapPlan {
    if region.arch != GuestArch::Arm64 {
        return RegRemapPlan::default();
    }
    let n = region.blocks.len();
    let mut in_loop = vec![false; n];
    for (idx, bb) in region.blocks.iter().enumerate() {
        let mut mark = |t: usize| {
            if t <= idx {
                for slot in &mut in_loop[t..=idx] {
                    *slot = true;
                }
            }
        };
        match bb.term {
            Terminator::Branch { target } => mark(target),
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
                mark(target);
                mark(fallthrough);
            }
            _ => {}
        }
    }

    let mut gpr_uses = [0u32; 32];
    let mut gpr_score = [0u32; 32];
    let mut xmm_uses = [0u32; 32];
    let mut xmm_score = [0u32; 32];

    let ug = |r: u8, u: &mut [u32; 32], s: &mut [u32; 32], w: u32| {
        if r < 32 {
            u[r as usize] += 1;
            s[r as usize] += w;
        }
    };

    for (idx, bb) in region.blocks.iter().enumerate() {
        let w = if in_loop[idx] { 16u32 } else { 1u32 };
        for inst in &bb.insts {
            match *inst {
                IrInst::GuestPc(_) | IrInst::Nop | IrInst::Fence => {}
                IrInst::ReadSysReg { dst, .. } => ug(dst, &mut gpr_uses, &mut gpr_score, w),
                IrInst::Mov { dst, src, .. } | IrInst::MovZx { dst, src, .. } | IrInst::MovSx { dst, src, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Lea { dst, addr, .. } | IrInst::Load { dst, addr, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Store { addr, src, .. } => {
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::StoreHighByte { addr, src_base, .. } => {
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                    ug(src_base, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::LoadPostIdx { dst, base, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(base, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::StorePostIdx { base, src, .. } => {
                    ug(base, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Alu { dst, src, .. }
                | IrInst::CMov { dst, src, .. }
                | IrInst::Rotate { dst, count: src, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Rotate3 { dst, src, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Alu3 { dst, lhs, rhs, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(lhs, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Alu3Shifted { dst, lhs, rhs, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(lhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Alu3Ext { dst, lhs, rhs, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(lhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::MulWidenAdd {
                    dst,
                    mul_lhs,
                    mul_rhs,
                    addend,
                    ..
                } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(mul_lhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(mul_rhs, &mut gpr_uses, &mut gpr_score, w);
                    if let Some(a) = addend {
                        ug(a, &mut gpr_uses, &mut gpr_score, w);
                    }
                }
                IrInst::CvtIntToFpFixed {
                    dst_xmm, src_gpr, ..
                } => {
                    ug(dst_xmm, &mut xmm_uses, &mut xmm_score, w);
                    ug(src_gpr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::CondSelect { dst, t_reg, f_reg, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(t_reg, &mut gpr_uses, &mut gpr_score, w);
                    ug(f_reg, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Msub { dst, mul_lhs, mul_rhs, minuend: acc, .. }
                | IrInst::Madd { dst, mul_lhs, mul_rhs, addend: acc, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(mul_lhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(mul_rhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(acc, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::MulHigh { dst, lhs, rhs, .. } | IrInst::Div3 { dst, lhs, rhs, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    ug(lhs, &mut gpr_uses, &mut gpr_score, w);
                    ug(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::AluMem { dst_mem, src, .. } => {
                    tally_addr(dst_mem, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Neg { dst, .. }
                | IrInst::Not { dst, .. }
                | IrInst::SetCc { dst, .. }
                | IrInst::Bswap { dst, .. } => ug(dst, &mut gpr_uses, &mut gpr_score, w),
                IrInst::Cmp { lhs, rhs, .. }
                | IrInst::Test { lhs, rhs, .. }
                | IrInst::CondCmp { lhs, rhs, .. } => {
                    ug(lhs, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::CmpMem { lhs_mem, rhs, .. } | IrInst::TestMem { lhs_mem, rhs, .. } => {
                    tally_addr(lhs_mem, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(rhs, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::BitTest { src, bit, .. } => {
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(bit, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::BitScan { dst, src, .. } => {
                    ug(dst, &mut gpr_uses, &mut gpr_score, w);
                    tally_op(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::Xchg { a, b, .. } => {
                    ug(a, &mut gpr_uses, &mut gpr_score, w);
                    ug(b, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::SignExtendA { .. } => {
                    ug(REG_RAX, &mut gpr_uses, &mut gpr_score, w);
                    ug(REG_RDX, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::XmmMov { dst, src, .. }
                | IrInst::XmmFpBin { dst, src, .. }
                | IrInst::XmmSqrt { dst, src, .. }
                | IrInst::XmmIntBin { dst, src, .. }
                | IrInst::XmmBit { dst, src, .. }
                | IrInst::XmmPshufd { dst, src, .. }
                | IrInst::XmmCmpEq { dst, src, .. }
                | IrInst::XmmCmpGt { dst, src, .. }
                | IrInst::XmmFpMinMax { dst, src, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_xsrc(src, &mut gpr_uses, &mut gpr_score, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmStore { addr, src, .. } => {
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                    ug(src, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmCmp { lhs, rhs, .. } => {
                    ug(lhs, &mut xmm_uses, &mut xmm_score, w);
                    tally_xsrc(rhs, &mut gpr_uses, &mut gpr_score, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmCmpEqZero { dst, src, .. }
                | IrInst::XmmZeroExt { dst, src, .. }
                | IrInst::XmmPairAddU64 { dst, src }
                | IrInst::CvtFpToFp { dst_xmm: dst, src_xmm: src, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(src, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmInsertLaneMem { dst, addr, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::XmmFpBin3 { dst, lhs, rhs, .. }
                | IrInst::XmmIntBin3 { dst, lhs, rhs, .. }
                | IrInst::XmmBit3 { dst, lhs, rhs, .. }
                | IrInst::XmmCmpEq3 { dst, lhs, rhs, .. }
                | IrInst::XmmPermute { dst, lhs, rhs, .. }
                | IrInst::XmmIntMul3 { dst, lhs, rhs, .. }
                | IrInst::XmmMulWidenU32 { dst, lhs, rhs, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(lhs, &mut xmm_uses, &mut xmm_score, w);
                    ug(rhs, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmNot { dst, src, .. }
                | IrInst::XmmReduce { dst, src, .. }
                | IrInst::XmmShiftRightNarrow { dst, src, .. }
                | IrInst::XmmCvtIntVecToFp { dst, src, .. }
                | IrInst::XmmSqrtPacked { dst, src, .. }
                | IrInst::XmmInsLane { dst, src, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(src, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmLoadDup { dst, addr, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::XmmStoreLaneMem { addr, src, .. } => {
                    ug(src, &mut xmm_uses, &mut xmm_score, w);
                    tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::XmmFma { dst, acc, lhs, rhs, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(acc, &mut xmm_uses, &mut xmm_score, w);
                    ug(lhs, &mut xmm_uses, &mut xmm_score, w);
                    ug(rhs, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmConst { dst, .. }
                | IrInst::XmmShiftImm { dst, .. }
                | IrInst::XmmShiftBytesRight { dst, .. }
                | IrInst::XmmShiftBytesLeft { dst, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmShiftReg { dst, count, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_xsrc(count, &mut gpr_uses, &mut gpr_score, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmUmaxB { dst, src }
                | IrInst::XmmMulUdq { dst, src }
                | IrInst::XmmPmaddwd { dst, src }
                | IrInst::XmmPackSsDw { dst, src }
                | IrInst::XmmPmulhw { dst, src }
                | IrInst::XmmShufps { dst, src, .. }
                | IrInst::XmmCvttps2dq { dst, src }
                | IrInst::XmmFpMinMaxP { dst, src, .. }
                | IrInst::XmmCmpScalar { dst, src, .. }
                | IrInst::XmmSqrtP { dst, src, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_xsrc(src, &mut gpr_uses, &mut gpr_score, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmDupGpr { dst, src, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(src, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::XmmCvtIntToFpPacked { dst, src }
                | IrInst::XmmCvtI32ToF64 { dst, src } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    tally_xsrc(src, &mut gpr_uses, &mut gpr_score, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmMovMaskB { dst_gpr, src_xmm } => {
                    ug(dst_gpr, &mut gpr_uses, &mut gpr_score, w);
                    ug(src_xmm, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmIntMla { dst, lhs, rhs, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(lhs, &mut xmm_uses, &mut xmm_score, w);
                    ug(rhs, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmMulWidenU16 { dst, lhs, rhs }
                | IrInst::XmmAddWidenU16 { dst, lhs, rhs }
                | IrInst::XmmExt { dst, lhs, rhs, .. } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(lhs, &mut xmm_uses, &mut xmm_score, w);
                    ug(rhs, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmNarrowU32ToU16 { dst, src }
                | IrInst::XmmRev64Bytes { dst, src } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(src, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::XmmTbl {
                    dst,
                    base_reg,
                    nregs,
                    idx_reg,
                } => {
                    ug(dst, &mut xmm_uses, &mut xmm_score, w);
                    ug(idx_reg, &mut xmm_uses, &mut xmm_score, w);
                    for k in 0..nregs {
                        ug((base_reg + k) & 31, &mut xmm_uses, &mut xmm_score, w);
                    }
                }
                IrInst::CvtIntToFp { dst_xmm, src_gpr, .. }
                | IrInst::GprToXmm { dst_xmm, src_gpr, .. } => {
                    ug(dst_xmm, &mut xmm_uses, &mut xmm_score, w);
                    ug(src_gpr, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::CvtFpToInt { dst_gpr, src_xmm, .. }
                | IrInst::XmmToGpr { dst_gpr, src_xmm, .. } => {
                    ug(dst_gpr, &mut gpr_uses, &mut gpr_score, w);
                    ug(src_xmm, &mut xmm_uses, &mut xmm_score, w);
                }
                IrInst::CvtFpMemToInt { dst_gpr, src_mem, .. } => {
                    ug(dst_gpr, &mut gpr_uses, &mut gpr_score, w);
                    tally_addr(src_mem, &mut gpr_uses, &mut gpr_score, w);
                }
                IrInst::CvtIntMemToFp { dst_xmm, src_mem, .. } => {
                    ug(dst_xmm, &mut xmm_uses, &mut xmm_score, w);
                    tally_addr(src_mem, &mut gpr_uses, &mut gpr_score, w);
                }
                _ => {}
            }
        }
        match bb.term {
            Terminator::CbzBranch { reg, .. }
            | Terminator::IndirectBranch { reg }
            | Terminator::Arm64Return { reg } => ug(reg, &mut gpr_uses, &mut gpr_score, w),
            Terminator::SwitchTable {
                idx_reg,
                base_reg,
                tmp_reg,
                ..
            } => {
                ug(idx_reg, &mut gpr_uses, &mut gpr_score, w);
                ug(base_reg, &mut gpr_uses, &mut gpr_score, w);
                ug(tmp_reg, &mut gpr_uses, &mut gpr_score, w);
            }
            Terminator::IndirectMemBranch { addr } => {
                tally_addr(addr, &mut gpr_uses, &mut gpr_score, w);
            }
            _ => {}
        }
    }

    let num_calls = region
        .blocks
        .iter()
        .filter(|b| {
            matches!(
                b.term,
                Terminator::DirectCallExt { .. }
                    | Terminator::IndirectCallExt { .. }
                    | Terminator::IndirectMemCallExt { .. }
            )
        })
        .count() as u32;
    let call_penalty = num_calls.saturating_mul(4);

    let mut cold_gprs: Vec<(u8, u8)> = PINNED_GPRS.to_vec();
    cold_gprs.sort_by(|a, b| gpr_score[a.0 as usize].cmp(&gpr_score[b.0 as usize]).then_with(|| a.0.cmp(&b.0)));
    let mut hot_gprs: Vec<(u32, u8)> = (10u8..=29)
        .filter(|&h| gpr_score[h as usize] >= 4)
        .map(|h| (gpr_score[h as usize], h))
        .collect();
    hot_gprs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut gpr_remaps: Vec<(u8, u8, u8)> = Vec::new();
    for ((u, hr), (h_score, h)) in cold_gprs.into_iter().zip(hot_gprs) {
        if (gpr_uses[u as usize] == 0 && h_score >= 4u32.saturating_add(call_penalty))
            || h_score >= gpr_score[u as usize].saturating_add(16 + call_penalty)
        {
            gpr_remaps.push((u, h, hr));
        }
    }

    let mut cold_xmms: Vec<u8> = (0u8..14).collect();
    cold_xmms.sort_by(|&a, &b| xmm_score[a as usize].cmp(&xmm_score[b as usize]).then_with(|| a.cmp(&b)));
    let mut hot_xmms: Vec<(u32, u8)> = (14u8..32)
        .filter(|&h| xmm_score[h as usize] >= 4)
        .map(|h| (xmm_score[h as usize], h))
        .collect();
    hot_xmms.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut xmm_remaps: Vec<(u8, u8, u8)> = Vec::new();
    for (u, (h_score, h)) in cold_xmms.into_iter().zip(hot_xmms) {
        if (xmm_uses[u as usize] == 0 && h_score >= 4u32.saturating_add(call_penalty))
            || h_score >= xmm_score[u as usize].saturating_add(16 + call_penalty)
        {
            xmm_remaps.push((u, h, u));
        }
    }

    RegRemapPlan {
        gpr_remaps,
        xmm_remaps,
    }
}

impl X86_64Backend {
    pub fn compile_with_abi(
        &self,
        region: &IrRegion,
        caps: TargetCaps,
        abi: X86HostAbi,
    ) -> Result<CompiledCode, String> {
        self.compile_with_opts(
            region,
            CompileOpts {
                caps,
                count_ibc_hits: true,
                enable_sched: true,
                enable_pic: false,
                reloc_range: None,
            },
            abi,
        )
    }

    pub fn compile_with_opts(
        &self,
        region: &IrRegion,
        opts: CompileOpts,
        abi: X86HostAbi,
    ) -> Result<CompiledCode, String> {
        let is_arm64 = region.arch == GuestArch::Arm64;
        let remap = compute_remap_plan(region);
        let mut gpr_map = [None; 32];
        for &(g, h) in &PINNED_GPRS {
            gpr_map[g as usize] = Some(h);
        }
        if is_arm64 {
            gpr_map[31] = Some(R15);
        } else {
            gpr_map[10] = Some(R15);
        }
        for &(u, h, hr) in &remap.gpr_remaps {
            gpr_map[u as usize] = None;
            gpr_map[h as usize] = Some(hr);
        }
        let mut xmm_map = [None; 32];
        for v in 0..14u8 {
            xmm_map[v as usize] = Some(v);
        }
        for &(u, h, hx) in &remap.xmm_remaps {
            xmm_map[u as usize] = None;
            xmm_map[h as usize] = Some(hx);
        }
        let remapped_count = remap.gpr_remaps.len() + remap.xmm_remaps.len();

        let mut em = X64Emitter {
            code: Vec::with_capacity(1024),
            side_table: Vec::new(),
            patch_sites: Vec::new(),
            pic_sites: Vec::new(),
            reloc_range: opts.reloc_range,
            relocs: Vec::new(),
            is_arm64,
            arm64_cf_inverted: true,
            has_avx2: opts.caps.has_avx2,
            has_fma: opts.caps.has_fma,
            gpr_map,
            xmm_map,
            remap,
            tso_plain_loads: 0,
            addr_modes_fused: 0,
            imm_shifts_emitted: 0,
            vex_insts_emitted: 0,
        };

        // --- Prologue ---
        match abi {
            X86HostAbi::SysV => {
                // 6 pushes (48B) + ret (8B) = 56B -> sub rsp, 8 aligns RSP to 16B.
                em.push_r64(RBX);
                em.push_r64(RBP);
                em.push_r64(R12);
                em.push_r64(R13);
                em.push_r64(R14);
                em.push_r64(R15);
                em.sub_r64_imm32(RSP, 8);
                em.mov_rr(true, RBP, RDI);
            }
            X86HostAbi::Win64 => {
                // 8 pushes (64B) + ret (8B) = 72B -> sub rsp, 168 aligns RSP to 16B
                // and provides 160B for saving XMM6..XMM15.
                em.push_r64(RBX);
                em.push_r64(RBP);
                em.push_r64(RDI);
                em.push_r64(RSI);
                em.push_r64(R12);
                em.push_r64(R13);
                em.push_r64(R14);
                em.push_r64(R15);
                em.sub_r64_imm32(RSP, 168);
                for k in 0..10u8 {
                    em.movups_store_mem(RSP, (k as i32) * 16, 6 + k);
                }
                em.mov_rr(true, RBP, RCX);
            }
        }

        // Save host RSP anchor for nested x86_64 CALL/RET shadow-RAS unwind & exit.
        em.mov_store_mr(Width::B64, RBP, OFF_X64_HOST_SP as i32, RSP);

        // Load pinned GPRs & XMM0..13 from CpuState.
        for &(g, h) in &PINNED_GPRS {
            em.mov_load_rm(Width::B64, h, RBP, arm64_reg_offset(g));
        }
        let sp_guest = if is_arm64 { 31 } else { 10 };
        em.mov_load_rm(Width::B64, R15, RBP, arm64_reg_offset(sp_guest));
        for v in 0..14u8 {
            em.movups_load_mem(v, RBP, arm64_xmm_offset(v));
        }

        let body_entry_offset = em.code.len();
        em.emit_remap_enter();
        let mut bb_offsets = vec![0usize; region.blocks.len()];
        let mut fixups: Vec<Rel32Fixup> = Vec::new();
        let mut epi_fixups: Vec<LabelFixup> = Vec::new();
        let mut ibc_fixups: Vec<LabelFixup> = Vec::new();
        let mut ibc_miss_fixups: Vec<LabelFixup> = Vec::new();
        let mut ras_miss_fixups: Vec<LabelFixup> = Vec::new();
        let mut call_slow_stubs: Vec<X64CallSlowStub> = Vec::new();
        let mut pic_cold_stubs: Vec<X64PicColdStub> = Vec::new();
        let mut switch_tables: Vec<X64SwitchTableEmit> = Vec::new();

        for (idx, bb) in region.blocks.iter().enumerate() {
            bb_offsets[idx] = em.code.len();
            em.arm64_cf_inverted = true;
            for inst in &bb.insts {
                em.emit_inst(inst)?;
            }

            match bb.term {
                Terminator::Branch { target } => {
                    if target != idx + 1 {
                        let off = em.jmp_rel32_placeholder();
                        fixups.push(Rel32Fixup {
                            disp_off: off,
                            target_bb: target,
                        });
                    }
                }
                Terminator::CondBranch {
                    cc,
                    target,
                    fallthrough,
                } => {
                    let xcc = em.x86_cc(cc);
                    if target == idx + 1 && fallthrough != idx + 1 {
                        let off = em.jcc_rel32_placeholder(xcc ^ 1);
                        fixups.push(Rel32Fixup {
                            disp_off: off,
                            target_bb: fallthrough,
                        });
                    } else {
                        let off = em.jcc_rel32_placeholder(xcc);
                        fixups.push(Rel32Fixup {
                            disp_off: off,
                            target_bb: target,
                        });
                        if fallthrough != idx + 1 {
                            let foff = em.jmp_rel32_placeholder();
                            fixups.push(Rel32Fixup {
                                disp_off: foff,
                                target_bb: fallthrough,
                            });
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
                    let w = if is64 { Width::B64 } else { Width::B32 };
                    let hr = em.load_guest_gpr(RAX, reg, w);
                    em.test_rr(is64, hr, hr);
                    let xcc = if is_nz { 5 /* NE */ } else { 4 /* E */ };
                    if target == idx + 1 && fallthrough != idx + 1 {
                        let off = em.jcc_rel32_placeholder(xcc ^ 1);
                        fixups.push(Rel32Fixup {
                            disp_off: off,
                            target_bb: fallthrough,
                        });
                    } else {
                        let off = em.jcc_rel32_placeholder(xcc);
                        fixups.push(Rel32Fixup {
                            disp_off: off,
                            target_bb: target,
                        });
                        if fallthrough != idx + 1 {
                            let foff = em.jmp_rel32_placeholder();
                            fixups.push(Rel32Fixup {
                                disp_off: foff,
                                target_bb: fallthrough,
                            });
                        }
                    }
                }
                Terminator::DirectBranchExt { target_va } => {
                    em.emit_remap_exit();
                    let patch_off = em.code.len() as u32;
                    em.nop5(); // 5-byte patch slot -> E9 rel32 target_body
                    em.patch_sites.push(DirectPatchSite {
                        host_offset: patch_off,
                        target_va,
                        is_call: false,
                    });
                    em.mov_r_imm64(RAX, target_va);
                    ibc_fixups.push(LabelFixup {
                        disp_off: em.jmp_rel32_placeholder(),
                    });
                }
                Terminator::DirectCallExt {
                    target_va,
                    ret_va,
                    fallthrough,
                } => {
                    em.emit_remap_exit();
                    // Shadow-RAS depth guard (64 KiB = 4096 nested 16B CALL/ret_va frames).
                    em.mov_load_rm(Width::B64, RCX, RBP, OFF_X64_HOST_SP as i32);
                    em.alu_rr(true, AluBinOp::Sub, RCX, RSP);
                    em.cmp_r64_imm32(RCX, 65536);
                    let depth_exceeded_disp = em.jcc_rel32_placeholder(3 /* AE */);
                    em.mov_r_imm64(RAX, ret_va);
                    em.push_r64(RAX);
                    let patch_off = em.code.len() as u32;
                    let unpatched_disp = em.jmp_rel32_placeholder(); // patched to E8 rel32 callee_body
                    em.patch_sites.push(DirectPatchSite {
                        host_offset: patch_off,
                        target_va,
                        is_call: true,
                    });
                    em.add_r64_imm32(RSP, 8);
                    em.emit_remap_enter();
                    if fallthrough != idx + 1 {
                        let foff = em.jmp_rel32_placeholder();
                        fixups.push(Rel32Fixup {
                            disp_off: foff,
                            target_bb: fallthrough,
                        });
                    }
                    call_slow_stubs.push(X64CallSlowStub {
                        target_va,
                        unpatched_disp,
                        depth_exceeded_disp,
                    });
                }
                Terminator::IndirectBranch { reg } => {
                    em.load_guest_gpr_into(RAX, reg, Width::B64);
                    em.emit_remap_exit();
                    if opts.enable_pic {
                        em.pic_sites.push(PicSite {
                            host_offset: em.code.len() as u32,
                        });
                        for slot_num in 0..2u32 {
                            let slot_off = em.code.len();
                            let jmp_disp_off = em.jmp_rel32_placeholder(); // 5B
                            for _ in 0..14 {
                                em.emit_u8(0x90); // pad to 19B
                            }
                            pic_cold_stubs.push(X64PicColdStub {
                                slot_off,
                                jmp_disp_off,
                                slot_num,
                            });
                        }
                    }
                    // Per-site inline 16K IBC probe (dedicated `jmp [rcx + 8]` avoids shared BTB aliasing).
                    em.mov_load_rm(Width::B64, RCX, RBP, OFF_IBC_PTR as i32);
                    em.test_rr(true, RCX, RCX);
                    ibc_miss_fixups.push(LabelFixup {
                        disp_off: em.jcc_rel32_placeholder(4 /* E */),
                    });
                    em.mov_rr(true, RDX, RAX);
                    em.shift_ri(true, AluBinOp::Shr, RDX, 2);
                    em.and_r32_imm32(RDX, IBC_MASK as u32);
                    em.shift_ri(true, AluBinOp::Shl, RDX, 4);
                    em.alu_rr(true, AluBinOp::Add, RCX, RDX);
                    em.cmp_rm64_r64(RCX, 0, RAX);
                    ibc_miss_fixups.push(LabelFixup {
                        disp_off: em.jcc_rel32_placeholder(5 /* NE */),
                    });
                    if opts.count_ibc_hits {
                        em.mov_load_rm(Width::B64, RDX, RBP, OFF_IBC_HITS as i32);
                        em.lea_disp(RDX, RDX, 1);
                        em.mov_store_mr(Width::B64, RBP, OFF_IBC_HITS as i32, RDX);
                    }
                    em.jmp_mem64(RCX, 8);
                }
                Terminator::SwitchTable {
                    idx_reg,
                    idx_is_32,
                    base_reg,
                    tmp_reg,
                    ref targets,
                } => {
                    let iw = if idx_is_32 { Width::B32 } else { Width::B64 };
                    em.load_guest_gpr_into(RDX, idx_reg, iw);
                    if idx_is_32 {
                        em.mov_rr(false, RDX, RDX); // zero-extend index
                    }
                    em.load_guest_gpr_into(RCX, base_reg, Width::B64);
                    em.emit_bytes(&[0x48, 0x63, 0x04, 0x91]); // movsxd rax, dword ptr [rcx + rdx*4]
                    em.alu_rr(true, AluBinOp::Add, RAX, RCX);
                    em.store_guest_gpr(tmp_reg, RAX, Width::B64);
                    em.emit_bytes(&[0x48, 0x8D, 0x05]); // lea rax, [rip + tbl]
                    let lea_disp_off = em.code.len();
                    em.emit_bytes(&[0, 0, 0, 0]);
                    em.emit_bytes(&[0x48, 0x63, 0x0C, 0x90]); // movsxd rcx, dword ptr [rax + rdx*4]
                    em.alu_rr(true, AluBinOp::Add, RAX, RCX);
                    em.emit_bytes(&[0xFF, 0xE0]); // jmp rax
                    switch_tables.push(X64SwitchTableEmit {
                        lea_disp_off,
                        targets: targets.clone(),
                    });
                }
                Terminator::IndirectCallExt { reg, ret_va, .. } => {
                    em.load_guest_gpr_into(RAX, reg, Width::B64);
                    em.load_guest_gpr_into(RCX, crate::state::REG_RSP, Width::B64);
                    em.lea_disp(RCX, RCX, -8);
                    em.mov_r_imm64(RDX, ret_va);
                    em.mov_store_mr(Width::B64, RCX, 0, RDX);
                    em.store_guest_gpr(crate::state::REG_RSP, RCX, Width::B64);
                    em.emit_remap_exit();
                    ibc_fixups.push(LabelFixup {
                        disp_off: em.jmp_rel32_placeholder(),
                    });
                }
                Terminator::IndirectMemCallExt { addr, ret_va, .. } => {
                    em.emit_addr(RDX, addr);
                    em.mov_load_rm(Width::B64, RAX, RDX, 0);
                    em.load_guest_gpr_into(RCX, crate::state::REG_RSP, Width::B64);
                    em.lea_disp(RCX, RCX, -8);
                    em.mov_r_imm64(RDX, ret_va);
                    em.mov_store_mr(Width::B64, RCX, 0, RDX);
                    em.store_guest_gpr(crate::state::REG_RSP, RCX, Width::B64);
                    em.emit_remap_exit();
                    ibc_fixups.push(LabelFixup {
                        disp_off: em.jmp_rel32_placeholder(),
                    });
                }
                Terminator::IndirectMemBranch { addr } => {
                    em.emit_addr(RDX, addr);
                    em.mov_load_rm(Width::B64, RAX, RDX, 0);
                    em.emit_remap_exit();
                    if opts.enable_pic {
                        em.pic_sites.push(PicSite {
                            host_offset: em.code.len() as u32,
                        });
                        for slot_num in 0..2u32 {
                            let slot_off = em.code.len();
                            let jmp_disp_off = em.jmp_rel32_placeholder(); // 5B
                            for _ in 0..14 {
                                em.emit_u8(0x90); // pad to 19B
                            }
                            pic_cold_stubs.push(X64PicColdStub {
                                slot_off,
                                jmp_disp_off,
                                slot_num,
                            });
                        }
                        em.mov_load_rm(Width::B64, RCX, RBP, OFF_IBC_PTR as i32);
                        em.test_rr(true, RCX, RCX);
                        ibc_miss_fixups.push(LabelFixup {
                            disp_off: em.jcc_rel32_placeholder(4 /* E */),
                        });
                        em.mov_rr(true, RDX, RAX);
                        em.shift_ri(true, AluBinOp::Shr, RDX, 2);
                        em.and_r32_imm32(RDX, IBC_MASK as u32);
                        em.shift_ri(true, AluBinOp::Shl, RDX, 4);
                        em.alu_rr(true, AluBinOp::Add, RCX, RDX);
                        em.cmp_rm64_r64(RCX, 0, RAX);
                        ibc_miss_fixups.push(LabelFixup {
                            disp_off: em.jcc_rel32_placeholder(5 /* NE */),
                        });
                        if opts.count_ibc_hits {
                            em.mov_load_rm(Width::B64, RDX, RBP, OFF_IBC_HITS as i32);
                            em.lea_disp(RDX, RDX, 1);
                            em.mov_store_mr(Width::B64, RBP, OFF_IBC_HITS as i32, RDX);
                        }
                        em.jmp_mem64(RCX, 8);
                    } else {
                        ibc_fixups.push(LabelFixup {
                            disp_off: em.jmp_rel32_placeholder(),
                        });
                    }
                }
                Terminator::Return => {
                    em.emit_remap_exit();
                    em.mov_r_imm64(RAX, 0);
                    em.mov_store_mr(Width::B64, RBP, OFF_RIP as i32, RAX);
                    em.mov_r_imm64(RCX, EXIT_RETURN as u64);
                    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_REASON as i32, RCX);
                    em.mov_r_imm64(RDX, 0);
                    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_IMM as i32, RDX);
                    epi_fixups.push(LabelFixup {
                        disp_off: em.jmp_rel32_placeholder(),
                    });
                }
                Terminator::Arm64Return { reg } => {
                    em.load_guest_gpr_into(RAX, reg, Width::B64);
                    em.emit_remap_exit();
                    em.cmp_r64_rm64(RSP, RBP, OFF_X64_HOST_SP as i32);
                    ras_miss_fixups.push(LabelFixup {
                        disp_off: em.jcc_rel32_placeholder(4 /* E */),
                    });
                    em.cmp_r64_rm64(RAX, RSP, 8);
                    ras_miss_fixups.push(LabelFixup {
                        disp_off: em.jcc_rel32_placeholder(5 /* NE */),
                    });
                    em.emit_u8(0xC3); // hardware x86_64 RET (RSB predicted)
                }
                Terminator::Exit { next_rip, reason } => {
                    em.emit_remap_exit();
                    em.mov_r_imm64(RAX, next_rip);
                    em.mov_store_mr(Width::B64, RBP, OFF_RIP as i32, RAX);
                    em.mov_r_imm64(RCX, reason as u64);
                    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_REASON as i32, RCX);
                    em.mov_r_imm64(RDX, 0);
                    em.mov_store_mr(Width::B32, RBP, OFF_EXIT_IMM as i32, RDX);
                    epi_fixups.push(LabelFixup {
                        disp_off: em.jmp_rel32_placeholder(),
                    });
                }
            }
        }

        // --- Out-of-line call slow stubs ---
        for stub in call_slow_stubs {
            let slow_pop_off = em.code.len();
            em.add_r64_imm32(RSP, 8);
            let slow_nopop_off = em.code.len();
            em.mov_r_imm64(RAX, stub.target_va);
            ibc_fixups.push(LabelFixup {
                disp_off: em.jmp_rel32_placeholder(),
            });
            let rel_pop = (slow_pop_off as isize - (stub.unpatched_disp as isize + 4)) as i32;
            em.code[stub.unpatched_disp..stub.unpatched_disp + 4]
                .copy_from_slice(&rel_pop.to_le_bytes());
            let rel_nopop =
                (slow_nopop_off as isize - (stub.depth_exceeded_disp as isize + 4)) as i32;
            em.code[stub.depth_exceeded_disp..stub.depth_exceeded_disp + 4]
                .copy_from_slice(&rel_nopop.to_le_bytes());
        }

        // --- Unpatched 2-Slot PIC Cold Stubs ---
        for stub in pic_cold_stubs {
            let stub_off = em.code.len();
            let rel_jmp = (stub_off as isize - (stub.jmp_disp_off as isize + 4)) as i32;
            em.code[stub.jmp_disp_off..stub.jmp_disp_off + 4]
                .copy_from_slice(&rel_jmp.to_le_bytes());
            em.emit_bytes(&[0x48, 0x8D, 0x0D]); // lea rcx, [rip + rel_to_slot]
            let disp_off = em.code.len();
            let rel_slot = (stub.slot_off as isize - (disp_off as isize + 4)) as i32;
            em.emit_bytes(&rel_slot.to_le_bytes());
            em.mov_store_mr(Width::B64, RBP, OFF_PIC_SITE_PTR as i32, RCX);
            em.mov_store_mr(Width::B64, RBP, OFF_RIP as i32, RAX);
            em.mov_r_imm32(RCX, EXIT_PIC_MISS);
            em.mov_store_mr(Width::B32, RBP, OFF_EXIT_REASON as i32, RCX);
            em.mov_r_imm32(RDX, stub.slot_num);
            em.mov_store_mr(Width::B32, RBP, OFF_EXIT_IMM as i32, RDX);
            epi_fixups.push(LabelFixup {
                disp_off: em.jmp_rel32_placeholder(),
            });
        }

        // --- Shared shadow-RAS miss unwind + inline 16K IBC lookup ---
        let ras_miss_off = em.code.len();
        em.mov_load_rm(Width::B64, RSP, RBP, OFF_X64_HOST_SP as i32);

        let ibc_stub_off = em.code.len();
        // Input: RAX = target_va
        em.mov_load_rm(Width::B64, RCX, RBP, OFF_IBC_PTR as i32);
        em.test_rr(true, RCX, RCX);
        let jz_miss = em.jcc_rel32_placeholder(4 /* E */);
        em.mov_rr(true, RDX, RAX);
        em.shift_ri(true, AluBinOp::Shr, RDX, 2);
        em.and_r32_imm32(RDX, IBC_MASK as u32);
        em.shift_ri(true, AluBinOp::Shl, RDX, 4);
        em.alu_rr(true, AluBinOp::Add, RCX, RDX);
        em.cmp_rm64_r64(RCX, 0, RAX);
        let jne_miss = em.jcc_rel32_placeholder(5 /* NE */);
        if opts.count_ibc_hits {
            em.mov_load_rm(Width::B64, RDX, RBP, OFF_IBC_HITS as i32);
            em.lea_disp(RDX, RDX, 1);
            em.mov_store_mr(Width::B64, RBP, OFF_IBC_HITS as i32, RDX);
        }
        em.jmp_mem64(RCX, 8);

        let ibc_miss_off = em.code.len();
        let rel_jz = (ibc_miss_off as isize - (jz_miss as isize + 4)) as i32;
        em.code[jz_miss..jz_miss + 4].copy_from_slice(&rel_jz.to_le_bytes());
        let rel_jne = (ibc_miss_off as isize - (jne_miss as isize + 4)) as i32;
        em.code[jne_miss..jne_miss + 4].copy_from_slice(&rel_jne.to_le_bytes());
        em.mov_store_mr(Width::B64, RBP, OFF_RIP as i32, RAX);
        em.mov_r_imm32(RCX, EXIT_BRANCH);
        em.mov_store_mr(Width::B32, RBP, OFF_EXIT_REASON as i32, RCX);
        em.mov_r_imm32(RDX, 0);
        em.mov_store_mr(Width::B32, RBP, OFF_EXIT_IMM as i32, RDX);

        // --- Epilogue ---
        let epi_off = em.code.len();
        em.mov_load_rm(Width::B64, RSP, RBP, OFF_X64_HOST_SP as i32);
        for &(g, h) in &PINNED_GPRS {
            em.mov_store_mr(Width::B64, RBP, arm64_reg_offset(g), h);
        }
        em.mov_store_mr(Width::B64, RBP, arm64_reg_offset(sp_guest), R15);
        for v in 0..14u8 {
            em.movups_store_mem(RBP, arm64_xmm_offset(v), v);
        }
        match abi {
            X86HostAbi::SysV => {
                em.add_r64_imm32(RSP, 8);
                em.pop_r64(R15);
                em.pop_r64(R14);
                em.pop_r64(R13);
                em.pop_r64(R12);
                em.pop_r64(RBP);
                em.pop_r64(RBX);
            }
            X86HostAbi::Win64 => {
                for k in 0..10u8 {
                    em.movups_load_mem(6 + k, RSP, (k as i32) * 16);
                }
                em.add_r64_imm32(RSP, 168);
                em.pop_r64(R15);
                em.pop_r64(R14);
                em.pop_r64(R13);
                em.pop_r64(R12);
                em.pop_r64(RSI);
                em.pop_r64(RDI);
                em.pop_r64(RBP);
                em.pop_r64(RBX);
            }
        }
        em.emit_u8(0xC3); // RET

        // --- Emit Switch Jump Tables (rel32 offsets from table start) ---
        for st in switch_tables {
            let tbl_off = em.code.len();
            let lea_rel = (tbl_off as isize - (st.lea_disp_off as isize + 4)) as i32;
            em.code[st.lea_disp_off..st.lea_disp_off + 4].copy_from_slice(&lea_rel.to_le_bytes());
            for &tbb in &st.targets {
                let rel = (bb_offsets[tbb] as isize - tbl_off as isize) as i32;
                em.emit_bytes(&rel.to_le_bytes());
            }
        }

        // --- Patch rel32 fixups ---
        for fx in fixups {
            let dst = bb_offsets[fx.target_bb] as isize;
            let rel = (dst - (fx.disp_off as isize + 4)) as i32;
            em.code[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for fx in epi_fixups {
            let rel = (epi_off as isize - (fx.disp_off as isize + 4)) as i32;
            em.code[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for fx in ras_miss_fixups {
            let rel = (ras_miss_off as isize - (fx.disp_off as isize + 4)) as i32;
            em.code[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for fx in ibc_fixups {
            let rel = (ibc_stub_off as isize - (fx.disp_off as isize + 4)) as i32;
            em.code[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for fx in ibc_miss_fixups {
            let rel = (ibc_miss_off as isize - (fx.disp_off as isize + 4)) as i32;
            em.code[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }

        Ok(CompiledCode {
            code: em.code,
            body_entry_offset,
            leaf_bl_offset: None,
            side_table: em.side_table,
            patch_sites: em.patch_sites,
            pic_sites: em.pic_sites,
            relocs: em.relocs,
            tso_plain_loads: em.tso_plain_loads,
            ordered_loads: 0,
            addr_modes_fused: em.addr_modes_fused,
            imm_shifts_emitted: em.imm_shifts_emitted,
            licm_consts_hoisted: 0,
            ea_cse_hits: 0,
            arm64_insts_reordered: 0,
            x64_regs_remapped: remapped_count,
            vex_insts_emitted: em.vex_insts_emitted,
        })
    }
}

fn imm_fits_simm32(is64: bool, imm: u64) -> Option<i32> {
    if is64 {
        let s = imm as i64;
        (i32::MIN as i64..=i32::MAX as i64).contains(&s).then_some(s as i32)
    } else {
        Some(imm as u32 as i32)
    }
}

enum DirectMem {
    BaseDisp(u8, i32),
    Sib(u8, u8, u8, i32),
    Indirect,
}

struct X64Emitter {
    code: Vec<u8>,
    side_table: Vec<SideTableEntry>,
    patch_sites: Vec<DirectPatchSite>,
    pic_sites: Vec<PicSite>,
    reloc_range: Option<(u64, u64)>,
    relocs: Vec<AotReloc>,
    is_arm64: bool,
    /// For ARM64 guests, `true` when host x86 `CF == !ARM64_C` (after `SUBS`/`CMP`/`CCMP`/`FCMP`),
    /// `false` when host x86 `CF == ARM64_C` (after `ADDS`/`CMN`/`ANDS`/`TST`).
    arm64_cf_inverted: bool,
    has_avx2: bool,
    has_fma: bool,
    gpr_map: [Option<u8>; 32],
    xmm_map: [Option<u8>; 32],
    remap: RegRemapPlan,
    tso_plain_loads: usize,
    addr_modes_fused: usize,
    imm_shifts_emitted: usize,
    vex_insts_emitted: usize,
}

impl X64Emitter {
    fn pinned_gpr(&self, g: u8) -> Option<u8> {
        if g < 32 {
            self.gpr_map[g as usize]
        } else {
            None
        }
    }

    fn pinned_xmm(&self, v: u8) -> Option<u8> {
        if v < 32 {
            self.xmm_map[v as usize]
        } else {
            None
        }
    }

    fn emit_remap_enter(&mut self) {
        let gprs = self.remap.gpr_remaps.clone();
        for (u, h, hr) in gprs {
            self.mov_store_mr(Width::B64, RBP, arm64_reg_offset(u), hr);
            self.mov_load_rm(Width::B64, hr, RBP, arm64_reg_offset(h));
        }
        let xmms = self.remap.xmm_remaps.clone();
        for (u, h, hx) in xmms {
            self.movups_store_mem(RBP, arm64_xmm_offset(u), hx);
            self.movups_load_mem(hx, RBP, arm64_xmm_offset(h));
        }
    }

    fn emit_remap_exit(&mut self) {
        let gprs = self.remap.gpr_remaps.clone();
        for (u, h, hr) in gprs {
            self.mov_store_mr(Width::B64, RBP, arm64_reg_offset(h), hr);
            self.mov_load_rm(Width::B64, hr, RBP, arm64_reg_offset(u));
        }
        let xmms = self.remap.xmm_remaps.clone();
        for (u, h, hx) in xmms {
            self.movups_store_mem(RBP, arm64_xmm_offset(h), hx);
            self.movups_load_mem(hx, RBP, arm64_xmm_offset(u));
        }
    }

    fn load_guest_gpr(&mut self, scratch: u8, g: u8, w: Width) -> u8 {
        if let Some(hr) = self.pinned_gpr(g) {
            hr
        } else {
            self.mov_load_rm(w, scratch, RBP, arm64_reg_offset(g));
            scratch
        }
    }

    fn load_guest_gpr_into(&mut self, dst: u8, g: u8, w: Width) {
        if let Some(hr) = self.pinned_gpr(g) {
            if hr != dst {
                self.mov_rr(w.is_64(), dst, hr);
            }
        } else {
            self.mov_load_rm(w, dst, RBP, arm64_reg_offset(g));
        }
    }

    fn store_guest_gpr(&mut self, g: u8, src: u8, w: Width) {
        if let Some(hr) = self.pinned_gpr(g) {
            if w == Width::B8 || w == Width::B16 {
                // On x86_64/ARM64 partial writes only update low bits or zero-extend depending on ISA.
                self.mov_rr_width(w, hr, src);
            } else if w == Width::B32 {
                self.mov_rr(false, hr, src);
            } else if hr != src {
                self.mov_rr(true, hr, src);
            }
        } else if w == Width::B32 {
            // Zero-extend 32-bit write into 64-bit state slot.
            self.mov_rr(false, src, src);
            self.mov_store_mr(Width::B64, RBP, arm64_reg_offset(g), src);
        } else {
            self.mov_store_mr(w, RBP, arm64_reg_offset(g), src);
        }
    }

    fn load_operand(&mut self, scratch: u8, op: Operand, w: Width) -> u8 {
        match op {
            Operand::Reg(g) => self.load_guest_gpr(scratch, g, w),
            Operand::Imm(imm) => {
                if w.is_64() {
                    self.mov_r_imm64(scratch, imm);
                } else {
                    self.mov_r_imm32(scratch, imm as u32);
                }
                scratch
            }
            Operand::Mem(addr) => {
                self.emit_load_addr(w, scratch, addr);
                scratch
            }
        }
    }

    fn load_xmm(&mut self, scratch: u8, v: u8, elem: SimdElem) -> u8 {
        if let Some(hx) = self.pinned_xmm(v) {
            hx
        } else {
            let off = arm64_xmm_offset(v);
            match elem {
                SimdElem::F32 | SimdElem::I32 => self.movss_load_mem(scratch, RBP, off),
                SimdElem::F64 | SimdElem::I64 => self.movsd_load_mem(scratch, RBP, off),
                _ => self.movups_load_mem(scratch, RBP, off),
            }
            scratch
        }
    }

    fn load_xmm_src(&mut self, scratch: u8, src: XmmSrc, elem: SimdElem) -> u8 {
        match src {
            XmmSrc::Reg(v) => self.load_xmm(scratch, v, elem),
            XmmSrc::Mem(addr) => {
                self.emit_xmm_load_addr(elem, scratch, addr);
                scratch
            }
        }
    }

    fn store_xmm(&mut self, v: u8, src_hx: u8, elem: SimdElem) {
        if let Some(hx) = self.pinned_xmm(v) {
            if hx != src_hx {
                match elem {
                    SimdElem::F32 | SimdElem::I32 => self.movss_rr(hx, src_hx),
                    SimdElem::F64 | SimdElem::I64 => self.movsd_rr(hx, src_hx),
                    _ => self.movups_rr(hx, src_hx),
                }
            }
        } else {
            let off = arm64_xmm_offset(v);
            match elem {
                SimdElem::F32 | SimdElem::I32 => self.movss_store_mem(RBP, off, src_hx),
                SimdElem::F64 | SimdElem::I64 => self.movsd_store_mem(RBP, off, src_hx),
                _ => self.movups_store_mem(RBP, off, src_hx),
            }
        }
    }

    fn emit_addr(&mut self, dst: u8, addr: MemAddr) {
        if let Some(abs) = addr.abs_base {
            self.mov_r_imm64(dst, abs);
        } else {
            match (addr.base, addr.index) {
                (Some(b), Some(idx)) => {
                    let hb = self.load_guest_gpr(dst, b, Width::B64);
                    if hb != dst {
                        self.mov_rr(true, dst, hb);
                    }
                    let hi = match addr.index_ext {
                        IndexExt::None => self.load_guest_gpr(RCX, idx, Width::B64),
                        IndexExt::Uxtw => {
                            let r = self.load_guest_gpr(RCX, idx, Width::B32);
                            self.mov_rr(false, RCX, r); // zero-extend 32->64
                            RCX
                        }
                        IndexExt::Sxtw => {
                            let r = self.load_guest_gpr(RCX, idx, Width::B32);
                            self.movsxd_rr(RCX, r); // sign-extend 32->64
                            RCX
                        }
                    };
                    let sh = match addr.scale {
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => 0,
                    };
                    if sh > 0 {
                        if hi == RCX {
                            self.shift_ri(true, AluBinOp::Shl, RCX, sh);
                            self.alu_rr(true, AluBinOp::Add, dst, RCX);
                        } else {
                            self.mov_rr(true, RCX, hi);
                            self.shift_ri(true, AluBinOp::Shl, RCX, sh);
                            self.alu_rr(true, AluBinOp::Add, dst, RCX);
                        }
                    } else {
                        self.alu_rr(true, AluBinOp::Add, dst, hi);
                    }
                }
                (Some(b), None) => {
                    let hb = self.load_guest_gpr(dst, b, Width::B64);
                    if hb != dst {
                        self.mov_rr(true, dst, hb);
                    }
                }
                (None, Some(idx)) => {
                    let hi = match addr.index_ext {
                        IndexExt::None => self.load_guest_gpr(dst, idx, Width::B64),
                        IndexExt::Uxtw => {
                            let r = self.load_guest_gpr(dst, idx, Width::B32);
                            self.mov_rr(false, dst, r);
                            dst
                        }
                        IndexExt::Sxtw => {
                            let r = self.load_guest_gpr(dst, idx, Width::B32);
                            self.movsxd_rr(dst, r);
                            dst
                        }
                    };
                    if hi != dst {
                        self.mov_rr(true, dst, hi);
                    }
                    let sh = match addr.scale {
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => 0,
                    };
                    if sh > 0 {
                        self.shift_ri(true, AluBinOp::Shl, dst, sh);
                    }
                }
                (None, None) => {
                    self.mov_r_imm32(dst, 0);
                }
            }
            if addr.disp != 0 {
                if addr.disp > 0 {
                    self.add_r64_imm32(dst, addr.disp as u32);
                } else {
                    self.sub_r64_imm32(dst, addr.disp.unsigned_abs());
                }
            }
        }
        match addr.seg {
            SegBase::Fs => {
                self.mov_load_rm(Width::B64, RCX, RBP, OFF_FS_BASE as i32);
                self.alu_rr(true, AluBinOp::Add, dst, RCX);
            }
            SegBase::Gs => {
                self.mov_load_rm(Width::B64, RCX, RBP, OFF_GS_BASE as i32);
                self.alu_rr(true, AluBinOp::Add, dst, RCX);
            }
            SegBase::None => {}
        }
    }

    fn x86_cc(&mut self, cc: CondCode) -> u8 {
        if self.is_arm64 && !self.arm64_cf_inverted {
            match cc {
                CondCode::B => return 3,  // JAE (CF == 0 == ARM64 LO after ADDS/CMN/ANDS)
                CondCode::Ae => return 2, // JB  (CF == 1 == ARM64 HS after ADDS/CMN/ANDS)
                CondCode::A | CondCode::Be => {
                    self.emit_u8(0xF5); // CMC: invert CF so JA/JBE match ARM64 HI/LS
                    self.arm64_cf_inverted = true;
                }
                _ => {}
            }
        }
        cc_to_x86(cc)
    }

    fn emit_inst(&mut self, inst: &IrInst) -> Result<(), String> {
        if self.is_arm64 {
            match *inst {
                IrInst::Alu { op, set_flags: true, .. }
                | IrInst::Alu3 { op, set_flags: true, .. }
                | IrInst::Alu3Ext { op, set_flags: true, .. }
                | IrInst::Alu3Shifted { op, set_flags: true, .. }
                | IrInst::AluMem { op, set_flags: true, .. } => {
                    self.arm64_cf_inverted = op == AluBinOp::Sub;
                }
                IrInst::Cmp { .. }
                | IrInst::CmpMem { .. }
                | IrInst::XmmCmp { .. }
                | IrInst::Neg { set_flags: true, .. } => {
                    self.arm64_cf_inverted = true;
                }
                IrInst::Test { .. } | IrInst::TestMem { .. } => {
                    self.arm64_cf_inverted = false;
                }
                _ => {}
            }
        }
        match *inst {
            IrInst::GuestPc(va) => {
                self.side_table.push(SideTableEntry {
                    host_offset: self.code.len() as u32,
                    guest_pc: va,
                });
            }
            IrInst::Nop => self.emit_u8(0x90),
            IrInst::Fence => self.emit_bytes(&[0x0F, 0xAE, 0xF0]), // MFENCE
            IrInst::ReadSysReg { dst, sys } => {
                let off = match sys {
                    SysReg::TpidrEl0 => OFF_TPIDR_EL0,
                    SysReg::TpidrroEl0 => OFF_TPIDRRO_EL0,
                };
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                self.mov_load_rm(Width::B64, d_hr, RBP, off as i32);
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, Width::B64);
                }
            }
            IrInst::Mov { dst, src, width } => {
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                match src {
                    Operand::Imm(imm) => {
                        if width.is_64() {
                            self.mov_r_imm64(d_hr, imm);
                        } else {
                            self.mov_r_imm32(d_hr, imm as u32);
                        }
                    }
                    Operand::Reg(s) => {
                        let s_hr = self.load_guest_gpr(RCX, s, width);
                        if d_hr != s_hr {
                            self.mov_rr_width(width, d_hr, s_hr);
                        } else if width == Width::B32 {
                            self.mov_rr(false, d_hr, d_hr);
                        }
                    }
                    Operand::Mem(addr) => {
                        self.emit_load_addr(width, d_hr, addr);
                    }
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::MovZx {
                dst,
                src,
                src_width,
            } => {
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                match src {
                    Operand::Mem(addr) => {
                        self.tso_plain_loads += 1;
                        match src_width {
                            Width::B8 => self.emit_movzx_addr(true, false, d_hr, addr),
                            Width::B16 => self.emit_movzx_addr(true, true, d_hr, addr),
                            Width::B32 => {
                                self.tso_plain_loads -= 1;
                                self.emit_load_addr(Width::B32, d_hr, addr);
                            }
                            Width::B64 => {
                                self.tso_plain_loads -= 1;
                                self.emit_load_addr(Width::B64, d_hr, addr);
                            }
                        }
                    }
                    Operand::Reg(s) => {
                        let s_hr = self.load_guest_gpr(RCX, s, src_width);
                        match src_width {
                            Width::B8 => self.movzx_rr(true, false, d_hr, s_hr),
                            Width::B16 => self.movzx_rr(true, true, d_hr, s_hr),
                            Width::B32 => self.mov_rr(false, d_hr, s_hr),
                            Width::B64 => self.mov_rr(true, d_hr, s_hr),
                        }
                    }
                    Operand::Imm(imm) => {
                        self.mov_r_imm64(d_hr, imm);
                    }
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, Width::B64);
                }
            }
            IrInst::MovSx {
                dst,
                src,
                src_width,
                dst_width,
            } => {
                let is64 = dst_width.is_64();
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                if let Operand::Mem(addr) = src {
                    if self.emit_movsx_addr(is64, src_width, d_hr, addr) {
                        if self.pinned_gpr(dst).is_none() {
                            self.store_guest_gpr(dst, d_hr, dst_width);
                        }
                        return Ok(());
                    }
                }
                let s_hr = self.load_operand(RCX, src, src_width);
                match src_width {
                    Width::B8 => self.movsx_rr(is64, 0, d_hr, s_hr),
                    Width::B16 => self.movsx_rr(is64, 1, d_hr, s_hr),
                    Width::B32 if is64 => self.movsxd_rr(d_hr, s_hr),
                    Width::B32 => self.mov_rr(false, d_hr, s_hr),
                    Width::B64 => self.mov_rr(true, d_hr, s_hr),
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, dst_width);
                }
            }
            IrInst::Lea { dst, addr, width } => {
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                match self.resolve_direct_mem(addr) {
                    DirectMem::BaseDisp(hb, disp) => self.lea_disp(d_hr, hb, disp),
                    DirectMem::Sib(hb, hi, scale, disp) => self.lea_sib(d_hr, hb, hi, scale, disp),
                    DirectMem::Indirect => self.emit_addr(d_hr, addr),
                }
                self.addr_modes_fused += 1;
                if !width.is_64() {
                    self.mov_rr(false, d_hr, d_hr);
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Alu {
                op,
                dst,
                src,
                width,
                ..
            } => {
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                self.emit_alu_into(op, d_hr, src, width);
                if self.pinned_gpr(dst).is_none() || matches!(width, Width::B8 | Width::B16) {
                    self.store_guest_gpr(dst, d_hr, width);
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
                let is64 = width.is_64();
                // 1-ins x86_64 LEA fast path for non-flag ADD/SUB Rd, Rn, imm32!
                if !set_flags && matches!(op, AluBinOp::Add | AluBinOp::Sub) && is64 {
                    if let Operand::Imm(imm) = rhs {
                        let simm_opt = if op == AluBinOp::Add {
                            let s = imm as i64;
                            (i32::MIN as i64..=i32::MAX as i64).contains(&s).then_some(s as i32)
                        } else {
                            let s = (imm as i64).checked_neg();
                            s.filter(|&v| (i32::MIN as i64..=i32::MAX as i64).contains(&v)).map(|v| v as i32)
                        };
                        if let Some(simm) = simm_opt {
                            let l_hr = self.load_guest_gpr(RCX, lhs, Width::B64);
                            let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                            // Always use LEA so non-flag ADD/SUB never clobbers EFLAGS across sched reordering.
                            self.lea_disp(d_hr, l_hr, simm);
                            if self.pinned_gpr(dst).is_none() {
                                self.store_guest_gpr(dst, d_hr, Width::B64);
                            }
                            return Ok(());
                        }
                    }
                }
                // In ARM64, dst == 31 with set_flags means XZR (discard), NOT SP (R15)!
                let discard_dst = self.is_arm64 && dst == 31 && set_flags;
                // Immediate fast path for 32/64-bit Add/Sub/And/Or/Xor.
                if matches!(width, Width::B32 | Width::B64)
                    && matches!(
                        op,
                        AluBinOp::Add | AluBinOp::Sub | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor
                    )
                {
                    if let Operand::Imm(imm) = rhs {
                        if let Some(simm) = imm_fits_simm32(is64, imm) {
                            let l_hr = self.load_guest_gpr(RDX, lhs, width);
                            let d_hr = if discard_dst {
                                RAX
                            } else {
                                self.pinned_gpr(dst).unwrap_or(RAX)
                            };
                            if d_hr != l_hr {
                                self.mov_rr(is64, d_hr, l_hr);
                            }
                            self.alu_ri(is64, op, d_hr, simm);
                            if !discard_dst && self.pinned_gpr(dst).is_none() {
                                self.store_guest_gpr(dst, d_hr, width);
                            }
                            return Ok(());
                        }
                    }
                }
                // Safe against dst == rhs aliasing by staging lhs in RAX when needed.
                let r_hr = self.load_operand(RCX, rhs, width);
                let l_hr = self.load_guest_gpr(RDX, lhs, width);
                let d_hr = if discard_dst {
                    RAX
                } else {
                    self.pinned_gpr(dst).unwrap_or(RAX)
                };
                // BMI2 3-operand variable shift (SHLX/SHRX/SARX): no mov, no RCX constraint, flag-clean!
                if self.has_avx2
                    && !set_flags
                    && !discard_dst
                    && matches!(width, Width::B32 | Width::B64)
                    && matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar)
                    && matches!(rhs, Operand::Reg(_))
                {
                    match op {
                        AluBinOp::Shl => self.shlx_rrr(is64, d_hr, l_hr, r_hr),
                        AluBinOp::Shr => self.shrx_rrr(is64, d_hr, l_hr, r_hr),
                        AluBinOp::Sar => self.sarx_rrr(is64, d_hr, l_hr, r_hr),
                        _ => unreachable!(),
                    }
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                    return Ok(());
                }
                if !set_flags
                    && op == AluBinOp::Add
                    && matches!(width, Width::B32 | Width::B64)
                    && d_hr != l_hr
                    && d_hr != r_hr
                    && r_hr != RSP
                    && l_hr != RSP
                {
                    self.lea_sib_w(is64, d_hr, l_hr, r_hr, 1, 0);
                    if !(self.is_arm64 && dst == 31 && set_flags)
                        && self.pinned_gpr(dst).is_none()
                    {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                    return Ok(());
                }
                if !discard_dst
                    && d_hr == r_hr
                    && matches!(
                        op,
                        AluBinOp::Add
                            | AluBinOp::And
                            | AluBinOp::Or
                            | AluBinOp::Xor
                            | AluBinOp::Mul
                    )
                {
                    self.alu_rr(is64, op, d_hr, l_hr);
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                    return Ok(());
                }
                let work = if d_hr == r_hr { RAX } else { d_hr };
                if work != l_hr {
                    self.mov_rr(is64, work, l_hr);
                }
                if matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar) {
                    if let Operand::Imm(imm) = rhs {
                        self.imm_shifts_emitted += 1;
                        self.shift_ri(is64, op, work, imm as u8);
                    } else {
                        if r_hr != RCX {
                            self.mov_rr(false, RCX, r_hr);
                        }
                        self.shift_rcl(is64, op, work);
                    }
                } else {
                    self.alu_rr(is64, op, work, r_hr);
                }
                if work != d_hr {
                    self.mov_rr(is64, d_hr, work);
                }
                if !(self.is_arm64 && dst == 31 && set_flags) {
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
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
                let bits = if is64 { 64u8 } else { 32u8 };
                let amt = shift_amt & (bits - 1);
                if !(self.is_arm64 && (dst == 31 || lhs == 31 || rhs == 31)) {
                    let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                    let l_hr = self.load_guest_gpr(RDX, lhs, width);
                    if amt == 0 && !invert_rhs {
                        let r_hr = self.load_guest_gpr(RCX, rhs, width);
                        if !set_flags
                            && op == AluBinOp::Add
                            && matches!(width, Width::B32 | Width::B64)
                            && d_hr != l_hr
                            && d_hr != r_hr
                            && r_hr != RSP
                            && l_hr != RSP
                        {
                            self.lea_sib_w(is64, d_hr, l_hr, r_hr, 1, 0);
                        } else if d_hr == r_hr
                            && matches!(
                                op,
                                AluBinOp::Add
                                    | AluBinOp::And
                                    | AluBinOp::Or
                                    | AluBinOp::Xor
                                    | AluBinOp::Mul
                            )
                        {
                            self.alu_rr(is64, op, d_hr, l_hr);
                        } else {
                            let work = if d_hr == r_hr { RAX } else { d_hr };
                            if work != l_hr {
                                self.mov_rr(is64, work, l_hr);
                            }
                            self.alu_rr(is64, op, work, r_hr);
                            if work != d_hr {
                                self.mov_rr(is64, d_hr, work);
                            }
                        }
                    } else if shift == ShiftKind::Lsl
                        && (1..=3).contains(&amt)
                        && !invert_rhs
                        && !set_flags
                        && op == AluBinOp::Add
                        && matches!(width, Width::B32 | Width::B64)
                        && l_hr != RSP
                    {
                        let r_hr = self.load_guest_gpr(RCX, rhs, width);
                        if r_hr != RSP {
                            self.lea_sib_w(is64, d_hr, l_hr, r_hr, 1 << amt, 0);
                        } else {
                            self.load_guest_gpr_into(RCX, rhs, width);
                            self.shift_ri(is64, AluBinOp::Shl, RCX, amt);
                            if d_hr != l_hr {
                                self.mov_rr(is64, d_hr, l_hr);
                            }
                            self.alu_rr(is64, op, d_hr, RCX);
                        }
                    } else if self.has_avx2
                        && op == AluBinOp::And
                        && invert_rhs
                        && amt == 0
                        && !set_flags
                        && matches!(width, Width::B32 | Width::B64)
                    {
                        let r_hr = self.load_guest_gpr(RCX, rhs, width);
                        self.andn_rrr(is64, d_hr, r_hr, l_hr);
                    } else if self.has_avx2
                        && shift == ShiftKind::Ror
                        && amt != 0
                        && !invert_rhs
                    {
                        let r_hr = self.load_guest_gpr(RCX, rhs, width);
                        self.rorx_ri(is64, RCX, r_hr, amt);
                        if d_hr != l_hr {
                            self.mov_rr(is64, d_hr, l_hr);
                        }
                        self.alu_rr(is64, op, d_hr, RCX);
                    } else {
                        self.load_guest_gpr_into(RCX, rhs, width);
                        if amt != 0 {
                            match shift {
                                ShiftKind::Lsl => self.shift_ri(is64, AluBinOp::Shl, RCX, amt),
                                ShiftKind::Lsr => self.shift_ri(is64, AluBinOp::Shr, RCX, amt),
                                ShiftKind::Asr => self.shift_ri(is64, AluBinOp::Sar, RCX, amt),
                                ShiftKind::Ror => {
                                    self.rex(is64, 1, RCX, false);
                                    self.emit_bytes(&[0xC1, modrm(3, 1, RCX), amt]);
                                }
                            }
                        }
                        if invert_rhs {
                            self.not_r(is64, RCX);
                        }
                        if d_hr != l_hr {
                            self.mov_rr(is64, d_hr, l_hr);
                        }
                        self.alu_rr(is64, op, d_hr, RCX);
                    }
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                    return Ok(());
                }
                // Fallback handling ARM64 XZR (reg 31).
                if self.is_arm64 && rhs == 31 {
                    self.mov_r_imm32(RCX, 0);
                } else {
                    self.load_guest_gpr_into(RCX, rhs, width);
                }
                if amt != 0 {
                    match shift {
                        ShiftKind::Lsl => self.shift_ri(is64, AluBinOp::Shl, RCX, amt),
                        ShiftKind::Lsr => self.shift_ri(is64, AluBinOp::Shr, RCX, amt),
                        ShiftKind::Asr => self.shift_ri(is64, AluBinOp::Sar, RCX, amt),
                        ShiftKind::Ror => {
                            self.rex(is64, 1, RCX, false);
                            self.emit_bytes(&[0xC1, modrm(3, 1, RCX), amt]);
                        }
                    }
                }
                if invert_rhs {
                    self.not_r(is64, RCX);
                }
                // Stage lhs into RAX (0 if ARM64 XZR).
                if self.is_arm64 && lhs == 31 {
                    self.mov_r_imm32(RAX, 0);
                } else {
                    self.load_guest_gpr_into(RAX, lhs, width);
                }
                self.alu_rr(is64, op, RAX, RCX);
                if !(self.is_arm64 && dst == 31) {
                    self.store_guest_gpr(dst, RAX, width);
                } else if !set_flags {
                    // unreachable if lifted cleanly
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
                // Load true/false candidates WITHOUT clobbering EFLAGS (mov imm32=0, NOT xor!).
                if self.is_arm64 && t_reg == 31 {
                    self.mov_r_imm32(RAX, 0);
                } else {
                    self.load_guest_gpr_into(RAX, t_reg, width);
                }
                if self.is_arm64 && f_reg == 31 {
                    self.mov_r_imm32(RDX, 0);
                } else {
                    self.load_guest_gpr_into(RDX, f_reg, width);
                }
                // Apply f_op without touching EFLAGS!
                match f_op {
                    CondSelOp::Plain => {}
                    CondSelOp::Inc => {
                        if is64 {
                            self.lea_disp(RDX, RDX, 1);
                        } else {
                            self.emit_bytes(&[0x8D, modrm(1, RDX, RDX), 1]);
                        }
                    }
                    CondSelOp::Inv => self.not_r(is64, RDX),
                    CondSelOp::Neg => {
                        self.not_r(is64, RDX);
                        if is64 {
                            self.lea_disp(RDX, RDX, 1);
                        } else {
                            self.emit_bytes(&[0x8D, modrm(1, RDX, RDX), 1]);
                        }
                    }
                }
                let xcc = self.x86_cc(cc);
                self.cmovcc_rr(is64, xcc, RDX, RAX);
                if !(self.is_arm64 && dst == 31) {
                    self.store_guest_gpr(dst, RDX, width);
                }
            }
            IrInst::Msub {
                dst,
                mul_lhs,
                mul_rhs,
                minuend,
                width,
            } => {
                let is64 = width.is_64();
                self.load_guest_gpr_into(RAX, mul_lhs, width);
                let r_hr = self.load_guest_gpr(RCX, mul_rhs, width);
                self.alu_rr(is64, AluBinOp::Mul, RAX, r_hr);
                if self.is_arm64 && minuend == 31 {
                    self.mov_r_imm32(RDX, 0);
                } else {
                    self.load_guest_gpr_into(RDX, minuend, width);
                }
                self.alu_rr(is64, AluBinOp::Sub, RDX, RAX);
                self.store_guest_gpr(dst, RDX, width);
            }
            IrInst::MulHigh {
                dst,
                lhs,
                rhs,
                signed,
            } => {
                self.load_guest_gpr_into(RAX, lhs, Width::B64);
                self.load_guest_gpr_into(RCX, rhs, Width::B64);
                let ext = if signed { 5 } else { 4 };
                self.rex(true, ext, RCX, false);
                self.emit_bytes(&[0xF7, modrm(3, ext, RCX)]);
                self.store_guest_gpr(dst, RDX, Width::B64);
            }
            IrInst::Div3 {
                dst,
                lhs,
                rhs,
                width,
                signed,
            } => {
                let is64 = width.is_64();
                self.load_guest_gpr_into(RAX, lhs, width);
                self.load_guest_gpr_into(RCX, rhs, width);
                if signed {
                    if is64 {
                        self.emit_bytes(&[0x48, 0x99]); // CQO
                    } else {
                        self.emit_u8(0x99); // CDQ
                    }
                    self.rex(is64, 7, RCX, false);
                    self.emit_bytes(&[0xF7, modrm(3, 7, RCX)]); // IDIV
                } else {
                    self.mov_r_imm32(RDX, 0);
                    self.rex(is64, 6, RCX, false);
                    self.emit_bytes(&[0xF7, modrm(3, 6, RCX)]); // DIV
                }
                self.store_guest_gpr(dst, RAX, width);
            }
            IrInst::AluMem {
                op,
                dst_mem,
                src,
                width,
                ..
            } => {
                self.emit_addr(RDX, dst_mem);
                self.mov_load_rm(width, RAX, RDX, 0);
                self.emit_alu_into(op, RAX, src, width);
                self.mov_store_mr(width, RDX, 0, RAX);
            }
            IrInst::Neg { dst, width, .. } => {
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                self.neg_r(width.is_64(), d_hr);
                if self.pinned_gpr(dst).is_none() || matches!(width, Width::B8 | Width::B16) {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Not { dst, width } => {
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                self.not_r(width.is_64(), d_hr);
                if self.pinned_gpr(dst).is_none() || matches!(width, Width::B8 | Width::B16) {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::CMov {
                cc,
                dst,
                src,
                width,
            } => {
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                let s_hr = self.load_operand(RCX, src, width);
                let xcc = self.x86_cc(cc);
                self.cmovcc_rr(width.is_64(), xcc, d_hr, s_hr);
                if self.pinned_gpr(dst).is_none() || matches!(width, Width::B8 | Width::B16) {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::SetCc { cc, dst } => {
                let d_hr = self.load_guest_gpr(RAX, dst, Width::B64);
                let xcc = self.x86_cc(cc);
                self.setcc_r8(xcc, d_hr);
                self.store_guest_gpr(dst, d_hr, Width::B64);
            }
            IrInst::SetCcMem { cc, dst_mem } => {
                let xcc = self.x86_cc(cc);
                self.setcc_r8(xcc, RAX);
                self.emit_store_addr(Width::B8, dst_mem, RAX);
            }
            IrInst::RotateMem {
                dst_mem,
                count,
                width,
                left,
            } => {
                let is64 = width.is_64();
                let bits = (width.bytes() * 8) as u8;
                self.emit_load_addr(width, RAX, dst_mem);
                let sub = if left { 0 } else { 1 };
                match count {
                    Operand::Imm(imm) => {
                        let m = (imm as u8) & (bits - 1);
                        if m != 0 {
                            match width {
                                Width::B8 => self.emit_bytes(&[0xC0, modrm(3, sub, RAX), m]),
                                Width::B16 => self.emit_bytes(&[0x66, 0xC1, modrm(3, sub, RAX), m]),
                                Width::B32 | Width::B64 => {
                                    self.rex(is64, sub, RAX, false);
                                    self.emit_bytes(&[0xC1, modrm(3, sub, RAX), m]);
                                }
                            }
                        }
                    }
                    other => {
                        let c_hr = self.load_operand(RCX, other, width);
                        if c_hr != RCX {
                            self.mov_rr(false, RCX, c_hr);
                        }
                        match width {
                            Width::B8 => self.emit_bytes(&[0xD2, modrm(3, sub, RAX)]),
                            Width::B16 => self.emit_bytes(&[0x66, 0xD3, modrm(3, sub, RAX)]),
                            Width::B32 | Width::B64 => {
                                self.rex(is64, sub, RAX, false);
                                self.emit_bytes(&[0xD3, modrm(3, sub, RAX)]);
                            }
                        }
                    }
                }
                self.emit_store_addr(width, dst_mem, RAX);
            }
            IrInst::Cmp { lhs, rhs, width } => {
                let is64 = width.is_64();
                let l_hr = self.load_guest_gpr(RAX, lhs, width);
                if matches!(width, Width::B32 | Width::B64) {
                    if let Operand::Imm(imm) = rhs {
                        if let Some(simm) = imm_fits_simm32(is64, imm) {
                            self.cmp_ri(is64, l_hr, simm);
                            return Ok(());
                        }
                    }
                }
                let r_hr = self.load_operand(RCX, rhs, width);
                self.cmp_rr(is64, l_hr, r_hr);
            }
            IrInst::CmpMem {
                lhs_mem,
                rhs,
                width,
                ..
            } => {
                self.emit_addr(RDX, lhs_mem);
                self.mov_load_rm(width, RAX, RDX, 0);
                let r_hr = self.load_operand(RCX, rhs, width);
                self.cmp_rr(width.is_64(), RAX, r_hr);
            }
            IrInst::Test { lhs, rhs, width } => {
                let is64 = width.is_64();
                let l_hr = self.load_guest_gpr(RAX, lhs, width);
                if matches!(width, Width::B32 | Width::B64) {
                    if let Operand::Imm(imm) = rhs {
                        if let Some(simm) = imm_fits_simm32(is64, imm) {
                            self.test_ri(is64, l_hr, simm);
                            return Ok(());
                        }
                    }
                }
                let r_hr = self.load_operand(RCX, rhs, width);
                self.test_rr(is64, l_hr, r_hr);
            }
            IrInst::TestMem {
                lhs_mem,
                rhs,
                width,
                ..
            } => {
                self.emit_addr(RDX, lhs_mem);
                self.mov_load_rm(width, RAX, RDX, 0);
                let r_hr = self.load_operand(RCX, rhs, width);
                self.test_rr(width.is_64(), RAX, r_hr);
            }
            IrInst::BitTest { src, bit, width } => {
                let is64 = width.is_64();
                let s_hr = self.load_operand(RAX, src, width);
                if let Operand::Imm(imm) = bit {
                    self.rex(is64, 4, s_hr, false);
                    self.emit_bytes(&[0x0F, 0xBA, modrm(3, 4, s_hr), imm as u8]);
                } else {
                    let b_hr = self.load_operand(RCX, bit, width);
                    self.rex(is64, b_hr, s_hr, false);
                    self.emit_bytes(&[0x0F, 0xA3, modrm(3, b_hr, s_hr)]);
                }
            }
            IrInst::Bswap { dst, width } => {
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                self.bswap_r(width.is_64(), d_hr);
                if self.pinned_gpr(dst).is_none() || matches!(width, Width::B8 | Width::B16) {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Madd {
                dst,
                mul_lhs,
                mul_rhs,
                addend,
                width,
            } => {
                let is64 = width.is_64();
                self.load_guest_gpr_into(RAX, mul_lhs, width);
                let r_hr = self.load_guest_gpr(RCX, mul_rhs, width);
                self.alu_rr(is64, AluBinOp::Mul, RAX, r_hr);
                let a_hr = self.load_guest_gpr(RDX, addend, width);
                self.alu_rr(is64, AluBinOp::Add, RAX, a_hr);
                self.store_guest_gpr(dst, RAX, width);
            }
            IrInst::Load {
                dst,
                addr,
                width,
                order,
            } => {
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                self.emit_load_addr(width, d_hr, addr);
                if order == MemOrder::SeqCst {
                    self.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Store {
                addr,
                src,
                width,
                order,
            } => {
                // Use RAX (not RCX) because emit_addr(RDX, addr) clobbers RCX for indexed/extended addresses.
                let s_hr = self.load_operand(RAX, src, width);
                self.emit_store_addr(width, addr, s_hr);
                if order == MemOrder::SeqCst {
                    self.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                }
            }
            IrInst::StoreHighByte {
                addr,
                src_base,
                order,
            } => {
                let s_hr = self.load_guest_gpr(RAX, src_base, Width::B32);
                if s_hr != RAX {
                    self.mov_rr(false, RAX, s_hr);
                }
                self.emit_bytes(&[0xC1, 0xE8, 0x08]); // shr eax, 8
                self.emit_store_addr(Width::B8, addr, RAX);
                if order == MemOrder::SeqCst {
                    self.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                }
            }
            IrInst::LoadPostIdx {
                dst,
                base,
                delta,
                width,
            } => {
                let b_hr = self.load_guest_gpr(RDX, base, Width::B64);
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                self.tso_plain_loads += 1;
                self.mov_load_rm(width, d_hr, b_hr, 0);
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
                let b_hr2 = self.load_guest_gpr(RDX, base, Width::B64);
                self.lea_disp(b_hr2, b_hr2, delta as i32); // flag-preserving post-index increment
                if self.pinned_gpr(base).is_none() {
                    self.store_guest_gpr(base, b_hr2, Width::B64);
                }
            }
            IrInst::StorePostIdx {
                base,
                src,
                delta,
                width,
            } => {
                let s_hr = self.load_operand(RCX, src, width);
                let b_hr = self.load_guest_gpr(RDX, base, Width::B64);
                self.mov_store_mr(width, b_hr, 0, s_hr);
                self.lea_disp(b_hr, b_hr, delta as i32); // flag-preserving post-index increment
                if self.pinned_gpr(base).is_none() {
                    self.store_guest_gpr(base, b_hr, Width::B64);
                }
            }
            IrInst::BitScan {
                dst,
                src,
                width,
                reverse,
                count_zeros,
            } => {
                let is64 = width.is_64();
                let s_hr = self.load_operand(RCX, src, width);
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                if reverse && count_zeros {
                    // LZCNT (F3 0F BD)
                    self.emit_u8(0xF3);
                    self.rex(is64, d_hr, s_hr, false);
                    self.emit_bytes(&[0x0F, 0xBD, modrm(3, d_hr, s_hr)]);
                } else if !reverse {
                    // BSF (0F BC)
                    self.rex(is64, d_hr, s_hr, false);
                    self.emit_bytes(&[0x0F, 0xBC, modrm(3, d_hr, s_hr)]);
                } else {
                    // BSR (0F BD)
                    self.rex(is64, d_hr, s_hr, false);
                    self.emit_bytes(&[0x0F, 0xBD, modrm(3, d_hr, s_hr)]);
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Rotate {
                dst,
                count,
                width,
                left,
            } => {
                let is64 = width.is_64();
                let bits = (width.bytes() * 8) as u8;
                let d_hr = self.load_guest_gpr(RAX, dst, width);
                let sub = if left { 0 } else { 1 };
                match count {
                    Operand::Imm(imm) => {
                        let m = (imm as u8) & (bits - 1);
                        if m != 0 {
                            match width {
                                Width::B8 => self.emit_bytes(&[0xC0, modrm(3, sub, d_hr), m]),
                                Width::B16 => self.emit_bytes(&[0x66, 0xC1, modrm(3, sub, d_hr), m]),
                                Width::B32 | Width::B64 => {
                                    self.rex(is64, sub, d_hr, false);
                                    self.emit_bytes(&[0xC1, modrm(3, sub, d_hr), m]);
                                }
                            }
                        } else if width == Width::B32 && self.pinned_gpr(dst).is_some() {
                            self.mov_rr(false, d_hr, d_hr);
                        }
                    }
                    other => {
                        let c_hr = self.load_operand(RCX, other, width);
                        if c_hr != RCX {
                            self.mov_rr(false, RCX, c_hr);
                        }
                        match width {
                            Width::B8 => self.emit_bytes(&[0xD2, modrm(3, sub, d_hr)]),
                            Width::B16 => self.emit_bytes(&[0x66, 0xD3, modrm(3, sub, d_hr)]),
                            Width::B32 | Width::B64 => {
                                self.rex(is64, sub, d_hr, false);
                                self.emit_bytes(&[0xD3, modrm(3, sub, d_hr)]);
                            }
                        }
                    }
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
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
                let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                let bits = if is64 { 64u8 } else { 32u8 };
                let m = count & (bits - 1);
                if self.has_avx2 && !left && m != 0 {
                    let s_hr = self.load_guest_gpr(RCX, src, width);
                    self.rorx_ri(is64, d_hr, s_hr, m);
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                    return Ok(());
                }
                self.load_guest_gpr_into(d_hr, src, width);
                if m != 0 {
                    let sub = if left { 0 } else { 1 };
                    self.rex(is64, sub, d_hr, false);
                    self.emit_bytes(&[0xC1, modrm(3, sub, d_hr), m]);
                } else if width == Width::B32 && self.pinned_gpr(dst).is_some() {
                    self.mov_rr(false, d_hr, d_hr);
                }
                if self.pinned_gpr(dst).is_none() {
                    self.store_guest_gpr(dst, d_hr, width);
                }
            }
            IrInst::Xchg { a, b, width } => {
                self.load_guest_gpr_into(RAX, a, width);
                self.load_guest_gpr_into(RCX, b, width);
                self.store_guest_gpr(a, RCX, width);
                self.store_guest_gpr(b, RAX, width);
            }
            IrInst::SignExtendA { width } => {
                self.load_guest_gpr_into(RAX, REG_RAX, width);
                if width.is_64() {
                    self.emit_bytes(&[0x48, 0x99]); // CQO
                } else {
                    self.emit_u8(0x99); // CDQ
                }
                self.store_guest_gpr(REG_RDX, RDX, width);
            }
            // --- SSE2 / Scalar FP & 128-bit SIMD ---
            IrInst::XmmMov { dst, src, elem } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match src {
                    XmmSrc::Reg(s) => {
                        let s_hx = self.load_xmm(XSCR1, s, elem);
                        if elem == SimdElem::I64 {
                            self.sse_rr(Some(0xF3), 0x7E, d_hx, s_hx); // MOVQ d, s (zeroes hi64)
                        } else if d_hx != s_hx {
                            match elem {
                                SimdElem::F32 | SimdElem::I32 => self.movss_rr(d_hx, s_hx),
                                SimdElem::F64 => self.movsd_rr(d_hx, s_hx),
                                _ => self.movups_rr(d_hx, s_hx),
                            }
                        }
                    }
                    XmmSrc::Mem(addr) => {
                        self.emit_xmm_load_addr(elem, d_hx, addr);
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    let store_elem = if elem == SimdElem::I64 || matches!(src, XmmSrc::Mem(_)) {
                        SimdElem::Bits128
                    } else {
                        elem
                    };
                    self.store_xmm(dst, d_hx, store_elem);
                }
            }
            IrInst::XmmStore { addr, src, elem } => {
                let s_hx = self.load_xmm(XSCR0, src, elem);
                self.emit_xmm_store_addr(elem, addr, s_hx);
            }
            IrInst::XmmFpBin {
                op,
                dst,
                src,
                elem,
                packed,
            } => {
                let load_elem = if packed { SimdElem::Bits128 } else { elem };
                let d_hx = self.load_xmm(XSCR0, dst, load_elem);
                let s_hx = self.load_xmm_src(XSCR1, src, load_elem);
                let is_f64 = matches!(elem, SimdElem::F64);
                let prefix = match (packed, is_f64) {
                    (false, false) => Some(0xF3), // ss
                    (false, true) => Some(0xF2),  // sd
                    (true, false) => None,        // ps
                    (true, true) => Some(0x66),   // pd
                };
                let opc = match op {
                    FpBinOp::Add => 0x58,
                    FpBinOp::Sub => 0x5C,
                    FpBinOp::Mul => 0x59,
                    FpBinOp::Div => 0x5E,
                };
                self.sse_rr(prefix, opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, if packed { SimdElem::Bits128 } else { elem });
                }
            }
            IrInst::XmmShiftBytesRight { dst, bytes } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                self.emit_u8(0x66);
                self.rex(false, 3, d_hx, false);
                self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, d_hx), bytes]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmShiftBytesLeft { dst, bytes } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                self.emit_u8(0x66);
                self.rex(false, 7, d_hx, false);
                self.emit_bytes(&[0x0F, 0x73, modrm(3, 7, d_hx), bytes]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmUmaxB { dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0xDE, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmMulUdq { dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0xF4, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPmaddwd { dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0xF5, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPackSsDw { dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0x6B, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPmulhw { dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0xE5, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPinsrw { dst, src, imm8 } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hr = self.load_operand(RAX, src, Width::B16);
                self.emit_bytes(&[0x66]);
                self.rex(false, d_hx, s_hr, false);
                self.emit_bytes(&[0x0F, 0xC4, modrm(3, d_hx, s_hr), imm8 & 7]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPextrw {
                dst_gpr,
                src_xmm,
                imm8,
            } => {
                let s_hx = self.load_xmm(XSCR0, src_xmm, SimdElem::Bits128);
                let d_hr = self.pinned_gpr(dst_gpr).unwrap_or(RAX);
                self.emit_bytes(&[0x66]);
                self.rex(false, d_hr, s_hx, false);
                self.emit_bytes(&[0x0F, 0xC5, modrm(3, d_hr, s_hx), imm8 & 7]);
                if self.pinned_gpr(dst_gpr).is_none() {
                    self.store_guest_gpr(dst_gpr, d_hr, Width::B64);
                }
            }
            IrInst::XmmShufps { dst, src, imm8 } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(None, 0xC6, d_hx, s_hx);
                self.emit_bytes(&[imm8]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCvttps2dq { dst, src } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0xF3), 0x5B, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmFpMinMaxP {
                dst,
                src,
                elem,
                is_max,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let prefix = if matches!(elem, SimdElem::F64) {
                    Some(0x66)
                } else {
                    None
                };
                let opc = if is_max { 0x5F } else { 0x5D };
                self.sse_rr(prefix, opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCmpScalar {
                dst,
                src,
                elem,
                pred,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, elem);
                let prefix = if matches!(elem, SimdElem::F64) {
                    Some(0xF2)
                } else {
                    Some(0xF3)
                };
                self.sse_rr(prefix, 0xC2, d_hx, s_hx);
                self.emit_u8(pred & 7);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmSqrtP { dst, src, elem } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let is_f64 = matches!(elem, SimdElem::F64);
                self.sse_rr(if is_f64 { Some(0x66) } else { None }, 0x51, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmSqrt { dst, src, elem } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let s_hx = self.load_xmm_src(XSCR1, src, elem);
                let prefix = if matches!(elem, SimdElem::F64) {
                    Some(0xF2)
                } else {
                    Some(0xF3)
                };
                self.sse_rr(prefix, 0x51, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, elem);
                }
            }
            IrInst::XmmFpMinMax {
                dst,
                src,
                elem,
                is_max,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, elem);
                let s_hx = self.load_xmm_src(XSCR1, src, elem);
                let prefix = if matches!(elem, SimdElem::F64) {
                    Some(0xF2)
                } else {
                    Some(0xF3)
                };
                let opc = if is_max { 0x5F } else { 0x5D }; // MAXSD/MAXSS or MINSD/MINSS
                self.sse_rr(prefix, opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, elem);
                }
            }
            IrInst::XmmCmp { lhs, rhs, elem } => {
                let l_hx = self.load_xmm(XSCR0, lhs, elem);
                let r_hx = self.load_xmm_src(XSCR1, rhs, elem);
                let prefix = if matches!(elem, SimdElem::F64) {
                    Some(0x66)
                } else {
                    None
                };
                self.sse_rr(prefix, 0x2E, l_hx, r_hx); // UCOMISD / UCOMISS
            }
            IrInst::XmmIntBin {
                dst,
                src,
                elem,
                is_sub,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let opc = match (is_sub, elem) {
                    (false, SimdElem::I8) => 0xFC,
                    (false, SimdElem::I16) => 0xFD,
                    (false, SimdElem::I32) => 0xFE,
                    (false, _) => 0xD4,
                    (true, SimdElem::I8) => 0xF8,
                    (true, SimdElem::I16) => 0xF9,
                    (true, SimdElem::I32) => 0xFA,
                    (true, _) => 0xFB,
                };
                self.sse_rr(Some(0x66), opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmBit { op, dst, src } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let opc = match op {
                    SimdBitOp::And => 0xDB,    // PAND
                    SimdBitOp::Or => 0xEB,     // POR
                    SimdBitOp::Xor => 0xEF,    // PXOR
                    SimdBitOp::AndNot => 0xDF, // PANDN: dst = (!dst) & src
                };
                self.sse_rr(Some(0x66), opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPshufd { dst, src, imm8 } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0x70, d_hx, s_hx);
                self.emit_u8(imm8);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCmpEq {
                dst,
                src,
                elem_size,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let opc = match elem_size {
                    Width::B8 => 0x74,
                    Width::B16 => 0x75,
                    _ => 0x76,
                };
                self.sse_rr(Some(0x66), opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCmpGt {
                dst,
                src,
                elem_size,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let opc = match elem_size {
                    Width::B8 => 0x64,
                    Width::B16 => 0x65,
                    _ => 0x66,
                };
                self.sse_rr(Some(0x66), opc, d_hx, s_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCmpEqZero {
                dst,
                src,
                elem_size,
            } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if d_hx != s_hx {
                    self.movups_rr(d_hx, s_hx);
                }
                // PXOR XSCR1, XSCR1
                self.sse_rr(Some(0x66), 0xEF, XSCR1, XSCR1);
                let opc = match elem_size {
                    Width::B8 => 0x74,
                    Width::B16 => 0x75,
                    _ => 0x76,
                };
                self.sse_rr(Some(0x66), opc, d_hx, XSCR1);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::CondCmp {
                lhs,
                rhs,
                nzcv,
                cc,
                width,
            } => {
                // If !cc, jump to set_nzcv; else compare lhs and rhs and jump past set_nzcv.
                let is64 = width.is_64();
                let xcc = self.x86_cc(cc);
                let jfalse_off = self.jcc_rel32_placeholder(xcc ^ 1);
                self.arm64_cf_inverted = true;
                let l_hr = self.load_guest_gpr(RAX, lhs, width);
                let r_hr = self.load_operand(RCX, rhs, width);
                self.cmp_rr(is64, l_hr, r_hr);
                let jmp_done_off = self.jmp_rel32_placeholder();
                let set_nzcv_off = self.code.len();
                // ARM64 C is inverted relative to x86_64 CF; use mov+cmp to set exact flags.
                match nzcv & 0xF {
                    0x2 => {
                        // N=0, Z=0, C=1(x86 CF=0), V=0
                        self.mov_r_imm32(RAX, 1);
                        self.mov_r_imm32(RCX, 0);
                        self.cmp_rr(false, RAX, RCX);
                    }
                    0x6 => {
                        // N=0, Z=1, C=1(x86 CF=0), V=0
                        self.mov_r_imm32(RAX, 0);
                        self.cmp_rr(false, RAX, RAX);
                    }
                    0x0 => {
                        // N=0, Z=0, C=0(x86 CF=1), V=0: 0 - (-1) = +1, CF=1
                        self.mov_r_imm32(RAX, 0);
                        self.mov_r_imm32(RCX, u32::MAX);
                        self.cmp_rr(false, RAX, RCX);
                    }
                    0x8 => {
                        // N=1, Z=0, C=0(x86 CF=1), V=0: 0 - 1 = -1
                        self.mov_r_imm32(RAX, 0);
                        self.mov_r_imm32(RCX, 1);
                        self.cmp_rr(false, RAX, RCX);
                    }
                    0xA => {
                        // N=1, Z=0, C=1(x86 CF=0), V=0: 0x80000000 - 0
                        self.mov_r_imm32(RAX, 0x8000_0000);
                        self.mov_r_imm32(RCX, 0);
                        self.cmp_rr(false, RAX, RCX);
                    }
                    _ => {
                        self.mov_r_imm32(RAX, 1);
                        self.mov_r_imm32(RCX, 0);
                        self.cmp_rr(false, RAX, RCX);
                    }
                }
                let done_off = self.code.len();
                let rel_false = (set_nzcv_off as isize - (jfalse_off as isize + 4)) as i32;
                self.code[jfalse_off..jfalse_off + 4].copy_from_slice(&rel_false.to_le_bytes());
                let rel_done = (done_off as isize - (jmp_done_off as isize + 4)) as i32;
                self.code[jmp_done_off..jmp_done_off + 4].copy_from_slice(&rel_done.to_le_bytes());
            }
            IrInst::XmmInsertLaneMem {
                dst,
                addr,
                lane,
                elem,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                self.emit_addr(RDX, addr);
                self.tso_plain_loads += 1;
                match (elem, lane) {
                    (SimdElem::F32 | SimdElem::I32, 0) => {
                        self.movss_load_mem(XSCR1, RDX, 0);
                        self.movss_rr(d_hx, XSCR1);
                    }
                    (SimdElem::F32 | SimdElem::I32, 1) => {
                        self.movss_load_mem(XSCR1, RDX, 0);
                        self.sse_rr(Some(0x66), 0x62, d_hx, XSCR1); // PUNPCKLDQ
                    }
                    (SimdElem::F32 | SimdElem::I32, _) => {
                        return Err(format!("X86_64Backend: XmmInsertLaneMem lane={lane} unsupported"));
                    }
                    (_, 1) => {
                        self.movsd_load_mem(XSCR1, RDX, 0);
                        self.sse_rr(Some(0x66), 0x6C, d_hx, XSCR1); // PUNPCKLQDQ (preserves lo64, sets hi64)
                    }
                    _ => {
                        self.movsd_load_mem(XSCR1, RDX, 0);
                        self.movsd_rr(d_hx, XSCR1);
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmZeroExt {
                dst,
                src,
                from_elem,
                high,
            } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if d_hx != s_hx {
                    self.movups_rr(d_hx, s_hx);
                }
                self.sse_rr(Some(0x66), 0xEF, XSCR1, XSCR1); // PXOR XSCR1, XSCR1
                let opc = match (high, from_elem) {
                    (false, Width::B8) => 0x60,  // PUNPCKLBW
                    (false, Width::B16) => 0x61, // PUNPCKLWD
                    (false, _) => 0x62,          // PUNPCKLDQ
                    (true, Width::B8) => 0x68,   // PUNPCKHBW
                    (true, Width::B16) => 0x69,  // PUNPCKHWD
                    (true, _) => 0x6A,           // PUNPCKHDQ
                };
                self.sse_rr(Some(0x66), opc, d_hx, XSCR1);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPairAddU64 { dst, src } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                self.sse_rr(Some(0x66), 0x70, XSCR1, s_hx); // PSHUFD XSCR1, src, 0x4E
                self.emit_u8(0x4E);
                if d_hx != s_hx {
                    self.movups_rr(d_hx, s_hx);
                }
                self.sse_rr(Some(0x66), 0xD4, d_hx, XSCR1); // PADDQ
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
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
                let load_elem = if packed { SimdElem::Bits128 } else { elem };
                let is_f64 = matches!(elem, SimdElem::F64);
                let opc = match op {
                    FpBinOp::Add => 0x58,
                    FpBinOp::Sub => 0x5C,
                    FpBinOp::Mul => 0x59,
                    FpBinOp::Div => 0x5E,
                };
                let l_hx = self.load_xmm(XSCR0, lhs, load_elem);
                let r_hx = self.load_xmm(XSCR1, rhs, load_elem);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if self.has_avx2 {
                    let pp = match (packed, is_f64) {
                        (true, false) => 0,
                        (true, true) => 1,
                        (false, false) => 2,
                        (false, true) => 3,
                    };
                    self.vex3_rr(false, false, 1, pp, d_hx, l_hx, r_hx, opc);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, load_elem);
                    }
                } else {
                    let prefix = match (packed, is_f64) {
                        (false, false) => Some(0xF3),
                        (false, true) => Some(0xF2),
                        (true, false) => None,
                        (true, true) => Some(0x66),
                    };
                    let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                    if work != l_hx {
                        self.copy_xmm(work, l_hx, load_elem);
                    }
                    self.sse_rr(prefix, opc, work, r_hx);
                    if work != d_hx {
                        self.copy_xmm(d_hx, work, load_elem);
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, load_elem);
                    }
                }
            }
            IrInst::XmmIntBin3 {
                dst,
                lhs,
                rhs,
                elem,
                is_sub,
                q,
            } => {
                let opc = match (is_sub, elem) {
                    (false, SimdElem::I8) => 0xFC,
                    (false, SimdElem::I16) => 0xFD,
                    (false, SimdElem::I32) => 0xFE,
                    (false, _) => 0xD4,
                    (true, SimdElem::I8) => 0xF8,
                    (true, SimdElem::I16) => 0xF9,
                    (true, SimdElem::I32) => 0xFA,
                    (true, _) => 0xFB,
                };
                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if self.has_avx2 {
                    self.vex3_rr(false, false, 1, 1, d_hx, l_hx, r_hx, opc);
                    if !q {
                        self.zero_hi64(d_hx); // zero upper 64b for Q=0
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                } else {
                    let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                    if work != l_hx {
                        self.movups_rr(work, l_hx);
                    }
                    self.sse_rr(Some(0x66), opc, work, r_hx);
                    if !q {
                        self.zero_hi64(work); // zero upper 64b for Q=0
                    }
                    if work != d_hx {
                        self.movups_rr(d_hx, work);
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
            }
            IrInst::XmmBit3 { op, dst, lhs, rhs, q } => {
                let opc = match op {
                    SimdBitOp::And => 0xDB,
                    SimdBitOp::Or => 0xEB,
                    SimdBitOp::Xor => 0xEF,
                    SimdBitOp::AndNot => 0xDF, // (!lhs) & rhs
                };
                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if self.has_avx2 {
                    self.vex3_rr(false, false, 1, 1, d_hx, l_hx, r_hx, opc);
                    if !q {
                        self.zero_hi64(d_hx);
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                } else {
                    let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                    if work != l_hx {
                        self.movups_rr(work, l_hx);
                    }
                    self.sse_rr(Some(0x66), opc, work, r_hx);
                    if !q {
                        self.zero_hi64(work);
                    }
                    if work != d_hx {
                        self.movups_rr(d_hx, work);
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
            }
            IrInst::XmmFma {
                dst,
                acc,
                lhs,
                rhs,
                elem,
                packed,
                negate_prod,
            } => {
                let load_elem = if packed { SimdElem::Bits128 } else { elem };
                let is_f64 = matches!(elem, SimdElem::F64);
                let opc_231 = match (packed, negate_prod) {
                    (true, false) => 0xB8,  // VFMADD231PS/PD
                    (true, true) => 0xBC,   // VFNMADD231PS/PD
                    (false, false) => 0xB9, // VFMADD231SS/SD
                    (false, true) => 0xBD,  // VFNMADD231SS/SD
                };
                if self.has_fma {
                    if dst == acc {
                        if let Some(d_hx) = self.pinned_xmm(dst) {
                            let l_hx = self.load_xmm(XSCR0, lhs, load_elem);
                            let r_hx = self.load_xmm(XSCR1, rhs, load_elem);
                            self.vex3_rr(is_f64, false, 2, 1, d_hx, l_hx, r_hx, opc_231);
                            return Ok(());
                        }
                    }
                    if let (Some(l_hx), Some(r_hx)) = (self.pinned_xmm(lhs), self.pinned_xmm(rhs)) {
                        let a_hx = self.load_xmm(XSCR0, acc, load_elem);
                        if a_hx != XSCR0 {
                            self.copy_xmm(XSCR0, a_hx, load_elem);
                        }
                        self.vex3_rr(is_f64, false, 2, 1, XSCR0, l_hx, r_hx, opc_231);
                        self.store_xmm(dst, XSCR0, load_elem);
                        return Ok(());
                    }
                }
                if self.has_avx2 {
                    let pp = match (packed, is_f64) {
                        (true, false) => 0,
                        (true, true) => 1,
                        (false, false) => 2,
                        (false, true) => 3,
                    };
                    let l_hx = self.load_xmm(XSCR0, lhs, load_elem);
                    let r_hx = self.load_xmm(XSCR1, rhs, load_elem);
                    self.vex3_rr(false, false, 1, pp, XSCR0, l_hx, r_hx, 0x59); // VMUL*
                    let a_hx = self.load_xmm(XSCR1, acc, load_elem);
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR1);
                    let add_opc = if negate_prod { 0x5C } else { 0x58 };
                    self.vex3_rr(false, false, 1, pp, d_hx, a_hx, XSCR0, add_opc);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, load_elem);
                    }
                } else {
                    let prefix = match (packed, is_f64) {
                        (false, false) => Some(0xF3),
                        (false, true) => Some(0xF2),
                        (true, false) => None,
                        (true, true) => Some(0x66),
                    };
                    let l_hx = self.load_xmm(XSCR0, lhs, load_elem);
                    if l_hx != XSCR0 {
                        self.copy_xmm(XSCR0, l_hx, load_elem);
                    }
                    let r_hx = self.load_xmm(XSCR1, rhs, load_elem);
                    self.sse_rr(prefix, 0x59, XSCR0, r_hx); // XSCR0 = lhs * rhs
                    let a_hx = self.load_xmm(XSCR1, acc, load_elem);
                    if a_hx != XSCR1 {
                        self.copy_xmm(XSCR1, a_hx, load_elem);
                    }
                    self.sse_rr(prefix, if negate_prod { 0x5C } else { 0x58 }, XSCR1, XSCR0);
                    self.store_xmm(dst, XSCR1, load_elem);
                }
            }
            IrInst::XmmConst { dst, lo, hi } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if lo == 0 && hi == 0 {
                    self.sse_rr(Some(0x66), 0xEF, d_hx, d_hx); // PXOR
                } else {
                    self.mov_r_imm64(RAX, lo);
                    self.movq_xmm_gpr(d_hx, RAX);
                    if hi == lo {
                        self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx); // PUNPCKLQDQ
                    } else if hi != 0 {
                        self.mov_r_imm64(RCX, hi);
                        self.movq_xmm_gpr(XSCR1, RCX);
                        self.sse_rr(Some(0x66), 0x6C, d_hx, XSCR1);
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmDupGpr { dst, src, elem, q } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match elem {
                    Width::B8 => {
                        let s_hr = self.load_guest_gpr(RAX, src, Width::B64);
                        self.movzx_rr(true, false, RAX, s_hr);
                        self.mov_r_imm64(RCX, 0x0101_0101_0101_0101);
                        self.alu_rr(true, AluBinOp::Mul, RAX, RCX);
                        self.movq_xmm_gpr(d_hx, RAX);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx);
                        }
                    }
                    Width::B16 => {
                        let s_hr = self.load_guest_gpr(RAX, src, Width::B32);
                        self.movd_xmm_gpr(d_hx, s_hr);
                        self.sse_rr(Some(0xF2), 0x70, d_hx, d_hx); // PSHUFLW d_hx, d_hx, 0
                        self.emit_u8(0x00);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx);
                        } else {
                            self.zero_hi64(d_hx);
                        }
                    }
                    Width::B32 => {
                        let s_hr = self.load_guest_gpr(RAX, src, Width::B32);
                        self.movd_xmm_gpr(d_hx, s_hr);
                        self.sse_rr(Some(0x66), 0x70, d_hx, d_hx); // PSHUFD d_hx, d_hx, 0
                        self.emit_u8(0x00);
                        if !q {
                            self.zero_hi64(d_hx);
                        }
                    }
                    Width::B64 => {
                        let s_hr = self.load_guest_gpr(RAX, src, Width::B64);
                        self.movq_xmm_gpr(d_hx, s_hr);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx);
                        }
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmShiftImm {
                dst,
                elem_size,
                shift,
                left,
                arithmetic,
            } => {
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let opc = match elem_size {
                    Width::B16 => 0x71,
                    Width::B32 => 0x72,
                    _ => 0x73,
                };
                let sub = if left {
                    6
                } else if arithmetic {
                    4
                } else {
                    2
                };
                self.emit_u8(0x66);
                self.rex(false, sub, d_hx, false);
                self.emit_bytes(&[0x0F, opc, modrm(3, sub, d_hx), shift]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmShiftReg {
                dst,
                count,
                elem_size,
                left,
                arithmetic,
            } => {
                let s_hx = self.load_xmm_src(XSCR1, count, SimdElem::Bits128);
                let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                let opc = match (elem_size, left, arithmetic) {
                    (Width::B16, true, _) => 0xF1,
                    (Width::B16, false, false) => 0xD1,
                    (Width::B16, false, true) => 0xE1,
                    (Width::B32, true, _) => 0xF2,
                    (Width::B32, false, false) => 0xD2,
                    (Width::B32, false, true) => 0xE2,
                    (Width::B64, true, _) => 0xF3,
                    _ => 0xD3,
                };
                self.emit_u8(0x66);
                self.rex(false, d_hx, s_hx, false);
                self.emit_bytes(&[0x0F, opc, modrm(3, d_hx, s_hx)]);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCvtIntToFpPacked { dst, src } => {
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if self.has_avx2 {
                    self.vex3_rr(false, false, 1, 0, d_hx, 0, s_hx, 0x5B); // VCVTDQ2PS
                } else {
                    self.sse_rr(None, 0x5B, d_hx, s_hx); // CVTDQ2PS
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCvtI32ToF64 { dst, src } => {
                let s_hx = self.load_xmm_src(XSCR1, src, SimdElem::I64);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                self.sse_rr(Some(0xF3), 0xE6, d_hx, s_hx); // CVTDQ2PD
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmMovMaskB { dst_gpr, src_xmm } => {
                let s_hx = self.load_xmm(XSCR0, src_xmm, SimdElem::Bits128);
                let d_hr = self.pinned_gpr(dst_gpr).unwrap_or(RAX);
                self.emit_u8(0x66);
                self.rex(false, d_hr, s_hx, false);
                self.emit_bytes(&[0x0F, 0xD7, modrm(3, d_hr, s_hx)]); // PMOVMSKB
                if self.pinned_gpr(dst_gpr).is_none() {
                    self.store_guest_gpr(dst_gpr, d_hr, Width::B64);
                }
            }
            IrInst::XmmIntMla {
                dst,
                lhs,
                rhs,
                elem,
                is_sub,
                q,
            } => {
                match elem {
                    Width::B16 => {
                        let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                        if l_hx != XSCR0 {
                            self.movups_rr(XSCR0, l_hx);
                        }
                        let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                        self.sse_rr(Some(0x66), 0xD5, XSCR0, r_hx); // PMULLW
                        let d_hx = self.load_xmm(XSCR1, dst, SimdElem::Bits128);
                        self.sse_rr(Some(0x66), if is_sub { 0xF9 } else { 0xFD }, d_hx, XSCR0);
                        if !q {
                            self.zero_hi64(d_hx);
                        }
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                    _ => {
                        if self.has_avx2 {
                            let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                            let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                            self.vex3_rr(false, false, 2, 1, XSCR0, l_hx, r_hx, 0x40); // VPMULLD
                            let d_hx = self.load_xmm(XSCR1, dst, SimdElem::Bits128);
                            let opc = if is_sub { 0xFA } else { 0xFE };
                            self.vex3_rr(false, false, 1, 1, d_hx, d_hx, XSCR0, opc);
                            if !q {
                                self.zero_hi64(d_hx);
                            }
                            if self.pinned_xmm(dst).is_none() {
                                self.store_xmm(dst, d_hx, SimdElem::Bits128);
                            }
                        } else {
                            self.sub_r64_imm32(RSP, 48);
                            let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                            self.movups_store_mem(RSP, 0, l_hx);
                            let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                            self.movups_store_mem(RSP, 16, r_hx);
                            let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                            self.movups_store_mem(RSP, 32, d_hx);
                            let lanes = if q { 4 } else { 2 };
                            for k in 0..lanes {
                                self.mov_load_rm(Width::B32, RAX, RSP, k * 4);
                                self.mov_load_rm(Width::B32, RCX, RSP, 16 + k * 4);
                                self.alu_rr(false, AluBinOp::Mul, RAX, RCX);
                                self.mov_load_rm(Width::B32, RDX, RSP, 32 + k * 4);
                                self.alu_rr(
                                    false,
                                    if is_sub { AluBinOp::Sub } else { AluBinOp::Add },
                                    RDX,
                                    RAX,
                                );
                                self.mov_store_mr(Width::B32, RSP, 32 + k * 4, RDX);
                            }
                            let d_dst = self.pinned_xmm(dst).unwrap_or(XSCR0);
                            if q {
                                self.movups_load_mem(d_dst, RSP, 32);
                            } else {
                                self.movsd_load_mem(d_dst, RSP, 32); // zeroes hi64
                            }
                            self.add_r64_imm32(RSP, 48);
                            if self.pinned_xmm(dst).is_none() {
                                self.store_xmm(dst, d_dst, SimdElem::Bits128);
                            }
                        }
                    }
                }
            }
            IrInst::XmmMulWidenU16 { dst, lhs, rhs } => {
                if let (Some(p_l), Some(p_r)) = (self.pinned_xmm(lhs), self.pinned_xmm(rhs)) {
                    self.movups_rr(XSCR0, p_l);
                    self.sse_rr(Some(0x66), 0xD5, XSCR0, p_r); // PMULLW
                    self.movups_rr(XSCR1, p_l);
                    self.sse_rr(Some(0x66), 0xE4, XSCR1, p_r); // PMULHUW
                    self.sse_rr(Some(0x66), 0x61, XSCR0, XSCR1); // PUNPCKLWD
                } else {
                    self.sub_r64_imm32(RSP, 32);
                    let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, l_hx);
                    let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 16, r_hx);
                    self.movups_load_mem(XSCR0, RSP, 0);
                    self.movups_load_mem(XSCR1, RSP, 16);
                    self.sse_rr(Some(0x66), 0xD5, XSCR0, XSCR1); // PMULLW
                    self.movups_store_mem(RSP, 0, XSCR0); // wait: save lo, reload original lhs below
                    let l_hx2 = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                    if l_hx2 != XSCR0 {
                        self.movups_rr(XSCR0, l_hx2);
                    }
                    self.movups_load_mem(XSCR1, RSP, 16);
                    self.sse_rr(Some(0x66), 0xE4, XSCR0, XSCR1); // PMULHUW
                    self.movups_load_mem(XSCR1, RSP, 0); // lo
                    self.sse_rr(Some(0x66), 0x61, XSCR1, XSCR0); // PUNPCKLWD
                    self.movups_rr(XSCR0, XSCR1);
                    self.add_r64_imm32(RSP, 32);
                }
                self.store_xmm(dst, XSCR0, SimdElem::Bits128);
            }
            IrInst::XmmNarrowU32ToU16 { dst, src } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if d_hx != s_hx {
                    self.movups_rr(d_hx, s_hx);
                }
                self.sse_rr(Some(0xF2), 0x70, d_hx, d_hx); // PSHUFLW 0x08
                self.emit_u8(0x08);
                self.sse_rr(Some(0xF3), 0x70, d_hx, d_hx); // PSHUFHW 0x08
                self.emit_u8(0x08);
                self.sse_rr(Some(0x66), 0x70, d_hx, d_hx); // PSHUFD 0x08
                self.emit_u8(0x08);
                self.zero_hi64(d_hx);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmAddWidenU16 { dst, lhs, rhs } => {
                let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                if r_hx != XSCR0 {
                    self.movups_rr(XSCR0, r_hx);
                }
                self.sse_rr(Some(0x66), 0xEF, XSCR1, XSCR1); // PXOR XSCR1, XSCR1
                self.sse_rr(Some(0x66), 0x61, XSCR0, XSCR1); // PUNPCKLWD
                let l_hx = self.load_xmm(XSCR1, lhs, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0xFE, XSCR0, l_hx); // PADDD
                self.store_xmm(dst, XSCR0, SimdElem::Bits128);
            }
            IrInst::XmmRev64Bytes { dst, src } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                self.movq_gpr_xmm(RAX, s_hx);
                self.bswap_r(true, RAX);
                self.sse_rr(Some(0x66), 0x70, XSCR1, s_hx); // PSHUFD 0x4E
                self.emit_u8(0x4E);
                self.movq_gpr_xmm(RCX, XSCR1);
                self.bswap_r(true, RCX);
                self.movq_xmm_gpr(XSCR0, RAX);
                self.movq_xmm_gpr(XSCR1, RCX);
                self.sse_rr(Some(0x66), 0x6C, XSCR0, XSCR1); // PUNPCKLQDQ
                self.store_xmm(dst, XSCR0, SimdElem::Bits128);
            }
            IrInst::XmmExt { dst, lhs, rhs, imm } => {
                if imm == 8 && lhs == rhs {
                    let s_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    self.sse_rr(Some(0x66), 0x70, d_hx, s_hx);
                    self.emit_u8(0x4E);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                } else {
                    self.sub_r64_imm32(RSP, 32);
                    let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, l_hx);
                    let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 16, r_hx);
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    self.movups_load_mem(d_hx, RSP, imm as i32);
                    self.add_r64_imm32(RSP, 32);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
            }
            IrInst::XmmTbl {
                dst,
                base_reg,
                nregs,
                idx_reg,
            } => {
                self.sub_r64_imm32(RSP, 112);
                for k in 0..nregs {
                    let t_hx = self.load_xmm(XSCR0, (base_reg + k) & 31, SimdElem::Bits128);
                    self.movups_store_mem(RSP, (k as i32) * 16, t_hx);
                }
                let i_hx = self.load_xmm(XSCR0, idx_reg, SimdElem::Bits128);
                self.movups_store_mem(RSP, 64, i_hx);
                self.mov_r_imm32(RAX, 0);
                self.mov_store_mr(Width::B64, RSP, 96, RAX);

                let loop_off = self.code.len();
                self.mov_load_rm(Width::B64, RCX, RSP, 96);
                self.lea_disp(RDX, RSP, 64);
                self.alu_rr(true, AluBinOp::Add, RDX, RCX);
                self.movzx_rm(true, false, RAX, RDX, 0);
                self.mov_r_imm32(RDX, 0);
                self.cmp_r64_imm32(RAX, (nregs as u32) * 16);
                let jae_disp = self.jcc_rel32_placeholder(3 /* AE */);
                self.mov_rr(true, RDX, RSP);
                self.alu_rr(true, AluBinOp::Add, RDX, RAX);
                self.movzx_rm(true, false, RDX, RDX, 0);
                let skip_off = self.code.len();
                let rel_skip = (skip_off as isize - (jae_disp as isize + 4)) as i32;
                self.code[jae_disp..jae_disp + 4].copy_from_slice(&rel_skip.to_le_bytes());

                self.lea_disp(RAX, RSP, 80);
                self.alu_rr(true, AluBinOp::Add, RAX, RCX);
                self.mov_store_mr(Width::B8, RAX, 0, RDX);
                self.lea_disp(RCX, RCX, 1);
                self.mov_store_mr(Width::B64, RSP, 96, RCX);
                self.cmp_r64_imm32(RCX, 16);
                let jb_disp = self.jcc_rel32_placeholder(2 /* B */);
                let rel_loop = (loop_off as isize - (jb_disp as isize + 4)) as i32;
                self.code[jb_disp..jb_disp + 4].copy_from_slice(&rel_loop.to_le_bytes());

                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                self.movups_load_mem(d_hx, RSP, 80);
                self.add_r64_imm32(RSP, 112);
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::CvtIntToFp {
                dst_xmm,
                src_gpr,
                int_width,
                fp_elem,
            } => {
                let d_hx = self.pinned_xmm(dst_xmm).unwrap_or(XSCR0);
                let s_hr = self.load_guest_gpr(RAX, src_gpr, int_width);
                let prefix = if matches!(fp_elem, SimdElem::F64) {
                    0xF2
                } else {
                    0xF3
                };
                self.emit_u8(prefix);
                self.rex(int_width.is_64(), d_hx, s_hr, false);
                self.emit_bytes(&[0x0F, 0x2A, modrm(3, d_hx, s_hr)]);
                if self.pinned_xmm(dst_xmm).is_none() {
                    self.store_xmm(dst_xmm, d_hx, fp_elem);
                }
            }
            IrInst::CvtFpToInt {
                dst_gpr,
                src_xmm,
                int_width,
                fp_elem,
            } => {
                let s_hx = self.load_xmm(XSCR0, src_xmm, fp_elem);
                let d_hr = self.pinned_gpr(dst_gpr).unwrap_or(RAX);
                let prefix = if matches!(fp_elem, SimdElem::F64) {
                    0xF2
                } else {
                    0xF3
                };
                self.emit_u8(prefix);
                self.rex(int_width.is_64(), d_hr, s_hx, false);
                self.emit_bytes(&[0x0F, 0x2C, modrm(3, d_hr, s_hx)]);
                if self.pinned_gpr(dst_gpr).is_none() {
                    self.store_guest_gpr(dst_gpr, d_hr, int_width);
                }
            }
            IrInst::CvtIntMemToFp {
                dst_xmm,
                src_mem,
                int_width,
                fp_elem,
            } => {
                self.emit_load_addr(int_width, RAX, src_mem);
                let d_hx = self.load_xmm(XSCR0, dst_xmm, SimdElem::Bits128);
                let prefix = if matches!(fp_elem, SimdElem::F64) {
                    0xF2
                } else {
                    0xF3
                };
                self.emit_u8(prefix);
                self.rex(int_width.is_64(), d_hx, RAX, false);
                self.emit_bytes(&[0x0F, 0x2A, modrm(3, d_hx, RAX)]);
                if self.pinned_xmm(dst_xmm).is_none() {
                    self.store_xmm(dst_xmm, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::CvtFpMemToInt {
                dst_gpr,
                src_mem,
                int_width,
                fp_elem,
            } => {
                let s_hx = self.load_xmm_src(XSCR0, XmmSrc::Mem(src_mem), fp_elem);
                let d_hr = self.pinned_gpr(dst_gpr).unwrap_or(RAX);
                let prefix = if matches!(fp_elem, SimdElem::F64) {
                    0xF2
                } else {
                    0xF3
                };
                self.emit_u8(prefix);
                self.rex(int_width.is_64(), d_hr, s_hx, false);
                self.emit_bytes(&[0x0F, 0x2C, modrm(3, d_hr, s_hx)]);
                if self.pinned_gpr(dst_gpr).is_none() {
                    self.store_guest_gpr(dst_gpr, d_hr, int_width);
                }
            }
            IrInst::CvtFpToFp {
                dst_xmm,
                src_xmm,
                from,
                to,
            } => {
                let d_hx = self.pinned_xmm(dst_xmm).unwrap_or(XSCR0);
                let s_hx = self.load_xmm(XSCR1, src_xmm, from);
                let prefix = match (from, to) {
                    (SimdElem::F64, SimdElem::F32) => 0xF2,
                    (SimdElem::F32, SimdElem::F64) => 0xF3,
                    _ => return Err(format!("unsupported CvtFpToFp {from:?}->{to:?}")),
                };
                self.sse_rr(Some(prefix), 0x5A, d_hx, s_hx);
                if self.pinned_xmm(dst_xmm).is_none() {
                    self.store_xmm(dst_xmm, d_hx, to);
                }
            }
            IrInst::GprToXmm {
                dst_xmm,
                src_gpr,
                width,
            } => {
                let d_hx = self.pinned_xmm(dst_xmm).unwrap_or(XSCR0);
                let s_hr = self.load_guest_gpr(RAX, src_gpr, width);
                self.emit_u8(0x66);
                self.rex(width.is_64(), d_hx, s_hr, false);
                self.emit_bytes(&[0x0F, 0x6E, modrm(3, d_hx, s_hr)]);
                if self.pinned_xmm(dst_xmm).is_none() {
                    self.store_xmm(
                        dst_xmm,
                        d_hx,
                        if width.is_64() {
                            SimdElem::I64
                        } else {
                            SimdElem::I32
                        },
                    );
                }
            }
            IrInst::XmmToGpr {
                dst_gpr,
                src_xmm,
                width,
            } => {
                let s_hx = self.load_xmm(
                    XSCR0,
                    src_xmm,
                    if width.is_64() {
                        SimdElem::I64
                    } else {
                        SimdElem::I32
                    },
                );
                let d_hr = self.pinned_gpr(dst_gpr).unwrap_or(RAX);
                self.emit_u8(0x66);
                self.rex(width.is_64(), s_hx, d_hr, false);
                self.emit_bytes(&[0x0F, 0x7E, modrm(3, s_hx, d_hr)]);
                if self.pinned_gpr(dst_gpr).is_none() {
                    self.store_guest_gpr(dst_gpr, d_hr, width);
                }
            }
            IrInst::Alu3Ext {
                op,
                dst,
                lhs,
                rhs,
                ext_width,
                signed_ext,
                shift_amt,
                width,
                set_flags,
            } => {
                let is64 = width.is_64();
                // Extend rhs into RCX (reg 31 is XZR = 0).
                if rhs == 31 {
                    self.mov_r_imm32(RCX, 0);
                } else {
                    let r_hr = self.load_guest_gpr(RCX, rhs, ext_width);
                    match (signed_ext, ext_width) {
                        (false, Width::B8) => self.movzx_rr(is64, false, RCX, r_hr),
                        (false, Width::B16) => self.movzx_rr(is64, true, RCX, r_hr),
                        (false, Width::B32) => self.mov_rr(false, RCX, r_hr),
                        (false, Width::B64) => {
                            if r_hr != RCX {
                                self.mov_rr(true, RCX, r_hr);
                            }
                        }
                        (true, Width::B8) => self.movsx_rr(is64, 0, RCX, r_hr),
                        (true, Width::B16) => self.movsx_rr(is64, 1, RCX, r_hr),
                        (true, Width::B32) => {
                            if is64 {
                                self.movsxd_rr(RCX, r_hr);
                            } else {
                                self.mov_rr(false, RCX, r_hr);
                            }
                        }
                        (true, Width::B64) => {
                            if r_hr != RCX {
                                self.mov_rr(true, RCX, r_hr);
                            }
                        }
                    }
                }
                if !set_flags && op == AluBinOp::Add && shift_amt <= 3 {
                    let l_hr = self.load_guest_gpr(RAX, lhs, width);
                    let d_hr = self.pinned_gpr(dst).unwrap_or(RAX);
                    self.lea_sib_w(is64, d_hr, l_hr, RCX, 1u8 << shift_amt, 0);
                    if self.pinned_gpr(dst).is_none() {
                        self.store_guest_gpr(dst, d_hr, width);
                    }
                } else {
                    if shift_amt > 0 {
                        self.shift_ri(is64, AluBinOp::Shl, RCX, shift_amt);
                    }
                    self.load_guest_gpr_into(RAX, lhs, width);
                    if set_flags && dst == 31 && op == AluBinOp::Sub {
                        self.cmp_rr(is64, RAX, RCX);
                    } else {
                        self.alu_rr(is64, op, RAX, RCX);
                        if !(set_flags && dst == 31) {
                            self.store_guest_gpr(dst, RAX, width);
                        }
                    }
                }
            }
            IrInst::MulWidenAdd {
                dst,
                mul_lhs,
                mul_rhs,
                addend,
                signed,
                negate_prod,
            } => {
                if mul_lhs == 31 || mul_rhs == 31 {
                    if let Some(a) = addend {
                        let a_hr = self.load_guest_gpr(RAX, a, Width::B64);
                        self.store_guest_gpr(dst, a_hr, Width::B64);
                    } else {
                        self.mov_r_imm32(RAX, 0);
                        self.store_guest_gpr(dst, RAX, Width::B64);
                    }
                    return Ok(());
                }
                let l_hr = self.load_guest_gpr(RAX, mul_lhs, Width::B32);
                if signed {
                    self.movsxd_rr(RAX, l_hr);
                } else {
                    self.mov_rr(false, RAX, l_hr);
                }
                let r_hr = self.load_guest_gpr(RCX, mul_rhs, Width::B32);
                if signed {
                    self.movsxd_rr(RCX, r_hr);
                } else {
                    self.mov_rr(false, RCX, r_hr);
                }
                self.alu_rr(true, AluBinOp::Mul, RAX, RCX);
                if let Some(a) = addend {
                    let a_hr = self.load_guest_gpr(RDX, a, Width::B64);
                    if negate_prod {
                        if a_hr != RDX {
                            self.mov_rr(true, RDX, a_hr);
                        }
                        self.alu_rr(true, AluBinOp::Sub, RDX, RAX);
                        self.store_guest_gpr(dst, RDX, Width::B64);
                    } else {
                        self.alu_rr(true, AluBinOp::Add, RAX, a_hr);
                        self.store_guest_gpr(dst, RAX, Width::B64);
                    }
                } else {
                    if negate_prod {
                        self.rex(true, 3, RAX, false);
                        self.emit_bytes(&[0xF7, modrm(3, 3, RAX)]); // NEG rax
                    }
                    self.store_guest_gpr(dst, RAX, Width::B64);
                }
            }
            IrInst::CvtIntToFpFixed {
                dst_xmm,
                src_gpr,
                int_width,
                fp_elem,
                signed,
                fbits,
            } => {
                let is_f64 = matches!(fp_elem, SimdElem::F64);
                let d_hx = self.pinned_xmm(dst_xmm).unwrap_or(XSCR0);
                let s_hr = self.load_guest_gpr(RAX, src_gpr, int_width);
                if signed {
                    self.sse_rr(Some(0x66), 0xEF, d_hx, d_hx); // PXOR d_hx, d_hx
                    self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
                    self.rex(int_width.is_64(), d_hx, s_hr, false);
                    self.emit_bytes(&[0x0F, 0x2A, modrm(3, d_hx, s_hr)]);
                } else if !int_width.is_64() {
                    self.mov_rr(false, RAX, s_hr); // zero-ext 32->64
                    self.sse_rr(Some(0x66), 0xEF, d_hx, d_hx);
                    self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
                    self.rex(true, d_hx, RAX, false);
                    self.emit_bytes(&[0x0F, 0x2A, modrm(3, d_hx, RAX)]);
                } else {
                    if s_hr != RAX {
                        self.mov_rr(true, RAX, s_hr);
                    }
                    self.emit_cvt_u64_to_fp(d_hx, RAX, is_f64);
                }
                if fbits > 0 {
                    if is_f64 {
                        let bits = ((1023i32 - fbits as i32) as u64) << 52;
                        self.mov_r_imm64(RAX, bits);
                        self.movq_xmm_gpr(XSCR1, RAX);
                        self.sse_rr(Some(0xF2), 0x59, d_hx, XSCR1); // MULSD
                    } else {
                        let bits = ((127i32 - fbits as i32) as u32) << 23;
                        self.mov_r_imm32(RAX, bits);
                        self.movd_xmm_gpr(XSCR1, RAX);
                        self.sse_rr(Some(0xF3), 0x59, d_hx, XSCR1); // MULSS
                    }
                }
                if self.pinned_xmm(dst_xmm).is_none() {
                    self.store_xmm(dst_xmm, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmNot { dst, src, q } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                if d_hx != s_hx {
                    self.movups_rr(d_hx, s_hx);
                }
                self.sse_rr(Some(0x66), 0x76, XSCR1, XSCR1); // PCMPEQD all-ones
                self.sse_rr(Some(0x66), 0xEF, d_hx, XSCR1); // PXOR
                if !q {
                    self.zero_hi64(d_hx);
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmCmpEq3 {
                dst,
                lhs,
                rhs,
                elem_size,
                q,
            } => {
                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                if work != l_hx {
                    self.movups_rr(work, l_hx);
                }
                match elem_size {
                    Width::B8 => self.sse_rr(Some(0x66), 0x74, work, r_hx),
                    Width::B16 => self.sse_rr(Some(0x66), 0x75, work, r_hx),
                    Width::B32 => self.sse_rr(Some(0x66), 0x76, work, r_hx),
                    Width::B64 => {
                        self.sse_rr(Some(0x66), 0x76, work, r_hx); // PCMPEQD
                        self.sse_rr(Some(0x66), 0x70, XSCR1, work); // PSHUFD 0xB1
                        self.emit_u8(0xB1);
                        self.sse_rr(Some(0x66), 0xDB, work, XSCR1); // PAND
                    }
                }
                if !q {
                    self.zero_hi64(work);
                }
                if work != d_hx {
                    self.movups_rr(d_hx, work);
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmPermute {
                op,
                dst,
                lhs,
                rhs,
                elem_size,
                q,
            } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match op {
                    VecPermOp::Zip1 => {
                        let opc = match elem_size {
                            Width::B8 => 0x60,
                            Width::B16 => 0x61,
                            Width::B32 => 0x62,
                            Width::B64 => 0x6C,
                        };
                        let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                        let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                        let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                        if work != l_hx {
                            self.movups_rr(work, l_hx);
                        }
                        self.sse_rr(Some(0x66), opc, work, r_hx);
                        if !q {
                            self.zero_hi64(work);
                        }
                        if work != d_hx {
                            self.movups_rr(d_hx, work);
                        }
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                    VecPermOp::Zip2 => {
                        if q {
                            let opc = match elem_size {
                                Width::B8 => 0x68,
                                Width::B16 => 0x69,
                                Width::B32 => 0x6A,
                                Width::B64 => 0x6D,
                            };
                            let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                            let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                            let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                            if work != l_hx {
                                self.movups_rr(work, l_hx);
                            }
                            self.sse_rr(Some(0x66), opc, work, r_hx);
                            if work != d_hx {
                                self.movups_rr(d_hx, work);
                            }
                            if self.pinned_xmm(dst).is_none() {
                                self.store_xmm(dst, d_hx, SimdElem::Bits128);
                            }
                        } else {
                            let opc = match elem_size {
                                Width::B8 => 0x60,
                                Width::B16 => 0x61,
                                Width::B32 => 0x62,
                                Width::B64 => 0x6C,
                            };
                            let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                            if l_hx != XSCR0 {
                                self.movups_rr(XSCR0, l_hx);
                            }
                            let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                            if r_hx != XSCR1 {
                                self.movups_rr(XSCR1, r_hx);
                            }
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR0, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR0), 4]); // PSRLDQ 4
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR1, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), 4]); // PSRLDQ 4
                            self.sse_rr(Some(0x66), opc, XSCR0, XSCR1);
                            self.zero_hi64(XSCR0);
                            self.store_xmm(dst, XSCR0, SimdElem::Bits128);
                        }
                    }
                    VecPermOp::Uzp1 | VecPermOp::Uzp2 => {
                        let is_odd = op == VecPermOp::Uzp2;
                        match elem_size {
                            Width::B8 => {
                                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                                if l_hx != XSCR0 {
                                    self.movups_rr(XSCR0, l_hx);
                                }
                                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                                if r_hx != XSCR1 {
                                    self.movups_rr(XSCR1, r_hx);
                                }
                                if !is_odd {
                                    for x in [XSCR0, XSCR1] {
                                        self.emit_u8(0x66);
                                        self.rex(false, 6, x, false);
                                        self.emit_bytes(&[0x0F, 0x71, modrm(3, 6, x), 8]);
                                        self.emit_u8(0x66);
                                        self.rex(false, 2, x, false);
                                        self.emit_bytes(&[0x0F, 0x71, modrm(3, 2, x), 8]);
                                    }
                                } else {
                                    for x in [XSCR0, XSCR1] {
                                        self.emit_u8(0x66);
                                        self.rex(false, 2, x, false);
                                        self.emit_bytes(&[0x0F, 0x71, modrm(3, 2, x), 8]);
                                    }
                                }
                                self.sse_rr(Some(0x66), 0x67, XSCR0, XSCR1); // PACKUSWB
                                if !q {
                                    self.sse_rr(Some(0x66), 0x70, XSCR0, XSCR0); // PSHUFD 0x08
                                    self.emit_u8(0x08);
                                    self.zero_hi64(XSCR0);
                                }
                                self.store_xmm(dst, XSCR0, SimdElem::Bits128);
                            }
                            Width::B64 => {
                                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                                let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                                if work != l_hx {
                                    self.movups_rr(work, l_hx);
                                }
                                self.sse_rr(
                                    Some(0x66),
                                    if is_odd { 0x6D } else { 0x6C },
                                    work,
                                    r_hx,
                                );
                                if work != d_hx {
                                    self.movups_rr(d_hx, work);
                                }
                                if self.pinned_xmm(dst).is_none() {
                                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                                }
                            }
                            Width::B32 => {
                                if q {
                                    let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                                    let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                                    let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                                    if work != l_hx {
                                        self.movups_rr(work, l_hx);
                                    }
                                    self.sse_rr(None, 0xC6, work, r_hx); // SHUFPS
                                    self.emit_u8(if is_odd { 0xDD } else { 0x88 });
                                    if work != d_hx {
                                        self.movups_rr(d_hx, work);
                                    }
                                    if self.pinned_xmm(dst).is_none() {
                                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                                    }
                                } else {
                                    let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                                    if l_hx != XSCR0 {
                                        self.movups_rr(XSCR0, l_hx);
                                    }
                                    let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                                    if r_hx != XSCR1 {
                                        self.movups_rr(XSCR1, r_hx);
                                    }
                                    if is_odd {
                                        self.emit_u8(0x66);
                                        self.rex(false, 3, XSCR0, false);
                                        self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR0), 4]);
                                        self.emit_u8(0x66);
                                        self.rex(false, 3, XSCR1, false);
                                        self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), 4]);
                                    }
                                    self.sse_rr(Some(0x66), 0x62, XSCR0, XSCR1); // PUNPCKLDQ
                                    self.zero_hi64(XSCR0);
                                    self.store_xmm(dst, XSCR0, SimdElem::Bits128);
                                }
                            }
                            Width::B16 => {
                                self.sub_r64_imm32(RSP, 48);
                                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                                self.movups_store_mem(RSP, 0, l_hx);
                                let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                                self.movups_store_mem(RSP, 16, r_hx);
                                let half = if q { 4 } else { 2 };
                                let odd = if is_odd { 2 } else { 0 };
                                for k in 0..half {
                                    self.movzx_rm(false, true, RAX, RSP, k * 4 + odd);
                                    self.mov_store_mr(Width::B16, RSP, 32 + k * 2, RAX);
                                }
                                for k in 0..half {
                                    self.movzx_rm(false, true, RAX, RSP, 16 + k * 4 + odd);
                                    self.mov_store_mr(Width::B16, RSP, 32 + (half + k) * 2, RAX);
                                }
                                if q {
                                    self.movups_load_mem(d_hx, RSP, 32);
                                } else {
                                    self.movsd_load_mem(d_hx, RSP, 32);
                                }
                                self.add_r64_imm32(RSP, 48);
                                if self.pinned_xmm(dst).is_none() {
                                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                                }
                            }
                        }
                    }
                }
            }
            IrInst::XmmReduce {
                op,
                dst,
                src,
                elem_size,
                q,
            } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                if s_hx != XSCR0 {
                    self.movups_rr(XSCR0, s_hx);
                }
                if !q {
                    self.zero_hi64(XSCR0);
                }
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match (op, elem_size) {
                    (VecReduceOp::Umax, Width::B8) => {
                        for sh in [8u8, 4, 2, 1] {
                            self.movups_rr(XSCR1, XSCR0);
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR1, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), sh]); // PSRLDQ
                            self.sse_rr(Some(0x66), 0xDE, XSCR0, XSCR1); // PMAXUB
                        }
                        self.emit_u8(0x66);
                        self.rex(false, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x7E, modrm(3, XSCR0, RAX)]);
                        self.movzx_rr(false, false, RAX, RAX);
                        self.movd_xmm_gpr(d_hx, RAX);
                    }
                    (VecReduceOp::Add, Width::B16) => {
                        for sh in [8u8, 4, 2] {
                            self.movups_rr(XSCR1, XSCR0);
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR1, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), sh]);
                            self.sse_rr(Some(0x66), 0xFD, XSCR0, XSCR1); // PADDW
                        }
                        self.emit_u8(0x66);
                        self.rex(false, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x7E, modrm(3, XSCR0, RAX)]);
                        self.movzx_rr(false, true, RAX, RAX);
                        self.movd_xmm_gpr(d_hx, RAX);
                    }
                    (VecReduceOp::Add, Width::B8) => {
                        for sh in [8u8, 4, 2, 1] {
                            self.movups_rr(XSCR1, XSCR0);
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR1, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), sh]);
                            self.sse_rr(Some(0x66), 0xFC, XSCR0, XSCR1); // PADDB
                        }
                        self.emit_u8(0x66);
                        self.rex(false, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x7E, modrm(3, XSCR0, RAX)]);
                        self.movzx_rr(false, false, RAX, RAX);
                        self.movd_xmm_gpr(d_hx, RAX);
                    }
                    (VecReduceOp::Add, Width::B32) => {
                        for sh in [8u8, 4] {
                            self.movups_rr(XSCR1, XSCR0);
                            self.emit_u8(0x66);
                            self.rex(false, 3, XSCR1, false);
                            self.emit_bytes(&[0x0F, 0x73, modrm(3, 3, XSCR1), sh]);
                            self.sse_rr(Some(0x66), 0xFE, XSCR0, XSCR1); // PADDD
                        }
                        self.emit_u8(0x66);
                        self.rex(false, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x7E, modrm(3, XSCR0, RAX)]);
                        self.movd_xmm_gpr(d_hx, RAX);
                    }
                    _ => {
                        self.sub_r64_imm32(RSP, 16);
                        self.movups_store_mem(RSP, 0, XSCR0);
                        let bytes = elem_size.bytes() as i32;
                        let lanes = (if q { 16 } else { 8 }) / bytes;
                        self.mov_load_rm(elem_size, RAX, RSP, 0);
                        for k in 1..lanes {
                            self.mov_load_rm(elem_size, RCX, RSP, k * bytes);
                            self.cmp_rr(false, RCX, RAX);
                            self.rex(false, RAX, RCX, false);
                            self.emit_bytes(&[0x0F, 0x47, modrm(3, RAX, RCX)]); // CMOVA
                        }
                        self.add_r64_imm32(RSP, 16);
                        self.movd_xmm_gpr(d_hx, RAX);
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmIntMul3 {
                dst,
                lhs,
                rhs,
                elem,
                q,
            } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match elem {
                    Width::B16 => {
                        let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                        let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                        let work = if d_hx == r_hx { XSCR0 } else { d_hx };
                        if work != l_hx {
                            self.movups_rr(work, l_hx);
                        }
                        self.sse_rr(Some(0x66), 0xD5, work, r_hx); // PMULLW
                        if !q {
                            self.zero_hi64(work);
                        }
                        if work != d_hx {
                            self.movups_rr(d_hx, work);
                        }
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                    Width::B32 if self.has_avx2 => {
                        let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                        let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                        self.vex3_rr(false, false, 2, 1, d_hx, l_hx, r_hx, 0x40); // VPMULLD
                        if !q {
                            self.zero_hi64(d_hx);
                        }
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                    Width::B32 | Width::B8 => {
                        self.sub_r64_imm32(RSP, 32);
                        let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                        self.movups_store_mem(RSP, 0, l_hx);
                        let r_hx = self.load_xmm(XSCR0, rhs, SimdElem::Bits128);
                        self.movups_store_mem(RSP, 16, r_hx);
                        let bytes = elem.bytes() as i32;
                        let lanes = (if q { 16 } else { 8 }) / bytes;
                        for k in 0..lanes {
                            self.mov_load_rm(elem, RAX, RSP, k * bytes);
                            self.mov_load_rm(elem, RCX, RSP, 16 + k * bytes);
                            self.alu_rr(false, AluBinOp::Mul, RAX, RCX);
                            self.mov_store_mr(elem, RSP, k * bytes, RAX);
                        }
                        if q {
                            self.movups_load_mem(d_hx, RSP, 0);
                        } else {
                            self.movsd_load_mem(d_hx, RSP, 0);
                        }
                        self.add_r64_imm32(RSP, 32);
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                    Width::B64 => {
                        return Err("X86_64Backend: XmmIntMul3 B64 unsupported".to_string());
                    }
                }
            }
            IrInst::XmmMulWidenU32 {
                dst,
                lhs,
                rhs,
                high,
            } => {
                let imm = if high { 0xFAu8 } else { 0x50u8 };
                let l_hx = self.load_xmm(XSCR0, lhs, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0x70, XSCR0, l_hx);
                self.emit_u8(imm);
                let r_hx = self.load_xmm(XSCR1, rhs, SimdElem::Bits128);
                self.sse_rr(Some(0x66), 0x70, XSCR1, r_hx);
                self.emit_u8(imm);
                self.sse_rr(Some(0x66), 0xF4, XSCR0, XSCR1); // PMULUDQ
                self.store_xmm(dst, XSCR0, SimdElem::Bits128);
            }
            IrInst::XmmShiftRightNarrow {
                dst,
                src,
                src_elem,
                shift,
                high,
            } => match src_elem {
                Width::B64 => {
                    let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                    if s_hx != XSCR0 {
                        self.movups_rr(XSCR0, s_hx);
                    }
                    self.emit_u8(0x66);
                    self.rex(false, 2, XSCR0, false);
                    self.emit_bytes(&[0x0F, 0x73, modrm(3, 2, XSCR0), shift]); // PSRLQ
                    self.sse_rr(Some(0x66), 0x70, XSCR0, XSCR0); // PSHUFD 0x08
                    self.emit_u8(0x08);
                    if !high {
                        self.zero_hi64(XSCR0);
                        self.store_xmm(dst, XSCR0, SimdElem::Bits128);
                    } else {
                        let d_hx = self.load_xmm(XSCR1, dst, SimdElem::Bits128);
                        self.sse_rr(Some(0x66), 0x6C, d_hx, XSCR0); // PUNPCKLQDQ
                        if self.pinned_xmm(dst).is_none() {
                            self.store_xmm(dst, d_hx, SimdElem::Bits128);
                        }
                    }
                }
                Width::B32 | Width::B16 => {
                    self.sub_r64_imm32(RSP, 32);
                    let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, s_hx);
                    if high {
                        let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                        self.movups_store_mem(RSP, 16, d_hx);
                    }
                    let dst_base = if high { 24 } else { 16 };
                    let (sw, dw, lanes) = if src_elem == Width::B32 {
                        (Width::B32, Width::B16, 4i32)
                    } else {
                        (Width::B16, Width::B8, 8i32)
                    };
                    let sb = sw.bytes() as i32;
                    let db = dw.bytes() as i32;
                    for k in 0..lanes {
                        self.mov_load_rm(sw, RAX, RSP, k * sb);
                        self.shift_ri(false, AluBinOp::Shr, RAX, shift);
                        self.mov_store_mr(dw, RSP, dst_base + k * db, RAX);
                    }
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    if high {
                        self.movups_load_mem(d_hx, RSP, 16);
                    } else {
                        self.movsd_load_mem(d_hx, RSP, 16);
                    }
                    self.add_r64_imm32(RSP, 32);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
                Width::B8 => {
                    return Err("X86_64Backend: XmmShiftRightNarrow B8 unsupported".to_string());
                }
            },
            IrInst::XmmCvtIntVecToFp {
                dst,
                src,
                is_f64,
                unsigned,
                q,
            } => {
                if is_f64 {
                    self.sub_r64_imm32(RSP, 16);
                    let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, s_hx);
                    self.mov_load_rm(Width::B64, RAX, RSP, 0);
                    if unsigned {
                        self.emit_cvt_u64_to_fp(XSCR0, RAX, true);
                    } else {
                        self.sse_rr(Some(0x66), 0xEF, XSCR0, XSCR0);
                        self.emit_u8(0xF2);
                        self.rex(true, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x2A, modrm(3, XSCR0, RAX)]);
                    }
                    self.mov_load_rm(Width::B64, RAX, RSP, 8);
                    if unsigned {
                        self.emit_cvt_u64_to_fp(XSCR1, RAX, true);
                    } else {
                        self.sse_rr(Some(0x66), 0xEF, XSCR1, XSCR1);
                        self.emit_u8(0xF2);
                        self.rex(true, XSCR1, RAX, false);
                        self.emit_bytes(&[0x0F, 0x2A, modrm(3, XSCR1, RAX)]);
                    }
                    self.sse_rr(Some(0x66), 0x6C, XSCR0, XSCR1); // PUNPCKLQDQ
                    self.add_r64_imm32(RSP, 16);
                    self.store_xmm(dst, XSCR0, SimdElem::Bits128);
                } else if !unsigned {
                    let s_hx = self.load_xmm(XSCR1, src, SimdElem::Bits128);
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    if self.has_avx2 {
                        self.vex3_rr(false, false, 1, 0, d_hx, 0, s_hx, 0x5B);
                    } else {
                        self.sse_rr(None, 0x5B, d_hx, s_hx); // CVTDQ2PS
                    }
                    if !q {
                        self.zero_hi64(d_hx);
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                } else {
                    self.sub_r64_imm32(RSP, 32);
                    let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, s_hx);
                    let lanes = if q { 4 } else { 2 };
                    for k in 0..lanes {
                        self.mov_load_rm(Width::B32, RAX, RSP, k * 4);
                        self.mov_rr(false, RAX, RAX); // zero-ext 32->64
                        self.emit_u8(0xF3);
                        self.rex(true, XSCR0, RAX, false);
                        self.emit_bytes(&[0x0F, 0x2A, modrm(3, XSCR0, RAX)]); // CVTSI2SS
                        self.movss_store_mem(RSP, 16 + k * 4, XSCR0);
                    }
                    let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    if q {
                        self.movups_load_mem(d_hx, RSP, 16);
                    } else {
                        self.movsd_load_mem(d_hx, RSP, 16);
                    }
                    self.add_r64_imm32(RSP, 32);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
            }
            IrInst::XmmSqrtPacked { dst, src, elem, q } => {
                let s_hx = self.load_xmm(XSCR1, src, SimdElem::Bits128);
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                let is_f64 = matches!(elem, SimdElem::F64);
                if self.has_avx2 {
                    self.vex3_rr(false, false, 1, if is_f64 { 1 } else { 0 }, d_hx, 0, s_hx, 0x51);
                } else {
                    self.sse_rr(if is_f64 { Some(0x66) } else { None }, 0x51, d_hx, s_hx);
                }
                if !q {
                    self.zero_hi64(d_hx);
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmLoadDup {
                dst,
                addr,
                elem,
                q,
            } => {
                let d_hx = self.pinned_xmm(dst).unwrap_or(XSCR0);
                match elem {
                    Width::B64 => {
                        self.emit_xmm_load_addr(SimdElem::F64, d_hx, addr);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx); // PUNPCKLQDQ
                        }
                    }
                    Width::B32 => {
                        self.emit_xmm_load_addr(SimdElem::F32, d_hx, addr);
                        self.sse_rr(Some(0x66), 0x70, d_hx, d_hx); // PSHUFD 0x00
                        self.emit_u8(0x00);
                        if !q {
                            self.zero_hi64(d_hx);
                        }
                    }
                    Width::B16 => {
                        self.emit_load_addr(Width::B16, RAX, addr);
                        self.movd_xmm_gpr(d_hx, RAX);
                        self.sse_rr(Some(0xF2), 0x70, d_hx, d_hx); // PSHUFLW 0x00
                        self.emit_u8(0x00);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx);
                        } else {
                            self.zero_hi64(d_hx);
                        }
                    }
                    Width::B8 => {
                        self.emit_load_addr(Width::B8, RAX, addr);
                        self.movzx_rr(true, false, RAX, RAX);
                        self.mov_r_imm64(RCX, 0x0101_0101_0101_0101);
                        self.alu_rr(true, AluBinOp::Mul, RAX, RCX);
                        self.movq_xmm_gpr(d_hx, RAX);
                        if q {
                            self.sse_rr(Some(0x66), 0x6C, d_hx, d_hx);
                        }
                    }
                }
                if self.pinned_xmm(dst).is_none() {
                    self.store_xmm(dst, d_hx, SimdElem::Bits128);
                }
            }
            IrInst::XmmStoreLaneMem {
                addr,
                src,
                lane,
                elem,
            } => {
                let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                match (elem, lane) {
                    (SimdElem::F64 | SimdElem::I64, 0) => {
                        self.emit_xmm_store_addr(SimdElem::F64, addr, s_hx);
                    }
                    (SimdElem::F64 | SimdElem::I64, 1) => {
                        self.sse_rr(Some(0x66), 0x70, XSCR1, s_hx); // PSHUFD 0x4E
                        self.emit_u8(0x4E);
                        self.emit_xmm_store_addr(SimdElem::F64, addr, XSCR1);
                    }
                    (SimdElem::F32 | SimdElem::I32, 0) => {
                        self.emit_xmm_store_addr(SimdElem::F32, addr, s_hx);
                    }
                    (SimdElem::F32 | SimdElem::I32, l) => {
                        self.sse_rr(Some(0x66), 0x70, XSCR1, s_hx);
                        self.emit_u8((l & 3) * 0x55);
                        self.emit_xmm_store_addr(SimdElem::F32, addr, XSCR1);
                    }
                    _ => {
                        return Err(format!(
                            "X86_64Backend: XmmStoreLaneMem elem={elem:?} lane={lane} unsupported"
                        ));
                    }
                }
            }
            IrInst::XmmInsLane {
                dst,
                src,
                dst_lane,
                src_lane,
                elem,
            } => match elem {
                Width::B64 => {
                    let s_hx = self.load_xmm(XSCR1, src, SimdElem::Bits128);
                    if src_lane == 1 {
                        self.sse_rr(Some(0x66), 0x70, XSCR1, s_hx);
                        self.emit_u8(0x4E);
                    } else if s_hx != XSCR1 {
                        self.movups_rr(XSCR1, s_hx);
                    }
                    let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                    if dst_lane == 0 {
                        self.movsd_rr(d_hx, XSCR1);
                    } else {
                        self.sse_rr(Some(0x66), 0x6C, d_hx, XSCR1); // PUNPCKLQDQ
                    }
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_hx, SimdElem::Bits128);
                    }
                }
                _ => {
                    let b = elem.bytes() as i32;
                    self.sub_r64_imm32(RSP, 32);
                    let s_hx = self.load_xmm(XSCR0, src, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 0, s_hx);
                    let d_hx = self.load_xmm(XSCR0, dst, SimdElem::Bits128);
                    self.movups_store_mem(RSP, 16, d_hx);
                    self.mov_load_rm(elem, RAX, RSP, (src_lane as i32) * b);
                    self.mov_store_mr(elem, RSP, 16 + (dst_lane as i32) * b, RAX);
                    let d_out = self.pinned_xmm(dst).unwrap_or(XSCR0);
                    self.movups_load_mem(d_out, RSP, 16);
                    self.add_r64_imm32(RSP, 32);
                    if self.pinned_xmm(dst).is_none() {
                        self.store_xmm(dst, d_out, SimdElem::Bits128);
                    }
                }
            },
            ref other => {
                return Err(format!("X86_64Backend: unimplemented IR inst {other:?}"));
            }
        }
        Ok(())
    }

    fn emit_alu_into(&mut self, op: AluBinOp, d_hr: u8, src: Operand, width: Width) {
        let is64 = width.is_64();
        if matches!(op, AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar) {
            match src {
                Operand::Imm(imm) => {
                    self.imm_shifts_emitted += 1;
                    self.shift_ri(is64, op, d_hr, imm as u8);
                }
                other => {
                    let c_hr = self.load_operand(RCX, other, width);
                    if c_hr != RCX {
                        self.mov_rr(false, RCX, c_hr);
                    }
                    self.shift_rcl(is64, op, d_hr);
                }
            }
            return;
        }
        if matches!(width, Width::B32 | Width::B64)
            && matches!(
                op,
                AluBinOp::Add | AluBinOp::Sub | AluBinOp::And | AluBinOp::Or | AluBinOp::Xor
            )
        {
            if let Operand::Imm(imm) = src {
                if let Some(simm) = imm_fits_simm32(is64, imm) {
                    self.alu_ri(is64, op, d_hr, simm);
                    return;
                }
            }
        }
        let s_hr = self.load_operand(RCX, src, width);
        self.alu_rr(is64, op, d_hr, s_hr);
    }

    // --- Low-level x86_64 encoding helpers ---

    fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    fn emit_bytes(&mut self, bs: &[u8]) {
        self.code.extend_from_slice(bs);
    }

    fn rex(&mut self, w: bool, reg: u8, rm: u8, force: bool) {
        let r = (reg >> 3) & 1;
        let b = (rm >> 3) & 1;
        let byte = 0x40 | ((w as u8) << 3) | (r << 2) | b;
        if force || byte != 0x40 {
            self.emit_u8(byte);
        }
    }

    fn emit_mem(&mut self, reg: u8, base: u8, disp: i32) {
        let base_lo = base & 7;
        let needs_sib = base_lo == 4; // RSP / R12
        if disp == 0 && base_lo != 5 {
            self.emit_u8(modrm(0, reg, base));
            if needs_sib {
                self.emit_u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(modrm(1, reg, base));
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(modrm(2, reg, base));
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_bytes(&disp.to_le_bytes());
        }
    }

    fn rex_sib(&mut self, w: bool, reg: u8, idx: u8, base: u8, force: bool) {
        let r = (reg >> 3) & 1;
        let x = (idx >> 3) & 1;
        let b = (base >> 3) & 1;
        let byte = 0x40 | ((w as u8) << 3) | (r << 2) | (x << 1) | b;
        if force || byte != 0x40 {
            self.emit_u8(byte);
        }
    }

    fn emit_mem_sib(&mut self, reg: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        debug_assert_ne!(idx, RSP, "RSP cannot be used as an x86_64 SIB index");
        let ss = match scale {
            1 => 0u8,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("invalid SIB scale {scale}"),
        };
        let sib = (ss << 6) | ((idx & 7) << 3) | (base & 7);
        if disp == 0 && (base & 7) != 5 {
            self.emit_u8(modrm(0, reg, 4));
            self.emit_u8(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(modrm(1, reg, 4));
            self.emit_u8(sib);
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(modrm(2, reg, 4));
            self.emit_u8(sib);
            self.emit_bytes(&disp.to_le_bytes());
        }
    }

    fn resolve_direct_mem(&self, addr: MemAddr) -> DirectMem {
        if addr.seg != SegBase::None || addr.abs_base.is_some() || addr.index_ext != IndexExt::None {
            return DirectMem::Indirect;
        }
        match (addr.base, addr.index) {
            (Some(b), None) => match self.pinned_gpr(b) {
                Some(hb) => DirectMem::BaseDisp(hb, addr.disp),
                None => DirectMem::Indirect,
            },
            (Some(b), Some(i)) if matches!(addr.scale, 1 | 2 | 4 | 8) => {
                match (self.pinned_gpr(b), self.pinned_gpr(i)) {
                    (Some(hb), Some(hi)) if hi != RSP => DirectMem::Sib(hb, hi, addr.scale, addr.disp),
                    _ => DirectMem::Indirect,
                }
            }
            _ => DirectMem::Indirect,
        }
    }

    fn emit_load_addr(&mut self, w: Width, dst: u8, addr: MemAddr) {
        self.tso_plain_loads += 1;
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.addr_modes_fused += 1;
                self.mov_load_rm(w, dst, hb, disp);
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.addr_modes_fused += 1;
                self.mov_load_rm_sib(w, dst, hb, hi, scale, disp);
            }
            DirectMem::Indirect => {
                self.emit_addr(RDX, addr);
                self.mov_load_rm(w, dst, RDX, 0);
            }
        }
    }

    fn emit_store_addr(&mut self, w: Width, addr: MemAddr, src: u8) {
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.addr_modes_fused += 1;
                self.mov_store_mr(w, hb, disp, src);
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.addr_modes_fused += 1;
                self.mov_store_mr_sib(w, hb, hi, scale, disp, src);
            }
            DirectMem::Indirect => {
                self.emit_addr(RDX, addr);
                self.mov_store_mr(w, RDX, 0, src);
            }
        }
    }

    fn emit_movsx_addr(&mut self, dst_is64: bool, src_w: Width, dst: u8, addr: MemAddr) -> bool {
        let (is64_op, opc1, opc2) = match (src_w, dst_is64) {
            (Width::B8, _) => (dst_is64, Some(0x0Fu8), 0xBEu8),
            (Width::B16, _) => (dst_is64, Some(0x0Fu8), 0xBFu8),
            (Width::B32, true) => (true, None, 0x63u8),
            _ => return false,
        };
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.tso_plain_loads += 1;
                self.addr_modes_fused += 1;
                self.rex(is64_op, dst, hb, false);
                if let Some(o1) = opc1 {
                    self.emit_u8(o1);
                }
                self.emit_u8(opc2);
                self.emit_mem(dst, hb, disp);
                true
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.tso_plain_loads += 1;
                self.addr_modes_fused += 1;
                self.rex_sib(is64_op, dst, hi, hb, false);
                if let Some(o1) = opc1 {
                    self.emit_u8(o1);
                }
                self.emit_u8(opc2);
                self.emit_mem_sib(dst, hb, hi, scale, disp);
                true
            }
            DirectMem::Indirect => false,
        }
    }

    fn emit_movzx_addr(&mut self, is64: bool, is16: bool, dst: u8, addr: MemAddr) {
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.addr_modes_fused += 1;
                self.movzx_rm(is64, is16, dst, hb, disp);
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.addr_modes_fused += 1;
                self.movzx_rm_sib(is64, is16, dst, hb, hi, scale, disp);
            }
            DirectMem::Indirect => {
                self.emit_addr(RDX, addr);
                self.movzx_rm(is64, is16, dst, RDX, 0);
            }
        }
    }

    fn emit_xmm_load_addr(&mut self, elem: SimdElem, dst_hx: u8, addr: MemAddr) {
        self.tso_plain_loads += 1;
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.addr_modes_fused += 1;
                match elem {
                    SimdElem::F32 | SimdElem::I32 => self.movss_load_mem(dst_hx, hb, disp),
                    SimdElem::F64 | SimdElem::I64 => self.movsd_load_mem(dst_hx, hb, disp),
                    _ => self.movups_load_mem(dst_hx, hb, disp),
                }
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.addr_modes_fused += 1;
                self.sse_load_sib(elem, dst_hx, hb, hi, scale, disp);
            }
            DirectMem::Indirect => {
                self.emit_addr(RDX, addr);
                match elem {
                    SimdElem::F32 | SimdElem::I32 => self.movss_load_mem(dst_hx, RDX, 0),
                    SimdElem::F64 | SimdElem::I64 => self.movsd_load_mem(dst_hx, RDX, 0),
                    _ => self.movups_load_mem(dst_hx, RDX, 0),
                }
            }
        }
    }

    fn emit_xmm_store_addr(&mut self, elem: SimdElem, addr: MemAddr, src_hx: u8) {
        match self.resolve_direct_mem(addr) {
            DirectMem::BaseDisp(hb, disp) => {
                self.addr_modes_fused += 1;
                match elem {
                    SimdElem::F32 | SimdElem::I32 => self.movss_store_mem(hb, disp, src_hx),
                    SimdElem::F64 | SimdElem::I64 => self.movsd_store_mem(hb, disp, src_hx),
                    _ => self.movups_store_mem(hb, disp, src_hx),
                }
            }
            DirectMem::Sib(hb, hi, scale, disp) => {
                self.addr_modes_fused += 1;
                self.sse_store_sib(elem, hb, hi, scale, disp, src_hx);
            }
            DirectMem::Indirect => {
                self.emit_addr(RDX, addr);
                match elem {
                    SimdElem::F32 | SimdElem::I32 => self.movss_store_mem(RDX, 0, src_hx),
                    SimdElem::F64 | SimdElem::I64 => self.movsd_store_mem(RDX, 0, src_hx),
                    _ => self.movups_store_mem(RDX, 0, src_hx),
                }
            }
        }
    }

    fn mov_load_rm_sib(&mut self, w: Width, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        match w {
            Width::B8 => {
                self.rex_sib(false, dst, idx, base, false);
                self.emit_bytes(&[0x0F, 0xB6]);
                self.emit_mem_sib(dst, base, idx, scale, disp);
            }
            Width::B16 => {
                self.rex_sib(false, dst, idx, base, false);
                self.emit_bytes(&[0x0F, 0xB7]);
                self.emit_mem_sib(dst, base, idx, scale, disp);
            }
            Width::B32 => {
                self.rex_sib(false, dst, idx, base, false);
                self.emit_u8(0x8B);
                self.emit_mem_sib(dst, base, idx, scale, disp);
            }
            Width::B64 => {
                self.rex_sib(true, dst, idx, base, false);
                self.emit_u8(0x8B);
                self.emit_mem_sib(dst, base, idx, scale, disp);
            }
        }
    }

    fn mov_store_mr_sib(&mut self, w: Width, base: u8, idx: u8, scale: u8, disp: i32, src: u8) {
        match w {
            Width::B8 => {
                let force = (4..=7).contains(&src);
                self.rex_sib(false, src, idx, base, force);
                self.emit_u8(0x88);
                self.emit_mem_sib(src, base, idx, scale, disp);
            }
            Width::B16 => {
                self.emit_u8(0x66);
                self.rex_sib(false, src, idx, base, false);
                self.emit_u8(0x89);
                self.emit_mem_sib(src, base, idx, scale, disp);
            }
            Width::B32 => {
                self.rex_sib(false, src, idx, base, false);
                self.emit_u8(0x89);
                self.emit_mem_sib(src, base, idx, scale, disp);
            }
            Width::B64 => {
                self.rex_sib(true, src, idx, base, false);
                self.emit_u8(0x89);
                self.emit_mem_sib(src, base, idx, scale, disp);
            }
        }
    }

    fn movzx_rm_sib(&mut self, is64: bool, is16: bool, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        self.rex_sib(is64, dst, idx, base, false);
        self.emit_bytes(&[0x0F, if is16 { 0xB7 } else { 0xB6 }]);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn lea_sib_w(&mut self, is64: bool, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        self.rex_sib(is64, dst, idx, base, false);
        self.emit_u8(0x8D);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn lea_sib(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        self.lea_sib_w(true, dst, base, idx, scale, disp);
    }

    fn sse_load_sib(&mut self, elem: SimdElem, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        match elem {
            SimdElem::F32 | SimdElem::I32 => self.emit_u8(0xF3),
            SimdElem::F64 | SimdElem::I64 => self.emit_u8(0xF2),
            _ => {}
        }
        self.rex_sib(false, dst, idx, base, false);
        self.emit_bytes(&[0x0F, 0x10]);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn sse_store_sib(&mut self, elem: SimdElem, base: u8, idx: u8, scale: u8, disp: i32, src: u8) {
        match elem {
            SimdElem::F32 | SimdElem::I32 => self.emit_u8(0xF3),
            SimdElem::F64 | SimdElem::I64 => self.emit_u8(0xF2),
            _ => {}
        }
        self.rex_sib(false, src, idx, base, false);
        self.emit_bytes(&[0x0F, 0x11]);
        self.emit_mem_sib(src, base, idx, scale, disp);
    }

    fn push_r64(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + (r & 7));
    }

    fn pop_r64(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + (r & 7));
    }

    fn add_r64_imm32(&mut self, r: u8, imm: u32) {
        self.rex(true, 0, r, false);
        if imm <= 127 {
            self.emit_bytes(&[0x83, modrm(3, 0, r), imm as u8]);
        } else {
            self.emit_bytes(&[0x81, modrm(3, 0, r)]);
            self.emit_bytes(&imm.to_le_bytes());
        }
    }

    fn sub_r64_imm32(&mut self, r: u8, imm: u32) {
        self.rex(true, 5, r, false);
        if imm <= 127 {
            self.emit_bytes(&[0x83, modrm(3, 5, r), imm as u8]);
        } else {
            self.emit_bytes(&[0x81, modrm(3, 5, r)]);
            self.emit_bytes(&imm.to_le_bytes());
        }
    }

    fn mov_r_imm32(&mut self, dst: u8, imm: u32) {
        if dst >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0xB8 + (dst & 7));
        self.emit_bytes(&imm.to_le_bytes());
    }

    fn mov_r_imm64(&mut self, dst: u8, imm: u64) {
        if let Some((lo, hi)) = self.reloc_range {
            if imm >= lo && imm < hi {
                self.rex(true, 0, dst, true);
                self.emit_u8(0xB8 + (dst & 7));
                let host_offset = self.code.len() as u32;
                self.emit_bytes(&imm.to_le_bytes());
                self.relocs.push(AotReloc {
                    host_offset,
                    addend: (imm - lo) as i64,
                    kind: AotRelocKind::X64Imm64,
                });
                return;
            }
        }
        if imm <= u32::MAX as u64 {
            self.mov_r_imm32(dst, imm as u32);
        } else {
            self.rex(true, 0, dst, true);
            self.emit_u8(0xB8 + (dst & 7));
            self.emit_bytes(&imm.to_le_bytes());
        }
    }

    fn mov_rr(&mut self, is64: bool, dst: u8, src: u8) {
        self.rex(is64, src, dst, false);
        self.emit_bytes(&[0x89, modrm(3, src, dst)]);
    }

    fn mov_rr_width(&mut self, w: Width, dst: u8, src: u8) {
        match w {
            Width::B8 => {
                let force = (4..=7).contains(&dst) || (4..=7).contains(&src);
                self.rex(false, src, dst, force);
                self.emit_bytes(&[0x88, modrm(3, src, dst)]);
            }
            Width::B16 => {
                self.emit_u8(0x66);
                self.rex(false, src, dst, false);
                self.emit_bytes(&[0x89, modrm(3, src, dst)]);
            }
            Width::B32 => self.mov_rr(false, dst, src),
            Width::B64 => self.mov_rr(true, dst, src),
        }
    }

    fn mov_load_rm(&mut self, w: Width, dst: u8, base: u8, disp: i32) {
        match w {
            Width::B8 => {
                self.rex(false, dst, base, false);
                self.emit_bytes(&[0x0F, 0xB6]); // MOVZX r32, byte [mem]
                self.emit_mem(dst, base, disp);
            }
            Width::B16 => {
                self.rex(false, dst, base, false);
                self.emit_bytes(&[0x0F, 0xB7]); // MOVZX r32, word [mem]
                self.emit_mem(dst, base, disp);
            }
            Width::B32 => {
                self.rex(false, dst, base, false);
                self.emit_u8(0x8B);
                self.emit_mem(dst, base, disp);
            }
            Width::B64 => {
                self.rex(true, dst, base, false);
                self.emit_u8(0x8B);
                self.emit_mem(dst, base, disp);
            }
        }
    }

    fn mov_store_mr(&mut self, w: Width, base: u8, disp: i32, src: u8) {
        match w {
            Width::B8 => {
                let force = (4..=7).contains(&src);
                self.rex(false, src, base, force);
                self.emit_u8(0x88);
                self.emit_mem(src, base, disp);
            }
            Width::B16 => {
                self.emit_u8(0x66);
                self.rex(false, src, base, false);
                self.emit_u8(0x89);
                self.emit_mem(src, base, disp);
            }
            Width::B32 => {
                self.rex(false, src, base, false);
                self.emit_u8(0x89);
                self.emit_mem(src, base, disp);
            }
            Width::B64 => {
                self.rex(true, src, base, false);
                self.emit_u8(0x89);
                self.emit_mem(src, base, disp);
            }
        }
    }

    fn movzx_rr(&mut self, is64: bool, is16: bool, dst: u8, src: u8) {
        let force = !is16 && (4..=7).contains(&src);
        self.rex(is64, dst, src, force);
        self.emit_bytes(&[0x0F, if is16 { 0xB7 } else { 0xB6 }, modrm(3, dst, src)]);
    }

    fn movzx_rm(&mut self, is64: bool, is16: bool, dst: u8, base: u8, disp: i32) {
        self.rex(is64, dst, base, false);
        self.emit_bytes(&[0x0F, if is16 { 0xB7 } else { 0xB6 }]);
        self.emit_mem(dst, base, disp);
    }

    fn movsx_rr(&mut self, is64: bool, kind: u8, dst: u8, src: u8) {
        let force = kind == 0 && (4..=7).contains(&src);
        self.rex(is64, dst, src, force);
        self.emit_bytes(&[0x0F, if kind == 1 { 0xBF } else { 0xBE }, modrm(3, dst, src)]);
    }

    fn movsxd_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, src, false);
        self.emit_bytes(&[0x63, modrm(3, dst, src)]);
    }

    fn lea_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, base, false);
        self.emit_u8(0x8D);
        self.emit_mem(dst, base, disp);
    }

    fn alu_rr(&mut self, is64: bool, op: AluBinOp, dst: u8, src: u8) {
        if op == AluBinOp::Mul {
            self.rex(is64, dst, src, false);
            self.emit_bytes(&[0x0F, 0xAF, modrm(3, dst, src)]);
            return;
        }
        let opc = match op {
            AluBinOp::Add => 0x01,
            AluBinOp::Sub => 0x29,
            AluBinOp::And => 0x21,
            AluBinOp::Or => 0x09,
            AluBinOp::Xor => 0x31,
            _ => unreachable!(),
        };
        self.rex(is64, src, dst, false);
        self.emit_bytes(&[opc, modrm(3, src, dst)]);
    }

    fn alu_ri(&mut self, is64: bool, op: AluBinOp, dst: u8, imm: i32) {
        let sub = match op {
            AluBinOp::Add => 0u8,
            AluBinOp::Or => 1,
            AluBinOp::And => 4,
            AluBinOp::Sub => 5,
            AluBinOp::Xor => 6,
            _ => unreachable!(),
        };
        self.rex(is64, sub, dst, false);
        if (-128..=127).contains(&imm) {
            self.emit_bytes(&[0x83, modrm(3, sub, dst), imm as i8 as u8]);
        } else {
            self.emit_bytes(&[0x81, modrm(3, sub, dst)]);
            self.emit_bytes(&imm.to_le_bytes());
        }
    }

    fn shift_ri(&mut self, is64: bool, op: AluBinOp, dst: u8, imm: u8) {
        let ext = match op {
            AluBinOp::Shl => 4,
            AluBinOp::Shr => 5,
            AluBinOp::Sar => 7,
            _ => unreachable!(),
        };
        self.rex(is64, ext, dst, false);
        self.emit_bytes(&[0xC1, modrm(3, ext, dst), imm]);
    }

    fn shift_rcl(&mut self, is64: bool, op: AluBinOp, dst: u8) {
        let ext = match op {
            AluBinOp::Shl => 4,
            AluBinOp::Shr => 5,
            AluBinOp::Sar => 7,
            _ => unreachable!(),
        };
        self.rex(is64, ext, dst, false);
        self.emit_bytes(&[0xD3, modrm(3, ext, dst)]);
    }

    fn cmp_rr(&mut self, is64: bool, lhs: u8, rhs: u8) {
        self.rex(is64, rhs, lhs, false);
        self.emit_bytes(&[0x39, modrm(3, rhs, lhs)]);
    }

    fn cmp_rm64_r64(&mut self, base: u8, disp: i32, reg: u8) {
        self.rex(true, reg, base, false);
        self.emit_u8(0x39);
        self.emit_mem(reg, base, disp);
    }

    fn cmp_r64_rm64(&mut self, reg: u8, base: u8, disp: i32) {
        self.rex(true, reg, base, false);
        self.emit_u8(0x3B);
        self.emit_mem(reg, base, disp);
    }

    fn cmp_r64_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(true, 7, dst, false);
        self.emit_bytes(&[0x81, modrm(3, 7, dst)]);
        self.emit_bytes(&imm.to_le_bytes());
    }

    fn cmp_ri(&mut self, is64: bool, dst: u8, imm: i32) {
        self.rex(is64, 7, dst, false);
        if (-128..=127).contains(&imm) {
            self.emit_bytes(&[0x83, modrm(3, 7, dst), imm as i8 as u8]);
        } else {
            self.emit_bytes(&[0x81, modrm(3, 7, dst)]);
            self.emit_bytes(&imm.to_le_bytes());
        }
    }

    fn test_ri(&mut self, is64: bool, dst: u8, imm: i32) {
        self.rex(is64, 0, dst, false);
        self.emit_bytes(&[0xF7, modrm(3, 0, dst)]);
        self.emit_bytes(&imm.to_le_bytes());
    }

    fn and_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 4, dst, false);
        self.emit_bytes(&[0x81, modrm(3, 4, dst)]);
        self.emit_bytes(&imm.to_le_bytes());
    }

    fn nop5(&mut self) {
        self.emit_bytes(&[0x0F, 0x1F, 0x44, 0x00, 0x00]);
    }

    fn jmp_mem64(&mut self, base: u8, disp: i32) {
        self.rex(false, 4, base, false);
        self.emit_u8(0xFF);
        self.emit_mem(4, base, disp);
    }

    fn test_rr(&mut self, is64: bool, lhs: u8, rhs: u8) {
        self.rex(is64, rhs, lhs, false);
        self.emit_bytes(&[0x85, modrm(3, rhs, lhs)]);
    }

    fn neg_r(&mut self, is64: bool, dst: u8) {
        self.rex(is64, 3, dst, false);
        self.emit_bytes(&[0xF7, modrm(3, 3, dst)]);
    }

    fn not_r(&mut self, is64: bool, dst: u8) {
        self.rex(is64, 2, dst, false);
        self.emit_bytes(&[0xF7, modrm(3, 2, dst)]);
    }

    fn bswap_r(&mut self, is64: bool, dst: u8) {
        self.rex(is64, 0, dst, false);
        self.emit_bytes(&[0x0F, 0xC8 + (dst & 7)]);
    }

    fn cmovcc_rr(&mut self, is64: bool, xcc: u8, dst: u8, src: u8) {
        self.rex(is64, dst, src, false);
        self.emit_bytes(&[0x0F, 0x40 + xcc, modrm(3, dst, src)]);
    }

    fn setcc_r8(&mut self, xcc: u8, dst: u8) {
        let force = (4..=7).contains(&dst);
        self.rex(false, 0, dst, force);
        self.emit_bytes(&[0x0F, 0x90 + xcc, modrm(3, 0, dst)]);
    }

    fn jmp_rel32_placeholder(&mut self) -> usize {
        self.emit_u8(0xE9);
        let off = self.code.len();
        self.emit_bytes(&[0, 0, 0, 0]);
        off
    }

    fn jcc_rel32_placeholder(&mut self, xcc: u8) -> usize {
        self.emit_bytes(&[0x0F, 0x80 + xcc]);
        let off = self.code.len();
        self.emit_bytes(&[0, 0, 0, 0]);
        off
    }

    fn sse_rr(&mut self, prefix: Option<u8>, opc: u8, dst: u8, src: u8) {
        if let Some(p) = prefix {
            self.emit_u8(p);
        }
        self.rex(false, dst, src, false);
        self.emit_bytes(&[0x0F, opc, modrm(3, dst, src)]);
    }

    fn vex3_rr(
        &mut self,
        w: bool,
        l: bool,
        mmmmm: u8,
        pp: u8,
        reg: u8,
        vvvv: u8,
        rm: u8,
        opc: u8,
    ) {
        let r_inv = (!(reg >> 3)) & 1;
        let b_inv = (!(rm >> 3)) & 1;
        let b1 = (r_inv << 7) | 0x40 | (b_inv << 5) | (mmmmm & 0x1F);
        let b2 = ((w as u8) << 7) | (((!vvvv) & 0xF) << 3) | ((l as u8) << 2) | (pp & 3);
        self.emit_bytes(&[0xC4, b1, b2, opc, modrm(3, reg, rm)]);
        self.vex_insts_emitted += 1;
    }

    fn rorx_ri(&mut self, is64: bool, dst: u8, src: u8, imm8: u8) {
        self.vex3_rr(is64, false, 3, 3, dst, 0, src, 0xF0);
        self.emit_u8(imm8);
    }

    fn shlx_rrr(&mut self, is64: bool, dst: u8, src: u8, cnt: u8) {
        self.vex3_rr(is64, false, 2, 1, dst, cnt, src, 0xF7);
    }

    fn shrx_rrr(&mut self, is64: bool, dst: u8, src: u8, cnt: u8) {
        self.vex3_rr(is64, false, 2, 3, dst, cnt, src, 0xF7);
    }

    fn sarx_rrr(&mut self, is64: bool, dst: u8, src: u8, cnt: u8) {
        self.vex3_rr(is64, false, 2, 2, dst, cnt, src, 0xF7);
    }

    fn andn_rrr(&mut self, is64: bool, dst: u8, inv_src: u8, src2: u8) {
        self.vex3_rr(is64, false, 2, 0, dst, inv_src, src2, 0xF2);
    }

    fn copy_xmm(&mut self, dst: u8, src: u8, elem: SimdElem) {
        if dst == src {
            return;
        }
        match elem {
            SimdElem::F32 | SimdElem::I32 => self.movss_rr(dst, src),
            SimdElem::F64 | SimdElem::I64 => self.movsd_rr(dst, src),
            _ => self.movups_rr(dst, src),
        }
    }

    fn movups_rr(&mut self, dst: u8, src: u8) {
        self.sse_rr(None, 0x10, dst, src);
    }

    fn movss_rr(&mut self, dst: u8, src: u8) {
        self.sse_rr(Some(0xF3), 0x10, dst, src);
    }

    fn movsd_rr(&mut self, dst: u8, src: u8) {
        self.sse_rr(Some(0xF2), 0x10, dst, src);
    }

    fn movups_load_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, base, false);
        self.emit_bytes(&[0x0F, 0x10]);
        self.emit_mem(dst, base, disp);
    }

    fn movups_store_mem(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(false, src, base, false);
        self.emit_bytes(&[0x0F, 0x11]);
        self.emit_mem(src, base, disp);
    }

    fn movss_load_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_u8(0xF3);
        self.rex(false, dst, base, false);
        self.emit_bytes(&[0x0F, 0x10]);
        self.emit_mem(dst, base, disp);
    }

    fn movss_store_mem(&mut self, base: u8, disp: i32, src: u8) {
        self.emit_u8(0xF3);
        self.rex(false, src, base, false);
        self.emit_bytes(&[0x0F, 0x11]);
        self.emit_mem(src, base, disp);
    }

    fn movsd_load_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_u8(0xF2);
        self.rex(false, dst, base, false);
        self.emit_bytes(&[0x0F, 0x10]);
        self.emit_mem(dst, base, disp);
    }

    fn movsd_store_mem(&mut self, base: u8, disp: i32, src: u8) {
        self.emit_u8(0xF2);
        self.rex(false, src, base, false);
        self.emit_bytes(&[0x0F, 0x11]);
        self.emit_mem(src, base, disp);
    }

    fn movd_xmm_gpr(&mut self, xmm: u8, gpr: u8) {
        self.emit_u8(0x66);
        self.rex(false, xmm, gpr, false);
        self.emit_bytes(&[0x0F, 0x6E, modrm(3, xmm, gpr)]);
    }

    fn movq_xmm_gpr(&mut self, xmm: u8, gpr: u8) {
        self.emit_u8(0x66);
        self.rex(true, xmm, gpr, false);
        self.emit_bytes(&[0x0F, 0x6E, modrm(3, xmm, gpr)]);
    }

    fn movq_gpr_xmm(&mut self, gpr: u8, xmm: u8) {
        self.emit_u8(0x66);
        self.rex(true, xmm, gpr, false);
        self.emit_bytes(&[0x0F, 0x7E, modrm(3, xmm, gpr)]);
    }

    fn emit_cvt_u64_to_fp(&mut self, dst_hx: u8, src_hr: u8, is_f64: bool) {
        self.sse_rr(Some(0x66), 0xEF, dst_hx, dst_hx); // PXOR dst, dst
        self.test_rr(true, src_hr, src_hr);
        let js_off = self.jcc_rel32_placeholder(8 /* S */);
        self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.rex(true, dst_hx, src_hr, false);
        self.emit_bytes(&[0x0F, 0x2A, modrm(3, dst_hx, src_hr)]);
        let jmp_done = self.jmp_rel32_placeholder();
        let big_off = self.code.len();
        self.mov_rr(true, RCX, src_hr);
        self.shift_ri(true, AluBinOp::Shr, src_hr, 1);
        self.alu_ri(true, AluBinOp::And, RCX, 1);
        self.alu_rr(true, AluBinOp::Or, src_hr, RCX);
        self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.rex(true, dst_hx, src_hr, false);
        self.emit_bytes(&[0x0F, 0x2A, modrm(3, dst_hx, src_hr)]);
        self.sse_rr(
            Some(if is_f64 { 0xF2 } else { 0xF3 }),
            0x58,
            dst_hx,
            dst_hx,
        );
        let done_off = self.code.len();
        let rel_js = (big_off as isize - (js_off as isize + 4)) as i32;
        self.code[js_off..js_off + 4].copy_from_slice(&rel_js.to_le_bytes());
        let rel_done = (done_off as isize - (jmp_done as isize + 4)) as i32;
        self.code[jmp_done..jmp_done + 4].copy_from_slice(&rel_done.to_le_bytes());
    }

    fn zero_hi64(&mut self, d_hx: u8) {
        let z = if d_hx == XSCR1 { XSCR0 } else { XSCR1 };
        self.sse_rr(Some(0x66), 0xEF, z, z); // PXOR z, z
        self.sse_rr(Some(0x66), 0x6C, d_hx, z); // PUNPCKLQDQ d_hx, z
    }
}

fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
    (md << 6) | ((reg & 7) << 3) | (rm & 7)
}

fn cc_to_x86(cc: CondCode) -> u8 {
    match cc {
        CondCode::O => 0,
        CondCode::No => 1,
        CondCode::B => 2,
        CondCode::Ae => 3,
        CondCode::E => 4,
        CondCode::Ne => 5,
        CondCode::Be => 6,
        CondCode::A => 7,
        CondCode::S => 8,
        CondCode::Ns => 9,
        CondCode::P => 10,
        CondCode::Np => 11,
        CondCode::L => 12,
        CondCode::Ge => 13,
        CondCode::Le => 14,
        CondCode::G => 15,
    }
}
