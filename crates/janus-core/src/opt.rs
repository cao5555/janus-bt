//! Optimizer passes operating on guest-agnostic `IrRegion`:
//! 1. Dead Flag Elimination (DFE) via backward CFG liveness
//! 2. Redundant `MOV r, r` & zero-op `ADD/SUB/OR/XOR r, 0` elimination
//! 3. Power-of-2 `MUL` strength reduction (`-> SHL`)
//! 4. Integer `MADD` fusion (`MUL; ADD -> MADD`)
//! 5. Auto-vectorized `VecSumU64Loop` fusion (8× u64 NEON reduction + scalar tail)
//! 6. Post-index `LDR/STR` fusion (when `has_tso` is enabled)
//! 7. `TEST r, r; JE/JNE -> CBZ/CBNZ` fusion

use crate::ir::{
    AluBinOp, CondCode, FpBinOp, GuestArch, IrInst, IrRegion, MemAddr, MemOrder, Operand, SegBase,
    ShiftKind, SimdBitOp, SimdElem, Terminator, Width, XmmSrc,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptStats {
    pub flags_before: usize,
    pub flags_eliminated: usize,
    pub addr_modes_fused: usize,
    pub post_idx_fused: usize,
    pub vec_loops_fused: usize,
    pub strided_loops_fused: usize,
    pub xmm_fill_loops_fused: usize,
    pub xmm_perms_fused: usize,
    pub fp_slp_packed: usize,
    pub loops_unrolled: usize,
    pub inlined_calls: usize,
    pub strength_reduced: usize,
    pub cbz_fused: usize,
    pub madd_fused: usize,
    pub licm_consts_hoisted: usize,
    pub ea_cse_hits: usize,
    pub dead_insts_removed: usize,
    pub blocks_scheduled: usize,
    pub insts_reordered: usize,
    pub arm64_insts_reordered: usize,
}

pub fn optimize_region(region: &mut IrRegion, enable_dfe: bool) -> OptStats {
    optimize_region_with_caps(region, enable_dfe, true)
}

pub fn optimize_region_with_caps(region: &mut IrRegion, enable_opt: bool, has_tso: bool) -> OptStats {
    optimize_region_full(region, enable_opt, has_tso, enable_opt)
}

pub fn optimize_region_full(
    region: &mut IrRegion,
    enable_opt: bool,
    has_tso: bool,
    enable_sched: bool,
) -> OptStats {
    if !enable_opt {
        let mut before = 0;
        for b in &region.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::Alu { set_flags: true, .. }
                    | IrInst::Alu3 { set_flags: true, .. }
                    | IrInst::Alu3Shifted { set_flags: true, .. }
                    | IrInst::AluMem { set_flags: true, .. }
                    | IrInst::Neg { set_flags: true, .. } => before += 1,
                    _ => {}
                }
            }
        }
        return OptStats {
            flags_before: before,
            ..OptStats::default()
        };
    }

    // 1. Fuse TEST r, r; JE/JNE -> CBZ/CBNZ first so dead flags feeding the old TEST can be removed.
    let cbz_fused = fuse_cbz_branches(region);

    // 2. Backward CFG Dead Flag Elimination.
    let mut stats = dead_flag_elimination(region);
    stats.cbz_fused = cbz_fused;

    // 3. Fuse counted contiguous u64 sum loops, strided store loops, & contiguous XMM fill loops BEFORE post-index fusion.
    if has_tso {
        stats.vec_loops_fused = fuse_vec_sum_u64_loops(region);
        stats.strided_loops_fused = fuse_strided_store_loops(region);
        if region.arch != GuestArch::Arm64 {
            stats.xmm_fill_loops_fused = fuse_xmm_fill_loops(region);
        }
    }

    // 4. Per-block peepholes (redundant mov/zero-alu, strength reduction, MADD, post-index).
    let n_blocks = region.blocks.len();
    let dead_hi64_masks: Vec<u16> = if region.arch != GuestArch::Arm64 {
        (0..n_blocks)
            .map(|bi| compute_dead_hi64_on_exit(region, bi))
            .collect()
    } else {
        vec![0u16; n_blocks]
    };
    for (bi, bb) in region.blocks.iter_mut().enumerate() {
        run_block_peepholes(&mut bb.insts, has_tso, &mut stats);
        fuse_shifted_alu_in_block(&mut bb.insts);
        if region.arch != GuestArch::Arm64 {
            run_fp_peepholes_in_block(&mut bb.insts, dead_hi64_masks[bi]);
        }
    }

    // 4b. Fuse x86 unary SIMD byte permutation chains (e.g. punpcklbw+punpcklwd+pshufd -> TBL).
    if region.arch != GuestArch::Arm64 {
        stats.xmm_perms_fused = fuse_xmm_perm_chains(region);
    }

    // 5. 2x unroll small register/read-only counted NE self-loops (+ XMM renaming & 2-lane F64 SLP).
    stats.loops_unrolled = unroll_counted_ne_loops(region, &mut stats);

    // 6. Stage 1 guest-agnostic IR dependency-DAG list scheduler.
    if enable_sched {
        let s = crate::sched::schedule_region(region);
        stats.blocks_scheduled = s.blocks_scheduled;
        stats.insts_reordered = s.insts_reordered;
    }

    stats
}

fn fuse_strided_store_loops(region: &mut IrRegion) -> usize {
    let mut fused = 0;
    for bb in &mut region.blocks {
        let (cc, fallthrough) = match bb.term {
            Terminator::CondBranch {
                cc: cc @ (CondCode::B | CondCode::Be),
                target,
                fallthrough,
            } if target == bb.id && fallthrough != bb.id => (cc, fallthrough),
            _ => continue,
        };

        let mut first_pc: Option<IrInst> = None;
        let mut real: Vec<&IrInst> = Vec::with_capacity(3);
        for inst in &bb.insts {
            if matches!(inst, IrInst::GuestPc(_)) {
                if first_pc.is_none() {
                    first_pc = Some(inst.clone());
                }
            } else {
                real.push(inst);
            }
        }
        if real.len() != 3 {
            continue;
        }

        // 1. Store { addr: [r_a + r_b], src: val, width, Tso|Relaxed }
        let (r_a, r_b, val, width) = match *real[0] {
            IrInst::Store {
                addr,
                src,
                width,
                order: MemOrder::Tso | MemOrder::Relaxed,
            } if addr.seg == SegBase::None
                && addr.abs_base.is_none()
                && addr.disp == 0
                && addr.scale == 1 =>
            {
                match (addr.base, addr.index) {
                    (Some(a), Some(b)) => (a, b, src, width),
                    _ => continue,
                }
            }
            _ => continue,
        };

        // 2. Add idx, stride (B64, flags dead)
        let (idx, stride) = match *real[1] {
            IrInst::Alu {
                op: AluBinOp::Add,
                dst,
                src: Operand::Reg(s),
                width: Width::B64,
                set_flags: false,
            } => (dst, s),
            _ => continue,
        };
        if idx != r_a && idx != r_b {
            continue;
        }
        let base = if idx == r_a { r_b } else { r_a };
        if base == idx || base == stride || idx == stride {
            continue;
        }

        // 3. Cmp idx, bound (B64)
        let bound = match *real[2] {
            IrInst::Cmp {
                lhs,
                rhs,
                width: Width::B64,
            } if lhs == idx => rhs,
            _ => continue,
        };

        // Ensure val & bound are safe (Imm or Reg != idx).
        let val_ok = match val {
            Operand::Imm(_) => true,
            Operand::Reg(v) => v != idx,
            Operand::Mem(_) => false,
        };
        let bound_ok = match bound {
            Operand::Imm(_) => true,
            Operand::Reg(b) => b != idx,
            Operand::Mem(_) => false,
        };
        if !val_ok || !bound_ok {
            continue;
        }

        bb.insts.clear();
        if let Some(pc) = first_pc {
            bb.insts.push(pc);
        }
        bb.insts.push(IrInst::StridedStoreLoop {
            base,
            idx,
            stride,
            val,
            bound,
            width,
            inclusive: cc == CondCode::Be,
        });
        bb.term = Terminator::Branch {
            target: fallthrough,
        };
        fused += 1;
    }
    fused
}

fn fuse_xmm_fill_loops(region: &mut IrRegion) -> usize {
    let mut fused = 0;
    for bb in &mut region.blocks {
        let fallthrough = match bb.term {
            Terminator::CondBranch {
                cc: CondCode::Ne,
                target,
                fallthrough,
            } if target == bb.id && fallthrough != bb.id => fallthrough,
            _ => continue,
        };

        let mut first_pc: Option<IrInst> = None;
        let mut real: Vec<&IrInst> = Vec::with_capacity(bb.insts.len());
        for inst in &bb.insts {
            if matches!(inst, IrInst::GuestPc(_)) {
                if first_pc.is_none() {
                    first_pc = Some(inst.clone());
                }
            } else {
                real.push(inst);
            }
        }
        // Require at least 2 contiguous XmmStore + Add + Cmp.
        if real.len() < 4 {
            continue;
        }
        let k = real.len() - 2;
        if k > 64 {
            continue;
        }

        let (idx, step) = match *real[k] {
            IrInst::Alu {
                op: AluBinOp::Add,
                dst,
                src: Operand::Imm(s),
                width: Width::B64,
                set_flags: false,
            } => (dst, s),
            _ => continue,
        };
        let step_bytes = (k as u64) * 16;

        let bound = match *real[k + 1] {
            IrInst::Cmp {
                lhs,
                rhs,
                width: Width::B64,
            } if lhs == idx => rhs,
            _ => continue,
        };
        let bound_ok = match bound {
            Operand::Imm(_) => true,
            Operand::Reg(b) => b != idx,
            Operand::Mem(_) => false,
        };
        if !bound_ok {
            continue;
        }

        let mut src_xmm_opt: Option<u8> = None;
        let mut base_opt: Option<u8> = None;
        let mut scale_opt: Option<u8> = None;
        let mut disps: Vec<i32> = Vec::with_capacity(k);
        let mut ok = true;
        for inst in &real[..k] {
            match **inst {
                IrInst::XmmStore {
                    addr,
                    src,
                    elem: SimdElem::Bits128,
                } if addr.seg == SegBase::None
                    && addr.abs_base.is_none()
                    && matches!(addr.scale, 1 | 2 | 4 | 8) =>
                {
                    if let Some(prev_s) = scale_opt {
                        if prev_s != addr.scale {
                            ok = false;
                            break;
                        }
                    } else {
                        scale_opt = Some(addr.scale);
                    }
                    let base = if addr.scale == 1 {
                        match (addr.base, addr.index) {
                            (Some(a), Some(b)) if a == idx && b != idx => b,
                            (Some(a), Some(b)) if b == idx && a != idx => a,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        match (addr.base, addr.index) {
                            (Some(b), Some(i)) if i == idx && b != idx => b,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    };
                    if let Some(sx) = src_xmm_opt {
                        if sx != src {
                            ok = false;
                            break;
                        }
                    } else {
                        src_xmm_opt = Some(src);
                    }
                    if let Some(prev_b) = base_opt {
                        if prev_b != base {
                            ok = false;
                            break;
                        }
                    } else {
                        base_opt = Some(base);
                    }
                    disps.push(addr.disp);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let (Some(src_xmm), Some(base), Some(scale)) = (src_xmm_opt, base_opt, scale_opt) else {
            continue;
        };
        if step.checked_mul(scale as u64) != Some(step_bytes) {
            continue;
        }
        disps.sort_unstable();
        let start_disp = disps[0];
        let mut contiguous = true;
        for (i, &d) in disps.iter().enumerate() {
            match start_disp.checked_add((i as i32) * 16) {
                Some(exp) if exp == d => {}
                _ => {
                    contiguous = false;
                    break;
                }
            }
        }
        if !contiguous {
            continue;
        }

        bb.insts.clear();
        if let Some(pc) = first_pc {
            bb.insts.push(pc);
        }
        bb.insts.push(IrInst::XmmFillLoop {
            base,
            idx,
            src_xmm,
            start_disp,
            step_bytes: step_bytes as u32,
            scale,
            bound,
        });
        bb.term = Terminator::Branch {
            target: fallthrough,
        };
        fused += 1;
    }
    fused
}

fn pshufd_tbl(imm8: u8) -> [u8; 16] {
    let mut tbl = [0u8; 16];
    for lane in 0..4usize {
        let sel = ((imm8 >> (lane * 2)) & 3) as u8;
        for b in 0..4usize {
            tbl[lane * 4 + b] = sel * 4 + b as u8;
        }
    }
    tbl
}

fn compose_perm(first: [u8; 16], second: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = first[second[i] as usize];
    }
    out
}

fn unary_perm_table(inst: &IrInst) -> Option<(u8, u8, [u8; 16])> {
    match *inst {
        IrInst::XmmUnpack {
            dst,
            src: XmmSrc::Reg(s),
            elem_size,
            high,
        } if dst == s => {
            let eb = elem_size.bytes() as usize;
            if !matches!(eb, 1 | 2 | 4 | 8) {
                return None;
            }
            let base_off = if high { 8usize } else { 0usize };
            let pairs = 8 / eb;
            let mut tbl = [0u8; 16];
            for p in 0..pairs {
                let src_off = base_off + p * eb;
                let dst_off = p * eb * 2;
                for b in 0..eb {
                    let v = (src_off + b) as u8;
                    tbl[dst_off + b] = v;
                    tbl[dst_off + eb + b] = v;
                }
            }
            Some((dst, s, tbl))
        }
        IrInst::XmmPshufd {
            dst,
            src: XmmSrc::Reg(s),
            imm8,
        } => Some((dst, s, pshufd_tbl(imm8))),
        IrInst::XmmPermBytes { dst, src, tbl } => Some((dst, src, tbl)),
        _ => None,
    }
}

/// Returns `(read_mask, write_mask, full128_overwrite_mask, is_barrier)` over guest XMM0..15.
pub(crate) fn inst_xmm_rw(inst: &IrInst) -> (u16, u16, u16, bool) {
    let xb = |r: u8| if r < 16 { 1u16 << r } else { 0 };
    let xsrc_r = |s: XmmSrc| match s {
        XmmSrc::Reg(r) => xb(r),
        XmmSrc::Mem(_) => 0,
    };
    match *inst {
        IrInst::GuestPc(_)
        | IrInst::Nop
        | IrInst::Fence
        | IrInst::Mov { .. }
        | IrInst::MovZx { .. }
        | IrInst::MovSx { .. }
        | IrInst::Lea { .. }
        | IrInst::Load { .. }
        | IrInst::Store { .. }
        | IrInst::StoreHighByte { .. }
        | IrInst::LoadPostIdx { .. }
        | IrInst::StorePostIdx { .. }
        | IrInst::Alu { .. }
        | IrInst::Alu3 { .. }
        | IrInst::Alu3Shifted { .. }
        | IrInst::AluMem { .. }
        | IrInst::Neg { .. }
        | IrInst::Not { .. }
        | IrInst::Cmp { .. }
        | IrInst::Test { .. }
        | IrInst::CmpMem { .. }
        | IrInst::TestMem { .. }
        | IrInst::CMov { .. }
        | IrInst::SetCc { .. }
        | IrInst::SetCcMem { .. }
        | IrInst::RotateMem { .. }
        | IrInst::Push { .. }
        | IrInst::Pop { .. }
        | IrInst::Xchg { .. }
        | IrInst::SignExtendA { .. }
        | IrInst::Div { .. }
        | IrInst::MulWide { .. }
        | IrInst::Adc { .. }
        | IrInst::Sbb { .. }
        | IrInst::Bswap { .. }
        | IrInst::BitTest { .. }
        | IrInst::BitTestMod { .. }
        | IrInst::BitScan { .. }
        | IrInst::Rotate { .. }
        | IrInst::Rotate3 { .. }
        | IrInst::Madd { .. }
        | IrInst::Msub { .. }
        | IrInst::MulHigh { .. }
        | IrInst::Div3 { .. }
        | IrInst::CondSelect { .. }
        | IrInst::CondCmp { .. }
        | IrInst::RepMovs { .. }
        | IrInst::RepStos { .. }
        | IrInst::AtomicCmpXchg { .. }
        | IrInst::AtomicXadd { .. }
        | IrInst::StridedStoreLoop { .. } => (0, 0, 0, false),
        IrInst::XmmMov { dst, src, elem } => {
            let rm = xsrc_r(src);
            let wm = xb(dst);
            let full = if matches!(elem, SimdElem::Bits128 | SimdElem::I8 | SimdElem::I16)
                || matches!(src, XmmSrc::Mem(_))
            {
                wm
            } else {
                0
            };
            (rm, wm, full, false)
        }
        IrInst::XmmStore { src, .. } => (xb(src), 0, 0, false),
        IrInst::XmmFpBin { dst, src, .. } => (xb(dst) | xsrc_r(src), xb(dst), 0, false),
        IrInst::XmmBit {
            op: SimdBitOp::Xor,
            dst,
            src: XmmSrc::Reg(s),
        } if dst == s => (0, xb(dst), xb(dst), false),
        IrInst::XmmIntBin { dst, src, .. }
        | IrInst::XmmBit { dst, src, .. }
        | IrInst::XmmCmpEq { dst, src, .. }
        | IrInst::XmmCmpGt { dst, src, .. }
        | IrInst::XmmFpMinMax { dst, src, .. }
        | IrInst::XmmUnpack { dst, src, .. }
        | IrInst::XmmPackUsWb { dst, src }
        | IrInst::XmmMulW { dst, src, .. }
        | IrInst::XmmPmaddwd { dst, src }
        | IrInst::XmmPackSsDw { dst, src }
        | IrInst::XmmPmulhw { dst, src }
        | IrInst::XmmShufps { dst, src, .. }
        | IrInst::XmmFpMinMaxP { dst, src, .. }
        | IrInst::XmmCmpScalar { dst, src, .. }
        | IrInst::XmmUmaxB { dst, src }
        | IrInst::XmmMulUdq { dst, src } => (xb(dst) | xsrc_r(src), xb(dst), 0, false),
        IrInst::XmmPinsrw { dst, .. } => (xb(dst), xb(dst), 0, false),
        IrInst::XmmPextrw { src_xmm, .. } => (xb(src_xmm), 0, 0, false),
        IrInst::XmmCvttps2dq { dst, src } => (xsrc_r(src), xb(dst), xb(dst), false),
        IrInst::XmmSqrt { dst, src, elem } => {
            if matches!(elem, SimdElem::F32 | SimdElem::F64) {
                (xsrc_r(src), xb(dst), xb(dst), false)
            } else {
                (xb(dst) | xsrc_r(src), xb(dst), 0, false)
            }
        }
        IrInst::XmmSqrtP { dst, src, .. }
        | IrInst::XmmPshufd { dst, src, .. }
        | IrInst::XmmPshufw { dst, src, .. }
        | IrInst::XmmCvtIntToFpPacked { dst, src } => (xsrc_r(src), xb(dst), xb(dst), false),
        IrInst::XmmCvtI32ToF64 { dst, src } => (xsrc_r(src), xb(dst), xb(dst), false),
        IrInst::XmmPermBytes { dst, src, .. } => (xb(src), xb(dst), xb(dst), false),
        IrInst::XmmPackF64 { dst, lo, hi } => (xb(lo) | xb(hi), xb(dst), xb(dst), false),
        IrInst::XmmExtractF64Hi { dst, src } => (xb(src), xb(dst), xb(dst), false),
        IrInst::XmmPairAddF64 { dst, src } => (xb(src), xb(dst), xb(dst), false),
        IrInst::XmmFpMulLaneF64 { dst, lhs, rhs, .. } => {
            (xb(lhs) | xb(rhs), xb(dst), xb(dst), false)
        }
        IrInst::XmmFpBin3 { dst, lhs, rhs, packed, .. } => {
            (xb(lhs) | xb(rhs), xb(dst), if packed { xb(dst) } else { 0 }, false)
        }
        IrInst::XmmCmp { lhs, rhs, .. } => (xb(lhs) | xsrc_r(rhs), 0, 0, false),
        IrInst::XmmShiftImm { dst, .. }
        | IrInst::XmmShiftBytesRight { dst, .. }
        | IrInst::XmmShiftBytesLeft { dst, .. } => {
            (xb(dst), xb(dst), 0, false)
        }
        IrInst::XmmShiftReg { dst, count, .. } => {
            (xb(dst) | xsrc_r(count), xb(dst), xb(dst), false)
        }
        IrInst::XmmConst { dst, .. } => (0, xb(dst), xb(dst), false),
        IrInst::XmmMovMaskB { src_xmm, .. } | IrInst::XmmToGpr { src_xmm, .. } => {
            (xb(src_xmm), 0, 0, false)
        }
        IrInst::GprToXmm { dst_xmm, .. } => (0, xb(dst_xmm), xb(dst_xmm), false),
        IrInst::CvtIntToFp { dst_xmm, .. } => (xb(dst_xmm), xb(dst_xmm), 0, false),
        IrInst::CvtIntMemToFp { dst_xmm, .. } => (xb(dst_xmm), xb(dst_xmm), 0, false),
        IrInst::CvtFpToInt { src_xmm, .. } => (xb(src_xmm), 0, 0, false),
        IrInst::CvtFpToFp {
            dst_xmm, src_xmm, ..
        } => (xb(dst_xmm) | xb(src_xmm), xb(dst_xmm), 0, false),
        IrInst::XmmFillLoop { src_xmm, .. } => (xb(src_xmm), 0, 0, true),
        _ => (0xFFFF, 0xFFFF, 0, true),
    }
}

fn fuse_xmm_perm_chains(region: &mut IrRegion) -> usize {
    let mut fused = 0usize;
    for bb in &mut region.blocks {
        let n = bb.insts.len();
        if n < 2 {
            continue;
        }
        let mut modified = false;
        for i in 0..n {
            let (r, src0, tbl0) = match unary_perm_table(&bb.insts[i]) {
                Some((d, s, t)) if d == s && d < 16 => (d, s, t),
                _ => continue,
            };
            let _ = src0;
            let mut cur_tbl = tbl0;
            let mut inplace_indices = vec![i];
            let mut fanout_rewrites: Vec<(usize, u8, [u8; 16])> = Vec::new();
            let mut killed_at: Option<(usize, Option<[u8; 16]>)> = None;

            for j in (i + 1)..n {
                if matches!(bb.insts[j], IrInst::GuestPc(_) | IrInst::Nop) {
                    continue;
                }
                if let Some((d, s, t)) = unary_perm_table(&bb.insts[j]) {
                    if d == r && s == r {
                        if fanout_rewrites.is_empty() {
                            cur_tbl = compose_perm(cur_tbl, t);
                            inplace_indices.push(j);
                            continue;
                        } else {
                            killed_at = Some((j, Some(compose_perm(cur_tbl, t))));
                            break;
                        }
                    }
                    if s == r && d != r && matches!(bb.insts[j], IrInst::XmmPshufd { .. }) {
                        fanout_rewrites.push((j, d, compose_perm(cur_tbl, t)));
                        continue;
                    }
                }
                let (rm, wm, full, barrier) = inst_xmm_rw(&bb.insts[j]);
                if barrier {
                    break;
                }
                let rb = 1u16 << r;
                if (rm & rb) != 0 {
                    break;
                }
                if (wm & rb) != 0 {
                    if (full & rb) != 0 {
                        killed_at = Some((j, None));
                    }
                    break;
                }
            }

            if killed_at.is_some() && !fanout_rewrites.is_empty() {
                for &idx in &inplace_indices {
                    bb.insts[idx] = IrInst::Nop;
                }
                for (idx, d, t) in fanout_rewrites {
                    bb.insts[idx] = IrInst::XmmPermBytes { dst: d, src: r, tbl: t };
                }
                if let Some((kj, Some(final_t))) = killed_at {
                    bb.insts[kj] = IrInst::XmmPermBytes {
                        dst: r,
                        src: r,
                        tbl: final_t,
                    };
                }
                fused += inplace_indices.len();
                modified = true;
            } else if inplace_indices.len() >= 2 {
                let last = *inplace_indices.last().unwrap();
                for &idx in &inplace_indices[..inplace_indices.len() - 1] {
                    bb.insts[idx] = IrInst::Nop;
                }
                bb.insts[last] = IrInst::XmmPermBytes {
                    dst: r,
                    src: r,
                    tbl: cur_tbl,
                };
                fused += inplace_indices.len() - 1;
                modified = true;
            }
        }
        if modified {
            bb.insts.retain(|inst| !matches!(inst, IrInst::Nop));
        }
    }
    fused
}

fn compute_dead_hi64_on_exit(region: &IrRegion, bb_idx: usize) -> u16 {
    let bb = &region.blocks[bb_idx];
    let fallthrough = match bb.term {
        Terminator::CondBranch {
            target,
            fallthrough,
            ..
        } if target == bb_idx && fallthrough != bb_idx && fallthrough < region.blocks.len() => {
            fallthrough
        }
        _ => return 0,
    };
    let mut dead = 0u16;
    let ft_insts = &region.blocks[fallthrough].insts;
    let ft_term_ok = matches!(
        region.blocks[fallthrough].term,
        Terminator::Return | Terminator::Branch { .. } | Terminator::CondBranch { .. }
    );
    if !ft_term_ok {
        return 0;
    }
    for r in 0..16u8 {
        let rb = 1u16 << r;
        // Require `r` to be overwritten before read inside `ft_insts`, OR completely untouched in `ft_insts`
        // when `ft` returns directly (caller-saved XMMs are dead on return in SysV).
        let mut ft_dead = false;
        let mut ft_read = false;
        for inst in ft_insts {
            if matches!(inst, IrInst::GuestPc(_) | IrInst::Nop) {
                continue;
            }
            let (rm, wm, full, barrier) = inst_xmm_rw(inst);
            if barrier {
                break;
            }
            if (rm & rb) != 0 {
                ft_read = true;
                break;
            }
            if (wm & rb) != 0 && (full & rb) != 0 {
                ft_dead = true;
                break;
            }
        }
        if ft_dead
            || (!ft_read
                && matches!(
                    region.blocks[fallthrough].term,
                    Terminator::Return | Terminator::CondBranch { target: _, fallthrough: _, .. }
                )
                && !region.blocks.iter().enumerate().any(|(oi, ob)| {
                    if oi == bb_idx || oi == fallthrough {
                        return false;
                    }
                    // Check other blocks conservatively only if `ft` doesn't return.
                    if matches!(region.blocks[fallthrough].term, Terminator::Return) {
                        return false;
                    }
                    ob.insts.iter().any(|inst| {
                        let (rm, _, _, barrier) = inst_xmm_rw(inst);
                        barrier || (rm & rb) != 0
                    })
                }))
        {
            dead |= rb;
        }
    }
    dead
}

fn run_fp_peepholes_in_block(insts: &mut Vec<IrInst>, dead_hi64_on_exit: u16) {
    let n = insts.len();
    if n < 2 {
        return;
    }
    let mut removed = vec![false; n];

    // 1. Dead zeroing (`xorps r, r`) immediately before scalar `XmmSqrt { dst: r, src != r }`.
    for i in 0..n {
        if removed[i] {
            continue;
        }
        let d = match insts[i] {
            IrInst::XmmBit {
                op: SimdBitOp::Xor,
                dst,
                src: XmmSrc::Reg(s),
            } if dst == s && dst < 16 => dst,
            _ => continue,
        };
        let mut j = i + 1;
        while j < n && (removed[j] || matches!(insts[j], IrInst::GuestPc(_))) {
            j += 1;
        }
        if j < n {
            if let IrInst::XmmSqrt {
                dst: d2,
                src,
                elem: SimdElem::F32 | SimdElem::F64,
            } = insts[j]
            {
                if d2 == d && src != XmmSrc::Reg(d) {
                    removed[i] = true;
                }
            }
        }
    }

    // 2. 3-address FP fusion: `movapd d, s; ...; op d, r -> XmmFpBin3(op, d, s, r)`.
    let is_scalar_only_read = |inst: &IrInst, r: u8| -> bool {
        match *inst {
            IrInst::XmmFpBin {
                dst,
                src,
                packed: false,
                ..
            } => dst == r || src == XmmSrc::Reg(r),
            IrInst::XmmFpBin3 {
                dst,
                lhs,
                rhs,
                packed: false,
                ..
            } => dst == r || lhs == r || rhs == r,
            IrInst::XmmSqrt {
                src: XmmSrc::Reg(s),
                elem: SimdElem::F32 | SimdElem::F64,
                ..
            } => s == r,
            IrInst::XmmCmp { rhs, lhs, .. } => lhs == r || rhs == XmmSrc::Reg(r),
            _ => false,
        }
    };
    let upper_dead_after = |insts: &[IrInst], removed: &[bool], start: usize, r: u8| -> bool {
        let rb = 1u16 << r;
        for k in start..insts.len() {
            if removed[k] || matches!(insts[k], IrInst::GuestPc(_)) {
                continue;
            }
            let (rm, wm, full, barrier) = inst_xmm_rw(&insts[k]);
            if barrier {
                return false;
            }
            if (rm & rb) != 0 && !is_scalar_only_read(&insts[k], r) {
                return false;
            }
            if (wm & rb) != 0 && (full & rb) != 0 && (rm & rb) == 0 {
                return true;
            }
            if (wm & rb) != 0 && !is_scalar_only_read(&insts[k], r) {
                return false;
            }
        }
        (dead_hi64_on_exit & rb) != 0
    };

    // 2a. Horizontal pairwise f64 add: `movapd d, s; unpckhpd d, s; addsd d, s -> XmmPairAddF64(d, s)`.
    for i in 0..n {
        if removed[i] {
            continue;
        }
        let (d, s) = match insts[i] {
            IrInst::XmmMov {
                dst,
                src: XmmSrc::Reg(src),
                elem: SimdElem::Bits128,
            } if dst != src && dst < 16 && src < 16 => (dst, src),
            _ => continue,
        };
        let mut j = i + 1;
        while j < n && (removed[j] || matches!(insts[j], IrInst::GuestPc(_))) {
            j += 1;
        }
        let mut k = j + 1;
        while k < n && (removed[k] || matches!(insts[k], IrInst::GuestPc(_))) {
            k += 1;
        }
        if j < n && k < n {
            if let (
                IrInst::XmmUnpack {
                    dst: d2,
                    src: XmmSrc::Reg(s2),
                    elem_size: Width::B64,
                    high: true,
                },
                IrInst::XmmFpBin {
                    op: FpBinOp::Add,
                    dst: d3,
                    src: XmmSrc::Reg(s3),
                    elem: SimdElem::F64,
                    packed: false,
                },
            ) = (&insts[j], &insts[k])
            {
                if *d2 == d && *s2 == s && *d3 == d && *s3 == s && upper_dead_after(insts, &removed, k + 1, d) {
                    removed[i] = true;
                    removed[j] = true;
                    insts[k] = IrInst::XmmPairAddF64 { dst: d, src: s };
                    continue;
                }
            }
        }
    }

    // 2b. Broadcast + packed f64 mul: `unpcklpd s, s; mulpd s, v -> XmmFpMulLaneF64(s, v, s, 0)`.
    // 100% bit-exact across all 128 bits!
    for i in 0..n {
        if removed[i] {
            continue;
        }
        let s = match insts[i] {
            IrInst::XmmUnpack {
                dst,
                src: XmmSrc::Reg(src),
                elem_size: Width::B64,
                high: false,
            } if dst == src && dst < 16 => dst,
            _ => continue,
        };
        let mut j = i + 1;
        while j < n && (removed[j] || matches!(insts[j], IrInst::GuestPc(_))) {
            j += 1;
        }
        if j < n {
            if let IrInst::XmmFpBin {
                op: FpBinOp::Mul,
                dst: s2,
                src: XmmSrc::Reg(v),
                elem: SimdElem::F64,
                packed: true,
            } = insts[j]
            {
                if s2 == s && v != s && v < 16 {
                    removed[i] = true;
                    insts[j] = IrInst::XmmFpMulLaneF64 {
                        dst: s,
                        lhs: v,
                        rhs: s,
                        lane: 0,
                    };
                }
            }
        }
    }

    for i in 0..n {
        if removed[i] {
            continue;
        }
        let (d, s) = match insts[i] {
            IrInst::XmmMov {
                dst,
                src: XmmSrc::Reg(src),
                elem: SimdElem::Bits128,
            } if dst != src && dst < 16 && src < 16 => (dst, src),
            _ => continue,
        };
        let db = 1u16 << d;
        let sb = 1u16 << s;
        let mut steps = 0usize;
        for j in (i + 1)..n {
            if removed[j] || matches!(insts[j], IrInst::GuestPc(_)) {
                continue;
            }
            steps += 1;
            if steps > 6 {
                break;
            }
            if let IrInst::XmmFpBin {
                op,
                dst: d2,
                src: XmmSrc::Reg(r),
                elem,
                packed,
            } = insts[j]
            {
                if d2 == d && r != d && r < 16 {
                    let safe = packed || upper_dead_after(insts, &removed, j + 1, d);
                    if safe {
                        insts[j] = IrInst::XmmFpBin3 {
                            op,
                            dst: d,
                            lhs: s,
                            rhs: r,
                            elem,
                            packed,
                        };
                        removed[i] = true;
                    }
                    break;
                }
            }
            let (rm, wm, _, barrier) = inst_xmm_rw(&insts[j]);
            if barrier || (rm & db) != 0 || (wm & db) != 0 || (wm & sb) != 0 {
                break;
            }
        }
    }

    if removed.iter().any(|&x| x) {
        let mut k = 0usize;
        insts.retain(|_| {
            let keep = !removed[k];
            k += 1;
            keep
        });
    }
}

fn is_renamable_xmm_inst(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::GuestPc(_)
            | IrInst::Nop
            | IrInst::Mov { .. }
            | IrInst::MovZx { .. }
            | IrInst::MovSx { .. }
            | IrInst::Alu { .. }
            | IrInst::Alu3 { .. }
            | IrInst::Alu3Shifted { .. }
            | IrInst::Cmp { .. }
            | IrInst::Test { .. }
            | IrInst::Load { .. }
            | IrInst::XmmMov { .. }
            | IrInst::XmmFpBin { .. }
            | IrInst::XmmFpBin3 { .. }
            | IrInst::XmmBit { .. }
            | IrInst::XmmSqrt { .. }
            | IrInst::XmmUnpack { .. }
            | IrInst::XmmPshufd { .. }
            | IrInst::XmmIntBin { .. }
            | IrInst::XmmCmpEq { .. }
            | IrInst::XmmCmpGt { .. }
            | IrInst::XmmFpMinMax { .. }
            | IrInst::XmmShiftImm { .. }
            | IrInst::XmmShiftReg { .. }
            | IrInst::XmmConst { .. }
            | IrInst::XmmPairAddF64 { .. }
            | IrInst::XmmFpMulLaneF64 { .. }
    )
}

fn inst_clean_xmm_def(inst: &IrInst) -> Option<u8> {
    match *inst {
        IrInst::XmmMov {
            dst,
            src: XmmSrc::Mem(_),
            elem: SimdElem::Bits128 | SimdElem::F64 | SimdElem::F32 | SimdElem::I64 | SimdElem::I32,
        } if dst < 16 => Some(dst),
        IrInst::XmmMov {
            dst,
            src: XmmSrc::Reg(s),
            elem: SimdElem::Bits128 | SimdElem::I64 | SimdElem::I32,
        } if dst < 16 && dst != s => Some(dst),
        IrInst::XmmFpBin3 { dst, lhs, rhs, .. } if dst < 16 && dst != lhs && dst != rhs => {
            Some(dst)
        }
        IrInst::XmmPairAddF64 { dst, src } if dst < 16 && dst != src => Some(dst),
        IrInst::XmmFpMulLaneF64 { dst, lhs, rhs, .. } if dst < 16 && dst != lhs && dst != rhs => {
            Some(dst)
        }
        IrInst::XmmSqrt { dst, src, .. } if dst < 16 && src != XmmSrc::Reg(dst) => Some(dst),
        IrInst::XmmPshufd { dst, src, .. } if dst < 16 && src != XmmSrc::Reg(dst) => Some(dst),
        IrInst::XmmConst { dst, .. } if dst < 16 => Some(dst),
        IrInst::XmmBit {
            op: SimdBitOp::Xor,
            dst,
            src: XmmSrc::Reg(s),
        } if dst < 16 && dst == s => Some(dst),
        _ => None,
    }
}

fn rename_xmm_regs(inst: &mut IrInst, map: &[(u8, u8)]) {
    let m = |r: &mut u8| {
        if let Some(&(_, nr)) = map.iter().find(|&&(o, _)| o == *r) {
            *r = nr;
        }
    };
    let mx = |s: &mut XmmSrc| {
        if let XmmSrc::Reg(r) = s {
            m(r);
        }
    };
    match inst {
        IrInst::XmmMov { dst, src, .. }
        | IrInst::XmmFpBin { dst, src, .. }
        | IrInst::XmmBit { dst, src, .. }
        | IrInst::XmmSqrt { dst, src, .. }
        | IrInst::XmmUnpack { dst, src, .. }
        | IrInst::XmmPshufd { dst, src, .. }
        | IrInst::XmmIntBin { dst, src, .. }
        | IrInst::XmmCmpEq { dst, src, .. }
        | IrInst::XmmCmpGt { dst, src, .. }
        | IrInst::XmmFpMinMax { dst, src, .. } => {
            m(dst);
            mx(src);
        }
        IrInst::XmmFpBin3 { dst, lhs, rhs, .. } => {
            m(dst);
            m(lhs);
            m(rhs);
        }
        IrInst::XmmPairAddF64 { dst, src } => {
            m(dst);
            m(src);
        }
        IrInst::XmmFpMulLaneF64 { dst, lhs, rhs, .. } => {
            m(dst);
            m(lhs);
            m(rhs);
        }
        IrInst::XmmShiftImm { dst, .. } | IrInst::XmmConst { dst, .. } => m(dst),
        IrInst::XmmShiftReg { dst, count, .. } => {
            m(dst);
            mx(count);
        }
        _ => {}
    }
}

fn try_slp_pack_f64_pair(
    copy1: &[IrInst],
    copy2_ren: &[IrInst],
    rename_map: &[(u8, u8)],
) -> Option<(Vec<IrInst>, u8, bool, bool)> {
    let map_of = |r: u8| rename_map.iter().find(|&&(o, _)| o == r).map(|&(_, n)| n);

    // Find scalar `XmmSqrt { dst: q1, src: Reg(x1), elem: F64 }` in copy1.
    let (s1, q1, x1) = copy1.iter().enumerate().find_map(|(idx, inst)| match *inst {
        IrInst::XmmSqrt {
            dst,
            src: XmmSrc::Reg(x),
            elem: SimdElem::F64,
        } if dst != x && map_of(dst).is_some() && map_of(x).is_some() => Some((idx, dst, x)),
        _ => None,
    })?;
    let q2 = map_of(q1)?;
    let x2 = map_of(x1)?;

    // Match corresponding XmmSqrt in copy2_ren at same position (skipping GuestPc).
    let s2 = copy2_ren.iter().enumerate().find_map(|(idx, inst)| match *inst {
        IrInst::XmmSqrt {
            dst,
            src: XmmSrc::Reg(x),
            elem: SimdElem::F64,
        } if dst == q2 && x == x2 => Some(idx),
        _ => None,
    })?;

    // Check optional contiguous Mul and Div immediately after sqrt in both copies.
    let next_real = |slice: &[IrInst], mut idx: usize| -> Option<usize> {
        while idx < slice.len() && matches!(slice[idx], IrInst::GuestPc(_)) {
            idx += 1;
        }
        if idx < slice.len() { Some(idx) } else { None }
    };

    let mut after1 = s1 + 1;
    let mut after2 = s2 + 1;
    let mut has_mul = false;
    if let (Some(m1), Some(m2)) = (next_real(copy1, after1), next_real(copy2_ren, after2)) {
        if matches!(
            (&copy1[m1], &copy2_ren[m2]),
            (
                IrInst::XmmFpBin {
                    op: FpBinOp::Mul,
                    dst: a,
                    src: XmmSrc::Reg(b),
                    elem: SimdElem::F64,
                    packed: false,
                },
                IrInst::XmmFpBin {
                    op: FpBinOp::Mul,
                    dst: c,
                    src: XmmSrc::Reg(d),
                    elem: SimdElem::F64,
                    packed: false,
                },
            ) if *a == q1 && *b == x1 && *c == q2 && *d == x2
        ) {
            has_mul = true;
            after1 = m1 + 1;
            after2 = m2 + 1;
        }
    }

    let mut div_pair: Option<(u8, u8)> = None;
    if let (Some(v1), Some(v2)) = (next_real(copy1, after1), next_real(copy2_ren, after2)) {
        if let (
            IrInst::XmmFpBin {
                op: FpBinOp::Div,
                dst: d1,
                src: XmmSrc::Reg(r1),
                elem: SimdElem::F64,
                packed: false,
            },
            IrInst::XmmFpBin {
                op: FpBinOp::Div,
                dst: d2,
                src: XmmSrc::Reg(r2),
                elem: SimdElem::F64,
                packed: false,
            },
        ) = (&copy1[v1], &copy2_ren[v2])
        {
            if *r1 == q1
                && *r2 == q2
                && *d1 != q1
                && *d1 != x1
                && map_of(*d1) == Some(*d2)
            {
                div_pair = Some((*d1, *d2));
                after1 = v1 + 1;
                after2 = v2 + 1;
            }
        }
    }

    // Verify no GPR writes inside copy1[..after1] or copy2_ren[..s2] (keeps IV update strictly after).
    let gpr_clean = |slice: &[IrInst]| -> bool {
        slice.iter().all(|i| inst_gpr_rw(i).1 == 0)
    };
    if !gpr_clean(&copy1[..after1]) || !gpr_clean(&copy2_ren[..after2]) {
        return None;
    }

    // Verify copy2_ren[..s2] does not read/write any XMM written by copy1[..after1].
    let mut c1_written = 0u16;
    for inst in &copy1[..after1] {
        let (_, wm, _, barrier) = inst_xmm_rw(inst);
        if barrier {
            return None;
        }
        c1_written |= wm;
    }
    for inst in &copy2_ren[..s2] {
        let (rm, wm, _, barrier) = inst_xmm_rw(inst);
        if barrier || ((rm | wm) & c1_written) != 0 {
            return None;
        }
    }

    // Check whether q1 is read or written after the packed chain in copy1[after1..].
    let qb1 = 1u16 << q1;
    let mut q_read_after = false;
    let mut q_written_after = false;
    for inst in &copy1[after1..] {
        let (rm, wm, _, _) = inst_xmm_rw(inst);
        if (rm & qb1) != 0 {
            q_read_after = true;
        }
        if (wm & qb1) != 0 {
            q_written_after = true;
        }
    }

    let mut out = Vec::with_capacity(copy1.len() + copy2_ren.len() + 8);
    out.extend_from_slice(&copy1[..s1]);
    out.extend_from_slice(&copy2_ren[..s2]);
    out.push(IrInst::XmmPackF64 {
        dst: 29,
        lo: x1,
        hi: x2,
    });
    out.push(IrInst::XmmSqrtP {
        dst: 30,
        src: XmmSrc::Reg(29),
        elem: SimdElem::F64,
    });
    if has_mul {
        out.push(IrInst::XmmFpBin3 {
            op: FpBinOp::Mul,
            dst: 30,
            lhs: 30,
            rhs: 29,
            elem: SimdElem::F64,
            packed: true,
        });
    }
    let mut c1_tail = copy1[after1..].to_vec();
    let mut c2_tail = copy2_ren[after2..].to_vec();
    if let Some((d1, d2)) = div_pair {
        out.push(IrInst::XmmPackF64 {
            dst: 29,
            lo: d1,
            hi: d2,
        });
        out.push(IrInst::XmmFpBin3 {
            op: FpBinOp::Div,
            dst: 29,
            lhs: 29,
            rhs: 30,
            elem: SimdElem::F64,
            packed: true,
        });

        // Try reading lane 0 (V29[0]) directly in copy1 tail to eliminate FMOV Dd1, D29.
        let mut c1_rewritten = c1_tail.clone();
        let mut c1_direct = true;
        let mut d1_overwritten = false;
        let d1b = 1u16 << d1;
        for inst in &mut c1_rewritten {
            if d1_overwritten || matches!(inst, IrInst::GuestPc(_) | IrInst::Nop) {
                continue;
            }
            match *inst {
                IrInst::XmmFpBin {
                    op: FpBinOp::Mul,
                    dst: z,
                    src: XmmSrc::Reg(r),
                    elem: SimdElem::F64,
                    packed: false,
                } if r == d1 && z != d1 => {
                    *inst = IrInst::XmmFpBin {
                        op: FpBinOp::Mul,
                        dst: z,
                        src: XmmSrc::Reg(29),
                        elem: SimdElem::F64,
                        packed: false,
                    };
                }
                IrInst::XmmFpMulLaneF64 {
                    dst,
                    lhs,
                    rhs,
                    lane: 0,
                } if dst == d1 && lhs != d1 && rhs == d1 => {
                    *inst = IrInst::XmmFpMulLaneF64 {
                        dst,
                        lhs,
                        rhs: 29,
                        lane: 0,
                    };
                    d1_overwritten = true;
                }
                _ => {
                    let (rm, wm, full, barrier) = inst_xmm_rw(inst);
                    if barrier || (rm & d1b) != 0 {
                        c1_direct = false;
                        break;
                    }
                    if (wm & d1b) != 0 {
                        if (full & d1b) != 0 {
                            d1_overwritten = true;
                        } else {
                            c1_direct = false;
                            break;
                        }
                    }
                }
            }
        }
        if c1_direct && d1_overwritten {
            c1_tail = c1_rewritten;
        } else {
            out.push(IrInst::XmmMov {
                dst: d1,
                src: XmmSrc::Reg(29),
                elem: SimdElem::I64,
            });
        }

        // Rewrite copy2 tail's lane broadcast mul to read V29[1] directly (breaks DUP dependency).
        for inst in &mut c2_tail {
            if matches!(inst, IrInst::GuestPc(_) | IrInst::Nop) {
                continue;
            }
            if let IrInst::XmmFpMulLaneF64 {
                dst,
                lhs,
                rhs,
                lane: 0,
            } = *inst
            {
                if dst == d2 && lhs != d2 && rhs == d2 {
                    *inst = IrInst::XmmFpMulLaneF64 {
                        dst,
                        lhs,
                        rhs: 29,
                        lane: 1,
                    };
                    break;
                }
            }
            let writes_d2 = match *inst {
                IrInst::XmmMov { dst, .. }
                | IrInst::XmmFpBin { dst, .. }
                | IrInst::XmmFpBin3 { dst, .. }
                | IrInst::XmmBit { dst, .. }
                | IrInst::XmmSqrt { dst, .. }
                | IrInst::XmmUnpack { dst, .. }
                | IrInst::XmmPshufd { dst, .. }
                | IrInst::XmmIntBin { dst, .. }
                | IrInst::XmmCmpEq { dst, .. }
                | IrInst::XmmCmpGt { dst, .. }
                | IrInst::XmmFpMinMax { dst, .. }
                | IrInst::XmmShiftImm { dst, .. }
                | IrInst::XmmShiftReg { dst, .. }
                | IrInst::XmmConst { dst, .. }
                | IrInst::XmmPairAddF64 { dst, .. }
                | IrInst::XmmFpMulLaneF64 { dst, .. } => dst == d2,
                _ => true,
            };
            if writes_d2 {
                break;
            }
        }
        out.push(IrInst::XmmExtractF64Hi { dst: d2, src: 29 });

        if q_read_after {
            out.push(IrInst::XmmMov {
                dst: q1,
                src: XmmSrc::Reg(30),
                elem: SimdElem::I64,
            });
            out.push(IrInst::XmmExtractF64Hi { dst: q2, src: 30 });
        }
    } else {
        out.push(IrInst::XmmMov {
            dst: q1,
            src: XmmSrc::Reg(30),
            elem: SimdElem::I64,
        });
        out.push(IrInst::XmmExtractF64Hi { dst: q2, src: 30 });
    }
    out.extend(c1_tail);
    out.extend(c2_tail);

    Some((out, q1, div_pair.is_some(), q_read_after || q_written_after))
}

fn unroll_counted_ne_loops(region: &mut IrRegion, stats: &mut OptStats) -> usize {
    let orig_len = region.blocks.len();
    let mut unrolled = 0;
    let can_use_v24_v30 = region.arch != GuestArch::Arm64
        && !region.blocks.iter().any(|bb| {
            matches!(
                bb.term,
                Terminator::DirectCallExt { .. }
                    | Terminator::IndirectCallExt { .. }
                    | Terminator::IndirectMemCallExt { .. }
            )
                || bb.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::Syscall { .. } | IrInst::Int { .. } | IrInst::XmmPermBytes { .. }
                    )
                })
        });

    for id in 0..orig_len {
        let fallthrough = match region.blocks[id].term {
            Terminator::CondBranch {
                cc: CondCode::Ne,
                target,
                fallthrough,
            } if target == id && fallthrough != id => fallthrough,
            _ => continue,
        };

        let mut first_pc: Option<IrInst> = None;
        let mut real_indices: Vec<usize> = Vec::new();
        let mut disallowed = false;
        for (k, inst) in region.blocks[id].insts.iter().enumerate() {
            if matches!(inst, IrInst::GuestPc(_)) {
                if first_pc.is_none() {
                    first_pc = Some(inst.clone());
                }
                continue;
            }
            if matches!(
                inst,
                IrInst::Store { .. }
                    | IrInst::StoreHighByte { .. }
                    | IrInst::StorePostIdx { .. }
                    | IrInst::AluMem { .. }
                    | IrInst::XmmStore { .. }
                    | IrInst::Push { .. }
                    | IrInst::Pop { .. }
                    | IrInst::Syscall { .. }
                    | IrInst::Int { .. }
                    | IrInst::AtomicCmpXchg { .. }
                    | IrInst::AtomicXadd { .. }
                    | IrInst::RepMovs { .. }
                    | IrInst::RepStos { .. }
                    | IrInst::VecSumU64Loop { .. }
                    | IrInst::StridedStoreLoop { .. }
                    | IrInst::XmmFillLoop { .. }
            ) {
                disallowed = true;
                break;
            }
            real_indices.push(k);
        }
        if disallowed || real_indices.len() < 4 || real_indices.len() > 32 {
            continue;
        }

        let last_real_idx = *real_indices.last().unwrap();
        let (iv, limit) = match region.blocks[id].insts[last_real_idx] {
            IrInst::Cmp {
                lhs,
                rhs: Operand::Imm(lim),
                width: Width::B64,
            } => (lhs, lim),
            _ => continue,
        };

        // Ensure body updates `iv` exactly once via `Add iv, Imm(step)` with flags dead.
        let mut iv_step: Option<u64> = None;
        let mut ok = true;
        for &k in &real_indices[..real_indices.len() - 1] {
            let inst = &region.blocks[id].insts[k];
            match *inst {
                IrInst::Alu {
                    op: AluBinOp::Add,
                    dst,
                    src: Operand::Imm(s),
                    width: Width::B64,
                    set_flags: false,
                } if dst == iv && s > 0 => {
                    if iv_step.is_some() {
                        ok = false;
                        break;
                    }
                    iv_step = Some(s);
                }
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
                | IrInst::Load { dst, .. }
                | IrInst::LoadPostIdx { dst, .. }
                | IrInst::Adc { dst, .. }
                | IrInst::Sbb { dst, .. }
                | IrInst::Bswap { dst, .. }
                | IrInst::Madd { dst, .. }
                | IrInst::BitScan { dst, .. }
                | IrInst::Rotate { dst, .. }
                | IrInst::Rotate3 { dst, .. }
                | IrInst::CvtFpToInt { dst_gpr: dst, .. }
                | IrInst::CvtFpMemToInt { dst_gpr: dst, .. }
                | IrInst::XmmToGpr { dst_gpr: dst, .. }
                | IrInst::XmmMovMaskB { dst_gpr: dst, .. }
                    if dst == iv =>
                {
                    ok = false;
                    break;
                }
                IrInst::LoadPostIdx { base, .. } if base == iv => {
                    ok = false;
                    break;
                }
                IrInst::Div { .. } | IrInst::MulWide { .. } | IrInst::Xchg { .. } => {
                    ok = false;
                    break;
                }
                _ => {}
            }
        }
        let Some(step) = iv_step else { continue };
        if !ok || limit < step.saturating_mul(2) {
            continue;
        }
        let fast_limit = limit - step;

        let orig_insts = region.blocks[id].insts.clone();
        let orig_va = region.blocks[id].start_va;
        let body_insts: Vec<IrInst> = orig_insts[..last_real_idx].to_vec();

        let id_fast = region.blocks.len();
        let id_check = id_fast + 1;
        let id_tail = id_fast + 2;

        // Keep `id` as the pre-check header so all existing CFG edges remain valid.
        let mut pre_insts = Vec::with_capacity(2);
        if let Some(pc) = first_pc.clone() {
            pre_insts.push(pc);
        }
        pre_insts.push(IrInst::Cmp {
            lhs: iv,
            rhs: Operand::Imm(fast_limit),
            width: Width::B64,
        });
        region.blocks[id].insts = pre_insts;
        region.blocks[id].term = Terminator::CondBranch {
            cc: CondCode::Ae,
            target: id_tail,
            fallthrough: id_fast,
        };

        let mut fast_insts = Vec::with_capacity(body_insts.len() * 2 + 8);
        let mut check_copybacks: Vec<IrInst> = Vec::new();
        if let Some((copy1, copy2)) = fold_unrolled_ivs(&body_insts) {
            let mut did_slp = false;
            if can_use_v24_v30 && body_insts.iter().all(is_renamable_xmm_inst) {
                let mut seen_read = 0u16;
                let mut local_regs: Vec<u8> = Vec::new();
                for inst in &body_insts {
                    let def = inst_clean_xmm_def(inst);
                    if let Some(d) = def {
                        let db = 1u16 << d;
                        if (seen_read & db) == 0 && !local_regs.contains(&d) {
                            local_regs.push(d);
                        }
                    } else {
                        let (rm, wm, _, _) = inst_xmm_rw(inst);
                        seen_read |= rm | wm;
                    }
                }
                if (1..=5).contains(&local_regs.len()) {
                    let rename_map: Vec<(u8, u8)> = local_regs
                        .iter()
                        .enumerate()
                        .map(|(i, &orig)| (orig, 24 + i as u8))
                        .collect();
                    let mut copy2_ren = copy2.clone();
                    for inst in &mut copy2_ren {
                        rename_xmm_regs(inst, &rename_map);
                    }
                    if let Some((packed, q1, had_div, q_in_ren)) =
                        try_slp_pack_f64_pair(&copy1, &copy2_ren, &rename_map)
                    {
                        fast_insts.extend(packed);
                        for &(orig, ren) in &rename_map {
                            if had_div && !q_in_ren && orig == q1 {
                                check_copybacks.push(IrInst::XmmExtractF64Hi {
                                    dst: orig,
                                    src: 30,
                                });
                            } else {
                                check_copybacks.push(IrInst::XmmMov {
                                    dst: orig,
                                    src: XmmSrc::Reg(ren),
                                    elem: SimdElem::Bits128,
                                });
                            }
                        }
                        stats.fp_slp_packed += 1;
                        did_slp = true;
                    } else {
                        fast_insts.extend(copy1.clone());
                        fast_insts.extend(copy2_ren);
                        for &(orig, ren) in &rename_map {
                            check_copybacks.push(IrInst::XmmMov {
                                dst: orig,
                                src: XmmSrc::Reg(ren),
                                elem: SimdElem::Bits128,
                            });
                        }
                        did_slp = true;
                    }
                }
            }
            if !did_slp {
                fast_insts.extend(copy1);
                fast_insts.extend(copy2);
            }
        } else {
            fast_insts.extend(body_insts.iter().cloned());
            fast_insts.extend(body_insts);
        }
        fast_insts.push(IrInst::Cmp {
            lhs: iv,
            rhs: Operand::Imm(limit - step),
            width: Width::B64,
        });
        region.blocks.push(crate::ir::BasicBlock {
            id: id_fast,
            start_va: orig_va,
            insts: fast_insts,
            term: Terminator::CondBranch {
                cc: CondCode::B,
                target: id_fast,
                fallthrough: id_check,
            },
        });

        check_copybacks.push(IrInst::Cmp {
            lhs: iv,
            rhs: Operand::Imm(limit),
            width: Width::B64,
        });
        region.blocks.push(crate::ir::BasicBlock {
            id: id_check,
            start_va: orig_va,
            insts: check_copybacks,
            term: Terminator::CondBranch {
                cc: CondCode::E,
                target: fallthrough,
                fallthrough: id_tail,
            },
        });

        region.blocks.push(crate::ir::BasicBlock {
            id: id_tail,
            start_va: orig_va,
            insts: orig_insts,
            term: Terminator::CondBranch {
                cc: CondCode::Ne,
                target: id_tail,
                fallthrough,
            },
        });

        unrolled += 1;
    }

    unrolled
}

fn addr_shift_iv(addr: &MemAddr, ivs: &[(u8, u64)]) -> Option<MemAddr> {
    let mut new_disp = addr.disp as i64;
    let mut changed = false;
    for &(r, delta) in ivs {
        if addr.base == Some(r) {
            new_disp = new_disp.checked_add(delta as i64)?;
            changed = true;
        }
        if addr.index == Some(r) {
            let inc = (delta as i64).checked_mul(addr.scale as i64)?;
            new_disp = new_disp.checked_add(inc)?;
            changed = true;
        }
    }
    if changed {
        let d = i32::try_from(new_disp).ok()?;
        let mut out = *addr;
        out.disp = d;
        Some(out)
    } else {
        Some(*addr)
    }
}

/// Checks whether `inst` references `r` outside a MemAddr.
/// Returns `Some(uses_mem)` if safe for IV displacement folding, or `None` if `r` is read/written non-addressably.
fn check_iv_in_inst(inst: &IrInst, r: u8) -> Option<bool> {
    let op_safe = |op: &Operand| -> Option<bool> {
        match op {
            Operand::Imm(_) => Some(false),
            Operand::Reg(x) => if *x == r { None } else { Some(false) },
            Operand::Mem(a) => Some(a.base == Some(r) || a.index == Some(r)),
        }
    };
    let xmm_safe = |s: &crate::ir::XmmSrc| -> bool {
        match s {
            crate::ir::XmmSrc::Reg(_) => false,
            crate::ir::XmmSrc::Mem(a) => a.base == Some(r) || a.index == Some(r),
        }
    };
    match inst {
        IrInst::GuestPc(_) | IrInst::Nop | IrInst::Fence => Some(false),
        IrInst::Mov { dst, src, .. }
        | IrInst::MovZx { dst, src, .. }
        | IrInst::MovSx { dst, src, .. }
        | IrInst::Alu { dst, src, .. }
        | IrInst::CMov { dst, src, .. }
        | IrInst::Adc { dst, src, .. }
        | IrInst::Sbb { dst, src, .. }
        | IrInst::BitScan { dst, src, .. }
        | IrInst::Rotate { dst, count: src, .. } => {
            if *dst == r {
                return None;
            }
            op_safe(src)
        }
        IrInst::Alu3 { dst, lhs, rhs, .. } => {
            if *dst == r || *lhs == r {
                return None;
            }
            op_safe(rhs)
        }
        IrInst::Alu3Shifted { dst, lhs, rhs, .. } => {
            if *dst == r || *lhs == r || *rhs == r {
                None
            } else {
                Some(false)
            }
        }
        IrInst::CondSelect { dst, t_reg, f_reg, .. } => {
            if *dst == r || *t_reg == r || *f_reg == r { None } else { Some(false) }
        }
        IrInst::Msub { dst, mul_lhs, mul_rhs, minuend, .. } => {
            if *dst == r || *mul_lhs == r || *mul_rhs == r || *minuend == r { None } else { Some(false) }
        }
        IrInst::Madd { dst, mul_lhs, mul_rhs, addend, .. } => {
            if *dst == r || *mul_lhs == r || *mul_rhs == r || *addend == r { None } else { Some(false) }
        }
        IrInst::MulHigh { dst, lhs, rhs, .. } | IrInst::Div3 { dst, lhs, rhs, .. } => {
            if *dst == r || *lhs == r || *rhs == r { None } else { Some(false) }
        }
        IrInst::Rotate3 { dst, src, .. } => {
            if *dst == r || *src == r { None } else { Some(false) }
        }
        IrInst::Neg { dst, .. } | IrInst::Not { dst, .. } | IrInst::Bswap { dst, .. } | IrInst::SetCc { dst, .. } => {
            if *dst == r { None } else { Some(false) }
        }
        IrInst::Load { dst, addr, .. } => {
            if *dst == r {
                return None;
            }
            Some(addr.base == Some(r) || addr.index == Some(r))
        }
        IrInst::Cmp { lhs, rhs, .. } | IrInst::Test { lhs, rhs, .. } => {
            if *lhs == r {
                return None;
            }
            op_safe(rhs)
        }
        IrInst::CmpMem { lhs_mem, rhs, .. } | IrInst::TestMem { lhs_mem, rhs, .. } => {
            let m1 = lhs_mem.base == Some(r) || lhs_mem.index == Some(r);
            let m2 = op_safe(rhs)?;
            Some(m1 || m2)
        }
        IrInst::CondCmp { lhs, rhs, .. } => {
            if *lhs == r {
                return None;
            }
            op_safe(rhs)
        }
        IrInst::XmmMov { src, .. }
        | IrInst::XmmFpBin { src, .. }
        | IrInst::XmmSqrt { src, .. }
        | IrInst::XmmIntBin { src, .. }
        | IrInst::XmmBit { src, .. }
        | IrInst::XmmPshufd { src, .. }
        | IrInst::XmmCmpEq { src, .. }
        | IrInst::XmmCmpGt { src, .. }
        | IrInst::XmmFpMinMax { src, .. }
        | IrInst::XmmUnpack { src, .. }
        | IrInst::XmmPackUsWb { src, .. }
        | IrInst::XmmShiftReg { count: src, .. }
        | IrInst::XmmMulW { src, .. }
        | IrInst::XmmPmaddwd { src, .. }
        | IrInst::XmmPackSsDw { src, .. }
        | IrInst::XmmPmulhw { src, .. }
        | IrInst::XmmShufps { src, .. }
        | IrInst::XmmCvttps2dq { src, .. }
        | IrInst::XmmFpMinMaxP { src, .. }
        | IrInst::XmmCmpScalar { src, .. }
        | IrInst::XmmPshufw { src, .. }
        | IrInst::XmmCvtIntToFpPacked { src, .. }
        | IrInst::XmmCvtI32ToF64 { src, .. }
        | IrInst::XmmUmaxB { src, .. }
        | IrInst::XmmMulUdq { src, .. }
        | IrInst::XmmSqrtP { src, .. } => Some(xmm_safe(src)),
        IrInst::XmmCmp { rhs, .. } => Some(xmm_safe(rhs)),
        IrInst::CvtIntMemToFp { src_mem, .. } => {
            Some(src_mem.base == Some(r) || src_mem.index == Some(r))
        }
        IrInst::XmmInsertLaneMem { addr, .. } => Some(addr.base == Some(r) || addr.index == Some(r)),
        IrInst::XmmDupGpr { src, .. }
        | IrInst::GprToXmm { src_gpr: src, .. }
        | IrInst::CvtIntToFp { src_gpr: src, .. } => {
            if *src == r { None } else { Some(false) }
        }
        IrInst::XmmToGpr { dst_gpr, .. }
        | IrInst::XmmMovMaskB { dst_gpr, .. }
        | IrInst::CvtFpToInt { dst_gpr, .. }
        | IrInst::CvtFpMemToInt { dst_gpr, .. }
        | IrInst::ReadSysReg { dst: dst_gpr, .. } => {
            if *dst_gpr == r { None } else { Some(false) }
        }
        IrInst::CvtFpToFp { .. }
        | IrInst::XmmCmpEqZero { .. }
        | IrInst::XmmZeroExt { .. }
        | IrInst::XmmPairAddU64 { .. }
        | IrInst::XmmFpBin3 { .. }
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
        | IrInst::XmmInsLane { .. }
        | IrInst::XmmFma { .. }
        | IrInst::XmmConst { .. }
        | IrInst::XmmIntMla { .. }
        | IrInst::XmmMulWidenU16 { .. }
        | IrInst::XmmNarrowU32ToU16 { .. }
        | IrInst::XmmAddWidenU16 { .. }
        | IrInst::XmmRev64Bytes { .. }
        | IrInst::XmmExt { .. }
        | IrInst::XmmTbl { .. }
        | IrInst::XmmShiftImm { .. }
        | IrInst::XmmShiftBytesRight { .. }
        | IrInst::XmmShiftBytesLeft { .. }
        | IrInst::XmmPackF64 { .. }
        | IrInst::XmmExtractF64Hi { .. }
        | IrInst::XmmPairAddF64 { .. }
        | IrInst::XmmFpMulLaneF64 { .. } => Some(false),
        // Conservatively reject Lea (uses r as value), LoadPostIdx, Div, MulWide, Xchg, etc.
        _ => None,
    }
}

fn shift_inst_mem_addrs(inst: &IrInst, ivs: &[(u8, u64)]) -> Option<IrInst> {
    let mut out = inst.clone();
    let shift_op = |op: &mut Operand| -> bool {
        if let Operand::Mem(a) = op {
            match addr_shift_iv(a, ivs) {
                Some(na) => *a = na,
                None => return false,
            }
        }
        true
    };
    let shift_xmm = |s: &mut crate::ir::XmmSrc| -> bool {
        if let crate::ir::XmmSrc::Mem(a) = s {
            match addr_shift_iv(a, ivs) {
                Some(na) => *a = na,
                None => return false,
            }
        }
        true
    };
    let ok = match &mut out {
        IrInst::Mov { src, .. }
        | IrInst::MovZx { src, .. }
        | IrInst::MovSx { src, .. }
        | IrInst::Alu { src, .. }
        | IrInst::CMov { src, .. }
        | IrInst::Adc { src, .. }
        | IrInst::Sbb { src, .. }
        | IrInst::BitScan { src, .. }
        | IrInst::Rotate { count: src, .. }
        | IrInst::Alu3 { rhs: src, .. }
        | IrInst::Cmp { rhs: src, .. }
        | IrInst::Test { rhs: src, .. }
        | IrInst::CondCmp { rhs: src, .. } => shift_op(src),
        IrInst::Load { addr, .. }
        | IrInst::XmmInsertLaneMem { addr, .. }
        | IrInst::XmmLoadDup { addr, .. } => match addr_shift_iv(addr, ivs) {
            Some(na) => { *addr = na; true }
            None => false,
        },
        IrInst::CmpMem { lhs_mem, rhs, .. } | IrInst::TestMem { lhs_mem, rhs, .. } => {
            match addr_shift_iv(lhs_mem, ivs) {
                Some(na) => { *lhs_mem = na; shift_op(rhs) }
                None => false,
            }
        }
        IrInst::XmmMov { src, .. }
        | IrInst::XmmFpBin { src, .. }
        | IrInst::XmmSqrt { src, .. }
        | IrInst::XmmIntBin { src, .. }
        | IrInst::XmmBit { src, .. }
        | IrInst::XmmPshufd { src, .. }
        | IrInst::XmmCmpEq { src, .. }
        | IrInst::XmmCmpGt { src, .. }
        | IrInst::XmmFpMinMax { src, .. }
        | IrInst::XmmUnpack { src, .. }
        | IrInst::XmmPackUsWb { src, .. }
        | IrInst::XmmShiftReg { count: src, .. }
        | IrInst::XmmMulW { src, .. }
        | IrInst::XmmPmaddwd { src, .. }
        | IrInst::XmmPackSsDw { src, .. }
        | IrInst::XmmPmulhw { src, .. }
        | IrInst::XmmShufps { src, .. }
        | IrInst::XmmCvttps2dq { src, .. }
        | IrInst::XmmFpMinMaxP { src, .. }
        | IrInst::XmmCmpScalar { src, .. }
        | IrInst::XmmPshufw { src, .. }
        | IrInst::XmmCvtIntToFpPacked { src, .. }
        | IrInst::XmmCvtI32ToF64 { src, .. }
        | IrInst::XmmUmaxB { src, .. }
        | IrInst::XmmMulUdq { src, .. }
        | IrInst::XmmSqrtP { src, .. } => shift_xmm(src),
        IrInst::XmmCmp { rhs, .. } => shift_xmm(rhs),
        _ => true,
    };
    if ok { Some(out) } else { None }
}

fn fold_unrolled_ivs(body: &[IrInst]) -> Option<(Vec<IrInst>, Vec<IrInst>)> {
    let mut add_counts = [0usize; 32];
    let mut add_info: Vec<(usize, u8, u64)> = Vec::new();
    for (idx, inst) in body.iter().enumerate() {
        if let IrInst::Alu {
            op: AluBinOp::Add,
            dst,
            src: Operand::Imm(delta),
            width: Width::B64,
            set_flags: false,
        } = *inst
        {
            if (dst as usize) < 32 && delta > 0 && delta <= 0x10_0000 {
                add_counts[dst as usize] += 1;
                add_info.push((idx, dst, delta));
            }
        }
    }

    let mut foldable: Vec<(usize, u8, u64)> = Vec::new();
    for (add_idx, r, delta) in add_info {
        if add_counts[r as usize] != 1 {
            continue;
        }
        let mut safe = true;
        let mut used_mem = false;
        for (idx, inst) in body.iter().enumerate() {
            if idx == add_idx {
                continue;
            }
            match check_iv_in_inst(inst, r) {
                Some(uses_mem) => {
                    if uses_mem {
                        used_mem = true;
                        // All memory uses of `r` must precede its `Add r, delta`.
                        if idx > add_idx {
                            safe = false;
                            break;
                        }
                    }
                }
                None => {
                    safe = false;
                    break;
                }
            }
        }
        if safe && used_mem {
            foldable.push((add_idx, r, delta));
        }
    }

    if foldable.is_empty() {
        return None;
    }

    let iv_deltas: Vec<(u8, u64)> = foldable.iter().map(|&(_, r, d)| (r, d)).collect();

    // First verify displacement shifts fit in i32 for all instructions.
    let mut copy2 = Vec::with_capacity(body.len());
    for (idx, inst) in body.iter().enumerate() {
        if let Some(&(_, r, delta)) = foldable.iter().find(|&&(ai, _, _)| ai == idx) {
            copy2.push(IrInst::Alu {
                op: AluBinOp::Add,
                dst: r,
                src: Operand::Imm(delta * 2),
                width: Width::B64,
                set_flags: false,
            });
        } else {
            copy2.push(shift_inst_mem_addrs(inst, &iv_deltas)?);
        }
    }

    let mut copy1 = Vec::with_capacity(body.len());
    for (idx, inst) in body.iter().enumerate() {
        if foldable.iter().any(|&(ai, _, _)| ai == idx) {
            continue;
        }
        copy1.push(inst.clone());
    }

    Some((copy1, copy2))
}

fn fuse_vec_sum_u64_loops(region: &mut IrRegion) -> usize {
    let mut fused = 0;
    for bb in &mut region.blocks {
        let fallthrough = match bb.term {
            Terminator::CondBranch {
                cc: CondCode::Ne,
                target,
                fallthrough,
            } if target == bb.id && fallthrough != bb.id => fallthrough,
            _ => continue,
        };

        let mut first_pc: Option<IrInst> = None;
        let mut real: Vec<&IrInst> = Vec::with_capacity(4);
        for inst in &bb.insts {
            if matches!(inst, IrInst::GuestPc(_)) {
                if first_pc.is_none() {
                    first_pc = Some(inst.clone());
                }
            } else {
                real.push(inst);
            }
        }
        if real.len() != 4 {
            continue;
        }

        // First real inst: Load { dst: tmp, addr: [ptr], B64, Tso | Relaxed }
        let (tmp, ptr) = match *real[0] {
            IrInst::Load {
                dst,
                addr,
                width: Width::B64,
                order: MemOrder::Tso | MemOrder::Relaxed,
            } if addr.seg == SegBase::None
                && addr.abs_base.is_none()
                && addr.index.is_none()
                && addr.disp == 0 =>
            {
                match addr.base {
                    Some(b) => (dst, b),
                    None => continue,
                }
            }
            _ => continue,
        };

        // Last real inst: Sub cnt, 1 (set_flags: true)
        let cnt = match *real[3] {
            IrInst::Alu {
                op: AluBinOp::Sub,
                dst,
                src: Operand::Imm(1),
                width: Width::B64,
                set_flags: true,
            } => dst,
            _ => continue,
        };

        // Middle two real insts (in either order):
        //   Add ptr, 8 (set_flags: false)
        //   Add acc, Reg(tmp) (set_flags: false)
        let is_ptr_inc = |inst: &IrInst| -> bool {
            matches!(
                *inst,
                IrInst::Alu {
                    op: AluBinOp::Add,
                    dst,
                    src: Operand::Imm(8),
                    width: Width::B64,
                    set_flags: false,
                } if dst == ptr
            )
        };
        let as_acc_add = |inst: &IrInst| -> Option<u8> {
            match *inst {
                IrInst::Alu {
                    op: AluBinOp::Add,
                    dst,
                    src: Operand::Reg(t),
                    width: Width::B64,
                    set_flags: false,
                } if t == tmp => Some(dst),
                _ => None,
            }
        };

        let acc = if is_ptr_inc(real[1]) {
            as_acc_add(real[2])
        } else if is_ptr_inc(real[2]) {
            as_acc_add(real[1])
        } else {
            None
        };
        let Some(acc) = acc else { continue };

        // All 4 registers must be distinct.
        if acc == ptr || acc == cnt || acc == tmp || ptr == cnt || ptr == tmp || cnt == tmp {
            continue;
        }

        bb.insts.clear();
        if let Some(pc) = first_pc {
            bb.insts.push(pc);
        }
        bb.insts.push(IrInst::VecSumU64Loop { acc, ptr, cnt, tmp });
        bb.term = Terminator::Branch {
            target: fallthrough,
        };
        fused += 1;
    }
    fused
}

fn fuse_cbz_branches(region: &mut IrRegion) -> usize {
    let live_in = compute_flags_live_in(region);
    let mut fused = 0;
    for bb in &mut region.blocks {
        let (cc, target, fallthrough) = match bb.term {
            Terminator::CondBranch {
                cc: cc @ (CondCode::E | CondCode::Ne),
                target,
                fallthrough,
            } => (cc, target, fallthrough),
            _ => continue,
        };
        // Only fuse when neither successor reads the flags set by TEST (e.g., `test; je; jns`).
        if live_in[target] || live_in[fallthrough] {
            continue;
        }
        // Find last non-GuestPc instruction.
        let mut pos = bb.insts.len();
        while pos > 0 {
            pos -= 1;
            if !matches!(bb.insts[pos], IrInst::GuestPc(_)) {
                break;
            }
        }
        if pos < bb.insts.len() {
            if let IrInst::Test {
                lhs,
                rhs: Operand::Reg(r2),
                width,
            } = bb.insts[pos]
            {
                if lhs == r2 && matches!(width, Width::B32 | Width::B64) {
                    bb.insts.remove(pos);
                    bb.term = Terminator::CbzBranch {
                        reg: lhs,
                        is_nz: cc == CondCode::Ne,
                        is64: width.is_64(),
                        target,
                        fallthrough,
                    };
                    fused += 1;
                }
            }
        }
    }
    fused
}

fn run_block_peepholes(insts: &mut Vec<IrInst>, has_tso: bool, stats: &mut OptStats) {
    let mut out = Vec::with_capacity(insts.len());
    let mut i = 0;
    while i < insts.len() {
        let cur = insts[i].clone();

        // Redundant self-move (64-bit)
        if let IrInst::Mov {
            dst,
            src: Operand::Reg(s),
            width: Width::B64,
        } = cur
        {
            if dst == s {
                stats.dead_insts_removed += 1;
                i += 1;
                continue;
            }
        }

        // Dead zero ALU (when flags are dead)
        if let IrInst::Alu {
            op: AluBinOp::Add | AluBinOp::Sub | AluBinOp::Or | AluBinOp::Xor | AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar,
            src: Operand::Imm(0),
            set_flags: false,
            width: Width::B64,
            ..
        } = cur
        {
            stats.dead_insts_removed += 1;
            i += 1;
            continue;
        }

        // Strength reduction: MUL dst, 2^k (flags dead) -> SHL dst, k
        let cur = if let IrInst::Alu {
            op: AluBinOp::Mul,
            dst,
            src: Operand::Imm(k),
            width,
            set_flags: false,
        } = cur
        {
            if k > 1 && k.is_power_of_two() {
                stats.strength_reduced += 1;
                IrInst::Alu {
                    op: AluBinOp::Shl,
                    dst,
                    src: Operand::Imm(k.trailing_zeros() as u64),
                    width,
                    set_flags: false,
                }
            } else {
                cur
            }
        } else if let IrInst::Alu3 {
            op: AluBinOp::Mul,
            dst,
            lhs,
            rhs: Operand::Imm(k),
            width,
            set_flags: false,
        } = cur
        {
            if k > 1 && k.is_power_of_two() {
                stats.strength_reduced += 1;
                IrInst::Alu3 {
                    op: AluBinOp::Shl,
                    dst,
                    lhs,
                    rhs: Operand::Imm(k.trailing_zeros() as u64),
                    width,
                    set_flags: false,
                }
            } else {
                cur
            }
        } else {
            cur
        };

        // Helper: find next non-GuestPc index.
        let mut next_idx = i + 1;
        while next_idx < insts.len() && matches!(insts[next_idx], IrInst::GuestPc(_)) {
            next_idx += 1;
        }

        // Integer MADD fusion: MUL d, m; ADD d, a -> MADD d, d, m, a
        if next_idx < insts.len() {
            if let (
                IrInst::Mov {
                    dst: d,
                    src: Operand::Reg(s),
                    width: w1,
                },
                IrInst::Rotate {
                    dst: d2,
                    count: Operand::Imm(k),
                    width: w2,
                    left,
                },
            ) = (cur.clone(), insts[next_idx].clone())
            {
                if d == d2 && w1 == w2 && matches!(w1, Width::B32 | Width::B64) {
                    out.push(IrInst::Rotate3 {
                        dst: d,
                        src: s,
                        count: k as u8,
                        width: w1,
                        left,
                    });
                    i = next_idx + 1;
                    continue;
                }
            }

            if let (
                IrInst::Mov {
                    dst: d,
                    src: Operand::Reg(s),
                    width: w1,
                },
                IrInst::Alu {
                    op,
                    dst: d2,
                    src: rhs,
                    width: w2,
                    set_flags: false,
                },
            ) = (cur.clone(), insts[next_idx].clone())
            {
                let rhs_reads_d = match rhs {
                    Operand::Reg(r) => r == d,
                    Operand::Imm(_) => false,
                    Operand::Mem(a) => a.base == Some(d) || a.index == Some(d),
                };
                if d == d2
                    && w1 == w2
                    && matches!(w1, Width::B32 | Width::B64)
                    && matches!(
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
                    && !rhs_reads_d
                {
                    out.push(IrInst::Alu3 {
                        op,
                        dst: d,
                        lhs: s,
                        rhs,
                        width: w1,
                        set_flags: false,
                    });
                    i = next_idx + 1;
                    continue;
                }
            }

            if let (
                IrInst::Alu {
                    op: AluBinOp::Mul,
                    dst: d,
                    src: Operand::Reg(m),
                    width: w1,
                    set_flags: false,
                },
                IrInst::Alu {
                    op: AluBinOp::Add,
                    dst: d2,
                    src: Operand::Reg(a),
                    width: w2,
                    set_flags: false,
                },
            ) = (cur.clone(), insts[next_idx].clone())
            {
                if d == d2 && w1 == w2 && a != d && a != m && matches!(w1, Width::B32 | Width::B64) {
                    out.push(IrInst::Madd {
                        dst: d,
                        mul_lhs: d,
                        mul_rhs: m,
                        addend: a,
                        width: w1,
                    });
                    stats.madd_fused += 1;
                    i = next_idx + 1;
                    continue;
                }
            }
        }

        // Post-index Load/Store fusion (when TSO allows plain LDR/STR)
        if has_tso && next_idx < insts.len() {
            if let (
                IrInst::Load {
                    dst,
                    addr,
                    width,
                    order: MemOrder::Tso | MemOrder::Relaxed,
                },
                IrInst::Alu {
                    op: op @ (AluBinOp::Add | AluBinOp::Sub),
                    dst: b2,
                    src: Operand::Imm(delta),
                    width: Width::B64,
                    set_flags: false,
                },
            ) = (cur.clone(), insts[next_idx].clone())
            {
                if addr.seg == SegBase::None
                    && addr.abs_base.is_none()
                    && addr.index.is_none()
                    && addr.disp == 0
                    && addr.base == Some(b2)
                    && dst != b2
                    && delta <= 255
                {
                    let signed_delta = if op == AluBinOp::Add {
                        delta as i16
                    } else {
                        -(delta as i16)
                    };
                    out.push(IrInst::LoadPostIdx {
                        dst,
                        base: b2,
                        delta: signed_delta,
                        width,
                    });
                    stats.post_idx_fused += 1;
                    i = next_idx + 1;
                    continue;
                }
            }

            if let (
                IrInst::Store {
                    addr,
                    src,
                    width,
                    order: MemOrder::Tso | MemOrder::Relaxed,
                },
                IrInst::Alu {
                    op: op @ (AluBinOp::Add | AluBinOp::Sub),
                    dst: b2,
                    src: Operand::Imm(delta),
                    width: Width::B64,
                    set_flags: false,
                },
            ) = (cur.clone(), insts[next_idx].clone())
            {
                let src_clobbers_base = matches!(src, Operand::Reg(r) if r == b2);
                if !src_clobbers_base
                    && addr.seg == SegBase::None
                    && addr.abs_base.is_none()
                    && addr.index.is_none()
                    && addr.disp == 0
                    && addr.base == Some(b2)
                    && delta <= 255
                {
                    let signed_delta = if op == AluBinOp::Add {
                        delta as i16
                    } else {
                        -(delta as i16)
                    };
                    out.push(IrInst::StorePostIdx {
                        base: b2,
                        src,
                        delta: signed_delta,
                        width,
                    });
                    stats.post_idx_fused += 1;
                    i = next_idx + 1;
                    continue;
                }
            }
        }

        out.push(cur);
        i += 1;
    }
    *insts = out;
}

fn inst_gpr_rw(inst: &IrInst) -> (u32, u32) {
    let bit = |r: u8| if r < 31 { 1u32 << r } else { 0 };
    let op_r = |op: &Operand| match *op {
        Operand::Reg(r) => bit(r),
        Operand::Imm(_) => 0,
        Operand::Mem(a) => a.base.map_or(0, bit) | a.index.map_or(0, bit),
    };
    let xmm_r = |s: &crate::ir::XmmSrc| match *s {
        crate::ir::XmmSrc::Reg(_) => 0,
        crate::ir::XmmSrc::Mem(a) => a.base.map_or(0, bit) | a.index.map_or(0, bit),
    };
    match inst {
        IrInst::GuestPc(_) | IrInst::Nop => (0, 0),
        IrInst::Mov { dst, src, width } => {
            let partial = if matches!(width, Width::B8 | Width::B16) { bit(*dst) } else { 0 };
            (op_r(src) | partial, bit(*dst))
        }
        IrInst::MovZx { dst, src, .. } | IrInst::MovSx { dst, src, .. } => (op_r(src), bit(*dst)),
        IrInst::Lea { dst, addr, .. } | IrInst::Load { dst, addr, .. } => {
            (addr.base.map_or(0, bit) | addr.index.map_or(0, bit), bit(*dst))
        }
        IrInst::Alu { dst, src, .. }
        | IrInst::Adc { dst, src, .. }
        | IrInst::Sbb { dst, src, .. }
        | IrInst::Rotate { dst, count: src, .. } => (bit(*dst) | op_r(src), bit(*dst)),
        IrInst::Alu3 { dst, lhs, rhs, .. } => (bit(*lhs) | op_r(rhs), bit(*dst)),
        IrInst::Alu3Shifted { dst, lhs, rhs, .. } => (bit(*lhs) | bit(*rhs), bit(*dst)),
        IrInst::Rotate3 { dst, src, .. } => (bit(*src), bit(*dst)),
        IrInst::Neg { dst, .. } | IrInst::Not { dst, .. } | IrInst::Bswap { dst, .. } => {
            (bit(*dst), bit(*dst))
        }
        IrInst::Store { addr, src, .. } => (
            addr.base.map_or(0, bit) | addr.index.map_or(0, bit) | op_r(src),
            0,
        ),
        IrInst::StoreHighByte { addr, src_base, .. } => (
            addr.base.map_or(0, bit) | addr.index.map_or(0, bit) | bit(*src_base),
            0,
        ),
        IrInst::Cmp { lhs, rhs, .. } | IrInst::Test { lhs, rhs, .. } => (bit(*lhs) | op_r(rhs), 0),
        IrInst::Madd { dst, mul_lhs, mul_rhs, addend, .. } => {
            (bit(*mul_lhs) | bit(*mul_rhs) | bit(*addend), bit(*dst))
        }
        IrInst::Msub { dst, mul_lhs, mul_rhs, minuend, .. } => {
            (bit(*mul_lhs) | bit(*mul_rhs) | bit(*minuend), bit(*dst))
        }
        IrInst::XmmMov { src, .. }
        | IrInst::XmmFpBin { src, .. }
        | IrInst::XmmSqrt { src, .. }
        | IrInst::XmmIntBin { src, .. }
        | IrInst::XmmBit { src, .. }
        | IrInst::XmmPshufd { src, .. }
        | IrInst::XmmCmpEq { src, .. }
        | IrInst::XmmCmpGt { src, .. }
        | IrInst::XmmFpMinMax { src, .. }
        | IrInst::XmmUnpack { src, .. }
        | IrInst::XmmPackUsWb { src, .. }
        | IrInst::XmmShiftReg { count: src, .. }
        | IrInst::XmmMulW { src, .. }
        | IrInst::XmmPmaddwd { src, .. }
        | IrInst::XmmPackSsDw { src, .. }
        | IrInst::XmmPmulhw { src, .. }
        | IrInst::XmmShufps { src, .. }
        | IrInst::XmmCvttps2dq { src, .. }
        | IrInst::XmmFpMinMaxP { src, .. }
        | IrInst::XmmCmpScalar { src, .. }
        | IrInst::XmmPshufw { src, .. }
        | IrInst::XmmCvtIntToFpPacked { src, .. }
        | IrInst::XmmCvtI32ToF64 { src, .. }
        | IrInst::XmmUmaxB { src, .. }
        | IrInst::XmmMulUdq { src, .. }
        | IrInst::XmmSqrtP { src, .. } => (xmm_r(src), 0),
        IrInst::XmmStore { addr, .. } => {
            (addr.base.map_or(0, bit) | addr.index.map_or(0, bit), 0)
        }
        IrInst::XmmCmp { rhs, .. } => (xmm_r(rhs), 0),
        IrInst::XmmFpBin3 { .. }
        | IrInst::XmmIntBin3 { .. }
        | IrInst::XmmBit3 { .. }
        | IrInst::XmmFma { .. }
        | IrInst::XmmConst { .. }
        | IrInst::XmmShiftImm { .. }
        | IrInst::XmmShiftBytesRight { .. }
        | IrInst::XmmShiftBytesLeft { .. }
        | IrInst::XmmPermBytes { .. }
        | IrInst::XmmPackF64 { .. }
        | IrInst::XmmExtractF64Hi { .. }
        | IrInst::XmmPairAddF64 { .. }
        | IrInst::XmmFpMulLaneF64 { .. } => (0, 0),
        _ => (u32::MAX, u32::MAX),
    }
}

/// Fuse `Rotate / Shift` followed (within a 10-inst window) by `Xor / Or / And / Add`
/// into a single `IrInst::Alu3Shifted` (native 1-ins ARM64 `EOR/ORR/AND/ADD/SUB shifted`).
fn fuse_shifted_alu_in_block(insts: &mut Vec<IrInst>) {
    let n = insts.len();
    if n < 2 {
        return;
    }
    let mut removed = vec![false; n];
    for j in 1..n {
        if removed[j] {
            continue;
        }
        let (op, d, other, w) = match insts[j] {
            IrInst::Alu {
                op: op @ (AluBinOp::Xor | AluBinOp::Or | AluBinOp::And | AluBinOp::Add),
                dst: d,
                src: Operand::Reg(other),
                width: w @ (Width::B32 | Width::B64),
                set_flags: false,
            } if d < 31 && other < 31 && d != other => (op, d, other, w),
            _ => continue,
        };
        let d_bit = 1u32 << d;
        let bits = if w.is_64() { 64u32 } else { 32u32 };
        let mut written_between = 0u32;
        let mut steps = 0usize;
        let mut i = j;
        while i > 0 && steps < 10 {
            i -= 1;
            if removed[i] || matches!(insts[i], IrInst::GuestPc(_)) {
                continue;
            }
            steps += 1;
            let cand = match insts[i] {
                IrInst::Rotate3 {
                    dst,
                    src,
                    count,
                    width,
                    left,
                } if dst == d && width == w && op != AluBinOp::Add => {
                    let m = (count as u32) & (bits - 1);
                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                    Some((src, ShiftKind::Ror, rot as u8))
                }
                IrInst::Rotate {
                    dst,
                    count: Operand::Imm(k),
                    width,
                    left,
                } if dst == d && width == w && op != AluBinOp::Add => {
                    let m = (k as u32) & (bits - 1);
                    let rot = if left { (bits - m) & (bits - 1) } else { m };
                    Some((d, ShiftKind::Ror, rot as u8))
                }
                IrInst::Alu3 {
                    op: sop @ (AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar),
                    dst,
                    lhs: src,
                    rhs: Operand::Imm(k),
                    width,
                    set_flags: false,
                } if dst == d && width == w => {
                    let sk = match sop {
                        AluBinOp::Shl => ShiftKind::Lsl,
                        AluBinOp::Shr => ShiftKind::Lsr,
                        AluBinOp::Sar => ShiftKind::Asr,
                        _ => unreachable!(),
                    };
                    Some((src, sk, ((k as u32) & (bits - 1)) as u8))
                }
                IrInst::Alu {
                    op: sop @ (AluBinOp::Shl | AluBinOp::Shr | AluBinOp::Sar),
                    dst,
                    src: Operand::Imm(k),
                    width,
                    set_flags: false,
                } if dst == d && width == w => {
                    let sk = match sop {
                        AluBinOp::Shl => ShiftKind::Lsl,
                        AluBinOp::Shr => ShiftKind::Lsr,
                        AluBinOp::Sar => ShiftKind::Asr,
                        _ => unreachable!(),
                    };
                    Some((d, sk, ((k as u32) & (bits - 1)) as u8))
                }
                _ => None,
            };
            if let Some((src, shift, shift_amt)) = cand {
                if src < 31 && (written_between & (1u32 << src)) == 0 {
                    insts[j] = IrInst::Alu3Shifted {
                        op,
                        dst: d,
                        lhs: other,
                        rhs: src,
                        shift,
                        shift_amt,
                        invert_rhs: false,
                        width: w,
                        set_flags: false,
                    };
                    removed[i] = true;
                }
                break;
            }
            let (rm, wm) = inst_gpr_rw(&insts[i]);
            if (rm | wm) & d_bit != 0 {
                break;
            }
            written_between |= wm;
        }
    }
    if removed.iter().any(|&r| r) {
        let mut out = Vec::with_capacity(insts.len());
        for (idx, inst) in insts.drain(..).enumerate() {
            if !removed[idx] {
                out.push(inst);
            }
        }
        *insts = out;
    }
}

fn compute_flags_live_in(region: &IrRegion) -> Vec<bool> {
    let n = region.blocks.len();
    let mut live_in = vec![false; n];

    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let b = &region.blocks[i];
            let mut out = match b.term {
                Terminator::Branch { target } => live_in[target],
                Terminator::CbzBranch { target, fallthrough, .. } => {
                    live_in[target] || live_in[fallthrough]
                }
                Terminator::SwitchTable { ref targets, .. } => {
                    targets.iter().any(|&t| live_in[t])
                }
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
        | IrInst::RotateMem { .. }
                    | IrInst::CondSelect { .. }
                    | IrInst::CondCmp { .. } => out = true,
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
                    IrInst::Adc { .. } | IrInst::Sbb { .. } => out = true,
                    IrInst::Alu { op, .. }
                    | IrInst::Alu3 { op, .. }
                    | IrInst::Alu3Ext { op, .. }
                    | IrInst::Alu3Shifted { op, .. }
                    | IrInst::AluMem { op, .. }
                        if op_clobbers_flags(*op) =>
                    {
                        out = false;
                    }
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
    live_in
}

fn dead_flag_elimination(region: &mut IrRegion) -> OptStats {
    let n = region.blocks.len();
    let is_arm64 = region.arch == GuestArch::Arm64;
    let live_in = compute_flags_live_in(region);

    let mut before = 0;
    let mut eliminated = 0;

    for i in 0..n {
        let b = &mut region.blocks[i];
        let mut live = match b.term {
            Terminator::Branch { target } => live_in[target],
            Terminator::CbzBranch { target, fallthrough, .. } => {
                live_in[target] || live_in[fallthrough]
            }
            Terminator::SwitchTable { ref targets, .. } => {
                targets.iter().any(|&t| live_in[t])
            }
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
        for inst in b.insts.iter_mut().rev() {
            match inst {
                IrInst::CMov { .. }
                | IrInst::SetCc { .. }
        | IrInst::SetCcMem { .. }
        | IrInst::RotateMem { .. }
                | IrInst::CondSelect { .. }
                | IrInst::CondCmp { .. } => {
                    live = true;
                }
                IrInst::Cmp { .. }
                | IrInst::CmpMem { .. }
                | IrInst::Test { .. }
                | IrInst::TestMem { .. }
                | IrInst::BitTest { .. }
                | IrInst::BitTestMod { .. }
                | IrInst::XmmCmp { .. }
                | IrInst::AtomicCmpXchg { .. }
                | IrInst::AtomicXadd { .. }
                | IrInst::BitScan { .. } => {
                    live = false;
                }
                IrInst::Adc { set_flags, .. } | IrInst::Sbb { set_flags, .. } => {
                    if *set_flags {
                        before += 1;
                        if !live {
                            *set_flags = false;
                            eliminated += 1;
                        }
                    }
                    // Reads incoming CF!
                    live = true;
                }
                IrInst::Neg { set_flags, .. } => {
                    if *set_flags {
                        before += 1;
                        if !live {
                            *set_flags = false;
                            eliminated += 1;
                        }
                    }
                    live = false;
                }
                IrInst::Alu { op, dst, set_flags, .. }
                | IrInst::Alu3 { op, dst, set_flags, .. }
                | IrInst::Alu3Ext { op, dst, set_flags, .. }
                | IrInst::Alu3Shifted { op, dst, set_flags, .. } => {
                    // On ARM64, reg 31 means XZR/WZR only when `set_flags == true` (CMN/CMP/TST);
                    // clearing `set_flags` turns it into SP!
                    let keep_arm64_xzr = is_arm64 && *dst == 31;
                    if *set_flags {
                        before += 1;
                        if !live && !keep_arm64_xzr {
                            *set_flags = false;
                            eliminated += 1;
                        }
                    }
                    if op_clobbers_flags(*op) {
                        live = false;
                    }
                }
                IrInst::AluMem { op, set_flags, .. } => {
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
        ..OptStats::default()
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
