//! Guest-agnostic Stage 1 basic-block dependency-DAG list scheduler.
//!
//! Runs after CFG optimizations and loop unrolling so unrolled loop bodies
//! (e.g., 2x SGEMM) can hoist independent loads ahead of multiply-add latency chains.

use crate::ir::{
    AluBinOp, FpBinOp, GuestArch, IrInst, IrRegion, MemAddr, Operand, SegBase, SimdElem, Width,
    XmmSrc,
};
use crate::state::{REG_RAX, REG_RDX, REG_RSP};
use std::cmp::Reverse;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedStats {
    pub blocks_scheduled: usize,
    pub insts_reordered: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pipe {
    Alu,
    Load,
    Store,
    Fp,
}

#[derive(Debug, Clone, Copy)]
struct InstEffects {
    gpr_read: u32,
    gpr_write: u32,
    xmm_read: u32,
    xmm_write: u32,
    flags_read: bool,
    flags_write: bool,
    mem_read: bool,
    mem_write: bool,
    /// `(base_gpr, disp, byte_width)` when proven simple `[base + disp]`.
    mem_slot: Option<(u8, i32, u8)>,
    latency: u16,
    pipe: Pipe,
}

impl Default for InstEffects {
    fn default() -> Self {
        Self {
            gpr_read: 0,
            gpr_write: 0,
            xmm_read: 0,
            xmm_write: 0,
            flags_read: false,
            flags_write: false,
            mem_read: false,
            mem_write: false,
            mem_slot: None,
            latency: 1,
            pipe: Pipe::Alu,
        }
    }
}

struct SchedItem {
    pcs: Vec<IrInst>,
    inst: IrInst,
}

pub fn schedule_region(region: &mut IrRegion) -> SchedStats {
    let mut stats = SchedStats::default();
    // On ARM64 -> x86_64, non-flag guest ops lowered to x86 ALU/IMUL/shift/loop clobber EFLAGS.
    let x86_host_flags = region.arch == GuestArch::Arm64;
    for bb in &mut region.blocks {
        let reordered = schedule_block(&mut bb.insts, x86_host_flags);
        if reordered > 0 {
            stats.blocks_scheduled += 1;
            stats.insts_reordered += reordered;
        }
    }
    stats
}

fn is_barrier(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::Syscall { .. }
            | IrInst::Int { .. }
            | IrInst::Fence
            | IrInst::AtomicCmpXchg { .. }
            | IrInst::AtomicXadd { .. }
            | IrInst::RepMovs { .. }
            | IrInst::RepStos { .. }
            | IrInst::VecSumU64Loop { .. }
            | IrInst::StridedStoreLoop { .. }
            | IrInst::XmmFillLoop { .. }
            | IrInst::Nop
    )
}

fn schedule_block(insts: &mut Vec<IrInst>, x86_host_flags: bool) -> usize {
    if insts.len() < 3 {
        return 0;
    }
    let mut out = Vec::with_capacity(insts.len());
    let mut seg: Vec<SchedItem> = Vec::new();
    let mut pending_pcs: Vec<IrInst> = Vec::new();
    let mut total_reordered = 0usize;

    let flush = |seg: &mut Vec<SchedItem>, out: &mut Vec<IrInst>, total: &mut usize| {
        if seg.is_empty() {
            return;
        }
        if seg.len() >= 3 {
            let (order, moved) = list_schedule_segment(seg, x86_host_flags);
            *total += moved;
            for idx in order {
                for pc in seg[idx].pcs.drain(..) {
                    out.push(pc);
                }
                // Move via placeholder swap (we replace/drain right after).
                let dummy = IrInst::Nop;
                out.push(std::mem::replace(&mut seg[idx].inst, dummy));
            }
            seg.clear();
        } else {
            for item in seg.drain(..) {
                out.extend(item.pcs);
                out.push(item.inst);
            }
        }
    };

    for inst in insts.drain(..) {
        if matches!(inst, IrInst::GuestPc(_)) {
            pending_pcs.push(inst);
        } else if is_barrier(&inst) {
            flush(&mut seg, &mut out, &mut total_reordered);
            out.extend(pending_pcs.drain(..));
            out.push(inst);
        } else {
            seg.push(SchedItem {
                pcs: std::mem::take(&mut pending_pcs),
                inst,
            });
        }
    }
    flush(&mut seg, &mut out, &mut total_reordered);
    out.extend(pending_pcs);
    *insts = out;
    total_reordered
}

fn gpr_bit(r: u8) -> u32 {
    if r < 32 { 1u32 << r } else { 0 }
}

fn xmm_bit(r: u8) -> u32 {
    if r < 32 { 1u32 << r } else { 0 }
}

fn addr_gpr_reads(addr: MemAddr) -> u32 {
    let mut m = 0u32;
    if let Some(b) = addr.base {
        m |= gpr_bit(b);
    }
    if let Some(i) = addr.index {
        m |= gpr_bit(i);
    }
    m
}

fn simple_slot(addr: MemAddr, bytes: u8) -> Option<(u8, i32, u8)> {
    if addr.seg == SegBase::None && addr.abs_base.is_none() && addr.index.is_none() {
        addr.base.map(|b| (b, addr.disp, bytes))
    } else {
        None
    }
}

fn elem_bytes(elem: SimdElem) -> u8 {
    match elem {
        SimdElem::F32 | SimdElem::I32 => 4,
        SimdElem::F64 | SimdElem::I64 => 8,
        SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128 => 16,
    }
}

fn apply_op_read(eff: &mut InstEffects, op: Operand, width: Width) {
    match op {
        Operand::Reg(r) => eff.gpr_read |= gpr_bit(r),
        Operand::Imm(_) => {}
        Operand::Mem(addr) => {
            eff.gpr_read |= addr_gpr_reads(addr);
            eff.mem_read = true;
            eff.mem_slot = simple_slot(addr, width.bytes() as u8);
            eff.pipe = Pipe::Load;
            eff.latency = eff.latency.max(4);
        }
    }
}

fn apply_xmm_src_read(eff: &mut InstEffects, src: XmmSrc, bytes: u8, op_lat: u16) {
    match src {
        XmmSrc::Reg(r) => {
            eff.xmm_read |= xmm_bit(r);
            eff.latency = op_lat;
            eff.pipe = Pipe::Fp;
        }
        XmmSrc::Mem(addr) => {
            eff.gpr_read |= addr_gpr_reads(addr);
            eff.mem_read = true;
            eff.mem_slot = simple_slot(addr, bytes);
            eff.latency = 4 + op_lat;
            eff.pipe = Pipe::Load;
        }
    }
}

fn effects_of(inst: &IrInst) -> InstEffects {
    let mut e = InstEffects::default();
    match *inst {
        IrInst::Mov { dst, src, width } => {
            apply_op_read(&mut e, src, width);
            if matches!(width, Width::B8 | Width::B16) {
                e.gpr_read |= gpr_bit(dst);
            }
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::MovZx {
            dst,
            src,
            src_width,
        } => {
            apply_op_read(&mut e, src, src_width);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::MovSx {
            dst,
            src,
            src_width,
            ..
        } => {
            apply_op_read(&mut e, src, src_width);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Lea { dst, addr, .. } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Alu {
            op,
            dst,
            src,
            width,
            set_flags,
        } => {
            e.gpr_read |= gpr_bit(dst);
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = set_flags;
            if op == crate::ir::AluBinOp::Mul {
                e.latency = e.latency.max(3);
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
            e.gpr_read |= gpr_bit(lhs);
            apply_op_read(&mut e, rhs, width);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = set_flags;
            if op == crate::ir::AluBinOp::Mul {
                e.latency = e.latency.max(3);
            }
        }
        IrInst::Alu3Shifted {
            op,
            dst,
            lhs,
            rhs,
            set_flags,
            ..
        } => {
            e.gpr_read |= gpr_bit(lhs) | gpr_bit(rhs);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = set_flags;
            if op == crate::ir::AluBinOp::Mul {
                e.latency = e.latency.max(3);
            }
        }
        IrInst::CondSelect {
            dst, t_reg, f_reg, ..
        } => {
            e.gpr_read |= gpr_bit(t_reg) | gpr_bit(f_reg);
            e.flags_read = true;
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Msub {
            dst,
            mul_lhs,
            mul_rhs,
            minuend,
            ..
        } => {
            e.gpr_read |= gpr_bit(mul_lhs) | gpr_bit(mul_rhs) | gpr_bit(minuend);
            e.gpr_write |= gpr_bit(dst);
            e.latency = 3;
        }
        IrInst::MulHigh { dst, lhs, rhs, .. } => {
            e.gpr_read |= gpr_bit(lhs) | gpr_bit(rhs);
            e.gpr_write |= gpr_bit(dst);
            e.latency = 4;
        }
        IrInst::Div3 { dst, lhs, rhs, .. } => {
            e.gpr_read |= gpr_bit(lhs) | gpr_bit(rhs);
            e.gpr_write |= gpr_bit(dst);
            e.latency = 10;
        }
        IrInst::XmmCmpEqZero { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::CondCmp {
            lhs, rhs, width, ..
        } => {
            e.gpr_read |= gpr_bit(lhs);
            apply_op_read(&mut e, rhs, width);
            e.flags_read = true;
            e.flags_write = true;
        }
        IrInst::XmmInsertLaneMem {
            dst, addr, elem, ..
        } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.xmm_read |= xmm_bit(dst);
            e.mem_read = true;
            e.mem_slot = simple_slot(addr, elem_bytes(elem));
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Load;
            e.latency = 5;
        }
        IrInst::XmmZeroExt { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmPairAddU64 { dst, src } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 3;
        }
        IrInst::XmmFpBin3 { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 3;
        }
        IrInst::XmmIntBin3 { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmBit3 { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 1;
        }
        IrInst::Alu3Ext {
            dst,
            lhs,
            rhs,
            set_flags,
            ..
        } => {
            e.gpr_read |= gpr_bit(lhs) | gpr_bit(rhs);
            if !(set_flags && dst == 31) {
                e.gpr_write |= gpr_bit(dst);
            }
            if set_flags {
                e.flags_write = true;
            }
            e.latency = 2;
        }
        IrInst::MulWidenAdd {
            dst,
            mul_lhs,
            mul_rhs,
            addend,
            ..
        } => {
            e.gpr_read |= gpr_bit(mul_lhs) | gpr_bit(mul_rhs);
            if let Some(a) = addend {
                e.gpr_read |= gpr_bit(a);
            }
            e.gpr_write |= gpr_bit(dst);
            e.latency = 4;
        }
        IrInst::CvtIntToFpFixed {
            dst_xmm, src_gpr, ..
        } => {
            e.gpr_read |= gpr_bit(src_gpr);
            e.xmm_write |= xmm_bit(dst_xmm);
            e.pipe = Pipe::Fp;
            e.latency = 5;
        }
        IrInst::XmmNot { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 1;
        }
        IrInst::XmmCmpEq3 { dst, lhs, rhs, .. }
        | IrInst::XmmPermute { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmReduce { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 4;
        }
        IrInst::XmmIntMul3 { dst, lhs, rhs, .. }
        | IrInst::XmmMulWidenU32 { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 3;
        }
        IrInst::XmmShiftRightNarrow {
            dst, src, high, ..
        } => {
            e.xmm_read |= xmm_bit(src);
            if high {
                e.xmm_read |= xmm_bit(dst);
            }
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmCvtIntVecToFp { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 4;
        }
        IrInst::XmmSqrtPacked { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 12;
        }
        IrInst::XmmLoadDup {
            dst, addr, elem, ..
        } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.mem_read = true;
            e.mem_slot = simple_slot(addr, elem.bytes() as u8);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Load;
            e.latency = 5;
        }
        IrInst::XmmStoreLaneMem {
            addr, src, elem, ..
        } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.xmm_read |= xmm_bit(src);
            e.mem_write = true;
            e.mem_slot = simple_slot(addr, elem_bytes(elem));
            e.pipe = Pipe::Store;
            e.latency = 1;
        }
        IrInst::XmmInsLane { dst, src, .. } => {
            e.xmm_read |= xmm_bit(dst) | xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmFma {
            dst,
            acc,
            lhs,
            rhs,
            ..
        } => {
            e.xmm_read |= xmm_bit(acc) | xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 4;
        }
        IrInst::XmmConst { dst, .. } => {
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 1;
        }
        IrInst::XmmDupGpr { dst, src, .. } => {
            e.gpr_read |= gpr_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmIntMla { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(dst) | xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 4;
        }
        IrInst::XmmMulWidenU16 { dst, lhs, rhs }
        | IrInst::XmmAddWidenU16 { dst, lhs, rhs } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 3;
        }
        IrInst::XmmNarrowU32ToU16 { dst, src }
        | IrInst::XmmRev64Bytes { dst, src } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmExt { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 2;
        }
        IrInst::XmmTbl {
            dst,
            base_reg,
            nregs,
            idx_reg,
        } => {
            let mut r = xmm_bit(idx_reg);
            for k in 0..nregs {
                r |= xmm_bit((base_reg + k) & 31);
            }
            e.xmm_read |= r;
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 6;
        }
        IrInst::ReadSysReg { dst, .. } => {
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::AluMem {
            op,
            dst_mem,
            src,
            width,
            set_flags,
            ..
        } => {
            e.gpr_read |= addr_gpr_reads(dst_mem);
            let src_is_mem = matches!(src, Operand::Mem(_));
            apply_op_read(&mut e, src, width);
            e.mem_read = true;
            e.mem_write = true;
            e.mem_slot = if !src_is_mem {
                simple_slot(dst_mem, width.bytes() as u8)
            } else {
                None
            };
            e.flags_write = set_flags;
            e.pipe = Pipe::Store;
            e.latency = if op == crate::ir::AluBinOp::Mul { 6 } else { 5 };
        }
        IrInst::Neg { dst, set_flags, .. } => {
            e.gpr_read |= gpr_bit(dst);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = set_flags;
        }
        IrInst::Not { dst, .. } | IrInst::Bswap { dst, .. } => {
            e.gpr_read |= gpr_bit(dst);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::CMov {
            dst, src, width, ..
        } => {
            e.gpr_read |= gpr_bit(dst);
            e.flags_read = true;
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::SetCc { dst, .. } => {
            // B8 partial write via BFI preserves upper bits.
            e.gpr_read |= gpr_bit(dst);
            e.flags_read = true;
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Div { src, width, .. } => {
            e.gpr_read |= gpr_bit(REG_RAX) | gpr_bit(REG_RDX);
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(REG_RAX) | gpr_bit(REG_RDX);
            e.latency = 10;
        }
        IrInst::MulWide { src, width, .. } => {
            e.gpr_read |= gpr_bit(REG_RAX);
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(REG_RAX) | gpr_bit(REG_RDX);
            e.latency = 4;
        }
        IrInst::SignExtendA { .. } => {
            e.gpr_read |= gpr_bit(REG_RAX);
            e.gpr_write |= gpr_bit(REG_RDX);
        }
        IrInst::Xchg { a, b, .. } => {
            e.gpr_read |= gpr_bit(a) | gpr_bit(b);
            e.gpr_write |= gpr_bit(a) | gpr_bit(b);
        }
        IrInst::Cmp { lhs, rhs, width } | IrInst::Test { lhs, rhs, width } => {
            e.gpr_read |= gpr_bit(lhs);
            apply_op_read(&mut e, rhs, width);
            e.flags_write = true;
        }
        IrInst::CmpMem {
            lhs_mem,
            rhs,
            width,
            ..
        }
        | IrInst::TestMem {
            lhs_mem,
            rhs,
            width,
            ..
        } => {
            let rhs_is_mem = matches!(rhs, Operand::Mem(_));
            apply_op_read(&mut e, rhs, width);
            e.gpr_read |= addr_gpr_reads(lhs_mem);
            e.mem_read = true;
            e.mem_slot = if !rhs_is_mem {
                simple_slot(lhs_mem, width.bytes() as u8)
            } else {
                None
            };
            e.flags_write = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        IrInst::Adc {
            dst,
            src,
            width,
            set_flags,
        }
        | IrInst::Sbb {
            dst,
            src,
            width,
            set_flags,
        } => {
            e.gpr_read |= gpr_bit(dst);
            e.flags_read = true;
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = set_flags;
        }
        IrInst::Load {
            dst, addr, width, ..
        } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.mem_read = true;
            e.mem_slot = simple_slot(addr, width.bytes() as u8);
            e.gpr_write |= gpr_bit(dst);
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        IrInst::Store {
            addr, src, width, ..
        } => {
            let src_is_mem = matches!(src, Operand::Mem(_));
            apply_op_read(&mut e, src, width);
            e.gpr_read |= addr_gpr_reads(addr);
            e.mem_write = true;
            e.mem_slot = if !src_is_mem {
                simple_slot(addr, width.bytes() as u8)
            } else {
                None
            };
            e.pipe = Pipe::Store;
        }
        IrInst::StoreHighByte { addr, src_base, .. } => {
            e.gpr_read |= addr_gpr_reads(addr) | gpr_bit(src_base);
            e.mem_write = true;
            e.mem_slot = simple_slot(addr, 1);
            e.pipe = Pipe::Store;
        }
        IrInst::LoadPostIdx { dst, base, .. } => {
            e.gpr_read |= gpr_bit(base);
            e.mem_read = true;
            e.mem_slot = None;
            e.gpr_write |= gpr_bit(dst) | gpr_bit(base);
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        IrInst::StorePostIdx {
            base, src, width, ..
        } => {
            apply_op_read(&mut e, src, width);
            e.gpr_read |= gpr_bit(base);
            e.mem_write = true;
            e.mem_slot = None;
            e.gpr_write |= gpr_bit(base);
            e.pipe = Pipe::Store;
        }
        IrInst::Push { src, width } => {
            apply_op_read(&mut e, src, width);
            e.gpr_read |= gpr_bit(REG_RSP);
            e.mem_write = true;
            e.mem_slot = None;
            e.gpr_write |= gpr_bit(REG_RSP);
            e.pipe = Pipe::Store;
        }
        IrInst::Pop { dst, .. } => {
            e.gpr_read |= gpr_bit(REG_RSP);
            e.mem_read = true;
            e.mem_slot = None;
            e.gpr_write |= gpr_bit(dst) | gpr_bit(REG_RSP);
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        IrInst::XmmMov { dst, src, elem } => {
            let bytes = elem_bytes(elem);
            if matches!(src, XmmSrc::Reg(_))
                && !matches!(elem, SimdElem::I8 | SimdElem::I16 | SimdElem::Bits128)
            {
                e.xmm_read |= xmm_bit(dst);
            }
            apply_xmm_src_read(&mut e, src, bytes, 1);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmStore { addr, src, elem } => {
            e.gpr_read |= addr_gpr_reads(addr);
            e.xmm_read |= xmm_bit(src);
            e.mem_write = true;
            e.mem_slot = simple_slot(addr, elem_bytes(elem));
            e.pipe = Pipe::Store;
        }
        IrInst::XmmFpBin {
            op,
            dst,
            src,
            elem,
            packed,
        } => {
            let op_lat = match op {
                FpBinOp::Div => 10,
                FpBinOp::Mul => 4,
                FpBinOp::Add | FpBinOp::Sub => 3,
            };
            e.xmm_read |= xmm_bit(dst);
            let bytes = if packed { 16 } else { elem_bytes(elem) };
            apply_xmm_src_read(&mut e, src, bytes, op_lat);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmSqrtP { dst, src, elem } => {
            apply_xmm_src_read(&mut e, src, elem_bytes(elem), 12);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmShiftBytesRight { dst, .. } | IrInst::XmmShiftBytesLeft { dst, .. } => {
            e.xmm_read |= xmm_bit(dst);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
            e.latency = 1;
        }
        IrInst::XmmUmaxB { dst, src } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, 16, 2);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmMulUdq { dst, src } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, 16, 4);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmSqrt { dst, src, elem } => {
            apply_xmm_src_read(&mut e, src, elem_bytes(elem), 12);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmCmp { lhs, rhs, elem } => {
            e.xmm_read |= xmm_bit(lhs);
            apply_xmm_src_read(&mut e, rhs, elem_bytes(elem), 4);
            e.flags_write = true;
        }
        IrInst::XmmIntBin { dst, src, .. }
        | IrInst::XmmBit { dst, src, .. }
        | IrInst::XmmCmpEq { dst, src, .. }
        | IrInst::XmmCmpGt { dst, src, .. }
        | IrInst::XmmUnpack { dst, src, .. } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, 16, 2);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmFpMinMax { dst, src, elem, .. } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, elem_bytes(elem), 4);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPshufd { dst, src, .. } => {
            apply_xmm_src_read(&mut e, src, 16, 2);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmPermBytes { dst, src, .. } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPackF64 { dst, lo, hi } => {
            e.xmm_read |= xmm_bit(lo) | xmm_bit(hi);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmExtractF64Hi { dst, src } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPairAddF64 { dst, src } => {
            e.xmm_read |= xmm_bit(src);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 3;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmFpMulLaneF64 { dst, lhs, rhs, .. } => {
            e.xmm_read |= xmm_bit(lhs) | xmm_bit(rhs);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 4;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmCvtIntToFpPacked { dst, src } => {
            apply_xmm_src_read(&mut e, src, 16, 3);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmCvtI32ToF64 { dst, src } => {
            apply_xmm_src_read(&mut e, src, 8, 2);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmMovMaskB { dst_gpr, src_xmm } => {
            e.xmm_read |= xmm_bit(src_xmm);
            e.gpr_write |= gpr_bit(dst_gpr);
            e.latency = 3;
        }
        IrInst::BitTest { src, bit, width } => {
            apply_op_read(&mut e, src, width);
            apply_op_read(&mut e, bit, width);
            e.flags_write = true;
        }
        IrInst::BitTestMod {
            dst, bit, width, ..
        } => {
            apply_op_read(&mut e, dst, width);
            match dst {
                Operand::Reg(r) => e.gpr_write |= gpr_bit(r),
                Operand::Mem(_) => e.mem_write = true,
                Operand::Imm(_) => {}
            }
            apply_op_read(&mut e, bit, width);
            e.flags_write = true;
            e.latency = e.latency.max(2);
        }
        IrInst::XmmShiftImm { dst, .. } => {
            e.xmm_read |= xmm_bit(dst);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmShiftReg { dst, count, .. } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, count, 16, 4);
            e.xmm_write |= xmm_bit(dst);
            e.latency = 4;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPackUsWb { dst, src } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, 16, 3);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::XmmMulW { dst, src, .. }
        | IrInst::XmmPmaddwd { dst, src }
        | IrInst::XmmPackSsDw { dst, src }
        | IrInst::XmmPmulhw { dst, src }
        | IrInst::XmmShufps { dst, src, .. }
        | IrInst::XmmFpMinMaxP { dst, src, .. }
        | IrInst::XmmCmpScalar { dst, src, .. } => {
            e.xmm_read |= xmm_bit(dst);
            apply_xmm_src_read(&mut e, src, 16, 4);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmCvttps2dq { dst, src } => {
            apply_xmm_src_read(&mut e, src, 16, 4);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPinsrw { dst, src, .. } => {
            e.xmm_read |= xmm_bit(dst);
            apply_op_read(&mut e, src, Width::B16);
            e.xmm_write |= xmm_bit(dst);
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmPextrw {
            dst_gpr, src_xmm, ..
        } => {
            e.xmm_read |= xmm_bit(src_xmm);
            e.gpr_write |= gpr_bit(dst_gpr);
            e.latency = 2;
            e.pipe = Pipe::Fp;
        }
        IrInst::SetCcMem { dst_mem, .. } => {
            e.flags_read = true;
            e.mem_write = true;
            e.gpr_read |= addr_gpr_reads(dst_mem);
            e.latency = e.latency.max(2);
        }
        IrInst::RotateMem {
            dst_mem,
            count,
            width,
            ..
        } => {
            e.gpr_read |= addr_gpr_reads(dst_mem);
            apply_op_read(&mut e, count, width);
            e.mem_read = true;
            e.mem_write = true;
            e.latency = e.latency.max(3);
        }
        IrInst::XmmPshufw { dst, src, .. } => {
            apply_xmm_src_read(&mut e, src, 16, 3);
            e.xmm_write |= xmm_bit(dst);
        }
        IrInst::CvtIntToFp {
            dst_xmm, src_gpr, ..
        } => {
            e.gpr_read |= gpr_bit(src_gpr);
            e.xmm_write |= xmm_bit(dst_xmm);
            e.latency = 4;
            e.pipe = Pipe::Fp;
        }
        IrInst::CvtFpToInt {
            dst_gpr, src_xmm, ..
        } => {
            e.xmm_read |= xmm_bit(src_xmm);
            e.gpr_write |= gpr_bit(dst_gpr);
            e.latency = 4;
            e.pipe = Pipe::Fp;
        }
        IrInst::CvtIntMemToFp {
            dst_xmm,
            src_mem,
            int_width,
            ..
        } => {
            e.gpr_read |= addr_gpr_reads(src_mem);
            e.mem_read = true;
            e.mem_slot = simple_slot(src_mem, int_width.bytes() as u8);
            e.xmm_read |= xmm_bit(dst_xmm);
            e.xmm_write |= xmm_bit(dst_xmm);
            e.latency = 8;
            e.pipe = Pipe::Fp;
        }
        IrInst::CvtFpMemToInt {
            dst_gpr, src_mem, ..
        } => {
            e.gpr_read |= addr_gpr_reads(src_mem);
            e.mem_read = true;
            e.gpr_write |= gpr_bit(dst_gpr);
            e.latency = 7;
            e.pipe = Pipe::Fp;
        }
        IrInst::CvtFpToFp {
            dst_xmm, src_xmm, ..
        } => {
            e.xmm_read |= xmm_bit(src_xmm);
            e.xmm_write |= xmm_bit(dst_xmm);
            e.latency = 3;
            e.pipe = Pipe::Fp;
        }
        IrInst::GprToXmm {
            dst_xmm, src_gpr, ..
        } => {
            e.gpr_read |= gpr_bit(src_gpr);
            e.xmm_write |= xmm_bit(dst_xmm);
            e.latency = 3;
            e.pipe = Pipe::Fp;
        }
        IrInst::XmmToGpr {
            dst_gpr, src_xmm, ..
        } => {
            e.xmm_read |= xmm_bit(src_xmm);
            e.gpr_write |= gpr_bit(dst_gpr);
            e.latency = 3;
            e.pipe = Pipe::Fp;
        }
        IrInst::BitScan {
            dst, src, width, ..
        } => {
            apply_op_read(&mut e, src, width);
            e.gpr_write |= gpr_bit(dst);
            e.flags_write = true;
            e.latency = 3;
        }
        IrInst::Rotate {
            dst, count, width, ..
        } => {
            e.gpr_read |= gpr_bit(dst);
            apply_op_read(&mut e, count, width);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Rotate3 { dst, src, .. } => {
            e.gpr_read |= gpr_bit(src);
            e.gpr_write |= gpr_bit(dst);
        }
        IrInst::Madd {
            dst,
            mul_lhs,
            mul_rhs,
            addend,
            ..
        } => {
            e.gpr_read |= gpr_bit(mul_lhs) | gpr_bit(mul_rhs) | gpr_bit(addend);
            e.gpr_write |= gpr_bit(dst);
            e.latency = 3;
        }
        // Barriers/GuestPc never reach effects_of.
        IrInst::GuestPc(_)
        | IrInst::Syscall { .. }
        | IrInst::Int { .. }
        | IrInst::RepMovs { .. }
        | IrInst::RepStos { .. }
        | IrInst::AtomicCmpXchg { .. }
        | IrInst::AtomicXadd { .. }
        | IrInst::VecSumU64Loop { .. }
        | IrInst::StridedStoreLoop { .. }
        | IrInst::XmmFillLoop { .. }
        | IrInst::Fence
        | IrInst::Nop => {}
    }
    e
}

fn mem_disjoint(a: Option<(u8, u32, i32, u8)>, b: Option<(u8, u32, i32, u8)>) -> bool {
    if let (Some((b1, v1, d1, w1)), Some((b2, v2, d2, w2))) = (a, b) {
        if b1 == b2 && v1 == v2 {
            let s1 = d1 as i64;
            let e1 = s1 + w1 as i64;
            let s2 = d2 as i64;
            let e2 = s2 + w2 as i64;
            return e1 <= s2 || e2 <= s1;
        }
    }
    false
}

fn x86_lowering_clobbers_flags(inst: &IrInst) -> bool {
    match *inst {
        // Guaranteed EFLAGS-clean under X86_64Backend:
        IrInst::Nop
        | IrInst::GuestPc(_)
        | IrInst::Mov { src: Operand::Reg(_) | Operand::Imm(_), .. }
        | IrInst::LoadPostIdx { .. }
        | IrInst::StorePostIdx { .. }
        | IrInst::CondSelect { .. }
        | IrInst::CMov { .. }
        | IrInst::SetCc { .. }
        | IrInst::XmmMov { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmConst { .. }
        | IrInst::XmmFpBin { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmFpBin3 { .. }
        | IrInst::XmmIntBin { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmIntBin3 { .. }
        | IrInst::XmmBit { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmBit3 { .. }
        | IrInst::XmmNot { .. }
        | IrInst::XmmCmpEq3 { .. }
        | IrInst::XmmPermute { .. }
        | IrInst::XmmMulWidenU32 { .. }
        | IrInst::XmmShiftRightNarrow { src_elem: Width::B64, .. }
        | IrInst::XmmSqrtPacked { .. }
        | IrInst::XmmFma { .. }
        | IrInst::XmmSqrt { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmPshufd { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmPermBytes { .. }
        | IrInst::XmmPackF64 { .. }
        | IrInst::XmmExtractF64Hi { .. }
        | IrInst::XmmPairAddF64 { .. }
        | IrInst::XmmFpMulLaneF64 { .. }
        | IrInst::XmmCmpEq { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmCmpGt { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmFpMinMax { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmCmpEqZero { .. }
        | IrInst::XmmZeroExt { .. }
        | IrInst::XmmPairAddU64 { .. }
        | IrInst::XmmCvtIntToFpPacked { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmShiftImm { .. }
        | IrInst::XmmShiftReg { count: XmmSrc::Reg(_), .. }
        | IrInst::XmmShiftBytesRight { .. }
        | IrInst::XmmShiftBytesLeft { .. }
        | IrInst::XmmUmaxB { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmMulUdq { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmSqrtP { src: XmmSrc::Reg(_), .. }
        | IrInst::XmmNarrowU32ToU16 { .. }
        | IrInst::XmmAddWidenU16 { .. }
        | IrInst::CvtIntToFp { .. }
        | IrInst::CvtFpToInt { .. }
        | IrInst::CvtFpMemToInt { .. }
        | IrInst::CvtIntMemToFp { .. }
        | IrInst::CvtFpToFp { .. }
        | IrInst::GprToXmm { .. }
        | IrInst::XmmToGpr { .. }
        | IrInst::ReadSysReg { .. } => false,
        IrInst::Alu3 {
            op: AluBinOp::Add,
            rhs: Operand::Imm(imm),
            width: Width::B64,
            set_flags: false,
            ..
        } => {
            let s = imm as i64;
            !(i32::MIN as i64..=i32::MAX as i64).contains(&s)
        }
        // Any MemAddr (emit_addr emits add/sub/shl), ALU, IMUL, shift, bswap, TBL, etc.:
        _ => true,
    }
}

fn list_schedule_segment(seg: &[SchedItem], x86_host_flags: bool) -> (Vec<usize>, usize) {
    let n = seg.len();
    let effs: Vec<InstEffects> = seg
        .iter()
        .map(|it| {
            let mut e = effects_of(&it.inst);
            if x86_host_flags && x86_lowering_clobbers_flags(&it.inst) {
                e.flags_write = true;
            }
            e
        })
        .collect();

    // Versioned base GPR tracking for sound alias disambiguation.
    let mut gpr_ver = [0u32; 32];
    let mut slot_ver: Vec<Option<(u8, u32, i32, u8)>> = Vec::with_capacity(n);
    for e in &effs {
        let sv = e.mem_slot.map(|(b, disp, w)| {
            let v = if (b as usize) < 32 { gpr_ver[b as usize] } else { 0 };
            (b, v, disp, w)
        });
        slot_ver.push(sv);
        let mut wm = e.gpr_write;
        while wm != 0 {
            let r = wm.trailing_zeros() as usize;
            gpr_ver[r] = gpr_ver[r].wrapping_add(1);
            wm &= wm - 1;
        }
    }

    let mut succs: Vec<Vec<(usize, u16)>> = vec![Vec::new(); n];
    let mut indeg = vec![0u32; n];
    let add_edge = |u: usize, v: usize, w: u16, succs: &mut [Vec<(usize, u16)>], indeg: &mut [u32]| {
        if let Some(existing) = succs[u].iter_mut().find(|(t, _)| *t == v) {
            if w > existing.1 {
                existing.1 = w;
            }
        } else {
            succs[u].push((v, w));
            indeg[v] += 1;
        }
    };

    // Track last writers & readers since last writer for GPRs, XMMs, and flags.
    let mut last_gpr_w: [Option<usize>; 32] = [None; 32];
    let mut gpr_readers: [Vec<usize>; 32] = Default::default();
    let mut last_xmm_w: [Option<usize>; 32] = [None; 32];
    let mut xmm_readers: [Vec<usize>; 32] = Default::default();
    let mut last_flags_w: Option<usize> = None;
    let mut flags_readers: Vec<usize> = Vec::new();
    let mut mem_ops: Vec<usize> = Vec::new();

    for i in 0..n {
        let e = &effs[i];

        // GPR RAW
        let mut rm = e.gpr_read;
        while rm != 0 {
            let r = rm.trailing_zeros() as usize;
            if let Some(w) = last_gpr_w[r] {
                add_edge(w, i, effs[w].latency, &mut succs, &mut indeg);
            }
            rm &= rm - 1;
        }
        // XMM RAW
        let mut xm = e.xmm_read;
        while xm != 0 {
            let r = xm.trailing_zeros() as usize;
            if let Some(w) = last_xmm_w[r] {
                add_edge(w, i, effs[w].latency, &mut succs, &mut indeg);
            }
            xm &= xm - 1;
        }
        // Flags RAW
        if e.flags_read {
            if let Some(w) = last_flags_w {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
        }

        // Memory edges (Load-Load free; Store/Load skip if proven disjoint).
        if e.mem_read || e.mem_write {
            for &prev in &mem_ops {
                let pe = &effs[prev];
                if !pe.mem_write && !e.mem_write {
                    continue;
                }
                if mem_disjoint(slot_ver[prev], slot_ver[i]) {
                    continue;
                }
                let w = if pe.mem_write { 1 } else { 0 };
                add_edge(prev, i, w, &mut succs, &mut indeg);
            }
            mem_ops.push(i);
        }

        // Record readers before processing writes (so read+write does not create self-edge).
        let mut rm2 = e.gpr_read;
        while rm2 != 0 {
            let r = rm2.trailing_zeros() as usize;
            gpr_readers[r].push(i);
            rm2 &= rm2 - 1;
        }
        let mut xm2 = e.xmm_read;
        while xm2 != 0 {
            let r = xm2.trailing_zeros() as usize;
            xmm_readers[r].push(i);
            xm2 &= xm2 - 1;
        }
        if e.flags_read {
            flags_readers.push(i);
        }

        // GPR WAW + WAR
        let mut wm = e.gpr_write;
        while wm != 0 {
            let r = wm.trailing_zeros() as usize;
            if let Some(w) = last_gpr_w[r] {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
            for &rd in &gpr_readers[r] {
                if rd != i {
                    add_edge(rd, i, 0, &mut succs, &mut indeg);
                }
            }
            gpr_readers[r].clear();
            last_gpr_w[r] = Some(i);
            wm &= wm - 1;
        }
        // XMM WAW + WAR
        let mut xwm = e.xmm_write;
        while xwm != 0 {
            let r = xwm.trailing_zeros() as usize;
            if let Some(w) = last_xmm_w[r] {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
            for &rd in &xmm_readers[r] {
                if rd != i {
                    add_edge(rd, i, 0, &mut succs, &mut indeg);
                }
            }
            xmm_readers[r].clear();
            last_xmm_w[r] = Some(i);
            xwm &= xwm - 1;
        }
        // Flags WAW + WAR
        if e.flags_write {
            if let Some(w) = last_flags_w {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
            for &rd in &flags_readers {
                if rd != i {
                    add_edge(rd, i, 0, &mut succs, &mut indeg);
                }
            }
            flags_readers.clear();
            last_flags_w = Some(i);
        }
    }

    // Critical-path height (bottom-up).
    let mut height = vec![0u16; n];
    for i in (0..n).rev() {
        let mut h = effs[i].latency;
        for &(v, w) in &succs[i] {
            h = h.max(height[v].saturating_add(w));
        }
        height[i] = h;
    }

    // 4-wide Apple Silicon issue list scheduler.
    let mut earliest = vec![0u32; n];
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    let mut cycle = 0u32;

    while order.len() < n {
        let mut issued_total = 0u32;
        let mut issued_ld = 0u32;
        let mut issued_st = 0u32;
        let mut issued_fp = 0u32;

        loop {
            if issued_total >= 4 {
                break;
            }
            let best = ready
                .iter()
                .enumerate()
                .filter(|&(_, &u)| {
                    if earliest[u] > cycle {
                        return false;
                    }
                    match effs[u].pipe {
                        Pipe::Load => issued_ld < 2,
                        Pipe::Store => issued_st < 1,
                        Pipe::Fp => issued_fp < 2,
                        Pipe::Alu => true,
                    }
                })
                .max_by_key(|&(_, &u)| {
                    let is_ld_or_fp = matches!(effs[u].pipe, Pipe::Load | Pipe::Fp) as u8;
                    (height[u], is_ld_or_fp, Reverse(u))
                })
                .map(|(pos, &u)| (pos, u));

            let Some((pos, u)) = best else {
                break;
            };
            ready.swap_remove(pos);
            order.push(u);
            issued_total += 1;
            match effs[u].pipe {
                Pipe::Load => issued_ld += 1,
                Pipe::Store => issued_st += 1,
                Pipe::Fp => issued_fp += 1,
                Pipe::Alu => {}
            }
            for &(v, w) in &succs[u] {
                let ready_cyc = cycle.saturating_add(w as u32);
                if ready_cyc > earliest[v] {
                    earliest[v] = ready_cyc;
                }
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.push(v);
                }
            }
        }

        if issued_total == 0 {
            let next_cyc = ready.iter().map(|&u| earliest[u]).min().unwrap_or(cycle + 1);
            cycle = next_cyc.max(cycle + 1);
        } else {
            cycle += 1;
        }
    }

    let moved = order.iter().enumerate().filter(|&(i, &orig)| i != orig).count();
    (order, moved)
}
