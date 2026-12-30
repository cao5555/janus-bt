//! Stage 2 ARM64 machine-code basic-block dependency-DAG list scheduler.
//!
//! Operates on already-lowered ARM64 instruction words emitted for a single basic
//! block (between `bb_loop_body[idx]` and `bb.term`). Unknown opcodes, branches,
//! pair loads/stores, pre/post-index addressing, atomics, barriers, FP compare/convert,
//! and any `SP` (`Rn == 31`) access are treated conservatively as hard barriers.

use crate::ir::SideTableEntry;
use std::cmp::Reverse;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pipe {
    Alu,
    Load,
    Store,
    Fp,
}

#[derive(Debug, Clone, Copy)]
struct Arm64Eff {
    is_barrier: bool,
    gpr_read: u32,
    gpr_write: u32,
    fp_read: u32,
    fp_write: u32,
    flags_read: bool,
    flags_write: bool,
    mem_read: bool,
    mem_write: bool,
    /// `(base_gpr, disp, byte_width)` when proven `[base + disp]`.
    mem_slot: Option<(u8, i32, u8)>,
    latency: u16,
    pipe: Pipe,
}

impl Arm64Eff {
    const fn barrier() -> Self {
        Self {
            is_barrier: true,
            gpr_read: 0,
            gpr_write: 0,
            fp_read: 0,
            fp_write: 0,
            flags_read: false,
            flags_write: false,
            mem_read: false,
            mem_write: false,
            mem_slot: None,
            latency: 1,
            pipe: Pipe::Alu,
        }
    }

    const fn empty() -> Self {
        Self {
            is_barrier: false,
            gpr_read: 0,
            gpr_write: 0,
            fp_read: 0,
            fp_write: 0,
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

fn rbit(r: u32) -> u32 {
    if r < 31 { 1u32 << r } else { 0 }
}

fn vbit(v: u32) -> u32 {
    if v < 32 { 1u32 << v } else { 0 }
}

fn sign_ext_9(v: u32) -> i32 {
    let x = (v & 0x1FF) as i32;
    if x >= 256 { x - 512 } else { x }
}

fn decode(w: u32) -> Arm64Eff {
    let rd = w & 31;
    let rn = (w >> 5) & 31;
    let rm = (w >> 16) & 31;
    let ra = (w >> 10) & 31;

    // 1. ADD/SUB imm12 (reject shifted imm or SP access).
    if (w & 0x1FC0_0000) == 0x1100_0000 {
        let s = ((w >> 29) & 1) != 0;
        if rn == 31 || (!s && rd == 31) {
            return Arm64Eff::barrier();
        }
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn);
        e.gpr_write = rbit(rd);
        e.flags_write = s;
        return e;
    }

    // 2. ADD/SUB shifted register.
    if (w & 0x1F20_0000) == 0x0B00_0000 {
        let s = ((w >> 29) & 1) != 0;
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        e.flags_write = s;
        return e;
    }

    // 3. Logical shifted register (AND/ORR/EOR/ORN/ANDS).
    if (w & 0x1F00_0000) == 0x0A00_0000 {
        let opc = (w >> 29) & 3;
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        e.flags_write = opc == 3; // ANDS
        return e;
    }

    // 4. MOVZ / MOVK (MOVK reads + writes rd!).
    if (w & 0x7F80_0000) == 0x5280_0000 {
        let mut e = Arm64Eff::empty();
        e.gpr_write = rbit(rd);
        return e;
    }
    if (w & 0x7F80_0000) == 0x7280_0000 {
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rd);
        e.gpr_write = rbit(rd);
        return e;
    }

    // 5. Bitfield SBFM / BFM (BFI reads + writes rd!) / UBFM.
    if (w & 0x1F80_0000) == 0x1300_0000 {
        let opc = (w >> 29) & 3;
        if opc == 3 {
            return Arm64Eff::barrier();
        }
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | if opc == 1 { rbit(rd) } else { 0 };
        e.gpr_write = rbit(rd);
        return e;
    }

    // 6. EXTR.
    if (w & 0x7F80_0000) == 0x1380_0000 {
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        return e;
    }

    // 7. Data-processing 3-source (MUL/MADD/MSUB/SMULH/UMULH/SMADDL/UMADDL).
    if (w & 0x1F00_0000) == 0x1B00_0000 {
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm) | rbit(ra);
        e.gpr_write = rbit(rd);
        e.latency = 3;
        return e;
    }

    // 8. Data-processing 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV).
    if (w & 0x7FE0_0000) == 0x1AC0_0000 {
        let opcode = (w >> 10) & 0x3F;
        let lat = if opcode == 2 || opcode == 3 { 10 } else { 1 };
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        e.latency = lat;
        return e;
    }

    // 9. Data-processing 1-source (RBIT/REV/CLZ).
    if (w & 0x7FFF_E000) == 0x5AC0_0000 {
        let opcode = (w >> 10) & 0x3F;
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn);
        e.gpr_write = rbit(rd);
        e.latency = if opcode == 4 { 3 } else { 1 };
        return e;
    }

    // 10. Conditional select (CSEL/CSINC/CSINV/CSNEG).
    if (w & 0x1FE0_0000) == 0x1A80_0000 {
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        e.flags_read = true;
        return e;
    }

    // 11. Add/sub with carry (ADC/ADCS/SBC/SBCS).
    if (w & 0x1FE0_FC00) == 0x1A00_0000 {
        let s = ((w >> 29) & 1) != 0;
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        e.gpr_write = rbit(rd);
        e.flags_read = true;
        e.flags_write = s;
        return e;
    }

    // 12. GPR unsigned-offset LDR / STR (0x3F00_0000 includes V bit 26 = 0!).
    if (w & 0x3F00_0000) == 0x3900_0000 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let size = (w >> 30) & 3;
        let bytes = 1u8 << size;
        let opc = (w >> 22) & 3;
        let disp = (((w >> 10) & 0xFFF) as i32) * (bytes as i32);
        let mut e = Arm64Eff::empty();
        e.mem_slot = Some((rn as u8, disp, bytes));
        if opc == 0 {
            e.gpr_read = rbit(rn) | rbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        } else {
            e.gpr_read = rbit(rn);
            e.gpr_write = rbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        return e;
    }

    // 13. GPR unscaled LDUR / STUR.
    if (w & 0x3F20_0C00) == 0x3800_0000 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let size = (w >> 30) & 3;
        let bytes = 1u8 << size;
        let opc = (w >> 22) & 3;
        let disp = sign_ext_9(w >> 12);
        let mut e = Arm64Eff::empty();
        e.mem_slot = Some((rn as u8, disp, bytes));
        if opc == 0 {
            e.gpr_read = rbit(rn) | rbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        } else {
            e.gpr_read = rbit(rn);
            e.gpr_write = rbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        return e;
    }

    // 14. GPR register-offset LDR / STR.
    if (w & 0x3F20_0C00) == 0x3820_0800 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let opc = (w >> 22) & 3;
        let mut e = Arm64Eff::empty();
        if opc == 0 {
            e.gpr_read = rbit(rn) | rbit(rm) | rbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        } else {
            e.gpr_read = rbit(rn) | rbit(rm);
            e.gpr_write = rbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        }
        return e;
    }

    // 15. FP/SIMD unsigned-offset LDR / STR (0x3F00_0000 includes V bit 26 = 1!).
    if (w & 0x3F00_0000) == 0x3D00_0000 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let is_load = (opc & 1) != 0;
        let is_128 = (opc & 2) != 0;
        let bytes = if is_128 { 16u8 } else { 1u8 << size };
        let disp = (((w >> 10) & 0xFFF) as i32) * (bytes as i32);
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn);
        e.mem_slot = Some((rn as u8, disp, bytes));
        if is_load {
            e.fp_write = vbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        } else {
            e.fp_read = vbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        }
        return e;
    }

    // 16. FP/SIMD unscaled LDUR / STUR.
    if (w & 0x3F20_0C00) == 0x3C00_0000 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let is_load = (opc & 1) != 0;
        let is_128 = (opc & 2) != 0;
        let bytes = if is_128 { 16u8 } else { 1u8 << size };
        let disp = sign_ext_9(w >> 12);
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn);
        e.mem_slot = Some((rn as u8, disp, bytes));
        if is_load {
            e.fp_write = vbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        } else {
            e.fp_read = vbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        }
        return e;
    }

    // 17. FP/SIMD register-offset LDR / STR.
    if (w & 0x3F20_0C00) == 0x3C20_0800 {
        if rn == 31 {
            return Arm64Eff::barrier();
        }
        let opc = (w >> 22) & 3;
        let is_load = (opc & 1) != 0;
        let mut e = Arm64Eff::empty();
        e.gpr_read = rbit(rn) | rbit(rm);
        if is_load {
            e.fp_write = vbit(rd);
            e.mem_read = true;
            e.pipe = Pipe::Load;
            e.latency = 4;
        } else {
            e.fp_read = vbit(rd);
            e.mem_write = true;
            e.pipe = Pipe::Store;
        }
        return e;
    }

    // 18. Scalar FP FMUL/FDIV/FADD/FSUB.
    if (w & 0xFFA0_0C00) == 0x1E20_0800 {
        let op = (w >> 12) & 0xF;
        if op <= 3 {
            let mut e = Arm64Eff::empty();
            e.fp_read = vbit(rn) | vbit(rm);
            e.fp_write = vbit(rd);
            e.pipe = Pipe::Fp;
            e.latency = match op {
                0 => 4,  // FMUL
                1 => 10, // FDIV
                _ => 3,  // FADD/FSUB
            };
            return e;
        }
    }

    // 19. Scalar FP FSQRT.
    if (w & 0xFFBF_FC00) == 0x1E21_C000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 12;
        return e;
    }

    // 19b. NEON FSQRT.2D/4S.
    if (w & 0xFFBF_FC00) == 0x6EA1_F800 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 12;
        return e;
    }

    // 19c. NEON FDIV.2D/4S (match before rule 20 so latency=10).
    if (w & 0xFFBF_FC00) == 0x6E20_FC00 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 10;
        return e;
    }

    // 19d. Scalar DUP Dd, Vn.D[1] / DUP Sd, Vn.S[k].
    if (w & 0xFFE0_FC00) == 0x5E00_0400 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 19e. Scalar FMOV Dd, Dn / FMOV Sd, Sn.
    if (w & 0xFFBF_FC00) == 0x1E20_4000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 19f. Scalar FADDP Dd, Vn.2D.
    if (w & 0xFFFF_FC00) == 0x7E70_D800 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 3;
        return e;
    }

    // 19g. NEON FMUL Vd.2D, Vn.2D, Vm.D[lane].
    if (w & 0xFFE0_F400) == 0x4FC0_9000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 4;
        return e;
    }

    // 20. NEON 3-same (FADD/FSUB/FMUL/FDIV, ADD/SUB, AND/ORR/EOR, CMEQ, MUL).
    if (w & 0xDF20_0400) == 0x4E20_0400 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 3;
        return e;
    }

    // 20b. NEON single-register TBL Vd.16B, {Vn.16B}, Vm.16B.
    if (w & 0xFFE0_FC00) == 0x4E00_0000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.latency = 2;
        e.pipe = Pipe::Fp;
        return e;
    }

    // 21. NEON UMULL/UMULL2.
    if (w & 0xBF20_FC00) == 0x2E20_C000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 4;
        return e;
    }

    // 22. NEON ZIP / UZP.
    if (w & 0xDF20_8C00) == 0x4E00_0800 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 23. NEON EXT.16B.
    if (w & 0xFFE0_8400) == 0x6E00_0000 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn) | vbit(rm);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 24. NEON DUP lane.
    if (w & 0xFFE0_FC00) == 0x4E00_0400 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 25. NEON INS element (READS + WRITES vd!).
    if (w & 0xFFE0_8400) == 0x6E00_0400 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rd) | vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 26. NEON SHL / SSHR / USHR.
    if (w & 0xDF80_FC00) == 0x4F00_5400 || (w & 0xDF80_FC00) == 0x4F00_0400 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    // 27. NEON REV64.4S.
    if (w & 0xFFFF_FC00) == 0x4EA0_0800 {
        let mut e = Arm64Eff::empty();
        e.fp_read = vbit(rn);
        e.fp_write = vbit(rd);
        e.pipe = Pipe::Fp;
        e.latency = 2;
        return e;
    }

    Arm64Eff::barrier()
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

/// Schedule non-barrier spans inside `words` (located at `base_word_off` in the emitted
/// function), remapping any overlapping `SideTableEntry` offsets and returning the count
/// of reordered instruction words.
pub fn schedule_span(
    words: &mut [u32],
    base_word_off: usize,
    side_table: &mut [SideTableEntry],
) -> usize {
    let total = words.len();
    if total < 3 {
        return 0;
    }

    let effs: Vec<Arm64Eff> = words.iter().map(|&w| decode(w)).collect();
    let mut new_pos: Vec<usize> = (0..total).collect();
    let mut reordered = 0usize;

    let mut i = 0usize;
    while i < total {
        if effs[i].is_barrier {
            i += 1;
            continue;
        }
        let start = i;
        while i < total && !effs[i].is_barrier {
            i += 1;
        }
        let len = i - start;
        if len < 3 {
            continue;
        }
        let (order, moved) = list_schedule(&effs[start..i]);
        if moved > 0 {
            reordered += moved;
            let orig: Vec<u32> = words[start..i].to_vec();
            for (dst_rel, &src_rel) in order.iter().enumerate() {
                words[start + dst_rel] = orig[src_rel];
                new_pos[start + src_rel] = start + dst_rel;
            }
        }
    }

    if reordered > 0 && !side_table.is_empty() {
        let base_byte = (base_word_off * 4) as u32;
        let end_byte = ((base_word_off + total) * 4) as u32;
        let mut touched = false;
        for st in side_table.iter_mut() {
            if st.host_offset >= base_byte && st.host_offset < end_byte {
                let rel = ((st.host_offset - base_byte) / 4) as usize;
                st.host_offset = ((base_word_off + new_pos[rel]) * 4) as u32;
                touched = true;
            }
        }
        if touched {
            side_table.sort_by_key(|e| e.host_offset);
        }
    }

    reordered
}

fn list_schedule(effs: &[Arm64Eff]) -> (Vec<usize>, usize) {
    let n = effs.len();
    let mut gpr_ver = [0u32; 31];
    let mut slot_ver: Vec<Option<(u8, u32, i32, u8)>> = Vec::with_capacity(n);
    for e in effs {
        let sv = e.mem_slot.map(|(b, disp, w)| {
            let v = if (b as usize) < 31 { gpr_ver[b as usize] } else { 0 };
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

    let mut last_gpr_w: [Option<usize>; 31] = [None; 31];
    let mut gpr_readers: [Vec<usize>; 31] = Default::default();
    let mut last_fp_w: [Option<usize>; 32] = [None; 32];
    let mut fp_readers: [Vec<usize>; 32] = Default::default();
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
        // FP RAW
        let mut fm = e.fp_read;
        while fm != 0 {
            let r = fm.trailing_zeros() as usize;
            if let Some(w) = last_fp_w[r] {
                add_edge(w, i, effs[w].latency, &mut succs, &mut indeg);
            }
            fm &= fm - 1;
        }
        // Flags RAW
        if e.flags_read {
            if let Some(w) = last_flags_w {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
        }

        // Memory edges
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

        // Record readers before writes (no self-edges on RMW).
        let mut rm2 = e.gpr_read;
        while rm2 != 0 {
            let r = rm2.trailing_zeros() as usize;
            gpr_readers[r].push(i);
            rm2 &= rm2 - 1;
        }
        let mut fm2 = e.fp_read;
        while fm2 != 0 {
            let r = fm2.trailing_zeros() as usize;
            fp_readers[r].push(i);
            fm2 &= fm2 - 1;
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
        // FP WAW + WAR
        let mut fwm = e.fp_write;
        while fwm != 0 {
            let r = fwm.trailing_zeros() as usize;
            if let Some(w) = last_fp_w[r] {
                add_edge(w, i, 1, &mut succs, &mut indeg);
            }
            for &rd in &fp_readers[r] {
                if rd != i {
                    add_edge(rd, i, 0, &mut succs, &mut indeg);
                }
            }
            fp_readers[r].clear();
            last_fp_w[r] = Some(i);
            fwm &= fwm - 1;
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

    let mut height = vec![0u16; n];
    for i in (0..n).rev() {
        let mut h = effs[i].latency;
        for &(v, w) in &succs[i] {
            h = h.max(height[v].saturating_add(w));
        }
        height[i] = h;
    }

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
