//! `x86_64` and `i386` frontend powered by `iced-x86`.
//!
//! Performs BFS discovery of reachable basic blocks inside the code buffer so
//! forward and backward branches (hot loops) stay inside one multi-block `IrRegion`.
//! External `CALL`/`JMP` and indirect branches exit via `DirectBranchExt` /
//! `IndirectBranch` and chain cleanly through the inline ARM64 IBC.

use crate::frontend::GuestFrontend;
use crate::ir::{
    AluBinOp, BasicBlock, BitModOp, CondCode, FpBinOp, GuestArch, IrInst, IrRegion, MemAddr,
    MemOrder, Operand, SegBase, SimdBitOp, SimdElem, Terminator, Width, XmmSrc,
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
        let (region, inlined, _targets) =
            self.lift_region_with_targets(code, base_va, entry_va, arch, enable_inline)?;
        Ok((region, inlined))
    }

    /// Lift an x86/x86_64 region and also return any statically discovered indirect jump-table
    /// target VAs that could not be folded into an in-region `Terminator::SwitchTable`.
    pub fn lift_region_with_targets(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
        enable_inline: bool,
    ) -> Result<(IrRegion, usize, Vec<u64>), String> {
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
        // Also propagate definitely-constant RIP-relative jump-table base registers
        // across CFG edges (handling GCC/Clang loop-hoisted `lea tbl(%rip), %rb`).
        struct SwitchMeta {
            idx_reg: u8,
            idx_is_32: bool,
            base_reg: u8,
            tmp_reg: u8,
            movsxd_va: u64,
            add_va: u64,
            jmp_va: u64,
            bound_is_local: bool,
            hoisted_base_va: Option<u64>,
            internal_vas: Vec<u64>,
            target_vas: Vec<u64>,
        }
        let mut leaders = BTreeSet::new();
        let mut work = VecDeque::new();
        leaders.insert(entry_va);
        work.push_back(entry_va);

        let mut decoded_at: BTreeMap<u64, Instruction> = BTreeMap::new();
        let mut incoming_edges: BTreeMap<u64, usize> = BTreeMap::new();
        incoming_edges.insert(entry_va, 1);
        let mut edges_seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut known_tbl_bases_in: BTreeMap<u64, [Option<u64>; 16]> = BTreeMap::new();
        known_tbl_bases_in.insert(entry_va, [None; 16]);
        let mut tbl_via_call_in: BTreeMap<u64, u16> = BTreeMap::new();
        tbl_via_call_in.insert(entry_va, 0);
        let mut processed: BTreeSet<u64> = BTreeSet::new();
        let mut bound_hints: BTreeMap<u64, (u8, Width, usize)> = BTreeMap::new();
        let mut switch_tables: BTreeMap<u64, SwitchMeta> = BTreeMap::new();
        let mut fallback_jump_targets: Vec<u64> = Vec::new();

        macro_rules! prop_edge {
            ($from:expr, $to:expr, $out_bases:expr, $via_call:expr) => {{
                let to_va: u64 = $to;
                if to_va >= base_va && to_va < end_va {
                    if edges_seen.insert(($from, to_va)) {
                        *incoming_edges.entry(to_va).or_insert(0) += 1;
                    }
                    let changed = match known_tbl_bases_in.get_mut(&to_va) {
                        None => {
                            known_tbl_bases_in.insert(to_va, $out_bases);
                            true
                        }
                        Some(cur) => {
                            let mut shrunk = false;
                            for r in 0..16 {
                                if cur[r].is_some() && cur[r] != $out_bases[r] {
                                    cur[r] = None;
                                    shrunk = true;
                                }
                            }
                            shrunk
                        }
                    };
                    let vc_entry = tbl_via_call_in.entry(to_va).or_insert(0);
                    let vc_before = *vc_entry;
                    *vc_entry |= $via_call;
                    let vc_changed = *vc_entry != vc_before;
                    if leaders.insert(to_va) || ((changed || vc_changed) && processed.contains(&to_va)) {
                        work.push_back(to_va);
                    }
                }
            }};
        }

        while let Some(bb_start) = work.pop_front() {
            if bb_start < base_va || bb_start >= end_va {
                continue;
            }
            processed.insert(bb_start);
            switch_tables.remove(&bb_start);
            let mut va = bb_start;
            let mut prev_cmp: Option<(u8, Width, u64)> = None;
            let mut local_and_bound: Option<(u8, Width, usize)> = None;
            let mut last_local_and_bound: Option<(u8, Width, usize)> = None;
            let mut tbl_bases: [Option<u64>; 16] =
                known_tbl_bases_in.get(&bb_start).copied().unwrap_or([None; 16]);
            let mut tbl_bases_via_call: u16 = tbl_via_call_in.get(&bb_start).copied().unwrap_or(0);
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
                        if bitness == 64 && matches!(mnemonic, Mnemonic::Jb | Mnemonic::Jbe) {
                            if let Some((idx_reg, bound_w, imm)) = prev_cmp {
                                let count = if mnemonic == Mnemonic::Jbe {
                                    imm.saturating_add(1)
                                } else {
                                    imm
                                };
                                if (2..=1024).contains(&count) {
                                    bound_hints
                                        .insert(target, (idx_reg, bound_w, count as usize));
                                }
                            }
                        }
                        prop_edge!(bb_start, target, tbl_bases, tbl_bases_via_call);
                    }
                    if next_va >= base_va && next_va < end_va {
                        if bitness == 64 && matches!(mnemonic, Mnemonic::Ja | Mnemonic::Jae) {
                            if let Some((idx_reg, bound_w, imm)) = prev_cmp {
                                let count = if mnemonic == Mnemonic::Ja {
                                    imm.saturating_add(1)
                                } else {
                                    imm
                                };
                                if (2..=1024).contains(&count) {
                                    bound_hints
                                        .insert(next_va, (idx_reg, bound_w, count as usize));
                                }
                            }
                        }
                        prop_edge!(bb_start, next_va, tbl_bases, tbl_bases_via_call);
                    }
                    break;
                }
                match mnemonic {
                    Mnemonic::Jmp => {
                        if is_near_branch(inst.op_kind(0)) {
                            let target = inst.near_branch_target();
                            prop_edge!(bb_start, target, tbl_bases, tbl_bases_via_call);
                        } else if bitness == 64 && inst.op_kind(0) == OpKind::Register {
                            let bound = bound_hints
                                .get(&bb_start)
                                .copied()
                                .map(|b| (b, false))
                                .or_else(|| {
                                    // `movsxd idx, [base + idx*4]; add idx, base; jmp *idx` overwrites
                                    // `idx` right before `jmp`; allow `try_match_pic_switch_table` to
                                    // validate the exact `and -> movsxd` window strictly.
                                    last_local_and_bound.map(|b| (b, true))
                                });
                            if let Some(((idx_reg, bound_w, count), bound_is_local)) = bound {
                                if let Some(m) = try_match_pic_switch_table(
                                    &bb_insts,
                                    code,
                                    base_va,
                                    end_va,
                                    va,
                                    idx_reg,
                                    bound_w,
                                    count,
                                    bound_is_local,
                                    Some(&tbl_bases),
                                ) {
                                    let base_crossed_call = m.hoisted_base_va.is_some()
                                        && (tbl_bases_via_call & (1u16 << m.base_reg)) != 0;
                                    if m.can_lower_switch && !base_crossed_call {
                                        for &t in &m.target_vas {
                                            prop_edge!(bb_start, t, tbl_bases, tbl_bases_via_call);
                                        }
                                        let internal_vas = bb_insts
                                            .iter()
                                            .skip(1)
                                            .map(|(iva, _)| *iva)
                                            .collect();
                                        switch_tables.insert(
                                            bb_start,
                                            SwitchMeta {
                                                idx_reg,
                                                idx_is_32: bound_w != Width::B64,
                                                base_reg: m.base_reg,
                                                tmp_reg: m.tmp_reg,
                                                movsxd_va: m.movsxd_va,
                                                add_va: m.add_va,
                                                jmp_va: va,
                                                bound_is_local,
                                                hoisted_base_va: m.hoisted_base_va,
                                                internal_vas,
                                                target_vas: m.target_vas,
                                            },
                                        );
                                    } else {
                                        fallback_jump_targets.extend(m.target_vas);
                                    }
                                }
                            }
                        } else if bitness == 64 && inst.op_kind(0) == OpKind::Memory {
                            let bound = bound_hints
                                .get(&bb_start)
                                .copied()
                                .or(local_and_bound);
                            if let Some((idx_reg, _idx_is_32, count)) = bound {
                                if let Some(targets) = try_match_abs_jump_table(
                                    &bb_insts, code, base_va, end_va, va, idx_reg, count,
                                ) {
                                    fallback_jump_targets.extend(targets);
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
                                local_and_bound = None;
                                clear_caller_saved_tbl_bases(&mut tbl_bases, &mut tbl_bases_via_call);
                                va = next_va;
                                if leaders.contains(&va) {
                                    prop_edge!(bb_start, va, tbl_bases, tbl_bases_via_call);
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
                                // External call: preserve SysV callee-saved bases ONLY for fallback
                                // AOT target discovery (marked in `tbl_bases_via_call` so they never
                                // fold into SwitchTable if a non-SysV callee ever clobbers one).
                                clear_caller_saved_tbl_bases(&mut tbl_bases, &mut tbl_bases_via_call);
                                prop_edge!(bb_start, next_va, tbl_bases, tbl_bases_via_call);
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
                            let imm = match rw {
                                Width::B8 => inst.immediate(1) & 0xFF,
                                Width::B16 => inst.immediate(1) & 0xFFFF,
                                _ => inst.immediate(1),
                            };
                            if imm <= 1023 {
                                reg_index(r).ok().map(|idx| (idx, rw, imm))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        va = next_va;
                        if leaders.contains(&va) {
                            prop_edge!(bb_start, va, tbl_bases, tbl_bases_via_call);
                            break;
                        }
                    }
                    Mnemonic::And => {
                        prev_cmp = None;
                        update_tbl_bases(&mut tbl_bases, &mut tbl_bases_via_call, &inst);
                        if bitness == 64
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
                            let count = imm.saturating_add(1);
                            if matches!(rw, Width::B32 | Width::B64)
                                && (2..=256).contains(&count)
                                && count.is_power_of_two()
                            {
                                if let Ok(idx) = reg_index(r) {
                                    local_and_bound = Some((idx, rw, count as usize));
                                    last_local_and_bound = Some((idx, rw, count as usize));
                                }
                            } else if let Some((lidx, _, _)) = local_and_bound {
                                if reg_index(r).ok() == Some(lidx) {
                                    local_and_bound = None;
                                }
                            }
                        } else if let Some((lidx, _, _)) = local_and_bound {
                            if x86_inst_gpr_reads_writes(&inst)
                                .is_none_or(|(_, w, _)| (w & (1u16 << lidx)) != 0)
                            {
                                local_and_bound = None;
                            }
                        }
                        va = next_va;
                        if leaders.contains(&va) {
                            prop_edge!(bb_start, va, tbl_bases, tbl_bases_via_call);
                            break;
                        }
                    }
                    Mnemonic::Nop
                    | Mnemonic::Endbr64
                    | Mnemonic::Endbr32
                    | Mnemonic::Fnop
                    | Mnemonic::Prefetcht0
                    | Mnemonic::Prefetcht1
                    | Mnemonic::Prefetcht2
                    | Mnemonic::Prefetchnta
                    | Mnemonic::Prefetchw
                    | Mnemonic::Mov
                    | Mnemonic::Movzx
                    | Mnemonic::Movsx
                    | Mnemonic::Movsxd
                    | Mnemonic::Lea
                    | Mnemonic::Push
                    | Mnemonic::Pop => {
                        // These instructions never modify RFLAGS; keep `prev_cmp` if `idx_reg` is untouched.
                        let rw_info = x86_inst_gpr_reads_writes(&inst);
                        if let Some((idx_reg, _, _)) = prev_cmp {
                            if rw_info.is_none_or(|(_, w, _)| (w & (1u16 << idx_reg)) != 0) {
                                prev_cmp = None;
                            }
                        }
                        if let Some((lidx, _, _)) = local_and_bound {
                            if rw_info.is_none_or(|(_, w, _)| (w & (1u16 << lidx)) != 0) {
                                local_and_bound = None;
                            }
                        }
                        update_tbl_bases(&mut tbl_bases, &mut tbl_bases_via_call, &inst);
                        va = next_va;
                        if leaders.contains(&va) {
                            prop_edge!(bb_start, va, tbl_bases, tbl_bases_via_call);
                            break;
                        }
                    }
                    _ => {
                        prev_cmp = None;
                        if let Some((lidx, _, _)) = local_and_bound {
                            if x86_inst_gpr_reads_writes(&inst)
                                .is_none_or(|(_, w, _)| (w & (1u16 << lidx)) != 0)
                            {
                                local_and_bound = None;
                            }
                        }
                        update_tbl_bases(&mut tbl_bases, &mut tbl_bases_via_call, &inst);
                        va = next_va;
                        if leaders.contains(&va) {
                            prop_edge!(bb_start, va, tbl_bases, tbl_bases_via_call);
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
            let active_switch = switch_tables.get(&start_va).and_then(|sm| {
                let entry_ok =
                    sm.bound_is_local || incoming_edges.get(&start_va).copied().unwrap_or(0) == 1;
                let base_ok = match sm.hoisted_base_va {
                    None => true,
                    Some(hva) => {
                        known_tbl_bases_in
                            .get(&start_va)
                            .and_then(|a| a[sm.base_reg as usize])
                            == Some(hva)
                    }
                };
                let no_mid_split = sm.internal_vas.iter().all(|iva| !va_to_id.contains_key(iva));
                if entry_ok && base_ok && no_mid_split {
                    let resolved: Option<Vec<usize>> = sm
                        .target_vas
                        .iter()
                        .map(|t| va_to_id.get(t).copied())
                        .collect();
                    if let Some(targets) = resolved {
                        return Some((sm, targets));
                    }
                }
                fallback_jump_targets.extend(sm.target_vas.iter().copied());
                None
            });
            loop {
                if let Some((sm, ref targets)) = active_switch {
                    if va == sm.movsxd_va || va == sm.add_va {
                        let Some(inst) = decoded_at.get(&va) else {
                            term = Terminator::Exit {
                                next_rip: va,
                                reason: EXIT_UNIMPL,
                            };
                            break;
                        };
                        va = inst.next_ip();
                        continue;
                    }
                    if va == sm.jmp_va {
                        term = Terminator::SwitchTable {
                            idx_reg: sm.idx_reg,
                            idx_is_32: sm.idx_is_32,
                            base_reg: sm.base_reg,
                            tmp_reg: sm.tmp_reg,
                            targets: targets.clone(),
                        };
                        break;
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
                    if inst.op_kind(0) == OpKind::Memory {
                        let dst_mem = extract_mem_addr(inst)?;
                        insts.push(IrInst::SetCcMem { cc, dst_mem });
                    } else {
                        let dst = reg_index(inst.op_register(0))?;
                        insts.push(IrInst::SetCc { cc, dst });
                    }
                    va = next_va;
                    if let Some(&next_bb) = va_to_id.get(&va) {
                        term = Terminator::Branch { target: next_bb };
                        break;
                    }
                    continue;
                }

                match m {
                    Mnemonic::Nop
                    | Mnemonic::Endbr64
                    | Mnemonic::Endbr32
                    | Mnemonic::Fnop
                    | Mnemonic::Prefetcht0
                    | Mnemonic::Prefetcht1
                    | Mnemonic::Prefetcht2
                    | Mnemonic::Prefetchnta
                    | Mnemonic::Prefetchw => insts.push(IrInst::Nop),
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
                        if inst.op_kind(0) == OpKind::Memory {
                            let width = mem_width(inst);
                            let dst_mem = extract_mem_addr(inst)?;
                            let count = extract_operand(inst, 1, width)?;
                            insts.push(IrInst::RotateMem {
                                dst_mem,
                                count,
                                width,
                                left: m == Mnemonic::Rol,
                            });
                        } else {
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
                    Mnemonic::Maxsd => insts.push(IrInst::XmmFpMinMax {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F64,
                        is_max: true,
                    }),
                    Mnemonic::Minsd => insts.push(IrInst::XmmFpMinMax {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F64,
                        is_max: false,
                    }),
                    Mnemonic::Maxss => insts.push(IrInst::XmmFpMinMax {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F32,
                        is_max: true,
                    }),
                    Mnemonic::Minss => insts.push(IrInst::XmmFpMinMax {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F32,
                        is_max: false,
                    }),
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
                    Mnemonic::Pslldq => {
                        if inst.op_kind(1) == OpKind::Immediate8 {
                            insts.push(IrInst::XmmShiftBytesLeft {
                                dst: xmm_index(inst.op_register(0))?,
                                bytes: inst.immediate8(),
                            });
                        } else {
                            return Err(format!("unsupported non-immediate Pslldq at 0x{va:x}"));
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
                    Mnemonic::Pmulhw => insts.push(IrInst::XmmPmulhw {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Pmaddwd => insts.push(IrInst::XmmPmaddwd {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Packssdw => insts.push(IrInst::XmmPackSsDw {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Pinsrw => insts.push(IrInst::XmmPinsrw {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_operand_or_mem(inst, 1, Width::B16)?,
                        imm8: inst.immediate8(),
                    }),
                    Mnemonic::Pextrw => {
                        if inst.op_kind(0) == OpKind::Memory {
                            insts.push(IrInst::XmmStoreLaneMem {
                                addr: extract_mem_addr(inst)?,
                                src: xmm_index(inst.op_register(1))?,
                                lane: inst.immediate8() & 7,
                                elem: SimdElem::I16,
                            });
                        } else {
                            insts.push(IrInst::XmmPextrw {
                                dst_gpr: reg_index(inst.op_register(0))?,
                                src_xmm: xmm_index(inst.op_register(1))?,
                                imm8: inst.immediate8(),
                            });
                        }
                    }
                    Mnemonic::Shufps => insts.push(IrInst::XmmShufps {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        imm8: inst.immediate8(),
                    }),
                    Mnemonic::Cvttps2dq => insts.push(IrInst::XmmCvttps2dq {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                    }),
                    Mnemonic::Maxps => insts.push(IrInst::XmmFpMinMaxP {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F32,
                        is_max: true,
                    }),
                    Mnemonic::Minps => insts.push(IrInst::XmmFpMinMaxP {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F32,
                        is_max: false,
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
                    Mnemonic::Pcmpgtb => insts.push(IrInst::XmmCmpGt {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B8,
                    }),
                    Mnemonic::Pcmpgtw => insts.push(IrInst::XmmCmpGt {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem_size: Width::B16,
                    }),
                    Mnemonic::Pcmpgtd => insts.push(IrInst::XmmCmpGt {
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
                    Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                        let width = if inst.op_kind(0) == OpKind::Register {
                            reg_width(inst.op_register(0))
                        } else {
                            mem_width(inst)
                        };
                        let dst = extract_operand_or_mem(inst, 0, width)?;
                        let bit = extract_operand(inst, 1, width)?;
                        let op = match m {
                            Mnemonic::Bts => BitModOp::Set,
                            Mnemonic::Btr => BitModOp::Reset,
                            Mnemonic::Btc => BitModOp::Complement,
                            _ => unreachable!(),
                        };
                        insts.push(IrInst::BitTestMod {
                            dst,
                            bit,
                            width,
                            op,
                        });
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
                    Mnemonic::Pandn | Mnemonic::Andnpd | Mnemonic::Andnps => {
                        lift_xmm_bit(inst, SimdBitOp::AndNot, &mut insts)?
                    }
                    Mnemonic::Cmpsd => insts.push(IrInst::XmmCmpScalar {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F64,
                        pred: inst.immediate8() & 7,
                    }),
                    Mnemonic::Cmpss => insts.push(IrInst::XmmCmpScalar {
                        dst: xmm_index(inst.op_register(0))?,
                        src: extract_xmm_src(inst, 1)?,
                        elem: SimdElem::F32,
                        pred: inst.immediate8() & 7,
                    }),
                    Mnemonic::Por | Mnemonic::Orps | Mnemonic::Orpd => {
                        lift_xmm_bit(inst, SimdBitOp::Or, &mut insts)?
                    }
                    Mnemonic::Cvtsi2sd => {
                        let dst_xmm = xmm_index(inst.op_register(0))?;
                        if inst.op_kind(1) == OpKind::Memory {
                            insts.push(IrInst::CvtIntMemToFp {
                                dst_xmm,
                                src_mem: extract_mem_addr(inst)?,
                                int_width: mem_width(inst),
                                fp_elem: SimdElem::F64,
                            });
                        } else {
                            insts.push(IrInst::CvtIntToFp {
                                dst_xmm,
                                src_gpr: reg_index(inst.op_register(1))?,
                                int_width: reg_width(inst.op_register(1)),
                                fp_elem: SimdElem::F64,
                            });
                        }
                    }
                    Mnemonic::Cvtsi2ss => {
                        let dst_xmm = xmm_index(inst.op_register(0))?;
                        if inst.op_kind(1) == OpKind::Memory {
                            insts.push(IrInst::CvtIntMemToFp {
                                dst_xmm,
                                src_mem: extract_mem_addr(inst)?,
                                int_width: mem_width(inst),
                                fp_elem: SimdElem::F32,
                            });
                        } else {
                            insts.push(IrInst::CvtIntToFp {
                                dst_xmm,
                                src_gpr: reg_index(inst.op_register(1))?,
                                int_width: reg_width(inst.op_register(1)),
                                fp_elem: SimdElem::F32,
                            });
                        }
                    }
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

        fallback_jump_targets.sort_unstable();
        fallback_jump_targets.dedup();
        Ok((
            IrRegion {
                arch,
                entry_va,
                blocks,
            },
            inlined_calls,
            fallback_jump_targets,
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
        Mnemonic::Jo => Some(CondCode::O),
        Mnemonic::Jno => Some(CondCode::No),
        Mnemonic::Jp => Some(CondCode::P),
        Mnemonic::Jnp => Some(CondCode::Np),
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
        Mnemonic::Cmovo => Some(CondCode::O),
        Mnemonic::Cmovno => Some(CondCode::No),
        Mnemonic::Cmovp => Some(CondCode::P),
        Mnemonic::Cmovnp => Some(CondCode::Np),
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
        Mnemonic::Seto => Some(CondCode::O),
        Mnemonic::Setno => Some(CondCode::No),
        Mnemonic::Setp => Some(CondCode::P),
        Mnemonic::Setnp => Some(CondCode::Np),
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

struct PicSwitchMatch {
    base_reg: u8,
    tmp_reg: u8,
    movsxd_va: u64,
    add_va: u64,
    hoisted_base_va: Option<u64>,
    target_vas: Vec<u64>,
    can_lower_switch: bool,
}

fn clear_caller_saved_tbl_bases(tbl_bases: &mut [Option<u64>; 16], via_call: &mut u16) {
    const CALLEE_SAVED_MASK: u16 =
        (1 << 3) | (1 << 5) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15);
    for r in 0..16u16 {
        if (CALLEE_SAVED_MASK & (1u16 << r)) == 0 {
            tbl_bases[r as usize] = None;
            *via_call &= !(1u16 << r);
        } else if tbl_bases[r as usize].is_some() {
            *via_call |= 1u16 << r;
        }
    }
}

fn update_tbl_bases(tbl_bases: &mut [Option<u64>; 16], via_call: &mut u16, inst: &Instruction) {
    if inst.mnemonic() == Mnemonic::Lea
        && inst.op_kind(0) == OpKind::Register
        && reg_width(inst.op_register(0)) == Width::B64
        && inst.is_ip_rel_memory_operand()
    {
        if let Ok(r) = reg_index(inst.op_register(0)) {
            tbl_bases[r as usize] = Some(inst.ip_rel_memory_address());
            *via_call &= !(1u16 << r);
            return;
        }
    }
    match x86_inst_gpr_reads_writes(inst) {
        Some((_, w_mask, _)) => {
            for r in 0..16u16 {
                if (w_mask & (1u16 << r)) != 0 {
                    tbl_bases[r as usize] = None;
                    *via_call &= !(1u16 << r);
                }
            }
        }
        None => {
            *tbl_bases = [None; 16];
            *via_call = 0;
        }
    }
}

fn mem_gpr_read_mask(inst: &Instruction) -> Option<u16> {
    if inst.segment_prefix() != Register::None {
        return None;
    }
    let mut mask = 0u16;
    let base = inst.memory_base();
    if !matches!(base, Register::None | Register::RIP | Register::EIP) {
        let r = reg_index(base).ok()?;
        mask |= 1u16 << r;
    }
    let index = inst.memory_index();
    if index != Register::None {
        let r = reg_index(index).ok()?;
        mask |= 1u16 << r;
    }
    Some(mask)
}

/// Conservative GPR read/write mask + flag-read indicator for common x86_64 instructions.
/// Returns `None` for any complex/implicit-operand instruction so callers treat it safely.
fn x86_inst_gpr_reads_writes(inst: &Instruction) -> Option<(u16, u16, bool)> {
    let m = inst.mnemonic();
    match m {
        Mnemonic::Nop
        | Mnemonic::Endbr64
        | Mnemonic::Endbr32
        | Mnemonic::Fnop
        | Mnemonic::Prefetcht0
        | Mnemonic::Prefetcht1
        | Mnemonic::Prefetcht2
        | Mnemonic::Prefetchnta
        | Mnemonic::Prefetchw => Some((0, 0, false)),
        Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd | Mnemonic::Lea => {
            let mut r_mask = 0u16;
            let mut w_mask = 0u16;
            match inst.op_kind(0) {
                OpKind::Register => {
                    let r0 = inst.op_register(0);
                    if !is_xmm_reg(r0) {
                        let idx = reg_index(r0).ok()?;
                        w_mask |= 1u16 << idx;
                        if matches!(reg_width(r0), Width::B8 | Width::B16) {
                            r_mask |= 1u16 << idx;
                        }
                    }
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                _ => return None,
            }
            match inst.op_kind(1) {
                OpKind::Register => {
                    let r1 = inst.op_register(1);
                    if !is_xmm_reg(r1) {
                        let idx = reg_index(r1).ok()?;
                        r_mask |= 1u16 << idx;
                    }
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => {}
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Xor
        | Mnemonic::Add
        | Mnemonic::Sub
        | Mnemonic::And
        | Mnemonic::Or
        | Mnemonic::Shl
        | Mnemonic::Shr
        | Mnemonic::Sar => {
            let mut r_mask = 0u16;
            let mut w_mask = 0u16;
            match inst.op_kind(0) {
                OpKind::Register => {
                    let idx = reg_index(inst.op_register(0)).ok()?;
                    r_mask |= 1u16 << idx;
                    w_mask |= 1u16 << idx;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                _ => return None,
            }
            match inst.op_kind(1) {
                OpKind::Register => {
                    let idx = reg_index(inst.op_register(1)).ok()?;
                    r_mask |= 1u16 << idx;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => {}
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Imul => {
            if inst.op_kind(0) != OpKind::Register {
                return None;
            }
            let d_idx = reg_index(inst.op_register(0)).ok()?;
            let mut r_mask = 0u16;
            let w_mask = 1u16 << d_idx;
            if inst.op_count() == 2 {
                r_mask |= w_mask;
            }
            match inst.op_kind(1) {
                OpKind::Register => {
                    r_mask |= 1u16 << reg_index(inst.op_register(1)).ok()?;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Inc | Mnemonic::Dec | Mnemonic::Neg | Mnemonic::Not => {
            let mut r_mask = 0u16;
            let mut w_mask = 0u16;
            match inst.op_kind(0) {
                OpKind::Register => {
                    let idx = reg_index(inst.op_register(0)).ok()?;
                    r_mask |= 1u16 << idx;
                    w_mask |= 1u16 << idx;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Cmp | Mnemonic::Test => {
            let mut r_mask = 0u16;
            for op in 0..2 {
                match inst.op_kind(op) {
                    OpKind::Register => {
                        let idx = reg_index(inst.op_register(op)).ok()?;
                        r_mask |= 1u16 << idx;
                    }
                    OpKind::Memory => {
                        r_mask |= mem_gpr_read_mask(inst)?;
                    }
                    OpKind::Immediate8
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate64
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => {}
                    _ => return None,
                }
            }
            Some((r_mask, 0, false))
        }
        Mnemonic::Push => {
            let mut r_mask = 1u16 << REG_RSP;
            let w_mask = 1u16 << REG_RSP;
            match inst.op_kind(0) {
                OpKind::Register => {
                    r_mask |= 1u16 << reg_index(inst.op_register(0)).ok()?;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => {}
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Pop => {
            let mut r_mask = 1u16 << REG_RSP;
            let mut w_mask = 1u16 << REG_RSP;
            match inst.op_kind(0) {
                OpKind::Register => {
                    w_mask |= 1u16 << reg_index(inst.op_register(0)).ok()?;
                }
                OpKind::Memory => {
                    r_mask |= mem_gpr_read_mask(inst)?;
                }
                _ => return None,
            }
            Some((r_mask, w_mask, false))
        }
        Mnemonic::Movss
        | Mnemonic::Movsd
        | Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Xorps
        | Mnemonic::Xorpd
        | Mnemonic::Pxor => {
            let mut r_mask = 0u16;
            for op in 0..inst.op_count() {
                match inst.op_kind(op) {
                    OpKind::Register => {
                        let r = inst.op_register(op);
                        if !is_xmm_reg(r) {
                            return None;
                        }
                    }
                    OpKind::Memory => {
                        r_mask |= mem_gpr_read_mask(inst)?;
                    }
                    _ => return None,
                }
            }
            Some((r_mask, 0, false))
        }
        _ => None,
    }
}

fn validate_jump_target_va(code: &[u8], base_va: u64, end_va: u64, jmp_va: u64, target_va: u64) -> bool {
    if target_va < base_va || target_va >= end_va {
        return false;
    }
    if (target_va as i128 - jmp_va as i128).abs() > 0x10_0000 {
        return false;
    }
    let toff = (target_va - base_va) as usize;
    if toff + 2 <= code.len() && code[toff] == 0x00 && code[toff + 1] == 0x00 {
        return false;
    }
    let mut dec = Decoder::with_ip(64, &code[toff..], target_va, DecoderOptions::NONE);
    !dec.decode().is_invalid()
}

fn try_match_pic_switch_table(
    bb_insts: &[(u64, Instruction)],
    code: &[u8],
    base_va: u64,
    end_va: u64,
    jmp_va: u64,
    idx_reg: u8,
    bound_w: Width,
    count: usize,
    bound_is_local: bool,
    hoisted_tbl_bases: Option<&[Option<u64>; 16]>,
) -> Option<PicSwitchMatch> {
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
    if non_nops.len() < 3 {
        return None;
    }
    let jmp_idx = non_nops.len() - 1;
    let (_, jmp) = non_nops[jmp_idx];
    if jmp.mnemonic() != Mnemonic::Jmp || jmp.op_kind(0) != OpKind::Register {
        return None;
    }
    let tmp_enum = jmp.op_register(0);
    if reg_width(tmp_enum) != Width::B64 {
        return None;
    }
    let tmp_reg = reg_index(tmp_enum).ok()?;

    // 1. Scan backwards from `jmp` to find `add tmp, base` or `lea tmp, [base + tmp]`
    //    (or fallback `add base, off` where `jmp *base`).
    let mut add_idx_opt = None;
    let mut base_enum = Register::None;
    let mut off_enum = tmp_enum;
    let mut add_writes_base = false;
    for i in (0..jmp_idx).rev() {
        let (_, inst) = non_nops[i];
        if inst.mnemonic() == Mnemonic::Add
            && inst.op_kind(0) == OpKind::Register
            && inst.op_kind(1) == OpKind::Register
            && inst.op_register(0) == tmp_enum
            && reg_width(inst.op_register(1)) == Width::B64
            && inst.op_register(1) != tmp_enum
        {
            add_idx_opt = Some(i);
            base_enum = inst.op_register(1);
            off_enum = tmp_enum;
            break;
        }
        if inst.mnemonic() == Mnemonic::Lea
            && inst.op_kind(0) == OpKind::Register
            && inst.op_register(0) == tmp_enum
            && inst.op_kind(1) == OpKind::Memory
            && inst.segment_prefix() == Register::None
            && inst.memory_displacement64() == 0
            && inst.memory_index_scale() == 1
        {
            let mb = inst.memory_base();
            let mi = inst.memory_index();
            if mb == tmp_enum && mi != Register::None && mi != tmp_enum && reg_width(mi) == Width::B64 {
                add_idx_opt = Some(i);
                base_enum = mi;
                off_enum = tmp_enum;
                break;
            } else if mi == tmp_enum && mb != Register::None && mb != tmp_enum && reg_width(mb) == Width::B64 {
                add_idx_opt = Some(i);
                base_enum = mb;
                off_enum = tmp_enum;
                break;
            }
        }
        // Intervening instruction between `add` and `jmp` must not overwrite `tmp_reg`.
        if x86_inst_gpr_reads_writes(&inst)
            .is_none_or(|(_, w, _)| (w & (1u16 << tmp_reg)) != 0)
        {
            return None;
        }
    }
    let add_idx = add_idx_opt?;
    let (add_va, add_inst) = non_nops[add_idx];
    let mut base_reg = reg_index(base_enum).ok()?;

    // 2. Scan backwards from `add` to find `movsxd off_enum, [base_enum + idx*4]`
    //    (or if `add base, off` was matched with swapped operands, detect `movsxd base_enum, [tmp_enum + idx*4]`).
    let mut movsxd_idx_opt = None;
    for i in (0..add_idx).rev() {
        let (_, inst) = non_nops[i];
        if inst.mnemonic() == Mnemonic::Movsxd
            && inst.op_kind(0) == OpKind::Register
            && reg_width(inst.op_register(0)) == Width::B64
            && inst.op_kind(1) == OpKind::Memory
            && inst.segment_prefix() == Register::None
            && inst.memory_index_scale() == 4
            && inst.memory_displacement64() == 0
            && reg_width(inst.memory_index()) == Width::B64
            && reg_index(inst.memory_index()).ok() == Some(idx_reg)
        {
            if inst.op_register(0) == off_enum && inst.memory_base() == base_enum {
                movsxd_idx_opt = Some(i);
                break;
            } else if add_inst.mnemonic() == Mnemonic::Add
                && inst.op_register(0) == base_enum
                && inst.memory_base() == tmp_enum
            {
                // Swapped `movsxd off, [base + idx*4]; add base, off; jmp *base`
                // -> discover targets safely, but do not fold into `SwitchTable` (preserves `off` reg).
                movsxd_idx_opt = Some(i);
                base_enum = tmp_enum;
                base_reg = tmp_reg;
                add_writes_base = true;
                break;
            }
        }
        if x86_inst_gpr_reads_writes(&inst)
            .is_none_or(|(_, w, _)| (w & ((1u16 << tmp_reg) | (1u16 << base_reg))) != 0)
        {
            return None;
        }
    }
    let movsxd_idx = movsxd_idx_opt?;
    let (movsxd_va, _) = non_nops[movsxd_idx];

    // 3. Scan backwards from `movsxd` to find `lea base_enum, table(%rip)`,
    //    or fall back to a loop/entry-hoisted definitely-constant base register.
    let mut lea_idx_opt = None;
    let mut base_clobbered = false;
    for i in (0..movsxd_idx).rev() {
        let (_, inst) = non_nops[i];
        if inst.mnemonic() == Mnemonic::Lea
            && inst.op_kind(0) == OpKind::Register
            && inst.op_register(0) == base_enum
            && inst.is_ip_rel_memory_operand()
        {
            lea_idx_opt = Some(i);
            break;
        }
        if x86_inst_gpr_reads_writes(&inst)
            .is_none_or(|(_, w, _)| (w & (1u16 << base_reg)) != 0)
        {
            base_clobbered = true;
            break;
        }
    }
    let (table_va, hoisted_base_va) = if let Some(lea_idx) = lea_idx_opt {
        (non_nops[lea_idx].1.ip_rel_memory_address(), None)
    } else if !base_clobbered {
        let va = hoisted_tbl_bases.and_then(|arr| arr[base_reg as usize])?;
        (va, Some(va))
    } else {
        return None;
    };

    // 4. Verify `idx_reg` is not clobbered before `movsxd` (after local `and` if `bound_is_local`).
    let mut idx_check_start = 0usize;
    if bound_is_local {
        let mut found_and = None;
        for (i, (_, inst)) in non_nops[..movsxd_idx].iter().enumerate() {
            if inst.mnemonic() == Mnemonic::And
                && inst.op_kind(0) == OpKind::Register
                && reg_index(inst.op_register(0)).ok() == Some(idx_reg)
            {
                found_and = Some(i + 1);
            }
        }
        idx_check_start = found_and?;
    }
    let mut eff_idx_w = bound_w;
    for (_, inst) in &non_nops[idx_check_start..movsxd_idx] {
        // Allow same-register zero-extension widening (e.g. `movzbl %r10b, %r10d` after `cmpb $5, %r10b`).
        if inst.mnemonic() == Mnemonic::Movzx
            && inst.op_kind(0) == OpKind::Register
            && inst.op_kind(1) == OpKind::Register
            && reg_index(inst.op_register(0)).ok() == Some(idx_reg)
            && reg_index(inst.op_register(1)).ok() == Some(idx_reg)
            && reg_width(inst.op_register(1)) == eff_idx_w
            && reg_width(inst.op_register(0)).bytes() > eff_idx_w.bytes()
        {
            eff_idx_w = reg_width(inst.op_register(0));
            continue;
        }
        if x86_inst_gpr_reads_writes(inst)
            .is_none_or(|(_, w, _)| (w & (1u16 << idx_reg)) != 0)
        {
            return None;
        }
    }
    if !matches!(eff_idx_w, Width::B32 | Width::B64) {
        return None;
    }

    // 5. Validate all jump-table entries in `code`.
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
        if !validate_jump_target_va(code, base_va, end_va, jmp_va, target_va) {
            return None;
        }
        target_vas.push(target_va);
    }

    // 6. Determine whether intervening instructions between `movsxd` and `jmp` can be safely
    //    hoisted before `Terminator::SwitchTable`.
    let mut can_lower_switch =
        !add_writes_base && base_reg != tmp_reg && matches!(bound_w, Width::B32 | Width::B64);
    if can_lower_switch {
        for (idx, (_, inst)) in non_nops.iter().enumerate() {
            if idx <= movsxd_idx || idx == add_idx || idx == jmp_idx {
                continue;
            }
            let Some((r_mask, w_mask, reads_flags)) = x86_inst_gpr_reads_writes(inst) else {
                can_lower_switch = false;
                break;
            };
            // Must not touch `tmp_reg`, clobber `idx_reg`/`base_reg`, read flags, or store via `base_reg`.
            let touches_tmp = ((r_mask | w_mask) & (1u16 << tmp_reg)) != 0;
            let clobbers_inputs = (w_mask & ((1u16 << idx_reg) | (1u16 << base_reg))) != 0;
            let stores_via_base = inst.op_kind(0) == OpKind::Memory
                && (reg_index(inst.memory_base()).ok() == Some(base_reg)
                    || reg_index(inst.memory_index()).ok() == Some(base_reg));
            if touches_tmp || clobbers_inputs || reads_flags || stores_via_base {
                can_lower_switch = false;
                break;
            }
        }
    }

    Some(PicSwitchMatch {
        base_reg,
        tmp_reg,
        movsxd_va,
        add_va,
        hoisted_base_va,
        target_vas,
        can_lower_switch,
    })
}

fn try_match_abs_jump_table(
    bb_insts: &[(u64, Instruction)],
    code: &[u8],
    base_va: u64,
    end_va: u64,
    jmp_va: u64,
    idx_reg: u8,
    count: usize,
) -> Option<Vec<u64>> {
    let (_, jmp) = *bb_insts.last()?;
    if jmp.mnemonic() != Mnemonic::Jmp
        || jmp.op_kind(0) != OpKind::Memory
        || jmp.segment_prefix() != Register::None
        || jmp.memory_base() != Register::None
        || jmp.memory_index_scale() != 8
        || reg_index(jmp.memory_index()).ok() != Some(idx_reg)
    {
        return None;
    }
    for (_, inst) in &bb_insts[..bb_insts.len() - 1] {
        if x86_inst_gpr_reads_writes(inst)
            .is_none_or(|(_, w, _)| (w & (1u16 << idx_reg)) != 0)
        {
            return None;
        }
    }
    let table_va = jmp.memory_displacement64();
    if table_va < base_va {
        return None;
    }
    let tbl_off = (table_va - base_va) as usize;
    let tbl_end = tbl_off.checked_add(count.checked_mul(8)?)?;
    if tbl_end > code.len() {
        return None;
    }
    let mut target_vas = Vec::with_capacity(count);
    for i in 0..count {
        let off = tbl_off + i * 8;
        let target_va = u64::from_le_bytes(code[off..off + 8].try_into().ok()?);
        if !validate_jump_target_va(code, base_va, end_va, jmp_va, target_va) {
            return None;
        }
        target_vas.push(target_va);
    }
    Some(target_vas)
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
