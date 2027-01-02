use janus_core::frontend::x86::X86Frontend;
use janus_core::ir::{GuestArch, Terminator};

/// Build a synthetic Clang `j_clone`-style x86_64 PIC switch table with an intervening
/// `movq %rdx, (%rsp)` store between `addq %rax, %rcx` and `jmpq *%rcx`.
///
/// Function signature:
/// - `r15d` = switch index (0..=4)
/// - `rdx`  = value stored to `(%rsp)` before the indirect jump; each case loads `(%rsp)` and
///            adds a case-unique constant `(case_idx + 1) * 10` into `rax` (Wait: preserves `rax`?
///            We return result in `rsi` so callers can also inspect exact architectural `rax`/`rcx`!).
fn build_j_clone_style_pic_switch() -> (Vec<u8>, u64, usize, Vec<usize>) {
    // Layout:
    //   0x00: cmpl $4, %r15d            (41 83 FF 04)
    //   0x04: ja default                (77 rel8)
    //   0x06: leaq tbl(%rip), %rax      (48 8D 05 disp32)  -> next_ip = 0x0d
    //   0x0d: movslq (%rax,%r15,4),%rcx (4A 63 0C B8)
    //   0x11: addq %rax, %rcx           (48 01 C1)
    //   0x14: movq %rdx, (%rsp)         (48 89 14 24)      <- intervening store!
    //   0x18: jmpq *%rcx                (FF E1)
    let mut code = Vec::with_capacity(256);
    code.extend_from_slice(&[
        0x41, 0x83, 0xFF, 0x04, // cmpl $4, %r15d
        0x77, 0x00, // ja default (patch at [5])
        0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, // leaq tbl(%rip), %rax (patch at [9..13])
        0x4A, 0x63, 0x0C, 0xB8, // movslq (%rax,%r15,4), %rcx
        0x48, 0x01, 0xC1, // addq %rax, %rcx
        0x48, 0x89, 0x14, 0x24, // movq %rdx, (%rsp)
        0xFF, 0xE1, // jmpq *%rcx
    ]);
    let mut case_offs = Vec::new();
    for addend in [10u8, 20, 30, 40, 50] {
        case_offs.push(code.len());
        // movq (%rsp), %rsi      (48 8B 34 24)
        // addq $addend, %rsi     (48 83 C6 imm8)
        // ret                    (C3)
        code.extend_from_slice(&[0x48, 0x8B, 0x34, 0x24, 0x48, 0x83, 0xC6, addend, 0xC3]);
    }
    let default_off = code.len();
    // movl $999, %esi; ret
    code.push(0xBE);
    code.extend_from_slice(&999u32.to_le_bytes());
    code.push(0xC3);

    let tbl_off = code.len();
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    code[5] = (default_off - 6) as u8;
    let lea_disp = (tbl_off as i32) - 13;
    code[9..13].copy_from_slice(&lea_disp.to_le_bytes());

    let base_va = code.as_ptr() as u64;
    (code, base_va, tbl_off, case_offs)
}

#[test]
fn test_pic_switch_with_intervening_store_lifts_switch_table() {
    let (code, base_va, _tbl_off, _case_offs) = build_j_clone_style_pic_switch();
    let (ir, _inlined, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        ir.blocks.iter().any(|b| matches!(
            b.term,
            Terminator::SwitchTable {
                idx_reg: 15,
                idx_is_32: true,
                base_reg: 0,
                tmp_reg: 1,
                ref targets,
            } if targets.len() == 5
        )),
        "expected SwitchTable(5 targets) despite intervening store, got:\n{ir}"
    );
    assert!(
        extra.is_empty(),
        "folded SwitchTable should not emit fallback targets"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_pic_switch_with_intervening_store_executes_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDX, REG_RSI, REG_RSP};

    let (code, base_va, tbl_off, case_offs) = build_j_clone_style_pic_switch();
    let tbl_va = base_va + tbl_off as u64;

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile_region failed");

    let mut stack = [0u64; 16];
    let rsp_va = unsafe { stack.as_mut_ptr().add(8) as u64 };
    for idx in 0..=6u64 {
        stack[8] = 0xDEAD_BEEF;
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RSP as usize] = rsp_va;
        st.regs[15] = idx; // r15
        st.regs[REG_RDX as usize] = 1000 + idx;
        reg.execute_once(&mut st);
        if idx < 5 {
            assert_eq!(
                st.regs[REG_RSI as usize],
                1000 + idx + (idx + 1) * 10,
                "intervening movq %rdx,(%rsp) must execute before SwitchTable (idx={idx})"
            );
            assert_eq!(stack[8], 1000 + idx, "stack slot written (idx={idx})");
            assert_eq!(st.regs[REG_RAX as usize], tbl_va, "rax base_va (idx={idx})");
            assert_eq!(
                st.regs[REG_RCX as usize],
                base_va + case_offs[idx as usize] as u64,
                "rcx exact guest target (idx={idx})"
            );
        } else {
            assert_eq!(st.regs[REG_RSI as usize], 999, "default idx={idx}");
            assert_eq!(stack[8], 0xDEAD_BEEF, "default must not execute store");
        }
    }
}

/// Inverted `cmp + mov (non-flag-clobbering) + jbe dispatch` PIC switch table.
fn build_jbe_inverted_pic_switch() -> (Vec<u8>, u64, Vec<usize>) {
    //   0x00: cmpl $3, %edi             (83 FF 03)
    //   0x03: movq %rsi, %r8            (49 89 F0)  <- preserves RFLAGS & rdi!
    //   0x06: jbe dispatch              (76 rel8)   -> next_ip = 0x08
    //   0x08: movl $777, %eax; ret      (B8 09 03 00 00 C3)  <- default fallthrough
    //   dispatch (0x0e):
    //         leaq tbl(%rip), %rcx      (48 8D 0D disp32)    -> next_ip = 0x15
    //         movslq (%rcx,%rdi,4),%rax (48 63 04 B9)
    //         addq %rcx, %rax           (48 01 C8)
    //         jmpq *%rax                (FF E0)
    let mut code = Vec::with_capacity(256);
    code.extend_from_slice(&[
        0x83, 0xFF, 0x03, // cmpl $3, %edi
        0x49, 0x89, 0xF0, // movq %rsi, %r8
        0x76, 0x06, // jbe +6 -> 0x0e
        0xB8, 0x09, 0x03, 0x00, 0x00, 0xC3, // movl $777, %eax; ret
        0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00, // leaq tbl(%rip), %rcx (patch at [17..21])
        0x48, 0x63, 0x04, 0xB9, // movslq (%rcx,%rdi,4), %rax
        0x48, 0x01, 0xC8, // addq %rcx, %rax
        0xFF, 0xE0, // jmpq *%rax
    ]);
    let mut case_offs = Vec::new();
    for addend in [1u8, 2, 3, 4] {
        case_offs.push(code.len());
        // leal addend(%r8), %eax; ret  (41 8D 40 imm8 C3)
        code.extend_from_slice(&[0x41, 0x8D, 0x40, addend, 0xC3]);
    }
    let tbl_off = code.len();
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    let lea_disp = (tbl_off as i32) - 21;
    code[17..21].copy_from_slice(&lea_disp.to_le_bytes());
    let base_va = code.as_ptr() as u64;
    (code, base_va, case_offs)
}

#[test]
fn test_pic_switch_jbe_inverted_and_intervening_mov_lifts() {
    let (code, base_va, _case_offs) = build_jbe_inverted_pic_switch();
    let (ir, _, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        ir.blocks.iter().any(|b| matches!(
            b.term,
            Terminator::SwitchTable {
                idx_reg: 7,
                idx_is_32: true,
                base_reg: 1,
                tmp_reg: 0,
                ref targets,
            } if targets.len() == 4
        )),
        "expected SwitchTable(4) for jbe + intervening mov, got:\n{ir}"
    );
    assert!(extra.is_empty());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_pic_switch_jbe_inverted_executes_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI};

    let (code, base_va, _case_offs) = build_jbe_inverted_pic_switch();
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile_region");
    for idx in 0..=5u64 {
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RDI as usize] = idx;
        st.regs[REG_RSI as usize] = 100;
        reg.execute_once(&mut st);
        if idx < 4 {
            assert_eq!(st.regs[REG_RAX as usize], 100 + idx + 1, "idx={idx}");
        } else {
            assert_eq!(st.regs[REG_RAX as usize], 777, "default idx={idx}");
        }
    }
}

/// Local bitmask-bounded (`andl $3, %edi`) PIC switch table without a predecessor `cmp+ja`.
fn build_and_masked_pic_switch() -> (Vec<u8>, u64) {
    //   0x00: andl $3, %edi             (83 E7 03)
    //   0x03: leaq tbl(%rip), %rax      (48 8D 05 disp32) -> next_ip = 0x0a
    //   0x0a: movslq (%rax,%rdi,4),%rcx (48 63 0C B8)
    //   0x0e: addq %rax, %rcx           (48 01 C1)
    //   0x11: jmpq *%rcx                (FF E1)
    let mut code = Vec::with_capacity(256);
    code.extend_from_slice(&[
        0x83, 0xE7, 0x03, // andl $3, %edi
        0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, // leaq tbl(%rip), %rax (patch at [6..10])
        0x48, 0x63, 0x0C, 0xB8, // movslq (%rax,%rdi,4), %rcx
        0x48, 0x01, 0xC1, // addq %rax, %rcx
        0xFF, 0xE1, // jmpq *%rcx
    ]);
    let mut case_offs = Vec::new();
    for val in [101u32, 202, 303, 404] {
        case_offs.push(code.len());
        code.push(0xB8);
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3);
    }
    let tbl_off = code.len();
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    let lea_disp = (tbl_off as i32) - 10;
    code[6..10].copy_from_slice(&lea_disp.to_le_bytes());
    let base_va = code.as_ptr() as u64;
    (code, base_va)
}

#[test]
fn test_pic_switch_local_and_mask_lifts() {
    let (code, base_va) = build_and_masked_pic_switch();
    let (ir, _, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        ir.blocks.iter().any(|b| matches!(
            b.term,
            Terminator::SwitchTable {
                idx_reg: 7,
                idx_is_32: true,
                ref targets,
                ..
            } if targets.len() == 4
        )),
        "expected SwitchTable(4) for local and-mask, got:\n{ir}"
    );
    assert!(extra.is_empty());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_pic_switch_local_and_mask_executes_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI};

    let (code, base_va) = build_and_masked_pic_switch();
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile_region");
    let expected = [101u64, 202, 303, 404];
    for idx in 0..16u64 {
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RDI as usize] = idx;
        reg.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], expected[(idx & 3) as usize]);
    }
}

/// Intervening instruction that READS `tmp_reg` (`movq %rcx, %rdx` between `add` and `jmp *%rcx`):
/// MUST NOT fold into `SwitchTable`, MUST still discover all 4 target VAs for AOT `jit_compiles=0`.
fn build_unfoldable_pic_switch_reading_tmp() -> (Vec<u8>, u64, Vec<usize>) {
    //   0x00: cmpl $3, %edi             (83 FF 03)
    //   0x03: ja default                (77 rel8)          -> next_ip = 0x05
    //   0x05: leaq tbl(%rip), %rax      (48 8D 05 disp32)  -> next_ip = 0x0c
    //   0x0c: movslq (%rax,%rdi,4),%rcx (48 63 0C B8)
    //   0x10: addq %rax, %rcx           (48 01 C1)
    //   0x13: movq %rcx, %rdx           (48 89 CA)         <- READS tmp_reg (%rcx)!
    //   0x16: jmpq *%rcx                (FF E1)
    let mut code = Vec::with_capacity(256);
    code.extend_from_slice(&[
        0x83, 0xFF, 0x03, // cmpl $3, %edi
        0x77, 0x00, // ja default (patch at [4])
        0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, // leaq tbl(%rip), %rax (patch at [8..12])
        0x48, 0x63, 0x0C, 0xB8, // movslq (%rax,%rdi,4), %rcx
        0x48, 0x01, 0xC1, // addq %rax, %rcx
        0x48, 0x89, 0xCA, // movq %rcx, %rdx
        0xFF, 0xE1, // jmpq *%rcx
    ]);
    let mut case_offs = Vec::new();
    for val in [111u32, 222, 333, 444] {
        case_offs.push(code.len());
        code.push(0xB8);
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3);
    }
    let default_off = code.len();
    code.push(0xB8);
    code.extend_from_slice(&888u32.to_le_bytes());
    code.push(0xC3);

    let tbl_off = code.len();
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    code[4] = (default_off - 5) as u8;
    let lea_disp = (tbl_off as i32) - 12;
    code[8..12].copy_from_slice(&lea_disp.to_le_bytes());
    let base_va = code.as_ptr() as u64;
    (code, base_va, case_offs)
}

#[test]
fn test_pic_switch_reading_tmp_falls_back_and_discovers_targets() {
    let (code, base_va, case_offs) = build_unfoldable_pic_switch_reading_tmp();
    let (ir, _, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        ir.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::IndirectBranch { reg: 1 })),
        "must preserve IndirectBranch when intervening inst reads tmp_reg, got:\n{ir}"
    );
    assert!(
        !ir.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::SwitchTable { .. })),
        "must not fold into SwitchTable when intervening inst reads tmp_reg"
    );
    let mut expected: Vec<u64> = case_offs.iter().map(|&o| base_va + o as u64).collect();
    expected.sort_unstable();
    assert_eq!(extra, expected, "must still discover all 4 target VAs");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_pic_switch_fallback_aot_bundle_zero_jit() {
    use janus_core::cache::AotBundle;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RDX, REG_RSP, SENTINEL_RETURN_VA};

    let (code, base_va, case_offs) = build_unfoldable_pic_switch_reading_tmp();
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut aot_eng = ExecutionEngine::new(cfg);
    let bundle = aot_eng
        .compile_aot_bundle(&code, base_va, base_va, GuestArch::X86_64, &[])
        .expect("compile_aot_bundle");
    // Entry region + all 4 discovered case targets must be in the bundle.
    assert!(
        bundle.regions.len() >= 5,
        "expected >=5 regions in AOT bundle, got {}",
        bundle.regions.len()
    );

    let encoded = bundle.encode();
    let decoded = AotBundle::decode(&encoded).expect("decode bundle");
    let hash = AotBundle::compute_image_hash(&code);

    let mut run_cfg = EngineConfig::default();
    run_cfg.count_ibc_hits = false;
    let mut run_eng = ExecutionEngine::new(run_cfg);
    let preloaded = run_eng
        .preload_aot_bundle(&decoded, base_va, hash)
        .expect("preload_aot_bundle");
    assert_eq!(preloaded, decoded.regions.len());

    let mut stack = [0u64; 16];
    let expected_vals = [111u64, 222, 333, 444];
    for idx in 0..=4u64 {
        stack[8] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_mut_ptr().add(8) as u64 };
        st.regs[REG_RDI as usize] = idx;
        run_eng
            .call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
            .expect("call_guest_fn");
        if idx < 4 {
            assert_eq!(st.regs[REG_RAX as usize], expected_vals[idx as usize]);
            assert_eq!(
                st.regs[REG_RDX as usize],
                base_va + case_offs[idx as usize] as u64,
                "rdx must receive exact guest target from movq %rcx, %rdx"
            );
        } else {
            assert_eq!(st.regs[REG_RAX as usize], 888);
        }
    }
    assert_eq!(
        run_eng.jit_compiles, 0,
        "fallback jump-table targets must all be preloaded with 0 JIT compiles"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_pic_switch_aot_bundle_aslr_relocation_zero_jit() {
    use janus_core::cache::AotBundle;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{
        CpuState, REG_RAX, REG_RCX, REG_RDX, REG_RSI, REG_RSP, SENTINEL_RETURN_VA,
    };

    // Framed `j_clone`-style PIC switch (`sub $8,%rsp; ... mov %rdx,(%rsp); jmp *%rcx;
    // cases: mov (%rsp),%rsi; add $k,%rsi; add $8,%rsp; ret`) so `call_guest_fn` can return cleanly.
    let mut framed1 = Vec::with_capacity(256);
    framed1.extend_from_slice(&[
        0x48, 0x83, 0xEC, 0x08, // subq $8, %rsp
        0x41, 0x83, 0xFF, 0x03, // cmpl $3, %r15d
        0x77, 0x00, // ja default (patch at [9])
        0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, // leaq tbl(%rip), %rax (patch at [13..17])
        0x4A, 0x63, 0x0C, 0xB8, // movslq (%rax,%r15,4), %rcx
        0x48, 0x01, 0xC1, // addq %rax, %rcx
        0x48, 0x89, 0x14, 0x24, // movq %rdx, (%rsp)
        0xFF, 0xE1, // jmpq *%rcx
    ]);
    let mut f_cases = Vec::new();
    for addend in [10u8, 20, 30, 40] {
        f_cases.push(framed1.len());
        framed1.extend_from_slice(&[
            0x48, 0x8B, 0x34, 0x24, // movq (%rsp), %rsi
            0x48, 0x83, 0xC6, addend, // addq $addend, %rsi
            0x48, 0x83, 0xC4, 0x08, // addq $8, %rsp
            0xC3, // ret
        ]);
    }
    let f_def = framed1.len();
    framed1.extend_from_slice(&[
        0xBE, 0xE7, 0x03, 0x00, 0x00, // movl $999, %esi
        0x48, 0x83, 0xC4, 0x08, // addq $8, %rsp
        0xC3, // ret
    ]);
    let f_tbl_off = framed1.len();
    for &co in &f_cases {
        let rel = (co as i32) - (f_tbl_off as i32);
        framed1.extend_from_slice(&rel.to_le_bytes());
    }
    framed1[9] = (f_def - 10) as u8;
    let lea_disp = (f_tbl_off as i32) - 17;
    framed1[13..17].copy_from_slice(&lea_disp.to_le_bytes());

    let fbase1 = framed1.as_ptr() as u64;
    let mut aot_cfg = EngineConfig::default();
    aot_cfg.count_ibc_hits = false;
    let mut aot_eng = ExecutionEngine::new(aot_cfg);
    let fbundle = aot_eng
        .compile_aot_bundle(&framed1, fbase1, fbase1, GuestArch::X86_64, &[])
        .expect("compile_aot_bundle framed");
    let fdec = AotBundle::decode(&fbundle.encode()).expect("decode framed");

    // Copy image to a distinct heap allocation (`fbase2 != fbase1`) to exercise ASLR relocation.
    let framed2 = framed1.clone();
    let fbase2 = framed2.as_ptr() as u64;
    assert_ne!(fbase1, fbase2);
    let fhash = AotBundle::compute_image_hash(&framed2);

    let mut run_cfg = EngineConfig::default();
    run_cfg.count_ibc_hits = false;
    let mut run_eng = ExecutionEngine::new(run_cfg);
    run_eng
        .preload_aot_bundle(&fdec, fbase2, fhash)
        .expect("preload relocated framed bundle");

    let mut stack = [0u64; 16];
    for idx in 0..=4u64 {
        stack[8] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(fbase2, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_mut_ptr().add(8) as u64 };
        st.regs[15] = idx;
        st.regs[REG_RDX as usize] = 500 + idx;
        run_eng
            .call_guest_fn(&framed2, fbase2, GuestArch::X86_64, &mut st)
            .expect("call_guest_fn relocated");
        if idx < 4 {
            assert_eq!(st.regs[REG_RSI as usize], 500 + idx + (idx + 1) * 10);
            assert_eq!(st.regs[REG_RAX as usize], fbase2 + f_tbl_off as u64);
            assert_eq!(
                st.regs[REG_RCX as usize],
                fbase2 + f_cases[idx as usize] as u64
            );
        } else {
            assert_eq!(st.regs[REG_RSI as usize], 999);
        }
    }
    assert_eq!(run_eng.jit_compiles, 0);
}

#[test]
fn test_pic_switch_rejects_out_of_bounds_table_entries() {
    let (mut code, _, tbl_off, _) = build_j_clone_style_pic_switch();
    // Corrupt entry 2 to point far outside the code buffer.
    let bad_rel: i32 = 0x0040_0000;
    code[tbl_off + 8..tbl_off + 12].copy_from_slice(&bad_rel.to_le_bytes());
    let base_va = code.as_ptr() as u64;

    let (ir, _, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        !ir.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::SwitchTable { .. })),
        "corrupted jump table must be rejected"
    );
    assert!(
        extra.is_empty(),
        "corrupted jump table must not emit fallback targets"
    );
}

#[test]
fn test_abs_jump_table_discovers_targets() {
    // Non-PIE style:
    //   0x00: cmpl $3, %edi             (83 FF 03)
    //   0x03: ja default                (77 rel8)
    //   0x05: jmpq *table(,%rdi,8)      (FF 24 FD disp32)  <- 32-bit sign-extended abs table VA!
    // Use a small synthetic base_va (0x40_0000) so table VA fits in disp32.
    let base_va: u64 = 0x0040_0000;
    let mut code = Vec::with_capacity(128);
    code.extend_from_slice(&[
        0x83, 0xFF, 0x03, // cmpl $3, %edi
        0x77, 0x00, // ja default (patch at [4])
        0xFF, 0x24, 0xFD, 0x00, 0x00, 0x00, 0x00, // jmpq *disp32(,%rdi,8) (patch at [8..12])
    ]);
    let mut case_vas = Vec::new();
    for val in [1u32, 2, 3, 4] {
        case_vas.push(base_va + code.len() as u64);
        code.push(0xB8);
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3);
    }
    let default_off = code.len();
    code.push(0xB8);
    code.extend_from_slice(&99u32.to_le_bytes());
    code.push(0xC3);

    let tbl_off = code.len();
    let tbl_va = (base_va + tbl_off as u64) as u32;
    for &cva in &case_vas {
        code.extend_from_slice(&cva.to_le_bytes());
    }
    code[4] = (default_off - 5) as u8;
    code[8..12].copy_from_slice(&tbl_va.to_le_bytes());

    let (ir, _, extra) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    assert!(
        ir.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::IndirectMemBranch { .. })),
        "expected IndirectMemBranch for abs jump table, got:\n{ir}"
    );
    assert_eq!(extra, case_vas, "expected all 4 abs jump-table target VAs");
}

#[test]
fn test_phase70_third_party_mnemonics_lift_cleanly() {
    use janus_core::ir::{CondCode, IrInst, SimdElem, Width};

    // pcmpgtd %xmm2, %xmm5 (66 0F 66 EA)
    // pcmpgtw %xmm2, %xmm5 (66 0F 65 EA)
    // pcmpgtb %xmm2, %xmm5 (66 0F 64 EA)
    // maxsd   %xmm4, %xmm3 (F2 0F 5F DC)
    // minsd   %xmm4, %xmm3 (F2 0F 5D DC)
    // maxss   %xmm4, %xmm3 (F3 0F 5F DC)
    // minss   %xmm4, %xmm3 (F3 0F 5D DC)
    // seto    %al          (0F 90 C0)
    // ucomisd %xmm1, %xmm0 (66 0F 2E C1)
    // jp      +1           (7A 01)
    // nop                  (90)
    // ret                  (C3)
    let code: [u8; 39] = [
        0x66, 0x0F, 0x66, 0xEA, // pcmpgtd %xmm2, %xmm5
        0x66, 0x0F, 0x65, 0xEA, // pcmpgtw %xmm2, %xmm5
        0x66, 0x0F, 0x64, 0xEA, // pcmpgtb %xmm2, %xmm5
        0xF2, 0x0F, 0x5F, 0xDC, // maxsd %xmm4, %xmm3
        0xF2, 0x0F, 0x5D, 0xDC, // minsd %xmm4, %xmm3
        0xF3, 0x0F, 0x5F, 0xDC, // maxss %xmm4, %xmm3
        0xF3, 0x0F, 0x5D, 0xDC, // minss %xmm4, %xmm3
        0x0F, 0x90, 0xC0, // seto %al
        0x66, 0x0F, 0x2E, 0xC1, // ucomisd %xmm1, %xmm0
        0x7A, 0x01, // jp +1
        0x90, // nop
        0xC3, // ret
    ];
    let base_va = 0x1000u64;
    let (ir, _, _) = X86Frontend
        .lift_region_with_targets(&code, base_va, base_va, GuestArch::X86_64, false)
        .expect("lift failed");
    let insts = &ir.blocks[0].insts;
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmCmpGt { dst: 5, elem_size: Width::B32, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmCmpGt { dst: 5, elem_size: Width::B16, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmCmpGt { dst: 5, elem_size: Width::B8, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmFpMinMax { dst: 3, elem: SimdElem::F64, is_max: true, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmFpMinMax { dst: 3, elem: SimdElem::F64, is_max: false, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmFpMinMax { dst: 3, elem: SimdElem::F32, is_max: true, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::XmmFpMinMax { dst: 3, elem: SimdElem::F32, is_max: false, .. }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::SetCc { cc: CondCode::O, dst: 0 }
    )));
    assert!(matches!(
        ir.blocks[0].term,
        Terminator::CondBranch { cc: CondCode::P, .. }
    ));
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase70_pcmpgtd_executes_signed_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::CpuState;

    // pcmpgtd %xmm1, %xmm0; ret
    let code: [u8; 5] = [0x66, 0x0F, 0x66, 0xC1, 0xC3];
    let base_va = code.as_ptr() as u64;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile_region");

    let lhs: [i32; 4] = [10, -5, i32::MAX, i32::MIN];
    let rhs: [i32; 4] = [5, -1, i32::MIN, i32::MAX];
    let mut st = CpuState::new(base_va, false);
    st.xmm[0] = [
        (lhs[0] as u32 as u64) | ((lhs[1] as u32 as u64) << 32),
        (lhs[2] as u32 as u64) | ((lhs[3] as u32 as u64) << 32),
    ];
    st.xmm[1] = [
        (rhs[0] as u32 as u64) | ((rhs[1] as u32 as u64) << 32),
        (rhs[2] as u32 as u64) | ((rhs[3] as u32 as u64) << 32),
    ];
    reg.execute_once(&mut st);

    let got = [
        st.xmm[0][0] as u32,
        (st.xmm[0][0] >> 32) as u32,
        st.xmm[0][1] as u32,
        (st.xmm[0][1] >> 32) as u32,
    ];
    assert_eq!(got, [0xFFFF_FFFF, 0, 0xFFFF_FFFF, 0], "pcmpgtd lanes");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase70_maxsd_minsd_nan_signed_zero_and_eflags_preservation() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI};

    // Test exact x86 MAXSD semantics AND EFLAGS preservation across MAXSD:
    //   cmpq  %rsi, %rdi       (48 39 F7)
    //   maxsd %xmm1, %xmm0     (F2 0F 5F C1) -> MUST NOT clobber EFLAGS!
    //   setg  %al              (0F 9F C0)
    //   movzbl %al, %eax       (0F B6 C0)
    //   ret                    (C3)
    let code_max: [u8; 14] = [
        0x48, 0x39, 0xF7, 0xF2, 0x0F, 0x5F, 0xC1, 0x0F, 0x9F, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3,
    ];
    let base_max = code_max.as_ptr() as u64;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg_max = eng
        .compile_region(&code_max, base_max, base_max, GuestArch::X86_64)
        .expect("compile maxsd");

    let qnan_a = f64::from_bits(0x7FF8_0000_0000_0001);
    let qnan_b = f64::from_bits(0x7FF8_0000_0000_0002);
    let cases_max: [(f64, f64, u64, i64, i64, u64); 7] = [
        (5.0, 2.0, 5.0f64.to_bits(), 10, 3, 1),
        (2.0, 5.0, 5.0f64.to_bits(), 3, 10, 0),
        (0.0, -0.0, (-0.0f64).to_bits(), 7, 2, 1), // +0.0 vs -0.0 -> returns SRC (-0.0)!
        (-0.0, 0.0, 0.0f64.to_bits(), 2, 7, 0),    // -0.0 vs +0.0 -> returns SRC (+0.0)!
        (qnan_a, 42.0, 42.0f64.to_bits(), 9, 1, 1), // DEST=NaN -> returns SRC (42.0)!
        (42.0, qnan_b, qnan_b.to_bits(), 1, 9, 0),  // SRC=NaN -> returns SRC (qnan_b)!
        (qnan_a, qnan_b, qnan_b.to_bits(), 5, 5, 0), // Both NaN -> returns SRC (qnan_b)!
    ];
    for (i, (dest, src, exp_bits, rdi, rsi, exp_gt)) in cases_max.into_iter().enumerate() {
        let mut st = CpuState::new(base_max, false);
        st.xmm[0][0] = dest.to_bits();
        st.xmm[1][0] = src.to_bits();
        st.regs[REG_RDI as usize] = rdi as u64;
        st.regs[REG_RSI as usize] = rsi as u64;
        reg_max.execute_once(&mut st);
        assert_eq!(st.xmm[0][0], exp_bits, "maxsd case {i} bits mismatch");
        assert_eq!(
            st.regs[REG_RAX as usize], exp_gt,
            "maxsd case {i} clobbered EFLAGS"
        );
    }

    // Also test exact x86 MINSD semantics (`IF (DEST < SRC) DEST ELSE SRC`; returns SRC on NaN/±0.0):
    let code_min: [u8; 5] = [0xF2, 0x0F, 0x5D, 0xC1, 0xC3];
    let base_min = code_min.as_ptr() as u64;
    let reg_min = eng
        .compile_region(&code_min, base_min, base_min, GuestArch::X86_64)
        .expect("compile minsd");
    let cases_min: [(f64, f64, u64); 6] = [
        (5.0, 2.0, 2.0f64.to_bits()),
        (2.0, 5.0, 2.0f64.to_bits()),
        (0.0, -0.0, (-0.0f64).to_bits()),
        (-0.0, 0.0, 0.0f64.to_bits()),
        (qnan_a, 42.0, 42.0f64.to_bits()),
        (42.0, qnan_b, qnan_b.to_bits()),
    ];
    for (i, (dest, src, exp_bits)) in cases_min.into_iter().enumerate() {
        let mut st = CpuState::new(base_min, false);
        st.xmm[0][0] = dest.to_bits();
        st.xmm[1][0] = src.to_bits();
        reg_min.execute_once(&mut st);
        assert_eq!(st.xmm[0][0], exp_bits, "minsd case {i} bits mismatch");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase70_ucomisd_jp_and_seto_execute_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI};

    // Pattern from cJSON.c `print_value`:
    //   ucomisd %xmm1, %xmm0     (66 0F 2E C1)
    //   jp      nan_branch       (7A 0C) -> +12 bytes
    //   jne     ne_branch        (75 06) -> +6 bytes
    //   movl    $1, %eax; ret    (B8 01 00 00 00 C3)
    // ne_branch:
    //   movl    $2, %eax; ret    (B8 02 00 00 00 C3)
    // nan_branch:
    //   movl    $3, %eax; ret    (B8 03 00 00 00 C3)
    let code_jp: [u8; 26] = [
        0x66, 0x0F, 0x2E, 0xC1, // ucomisd %xmm1, %xmm0
        0x7A, 0x0E, // jp nan_branch (0x06 + 14 = 0x14)
        0x75, 0x06, // jne ne_branch (0x08 + 6 = 0x0e)
        0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3, // equal -> 1
        0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3, // not equal -> 2
        0xB8, 0x03, 0x00, 0x00, 0x00, 0xC3, // NaN/unordered -> 3
    ];
    let base_jp = code_jp.as_ptr() as u64;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg_jp = eng
        .compile_region(&code_jp, base_jp, base_jp, GuestArch::X86_64)
        .expect("compile ucomisd+jp");

    for (a, b, exp) in [
        (3.0f64, 3.0f64, 1u64),
        (3.0, 4.0, 2),
        (4.0, 3.0, 2),
        (f64::NAN, 3.0, 3),
        (3.0, f64::NAN, 3),
        (f64::NAN, f64::NAN, 3),
    ] {
        let mut st = CpuState::new(base_jp, false);
        st.xmm[0][0] = a.to_bits();
        st.xmm[1][0] = b.to_bits();
        reg_jp.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp, "ucomisd+jp ({a}, {b})");
    }

    // Pattern from cJSON.c `cJSON_IsRaw`:
    //   xorl %ecx, %ecx         (31 C9)
    //   xorl %eax, %eax         (31 C0)
    //   cmpb %dil, %cl          (40 38 F9) -> 0 - (i8)dil; overflows iff dil == -128 (0x80)!
    //   seto %al                (0F 90 C0)
    //   ret                     (C3)
    let code_seto: [u8; 11] = [
        0x31, 0xC9, 0x31, 0xC0, 0x40, 0x38, 0xF9, 0x0F, 0x90, 0xC0, 0xC3,
    ];
    let base_seto = code_seto.as_ptr() as u64;
    let reg_seto = eng
        .compile_region(&code_seto, base_seto, base_seto, GuestArch::X86_64)
        .expect("compile seto");
    for (v, exp) in [(0u8, 0u64), (1, 0), (0x7F, 0), (0x80, 1), (0xFF, 0)] {
        let mut st = CpuState::new(base_seto, false);
        st.regs[REG_RDI as usize] = v as u64;
        reg_seto.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp, "cmpb 0, 0x{v:02x} + seto");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase70_add_cf_inverted_jb_setb_and_divw_divl_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI};

    let mut eng = ExecutionEngine::new(EngineConfig::default());

    // 1. LZ4_decompress_safe pointer-overflow check: `addq %rsi, %rdi; setb %dl; jb overflow`
    //   0x00: xorl %edx, %edx           (31 D2)
    //   0x02: addq %rsi, %rdi           (48 01 F7)
    //   0x05: setb %dl                  (0F 92 C2)
    //   0x08: jb   overflow             (72 06)  -> 0x10
    //   0x0a: movl $10, %eax; ret       (B8 0A 00 00 00 C3)
    //   0x10: movl $20, %eax; ret       (B8 14 00 00 00 C3)
    let code_cf: [u8; 22] = [
        0x31, 0xD2, 0x48, 0x01, 0xF7, 0x0F, 0x92, 0xC2, 0x72, 0x06, 0xB8, 0x0A, 0x00, 0x00, 0x00,
        0xC3, 0xB8, 0x14, 0x00, 0x00, 0x00, 0xC3,
    ];
    let base_cf = code_cf.as_ptr() as u64;
    let reg_cf = eng
        .compile_region(&code_cf, base_cf, base_cf, GuestArch::X86_64)
        .expect("compile add+setb+jb");

    for (a, b, exp_eax, exp_cf) in [
        (0x1000u64, 0x20u64, 10u64, 0u64),
        (u64::MAX - 5, 5, 10, 0),
        (u64::MAX - 5, 6, 20, 1),
        (u64::MAX, 1, 20, 1),
    ] {
        let mut st = CpuState::new(base_cf, false);
        st.regs[REG_RDI as usize] = a;
        st.regs[REG_RSI as usize] = b;
        reg_cf.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_eax, "add+jb ({a:#x}, {b:#x})");
        assert_eq!(st.regs[REG_RDX as usize], exp_cf, "add+setb ({a:#x}, {b:#x})");
    }

    // 2. LZ4_compress_fast_extState 16-bit `divw %cx` with dirty upper bits in %rcx & %rax:
    //   movw $0xff, %cx  (66 B9 FF 00) -> leaves upper 48 bits of RCX dirty!
    //   divw %cx         (66 F7 F1)    -> DX:AX / CX -> AX=quot, DX=rem
    //   ret              (C3)
    let code_divw: [u8; 8] = [0x66, 0xB9, 0xFF, 0x00, 0x66, 0xF7, 0xF1, 0xC3];
    let base_divw = code_divw.as_ptr() as u64;
    let reg_divw = eng
        .compile_region(&code_divw, base_divw, base_divw, GuestArch::X86_64)
        .expect("compile divw");
    let mut st = CpuState::new(base_divw, false);
    st.regs[REG_RAX as usize] = 0xDEAD_BEEF_0000_0200; // AX = 512
    st.regs[REG_RDX as usize] = 0xCAFE_BABE_0000_0000; // DX = 0
    st.regs[REG_RCX as usize] = 0x1234_5678_9ABC_0000; // dirty upper bits!
    reg_divw.execute_once(&mut st);
    // 512 / 255 = 2 rem 2, preserving upper 48 bits of RAX/RDX!
    assert_eq!(st.regs[REG_RAX as usize], 0xDEAD_BEEF_0000_0002);
    assert_eq!(st.regs[REG_RDX as usize], 0xCAFE_BABE_0000_0002);

    // 3. 32-bit `divl %ecx` with non-zero EDX (`EDX:EAX / ECX`):
    let code_divl: [u8; 3] = [0xF7, 0xF1, 0xC3];
    let base_divl = code_divl.as_ptr() as u64;
    let reg_divl = eng
        .compile_region(&code_divl, base_divl, base_divl, GuestArch::X86_64)
        .expect("compile divl");
    let mut st2 = CpuState::new(base_divl, false);
    // (1 << 32 | 100) / 1000 = 4294967 rem 396
    st2.regs[REG_RAX as usize] = 100;
    st2.regs[REG_RDX as usize] = 1;
    st2.regs[REG_RCX as usize] = 1000;
    reg_divl.execute_once(&mut st2);
    assert_eq!(st2.regs[REG_RAX as usize], ((1u64 << 32) + 100) / 1000);
    assert_eq!(st2.regs[REG_RDX as usize], ((1u64 << 32) + 100) % 1000);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase70_arm64_guest_cmn_blo_preserves_native_carry_polarity() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::CompileOpts;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::{AluBinOp, BasicBlock, CondCode, IrInst, IrRegion, Operand, Width};
    use janus_core::jit_mem::JitMemory;
    use janus_core::state::CpuState;

    // ARM64 guest: `cmn w8, #10` (Alu3 Add set_flags=true) + `b.lo taken` (CondCode::B).
    // On ARM64, `CMN W8, #10` sets C=0 when `w8 + 10` does NOT wrap 32 bits, so `B.LO` (C==0)
    // is TAKEN for e.g. `w8 = 5`, and NOT taken for `w8 = 0xFFFF_FFFA` (`-6`, wraps to 4 with C=1).
    let region = IrRegion {
        arch: GuestArch::Arm64,
        entry_va: 0x1000,
        blocks: vec![
            BasicBlock {
                id: 0,
                start_va: 0x1000,
                insts: vec![IrInst::Alu3 {
                    op: AluBinOp::Add,
                    dst: 31, // WZR
                    lhs: 8,  // W8
                    rhs: Operand::Imm(10),
                    width: Width::B32,
                    set_flags: true,
                }],
                term: Terminator::CondBranch {
                    cc: CondCode::B, // ARM64 B.LO (C == 0)
                    target: 2,
                    fallthrough: 1,
                },
            },
            BasicBlock {
                id: 1,
                start_va: 0x1008,
                insts: vec![IrInst::Mov {
                    dst: 0,
                    src: Operand::Imm(200), // wrapped (C == 1, B.LO not taken)
                    width: Width::B64,
                }],
                term: Terminator::Return,
            },
            BasicBlock {
                id: 2,
                start_va: 0x1010,
                insts: vec![IrInst::Mov {
                    dst: 0,
                    src: Operand::Imm(100), // no wrap (C == 0, B.LO taken)
                    width: Width::B64,
                }],
                term: Terminator::Return,
            },
        ],
    };

    let compiled = Arm64Backend
        .compile_with_opts(
            &region,
            CompileOpts {
                caps: TargetCaps::detect_host(),
                count_ibc_hits: false,
                enable_sched: false,
                enable_pic: false,
                reloc_range: None,
            },
        )
        .expect("compile ARM64 guest CMN+B.LO");
    let mem = JitMemory::from_code(&compiled.code).expect("JitMemory");
    let f: extern "C" fn(*mut CpuState) = unsafe { std::mem::transmute(mem.as_ptr()) };

    for (w8, expected_x0) in [
        (0u64, 100u64),
        (5, 100),
        (0xFFFF_FFF5, 100), // 0xFFFF_FFF5 + 10 = 0xFFFF_FFFF (no carry -> B.LO taken)
        (0xFFFF_FFF6, 200), // 0xFFFF_FFF6 + 10 = 0x1_0000_0000 (carry=1 -> B.LO not taken)
        (0xFFFF_FFFF, 200), // -1 + 10 = 9 with carry=1 -> B.LO not taken
    ] {
        let mut st = CpuState::new(0x1000, false);
        st.regs[8] = w8;
        f(&mut st as *mut CpuState);
        assert_eq!(st.regs[0], expected_x0, "ARM64 guest cmn w8={w8:#x}, #10; b.lo");
    }

    // Also verify X86_64Backend emits `JAE` (0F 83, CF==0) — NOT `JB` (0F 82) — for ARM64 `CMN + B.LO`
    // and passes full ARM64 -> x86_64 -> ARM64 round-trip execution!
    use janus_core::backend::x86_64::X86_64Backend;
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{REG_RDI, REG_RSP, SENTINEL_RETURN_VA};
    let x64 = X86_64Backend
        .compile_with_opts(
            &region,
            CompileOpts {
                caps: TargetCaps::detect_host(),
                count_ibc_hits: false,
                enable_sched: false,
                enable_pic: false,
                reloc_range: None,
            },
            X86HostAbi::SysV,
        )
        .expect("X86_64Backend compile ARM64 CMN+B.LO");
    // Must contain `0F 83` (JAE rel32) for `B.LO` after `ADDS`/`CMN`!
    assert!(
        x64.code.windows(2).any(|w| w == [0x0F, 0x83]),
        "X86_64Backend must emit JAE (0F 83) for ARM64 CMN + B.LO"
    );
    let mut rt_eng = ExecutionEngine::new(EngineConfig::default());
    let x64_base = x64.code.as_ptr() as u64;
    let rt_reg = rt_eng
        .compile_region(&x64.code, x64_base, x64_base, GuestArch::X86_64)
        .expect("roundtrip compile");
    let mut host_stack = [0u64; 32];
    for (w8, expected_x0) in [
        (0u64, 100u64),
        (5, 100),
        (0xFFFF_FFF5, 100),
        (0xFFFF_FFF6, 200),
        (0xFFFF_FFFF, 200),
    ] {
        let mut arm_st = CpuState::new(0x1000, false);
        arm_st.set_arm64_reg(8, w8);
        host_stack[16] = SENTINEL_RETURN_VA;
        let mut x_st = CpuState::new(x64_base, false);
        x_st.regs[REG_RSP as usize] = unsafe { host_stack.as_mut_ptr().add(16) as u64 };
        x_st.regs[REG_RDI as usize] = &mut arm_st as *mut CpuState as u64;
        rt_reg.execute_once(&mut x_st);
        assert_eq!(
            arm_st.arm64_reg(0),
            expected_x0,
            "ARM64->x86_64->ARM64 round-trip cmn w8={w8:#x}, #10; b.lo"
        );
    }
}

#[test]
fn test_phase71_prefetch_hints_lift_as_nop() {
    use janus_core::ir::IrInst;

    // prefetcht0 (%rdx)  : 0F 18 0A
    // prefetcht1 (%rdx)  : 0F 18 12
    // prefetcht2 (%rdx)  : 0F 18 1A
    // prefetchnta (%rdx) : 0F 18 02
    // prefetchw (%rdx)   : 0F 0D 0A
    // ret                : C3
    let code: [u8; 16] = [
        0x0F, 0x18, 0x0A, 0x0F, 0x18, 0x12, 0x0F, 0x18, 0x1A, 0x0F, 0x18, 0x02, 0x0F, 0x0D, 0x0A,
        0xC3,
    ];
    let (ir, _, _) = X86Frontend
        .lift_region_with_targets(&code, 0x1000, 0x1000, GuestArch::X86_64, false)
        .expect("lift prefetch hints");
    let nops = ir.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i, IrInst::Nop))
        .count();
    assert_eq!(nops, 5, "all 5 prefetch hints must lift as Nop:\n{ir}");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase71_prefetcht0_preserves_eflags_exec() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RDX, REG_RSI};

    // xorl %eax, %eax; cmpq %rsi, %rdi; prefetcht0 (%rdx); setg %al; ret
    let code: [u8; 12] = [
        0x31, 0xC0, 0x48, 0x39, 0xF7, 0x0F, 0x18, 0x0A, 0x0F, 0x9F, 0xC0, 0xC3,
    ];
    let base_va = code.as_ptr() as u64;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile prefetcht0");
    let dummy = 0u64;
    for (a, b, exp) in [(10i64, 3i64, 1u64), (3, 10, 0), (5, 5, 0)] {
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RDI as usize] = a as u64;
        st.regs[REG_RSI as usize] = b as u64;
        st.regs[REG_RDX as usize] = &dummy as *const u64 as u64;
        reg.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp, "prefetcht0 clobbered flags");
    }
}

#[test]
fn test_phase71_bts_btr_btc_lift_cleanly() {
    use janus_core::ir::{BitModOp, IrInst, Width};

    // btsl $5, %eax     : 0F BA E8 05
    // btrl %ecx, %eax   : 0F B3 C8
    // btcq %rcx, %rax   : 48 0F BB C8
    // btsl %ecx, (%rdx) : 0F AB 0A
    // ret               : C3
    let code: [u8; 15] = [
        0x0F, 0xBA, 0xE8, 0x05, 0x0F, 0xB3, 0xC8, 0x48, 0x0F, 0xBB, 0xC8, 0x0F, 0xAB, 0x0A, 0xC3,
    ];
    let (ir, _, _) = X86Frontend
        .lift_region_with_targets(&code, 0x1000, 0x1000, GuestArch::X86_64, false)
        .expect("lift bts/btr/btc");
    let insts = &ir.blocks[0].insts;
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BitTestMod {
            width: Width::B32,
            op: BitModOp::Set,
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BitTestMod {
            width: Width::B32,
            op: BitModOp::Reset,
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BitTestMod {
            width: Width::B64,
            op: BitModOp::Complement,
            ..
        }
    )));
    assert!(
        insts
            .iter()
            .filter(|i| matches!(i, IrInst::BitTestMod { .. }))
            .count()
            == 4
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase71_bts_btr_btc_execute_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI};

    let mut eng = ExecutionEngine::new(EngineConfig::default());

    // 1. btsl $5, %edi; setc %al; ret (checks CF and zero-extending 32-bit dst)
    let code_btsl_imm: [u8; 10] = [0x31, 0xC0, 0x0F, 0xBA, 0xEF, 0x05, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_btsl_imm = eng
        .compile_region(
            &code_btsl_imm,
            code_btsl_imm.as_ptr() as u64,
            code_btsl_imm.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btsl imm");
    for (v, exp_cf, exp_rdi) in [
        (0xDEAD_BEEF_0000_0001u64, 0u64, 0x21u64),
        (0xDEAD_BEEF_0000_0021u64, 1u64, 0x21u64),
    ] {
        let mut st = CpuState::new(code_btsl_imm.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = v;
        reg_btsl_imm.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_cf, "btsl imm cf");
        assert_eq!(st.regs[REG_RDI as usize], exp_rdi, "btsl imm dst");
    }

    // 2. btsq %rsi, %rdi; setc %al; ret (checks high bit 40+)
    let code_btsq_reg: [u8; 10] = [0x31, 0xC0, 0x48, 0x0F, 0xAB, 0xF7, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_btsq_reg = eng
        .compile_region(
            &code_btsq_reg,
            code_btsq_reg.as_ptr() as u64,
            code_btsq_reg.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btsq reg");
    for (dst, bit, exp_cf, exp_dst) in [
        (0u64, 41u64, 0u64, 1u64 << 41),
        (1u64 << 41, 41, 1, 1u64 << 41),
        (0u64, 41 + 64, 0, 1u64 << 41), // masked mod 64 for register operand
    ] {
        let mut st = CpuState::new(code_btsq_reg.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = dst;
        st.regs[REG_RSI as usize] = bit;
        reg_btsq_reg.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_cf, "btsq reg cf bit={bit}");
        assert_eq!(st.regs[REG_RDI as usize], exp_dst, "btsq reg dst bit={bit}");
    }

    // 3. btrl %esi, %edi; setc %al; ret
    let code_btrl: [u8; 9] = [0x31, 0xC0, 0x0F, 0xB3, 0xF7, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_btrl = eng
        .compile_region(
            &code_btrl,
            code_btrl.as_ptr() as u64,
            code_btrl.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btrl");
    let mut st_r = CpuState::new(code_btrl.as_ptr() as u64, false);
    st_r.regs[REG_RDI as usize] = 0b1010;
    st_r.regs[REG_RSI as usize] = 3;
    reg_btrl.execute_once(&mut st_r);
    assert_eq!(st_r.regs[REG_RAX as usize], 1);
    assert_eq!(st_r.regs[REG_RDI as usize], 0b0010);

    // 4. btcl %esi, %edi; setc %al; ret
    let code_btcl: [u8; 9] = [0x31, 0xC0, 0x0F, 0xBB, 0xF7, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_btcl = eng
        .compile_region(
            &code_btcl,
            code_btcl.as_ptr() as u64,
            code_btcl.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btcl");
    let mut st_c = CpuState::new(code_btcl.as_ptr() as u64, false);
    st_c.regs[REG_RDI as usize] = 0b1010;
    st_c.regs[REG_RSI as usize] = 0;
    reg_btcl.execute_once(&mut st_c);
    assert_eq!(st_c.regs[REG_RAX as usize], 0);
    assert_eq!(st_c.regs[REG_RDI as usize], 0b1011);

    // 5. Self-alias: btsl %ecx, %ecx; setc %al; ret
    let code_self: [u8; 9] = [0x31, 0xC0, 0x0F, 0xAB, 0xC9, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_self = eng
        .compile_region(
            &code_self,
            code_self.as_ptr() as u64,
            code_self.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btsl self");
    let mut st_s = CpuState::new(code_self.as_ptr() as u64, false);
    st_s.regs[REG_RCX as usize] = 3; // bit 3 is 0 in 0b11 -> sets bit 3 -> 0b1011
    reg_self.execute_once(&mut st_s);
    assert_eq!(st_s.regs[REG_RAX as usize], 0);
    assert_eq!(st_s.regs[REG_RCX as usize], 0b1011);

    // 6. 16-bit btsw $2, %di; setc %al; ret (must preserve upper 48 bits of RDI)
    let code_btsw: [u8; 11] = [
        0x31, 0xC0, 0x66, 0x0F, 0xBA, 0xEF, 0x02, 0x0F, 0x92, 0xC0, 0xC3,
    ];
    let reg_btsw = eng
        .compile_region(
            &code_btsw,
            code_btsw.as_ptr() as u64,
            code_btsw.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btsw");
    let mut st_w = CpuState::new(code_btsw.as_ptr() as u64, false);
    st_w.regs[REG_RDI as usize] = 0x1234_5678_9ABC_0001;
    reg_btsw.execute_once(&mut st_w);
    assert_eq!(st_w.regs[REG_RAX as usize], 0);
    assert_eq!(st_w.regs[REG_RDI as usize], 0x1234_5678_9ABC_0005);

    // 7. Memory operand with signed register bit index: btsl %ecx, (%rdx); setc %al; ret
    let code_mem: [u8; 9] = [0x31, 0xC0, 0x0F, 0xAB, 0x0A, 0x0F, 0x92, 0xC0, 0xC3];
    let reg_mem = eng
        .compile_region(
            &code_mem,
            code_mem.as_ptr() as u64,
            code_mem.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile btsl mem reg");
    let mut words = [0u32; 4];
    let base_mem = unsafe { words.as_mut_ptr().add(1) as u64 };
    // bit = -1 -> words[0] bit 31
    let mut st_m = CpuState::new(code_mem.as_ptr() as u64, false);
    st_m.regs[REG_RDX as usize] = base_mem;
    st_m.regs[REG_RCX as usize] = (-1i32) as u32 as u64;
    reg_mem.execute_once(&mut st_m);
    assert_eq!(st_m.regs[REG_RAX as usize], 0);
    assert_eq!(words[0], 0x8000_0000);
    // bit = 35 -> words[2] bit 3
    let mut st_m2 = CpuState::new(code_mem.as_ptr() as u64, false);
    st_m2.regs[REG_RDX as usize] = base_mem;
    st_m2.regs[REG_RCX as usize] = 35;
    reg_mem.execute_once(&mut st_m2);
    assert_eq!(st_m2.regs[REG_RAX as usize], 0);
    assert_eq!(words[2], 1 << 3);
    // re-test bit = 35 -> CF=1, unchanged
    let mut st_m3 = CpuState::new(code_mem.as_ptr() as u64, false);
    st_m3.regs[REG_RDX as usize] = base_mem;
    st_m3.regs[REG_RCX as usize] = 35;
    reg_mem.execute_once(&mut st_m3);
    assert_eq!(st_m3.regs[REG_RAX as usize], 1);
    assert_eq!(words[2], 1 << 3);
}

/// Build a hoisted-base PIC jump table (like Clang's `cJSON_Minify` / `parse_string`):
/// `leaq tbl(%rip), %r12` happens in the entry block (optionally followed by a `call`
/// before the 3-instruction switch block `movslq (%r12,%rdi,4),%rcx; addq %r12,%rcx; jmpq *%rcx`).
fn build_hoisted_base_pic_switch(with_intervening_call: bool) -> (Vec<u8>, u64, Vec<usize>) {
    let mut code = Vec::with_capacity(256);
    // 0x00: leaq tbl(%rip), %r12        (4C 8D 25 disp32)  -> next_ip = 0x07
    code.extend_from_slice(&[0x4C, 0x8D, 0x25, 0x00, 0x00, 0x00, 0x00]);
    let call_patch_off = if with_intervening_call {
        // callq helper (E8 rel32) -> 5 bytes
        let off = code.len() + 1;
        code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
        Some(off)
    } else {
        None
    };
    // cmpl $3, %edi (83 FF 03)
    // ja default    (77 rel8)
    code.extend_from_slice(&[0x83, 0xFF, 0x03, 0x77, 0x00]);
    let ja_disp_off = code.len() - 1;
    let ja_next_ip = code.len();
    // 3-instruction switch block (NO in-block lea!):
    //   movslq (%r12,%rdi,4), %rcx (49 63 0C BC)
    //   addq   %r12, %rcx          (4C 01 E1)
    //   jmpq   *%rcx               (FF E1)
    code.extend_from_slice(&[0x49, 0x63, 0x0C, 0xBC, 0x4C, 0x01, 0xE1, 0xFF, 0xE1]);

    let mut case_offs = Vec::new();
    for val in [11u32, 22, 33, 44] {
        case_offs.push(code.len());
        code.push(0xB8);
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3);
    }
    let default_off = code.len();
    code.push(0xB8);
    code.extend_from_slice(&99u32.to_le_bytes());
    code.push(0xC3);

    if let Some(cpo) = call_patch_off {
        let helper_off = code.len();
        code.push(0xC3); // ret (preserves callee-saved %r12)
        let call_rel = (helper_off as i32) - ((cpo + 4) as i32);
        code[cpo..cpo + 4].copy_from_slice(&call_rel.to_le_bytes());
    }

    let tbl_off = code.len();
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    let lea_disp = (tbl_off as i32) - 7;
    code[3..7].copy_from_slice(&lea_disp.to_le_bytes());
    code[ja_disp_off] = (default_off - ja_next_ip) as u8;
    let base_va = code.as_ptr() as u64;
    (code, base_va, case_offs)
}

#[test]
fn test_phase71_hoisted_base_pic_switch_folds_without_call_and_falls_back_with_call() {
    // Without intervening call: folds into SwitchTable with 0 fallback targets.
    let (code_no_call, base_no_call, _) = build_hoisted_base_pic_switch(false);
    let (ir1, _, extra1) = X86Frontend
        .lift_region_with_targets(&code_no_call, base_no_call, base_no_call, GuestArch::X86_64, false)
        .expect("lift hoisted base without call");
    assert!(
        ir1.blocks.iter().any(|b| matches!(
            b.term,
            Terminator::SwitchTable {
                idx_reg: 7,
                idx_is_32: true,
                base_reg: 12,
                tmp_reg: 1,
                ref targets,
            } if targets.len() == 4
        )),
        "expected hoisted-base SwitchTable(4), got:\n{ir1}"
    );
    assert!(extra1.is_empty(), "folded SwitchTable must have no fallback targets");

    // With intervening call: must NOT fold, must still discover all 4 target VAs!
    let (code_call, base_call, case_offs) = build_hoisted_base_pic_switch(true);
    let (ir2, _, extra2) = X86Frontend
        .lift_region_with_targets(&code_call, base_call, base_call, GuestArch::X86_64, false)
        .expect("lift hoisted base with call");
    assert!(
        !ir2.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::SwitchTable { .. })),
        "hoisted base crossing call must NOT fold into SwitchTable:\n{ir2}"
    );
    assert!(
        ir2.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::IndirectBranch { reg: 1 })),
        "hoisted base crossing call must preserve IndirectBranch:\n{ir2}"
    );
    let mut expected: Vec<u64> = case_offs.iter().map(|&o| base_call + o as u64).collect();
    expected.sort_unstable();
    assert_eq!(extra2, expected, "must discover all 4 hoisted-base targets across call");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase71_hoisted_base_pic_switch_executes_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI};

    let (code, base_va, _) = build_hoisted_base_pic_switch(false);
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .expect("compile hoisted-base switch");
    let expected = [11u64, 22, 33, 44];
    for idx in 0..=5u64 {
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RDI as usize] = idx;
        reg.execute_once(&mut st);
        assert_eq!(
            st.regs[REG_RAX as usize],
            if idx < 4 { expected[idx as usize] } else { 99 },
            "hoisted-base switch idx={idx}"
        );
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase71_shift_live_flags_exact() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDI};

    let mut eng = ExecutionEngine::new(EngineConfig::default());

    // Exact miniz `mz_compress2` / `mz_uncompress2` pattern:
    //   cmpq  %rdi, %rdi         (sets ZF=1 beforehand to catch stale flags!)
    //   shrq  $0x20, %rcx        (48 C1 E9 20) -> updates ZF!
    //   movl  $0xffffd8f0, %eax  (B8 F0 D8 FF FF)
    //   jne   err                (75 02)
    //   xorl  %eax, %eax         (31 C0)
    // err:
    //   ret                      (C3)
    let code_miniz: [u8; 17] = [
        0x48, 0x39, 0xFF, 0x48, 0xC1, 0xE9, 0x20, 0xB8, 0xF0, 0xD8, 0xFF, 0xFF, 0x75, 0x02, 0x31,
        0xC0, 0xC3,
    ];
    let reg_miniz = eng
        .compile_region(
            &code_miniz,
            code_miniz.as_ptr() as u64,
            code_miniz.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile miniz shrq+jne");
    for (rcx, exp_eax) in [
        (0u64, 0u64),
        (0x0000_FFFF_FFFF, 0),
        (0x0001_0000_0000, 0xFFFF_D8F0),
        (0x1234_0000_0000, 0xFFFF_D8F0),
    ] {
        let mut st = CpuState::new(code_miniz.as_ptr() as u64, false);
        st.regs[REG_RCX as usize] = rcx;
        reg_miniz.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_eax, "shrq $32, {rcx:#x}");
    }

    // 32-bit shll $1, %edi; setz %al (stale ZF=0 from `test %eax,%eax` after `mov $1,%eax`)
    let code_shll: [u8; 12] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC0, 0xD1, 0xE7, 0x0F, 0x94, 0xC0,
    ];
    let mut code_shll_ret = code_shll.to_vec();
    code_shll_ret.push(0xC3);
    let reg_shll = eng
        .compile_region(
            &code_shll_ret,
            code_shll_ret.as_ptr() as u64,
            code_shll_ret.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile shll+setz");
    for (rdi, exp_zf) in [(0x8000_0000u64, 1u64), (0x4000_0000, 0), (0, 1)] {
        let mut st = CpuState::new(code_shll_ret.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = rdi;
        reg_shll.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_zf, "shll $1, {rdi:#x} setz");
    }

    // 64-bit sarq $4, %rdi; setz %al (and check sign-extended result)
    let code_sarq: [u8; 13] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC0, 0x48, 0xC1, 0xFF, 0x04, 0x0F, 0x94,
    ];
    let mut code_sarq_ret = code_sarq.to_vec();
    code_sarq_ret.extend_from_slice(&[0xC0, 0xC3]);
    let reg_sarq = eng
        .compile_region(
            &code_sarq_ret,
            code_sarq_ret.as_ptr() as u64,
            code_sarq_ret.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile sarq+setz");
    for (rdi, exp_zf) in [(0x0Fu64, 1u64), (0x10, 0), (-1i64 as u64, 0)] {
        let mut st = CpuState::new(code_sarq_ret.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = rdi;
        reg_sarq.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_zf, "sarq $4, {rdi:#x} setz");
    }

    // 8-bit shlb $1, %dil; setz %al
    let code_shlb: [u8; 15] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC0, 0x40, 0xD0, 0xE7, 0x0F, 0x94, 0xC0, 0xC3, 0x90,
    ];
    let reg_shlb = eng
        .compile_region(
            &code_shlb,
            code_shlb.as_ptr() as u64,
            code_shlb.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile shlb+setz");
    for (rdi, exp_zf) in [(0x80u64, 1u64), (0x40, 0)] {
        let mut st = CpuState::new(code_shlb.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = rdi;
        reg_shlb.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_zf, "shlb $1, {rdi:#x} setz");
    }

    // 16-bit shrw $1, %di; setz %al
    let code_shrw: [u8; 15] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC0, 0x66, 0xD1, 0xEF, 0x0F, 0x94, 0xC0, 0xC3, 0x90,
    ];
    let reg_shrw = eng
        .compile_region(
            &code_shrw,
            code_shrw.as_ptr() as u64,
            code_shrw.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile shrw+setz");
    for (rdi, exp_zf) in [(0x0001u64, 1u64), (0x0002, 0)] {
        let mut st = CpuState::new(code_shrw.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = rdi;
        reg_shrw.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_zf, "shrw $1, {rdi:#x} setz");
    }

    // Variable shift: shrq %cl, %rdi; setz %al
    let code_var: [u8; 14] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC0, 0x48, 0xD3, 0xEF, 0x0F, 0x94, 0xC0, 0xC3,
    ];
    let reg_var = eng
        .compile_region(
            &code_var,
            code_var.as_ptr() as u64,
            code_var.as_ptr() as u64,
            GuestArch::X86_64,
        )
        .expect("compile shrq %cl+setz");
    for (rdi, cl, exp_zf) in [(0xFFu64, 8u64, 1u64), (0x100, 8, 0)] {
        let mut st = CpuState::new(code_var.as_ptr() as u64, false);
        st.regs[REG_RDI as usize] = rdi;
        st.regs[REG_RCX as usize] = cl;
        reg_var.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp_zf, "shrq {cl}, {rdi:#x} setz");
    }
}
