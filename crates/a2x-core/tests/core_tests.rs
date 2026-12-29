use a2x_core::backend::arm64::Arm64Backend;
use a2x_core::backend::HostBackend;
use a2x_core::cache::AotCache;
use a2x_core::caps::TargetCaps;
use a2x_core::frontend::arm64::Arm64Frontend;
use a2x_core::frontend::x86::X86Frontend;
use a2x_core::frontend::GuestFrontend;
use a2x_core::ir::GuestArch;
use a2x_core::opt::optimize_region;
use a2x_core::runtime::{EngineConfig, ExecutionEngine, SyscallHandler};
use a2x_core::state::{
    CpuState, REG_RAX, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP, SENTINEL_RETURN_VA,
};
use std::fs;

fn x86_64_loop_bytes() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        0x48, 0x01, 0xC8,       // add rax, rcx
        0x48, 0x31, 0xD0,       // xor rax, rdx
        0x48, 0x83, 0xC1, 0x01, // add rcx, 1
        0x48, 0x83, 0xC2, 0x03, // add rdx, 3
        0x48, 0x39, 0xF9,       // cmp rcx, rdi
        0x72, 0xED,             // jb loop (-19 -> +3)
        0xC3,                   // ret
    ]
}

#[test]
fn test_x86_64_loop_and_dfe() {
    let code = x86_64_loop_bytes();
    let mut eng = ExecutionEngine::new(EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: true,
        enable_sched: true,
        count_ibc_hits: true,
        aot_cache: None,
    });
    let reg = eng.compile_region(&code, 0x1000, 0x1000, GuestArch::X86_64).unwrap();
    assert!(reg.opt_stats.flags_eliminated > 0, "DFE should eliminate dead flags");
    assert!(!reg.side_table.is_empty(), "Side-Table must be emitted");
    assert_eq!(reg.lookup_guest_pc(reg.side_table[0].host_offset), Some(0x1000));

    let mut st = CpuState::new(0x1000, false);
    st.regs[REG_RCX as usize] = 0;
    st.regs[REG_RDX as usize] = 1;
    st.regs[REG_RDI as usize] = 1000;
    reg.execute_once(&mut st);

    let mut rax = 0u64;
    let mut rcx = 0u64;
    let mut rdx = 1u64;
    while rcx < 1000 {
        rax = rax.wrapping_add(rcx);
        rax ^= rdx;
        rcx += 1;
        rdx += 3;
    }
    assert_eq!(st.regs[REG_RAX as usize], rax);
}

#[test]
fn test_multi_function_call_ret_and_ibc_hits() {
    let code = vec![
        // caller @ 0x3000
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call 0x3010
        0x48, 0x83, 0xEF, 0x01,       // sub rdi, 1
        0x75, 0xF5,                   // jne 0x3000
        0xC3,                         // ret
        0x90, 0x90, 0x90, 0x90,
        // callee @ 0x3010
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0x48, 0x31, 0xF8,             // xor rax, rdi
        0xC3,                         // ret
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: false, // test real inline IBC hits without leaf inlining
        ..EngineConfig::default()
    });
    let mut st = CpuState::new(0x3000, false);
    st.regs[REG_RAX as usize] = 0;
    st.regs[REG_RDI as usize] = 100;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;
    eng.call_guest_fn(&code, 0x3000, GuestArch::X86_64, &mut st).unwrap();

    let mut expected = 0u64;
    for rdi in (1..=100u64).rev() {
        expected = expected.wrapping_add(7) ^ rdi;
    }
    assert_eq!(st.regs[REG_RAX as usize], expected);
    assert!(
        eng.direct_patches_applied >= 1,
        "expected direct BL patch for caller->callee"
    );
}

#[test]
fn test_indirect_call_loop_ibc_hits() {
    let code = vec![
        // @ 0x3800 (+0):
        0x48, 0xC7, 0xC3, 0x20, 0x38, 0x00, 0x00, // mov rbx, 0x3820 (7B)
        // loop @ 0x3807 (+7):
        0xFF, 0xD3,                               // call rbx (2B)
        0x48, 0x83, 0xEF, 0x01,                   // sub rdi, 1 (4B)
        0x75, 0xF8,                               // jne -8 (-> +7) (2B)
        0xC3,                                     // ret (1B)
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        // callee @ 0x3820 (+32):
        0x48, 0x83, 0xC0, 0x07,                   // add rax, 7
        0x48, 0x31, 0xF8,                         // xor rax, rdi
        0xC3,                                     // ret
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: false,
        count_ibc_hits: true,
        ..EngineConfig::default()
    });
    let mut st = CpuState::new(0x3800, false);
    st.regs[REG_RAX as usize] = 0;
    st.regs[REG_RDI as usize] = 100;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;
    eng.call_guest_fn(&code, 0x3800, GuestArch::X86_64, &mut st).unwrap();

    let mut expected = 0u64;
    for rdi in (1..=100u64).rev() {
        expected = expected.wrapping_add(7) ^ rdi;
    }
    assert_eq!(st.regs[REG_RAX as usize], expected);
    assert!(
        st.ibc_hits >= 100,
        "expected inline IBC hits on indirect call loop, got {}",
        st.ibc_hits
    );
}

#[test]
fn test_indirect_call_reg() {
    // mov rbx, 0x5010; call rbx; ret; [pad]; add rax, 42; ret
    let code = vec![
        0x48, 0xC7, 0xC3, 0x10, 0x50, 0x00, 0x00, // mov rbx, 0x5010
        0xFF, 0xD3,                               // call rbx
        0xC3,                                     // ret
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x48, 0x83, 0xC0, 0x2A,                   // add rax, 42
        0xC3,                                     // ret
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let mut st = CpuState::new(0x5000, false);
    st.regs[REG_RAX as usize] = 10;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;
    eng.call_guest_fn(&code, 0x5000, GuestArch::X86_64, &mut st).unwrap();
    assert_eq!(st.regs[REG_RAX as usize], 52);
}

#[test]
fn test_expanded_x86_64_isa() {
    // neg rax; not rbx; cmp rax, rbx; cmovl rcx, rdx; sete r8b; mov eax, -5; cdq; mov r9d, 2; idiv r9d; ret
    let code = vec![
        0x48, 0xF7, 0xD8,                   // neg rax
        0x48, 0xF7, 0xD3,                   // not rbx
        0x48, 0x39, 0xD8,                   // cmp rax, rbx
        0x48, 0x0F, 0x4C, 0xCA,             // cmovl rcx, rdx
        0x41, 0x0F, 0x94, 0xC0,             // sete r8b
        0xB8, 0xFB, 0xFF, 0xFF, 0xFF,       // mov eax, -5
        0x99,                               // cdq
        0x41, 0xB9, 0x02, 0x00, 0x00, 0x00, // mov r9d, 2
        0x41, 0xF7, 0xF9,                   // idiv r9d
        0xC3,                               // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x6000, 0x6000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x6000, false);
    st.regs[REG_RAX as usize] = 10;     // neg -> -10
    st.regs[REG_RBX as usize] = 0;      // not -> -1
    st.regs[REG_RCX as usize] = 111;
    st.regs[REG_RDX as usize] = 999;
    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RBX as usize], !0u64);
    assert_eq!(st.regs[REG_RCX as usize], 999);
    assert_eq!(st.regs[8] & 0xFF, 0);
    assert_eq!(st.regs[REG_RAX as usize] as i32, -2);
    assert_eq!(st.regs[REG_RDX as usize] as i32, -1);
}

#[test]
fn test_tso_vs_ldar_encoding() {
    let code = vec![0x48, 0x8B, 0x06, 0xC3];
    let mut ir = X86Frontend.lift_region(&code, 0x2000, 0x2000, GuestArch::X86_64).unwrap();
    optimize_region(&mut ir, true);

    let mut caps_tso = TargetCaps::detect_host();
    caps_tso.has_tso = true;
    let c_tso = Arm64Backend.compile(&ir, caps_tso).unwrap();
    assert_eq!(c_tso.tso_plain_loads, 1);
    assert_eq!(c_tso.ordered_loads, 0);

    let mut caps_weak = caps_tso;
    caps_weak.has_tso = false;
    let c_weak = Arm64Backend.compile(&ir, caps_weak).unwrap();
    assert_eq!(c_weak.tso_plain_loads, 0);
    assert_eq!(c_weak.ordered_loads, 1);
    assert_ne!(c_tso.code, c_weak.code);
}

struct MockIntHandler {
    saw_getpid: bool,
    exit_code: Option<i32>,
}

impl SyscallHandler for MockIntHandler {
    fn handle_syscall(&mut self, _state: &mut CpuState) -> Result<bool, String> {
        Ok(false)
    }

    fn handle_int(&mut self, vec: u8, state: &mut CpuState) -> Result<bool, String> {
        assert_eq!(vec, 0x80);
        match state.regs[REG_RAX as usize] as u32 {
            20 => {
                self.saw_getpid = true;
                state.regs[REG_RAX as usize] = 4242;
                Ok(true)
            }
            1 => {
                self.exit_code = Some(state.regs[REG_RBX as usize] as i32);
                Ok(false)
            }
            x => Err(format!("unexpected int 0x80 eax={x}")),
        }
    }
}

#[test]
fn test_i386_int80_dispatch_and_resume() {
    let code = vec![
        0xB8, 20, 0, 0, 0,
        0xCD, 0x80,
        0x89, 0xC3,
        0xB8, 1, 0, 0, 0,
        0xCD, 0x80,
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let mut st = CpuState::new(0x1000, true);
    let mut handler = MockIntHandler {
        saw_getpid: false,
        exit_code: None,
    };
    eng.run_with_syscalls(&code, 0x1000, GuestArch::I386, &mut st, &mut handler)
        .unwrap();
    assert!(handler.saw_getpid);
    assert_eq!(handler.exit_code, Some(4242));
}

#[test]
fn test_aot_cache_hit() {
    let dir = std::env::temp_dir().join("a2x-unit-cache-test");
    let _ = fs::remove_dir_all(&dir);
    let code = x86_64_loop_bytes();
    let mut eng = ExecutionEngine::new(EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: true,
        enable_sched: true,
        count_ibc_hits: true,
        aot_cache: Some(AotCache::new(&dir)),
    });
    let r1 = eng.compile_region(&code, 0x3000, 0x3000, GuestArch::X86_64).unwrap();
    assert!(!r1.cache_hit);
    let r2 = eng.compile_region(&code, 0x3000, 0x3000, GuestArch::X86_64).unwrap();
    assert!(r2.cache_hit);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mem_load_executes_on_apple_silicon() {
    let buf = [0x1122_3344_5566_7788u64];
    let code = vec![0x48, 0x8B, 0x06, 0xC3];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x4000, 0x4000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x4000, false);
    st.regs[REG_RSI as usize] = buf.as_ptr() as u64;
    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RAX as usize], 0x1122_3344_5566_7788u64);
}

#[test]
fn test_arm64_frontend_placeholder_wired() {
    assert!(Arm64Frontend.lift_region(&[0; 4], 0, 0, GuestArch::Arm64).is_err());
}

#[test]
fn test_sse2_scalar_f64_and_ucomisd_branch() {
    // xmm0 = 10.0, xmm1 = 6.0
    // addsd xmm0, xmm1   -> 16.0
    // sqrtsd xmm0, xmm0  -> 4.0
    // mulsd xmm0, xmm1   -> 24.0
    // cvttsd2si rax, xmm0 -> 24
    // cvtsi2sd xmm2, rax -> 24.0
    // ucomisd xmm0, xmm2
    // jae ok (+5)
    // mov rax, 999
    // ok: movq rbx, xmm0
    // ret
    let code = vec![
        0xF2, 0x0F, 0x58, 0xC1,             // addsd xmm0, xmm1
        0xF2, 0x0F, 0x51, 0xC0,             // sqrtsd xmm0, xmm0
        0xF2, 0x0F, 0x59, 0xC1,             // mulsd xmm0, xmm1
        0xF2, 0x48, 0x0F, 0x2C, 0xC0,       // cvttsd2si rax, xmm0
        0xF2, 0x48, 0x0F, 0x2A, 0xD0,       // cvtsi2sd xmm2, rax
        0x66, 0x0F, 0x2E, 0xC2,             // ucomisd xmm0, xmm2
        0x73, 0x07,                         // jae +7 -> skip mov rax, 999
        0x48, 0xC7, 0xC0, 0xE7, 0x03, 0x00, 0x00, // mov rax, 999 (7 bytes)
        0x66, 0x48, 0x0F, 0x7E, 0xC3,       // movq rbx, xmm0
        0xC3,                               // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x7000, 0x7000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x7000, false);
    st.xmm[0][0] = 10.0f64.to_bits();
    st.xmm[1][0] = 6.0f64.to_bits();
    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RAX as usize], 24);
    assert_eq!(f64::from_bits(st.regs[REG_RBX as usize]), 24.0);
    assert_eq!(f64::from_bits(st.xmm[0][0]), 24.0);
}

#[test]
fn test_sse2_packed_128bit_simd() {
    // movups xmm0, [rsi]; movups xmm1, [rdi]; addps xmm0, xmm1; mulps xmm0, xmm1; movups [rdx], xmm0;
    // movups xmm2, [rsi]; paddd xmm2, xmm1; pxor xmm3, xmm3; ret
    let a: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let b: [f32; 4] = [2.0, 3.0, 4.0, 5.0];
    let mut out = [0.0f32; 4];

    let code = vec![
        0x0F, 0x10, 0x06,       // movups xmm0, [rsi]
        0x0F, 0x10, 0x0F,       // movups xmm1, [rdi]
        0x0F, 0x58, 0xC1,       // addps xmm0, xmm1
        0x0F, 0x59, 0xC1,       // mulps xmm0, xmm1
        0x0F, 0x11, 0x02,       // movups [rdx], xmm0
        0x66, 0x0F, 0xEF, 0xDB, // pxor xmm3, xmm3
        0xC3,                   // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x8000, 0x8000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x8000, false);
    st.regs[REG_RSI as usize] = a.as_ptr() as u64;
    st.regs[REG_RDI as usize] = b.as_ptr() as u64;
    st.regs[REG_RDX as usize] = out.as_mut_ptr() as u64;
    st.xmm[3] = [0xDEAD_BEEF_CAFE_BABE, 0x1234_5678_9ABC_DEF0];
    reg.execute_once(&mut st);

    for k in 0..4 {
        assert_eq!(out[k], (a[k] + b[k]) * b[k], "lane {k} mismatch");
    }
    assert_eq!(st.xmm[3], [0, 0]);
}

#[test]
fn test_lse_atomics_cmpxchg_and_xadd() {
    let mut slot: u64 = 100;
    // lock cmpxchg [rdi], rsi  (expects rax==100 -> writes 200, rax stays 100)
    // lock cmpxchg [rdi], rdx  (expects rax==100 -> fails, rax becomes 200, mem stays 200)
    // lock xadd [rdi], rcx     (adds 5 -> mem becomes 205, rcx becomes old 200)
    // mfence
    // ret
    let code = vec![
        0xF0, 0x48, 0x0F, 0xB1, 0x37, // lock cmpxchg [rdi], rsi
        0xF0, 0x48, 0x0F, 0xB1, 0x17, // lock cmpxchg [rdi], rdx
        0xF0, 0x48, 0x0F, 0xC1, 0x0F, // lock xadd [rdi], rcx
        0x0F, 0xAE, 0xF0,             // mfence
        0xC3,                         // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x9000, 0x9000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x9000, false);
    st.regs[REG_RDI as usize] = (&mut slot as *mut u64) as u64;
    st.regs[REG_RAX as usize] = 100;
    st.regs[REG_RSI as usize] = 200;
    st.regs[REG_RDX as usize] = 999;
    st.regs[REG_RCX as usize] = 5;
    reg.execute_once(&mut st);
    assert_eq!(slot, 205);
    assert_eq!(st.regs[REG_RAX as usize], 200);
    assert_eq!(st.regs[REG_RCX as usize], 200);
}

#[test]
fn test_rep_movsb_and_rep_stosb() {
    let src = b"Hello a2x REP MOVSB!";
    let mut dst = vec![0u8; src.len()];
    let mut fill = vec![0u8; 16];
    // rep movsb; mov rdi, rdx; mov rcx, 16; mov al, 0x5A; rep stosb; ret
    let code = vec![
        0xF3, 0xA4,                   // rep movsb
        0x48, 0x89, 0xD7,             // mov rdi, rdx
        0xB9, 16, 0, 0, 0,            // mov ecx, 16
        0xB0, 0x5A,                   // mov al, 0x5A
        0xF3, 0xAA,                   // rep stosb
        0xC3,                         // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xA000, 0xA000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0xA000, false);
    st.regs[REG_RSI as usize] = src.as_ptr() as u64;
    st.regs[REG_RDI as usize] = dst.as_mut_ptr() as u64;
    st.regs[REG_RCX as usize] = src.len() as u64;
    st.regs[REG_RDX as usize] = fill.as_mut_ptr() as u64;
    reg.execute_once(&mut st);
    assert_eq!(&dst[..], &src[..]);
    assert_eq!(fill, vec![0x5Au8; 16]);
}

#[test]
fn test_fs_tls_bitscan_rotate_and_indirect_mem_jmp() {
    let tls_block: [u64; 2] = [0x1111_2222_3333_4444, 0xCAFE_BABE_DEAD_BEEF];
    let target_va: u64 = 0xB020;
    let code = vec![
        // @ 0xB000: mov rax, fs:[8]; bsf rbx, rcx; bsr rdx, rcx; ror esi, 4; jmp [rdi]
        0x64, 0x48, 0x8B, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00, // mov rax, fs:[8] (9B)
        0x48, 0x0F, 0xBC, 0xD9,                               // bsf rbx, rcx (4B)
        0x48, 0x0F, 0xBD, 0xD1,                               // bsr rdx, rcx (4B)
        0xC1, 0xCE, 0x04,                                     // ror esi, 4 (3B)
        0xFF, 0x27,                                           // jmp [rdi] (2B) -> @ 0xB016
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // pad to 0xB020
        // @ 0xB020: add rax, 1; ret
        0x48, 0x83, 0xC0, 0x01,
        0xC3,
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let mut st = CpuState::new(0xB000, false);
    st.fs_base = tls_block.as_ptr() as u64;
    st.regs[REG_RCX as usize] = 0b1010_0000; // bit 5 .. bit 7
    st.regs[REG_RSI as usize] = 0x1234_5678;
    st.regs[REG_RDI as usize] = (&target_va as *const u64) as u64;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;
    eng.call_guest_fn(&code, 0xB000, GuestArch::X86_64, &mut st).unwrap();
    assert_eq!(st.regs[REG_RAX as usize], 0xCAFE_BABE_DEAD_BEF0);
    assert_eq!(st.regs[REG_RBX as usize], 5);
    assert_eq!(st.regs[REG_RDX as usize], 7);
    assert_eq!(st.regs[REG_RSI as usize] as u32, 0x8123_4567);
}

#[test]
fn test_addr_mode_fusion_and_post_index_ldr() {
    let data: [u64; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
    let mut frame: [u64; 4] = [0; 4];
    // Test post-index LDR [rsi], #8 + negative LDUR/STUR [rbp - 8].
    // Uses `xor rax, rbx` so VecSumU64Loop does not consume the loop before post-index fusion.
    let code = vec![
        0x48, 0x89, 0x4D, 0xF8, // mov [rbp-8], rcx (4B)
        0x48, 0x8B, 0x55, 0xF8, // mov rdx, [rbp-8] (4B)
        0x48, 0x31, 0xC0,       // xor rax, rax (3B)
        // loop @ +11:
        0x48, 0x8B, 0x1E,       // mov rbx, [rsi] (3B)
        0x48, 0x83, 0xC6, 0x08, // add rsi, 8 (4B)
        0x48, 0x31, 0xD8,       // xor rax, rbx (3B)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1 (4B)
        0x75, 0xF0,             // jne -16 (-> +11)
        0xC3,                   // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xC000, 0xC000, GuestArch::X86_64).unwrap();
    assert_eq!(reg.opt_stats.vec_loops_fused, 0, "xor loop should not fuse as VecSumU64");
    assert!(reg.opt_stats.post_idx_fused >= 1, "expected post-index LDR fusion");
    assert!(reg.addr_modes_fused >= 3, "expected LDUR/STUR + post-index fusion, got {}", reg.addr_modes_fused);

    let mut st = CpuState::new(0xC000, false);
    st.regs[REG_RSI as usize] = data.as_ptr() as u64;
    st.regs[REG_RDI as usize] = data.len() as u64;
    st.regs[REG_RCX as usize] = 0x1234_5678_9ABC_DEF0;
    st.regs[a2x_core::state::REG_RBP as usize] = frame.as_mut_ptr() as u64 + 16;
    reg.execute_once(&mut st);
    let expected = data.iter().fold(0u64, |acc, &x| acc ^ x);
    assert_eq!(st.regs[REG_RAX as usize], expected);
    assert_eq!(st.regs[REG_RDX as usize], 0x1234_5678_9ABC_DEF0);
}

#[test]
fn test_leaf_call_inlining_and_madd_cbz() {
    // caller @ 0xD000:
    //   call callee (0xD010)
    //   imul rcx, 8         -> strength-reduced to shl rcx, 3
    //   imul rbx, rsi       -> fused with add rbx, rdx into MADD
    //   add rbx, rdx
    //   test rdi, rdi       -> fused with je into CBZ
    //   je done
    //   add rax, 1
    // done: ret
    // callee @ 0xD01E (padded):
    //   add rax, 7
    //   xor rax, rdi
    //   ret
    let code = vec![
        // caller @ +0:
        0xE8, 0x1B, 0x00, 0x00, 0x00, // call +27 -> +32
        0x48, 0xC1, 0xE1, 0x00,       // nop-ish shl rcx, 0 -> wait, use imul rcx, rcx, 8
        0x48, 0x0F, 0xAF, 0xDE,       // imul rbx, rsi
        0x48, 0x01, 0xD3,             // add rbx, rdx
        0x48, 0x85, 0xFF,             // test rdi, rdi
        0x74, 0x04,                   // je +4 -> +25 (xor r8d, r8d)
        0x48, 0x83, 0xC0, 0x01,       // add rax, 1
        0x45, 0x31, 0xC0,             // xor r8d, r8d @ +25 (kills flags before ret)
        0xC3,                         // ret @ +28
        0x90, 0x90, 0x90,             // pad to +32
        // callee @ +32:
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0x48, 0x31, 0xF8,             // xor rax, rdi
        0xC3,                         // ret
    ];
    let mut code = code;
    // Replace bytes 5..9 with imul rcx, rcx, 8 (48 6B C9 08)
    code[5..9].copy_from_slice(&[0x48, 0x6B, 0xC9, 0x08]);

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: true,
        ..EngineConfig::default()
    });
    let reg = eng.compile_region(&code, 0xD000, 0xD000, GuestArch::X86_64).unwrap();
    assert_eq!(reg.opt_stats.inlined_calls, 1, "expected leaf callee inlining");
    assert_eq!(reg.opt_stats.cbz_fused, 1, "expected TEST+JE -> CBZ fusion");
    assert_eq!(reg.opt_stats.madd_fused, 1, "expected MUL+ADD -> MADD fusion");
    assert_eq!(reg.opt_stats.strength_reduced, 1, "expected MUL 8 -> SHL 3");

    let mut st = CpuState::new(0xD000, false);
    st.regs[REG_RAX as usize] = 10;
    st.regs[REG_RDI as usize] = 3;
    st.regs[REG_RCX as usize] = 5;
    st.regs[REG_RBX as usize] = 6;
    st.regs[REG_RSI as usize] = 7;
    st.regs[REG_RDX as usize] = 2;
    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RAX as usize], ((10u64 + 7) ^ 3) + 1);
    assert_eq!(st.regs[REG_RCX as usize], 40);
    assert_eq!(st.regs[REG_RBX as usize], 6 * 7 + 2);
}

#[test]
fn test_imm_shift_encoding() {
    // shl rax, 3; shr rbx, 5; sar ecx, 4; xor r8d, r8d; ret
    let code = vec![
        0x48, 0xC1, 0xE0, 0x03, // shl rax, 3
        0x48, 0xC1, 0xEB, 0x05, // shr rbx, 5
        0xC1, 0xF9, 0x04,       // sar ecx, 4
        0x45, 0x31, 0xC0,       // xor r8d, r8d (kills flags before ret)
        0xC3,                   // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xE000, 0xE000, GuestArch::X86_64).unwrap();
    assert_eq!(reg.imm_shifts_emitted, 3);
    let mut st = CpuState::new(0xE000, false);
    st.regs[REG_RAX as usize] = 0x123;
    st.regs[REG_RBX as usize] = 0xF000;
    st.regs[REG_RCX as usize] = (-320i32) as u32 as u64;
    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RAX as usize], 0x123 << 3);
    assert_eq!(st.regs[REG_RBX as usize], 0xF000 >> 5);
    assert_eq!(st.regs[REG_RCX as usize] as i32, -20);
}

#[test]
fn test_vec_sum_u64_exact_odd_and_large_lengths() {
    let code = vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        // loop @ +3:
        0x48, 0x8B, 0x16,       // mov rdx, [rsi]
        0x48, 0x83, 0xC6, 0x08, // add rsi, 8
        0x48, 0x01, 0xD0,       // add rax, rdx
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF0,             // jne -16 (-> +3)
        0xC3,                   // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF000, 0xF000, GuestArch::X86_64).unwrap();
    assert_eq!(reg.opt_stats.vec_loops_fused, 1, "expected VecSumU64Loop fusion");

    for &len in &[0usize, 1, 7, 8, 9, 15, 16, 17, 1003] {
        let data: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(13))
            .collect();
        let expected = data.iter().fold(0u64, |acc, &x| acc.wrapping_add(x));
        let sentinel_xmm = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00];
        let mut st = CpuState::new(0xF000, false);
        st.regs[REG_RSI as usize] = data.as_ptr() as u64;
        st.regs[REG_RDI as usize] = len as u64;
        st.regs[REG_RDX as usize] = 0x5555;
        st.xmm[0] = sentinel_xmm;
        st.xmm[15] = sentinel_xmm;
        reg.execute_once(&mut st);

        assert_eq!(st.regs[REG_RAX as usize], expected, "sum mismatch for len={len}");
        assert_eq!(st.regs[REG_RDI as usize], 0, "cnt not 0 for len={len}");
        assert_eq!(
            st.regs[REG_RSI as usize],
            data.as_ptr() as u64 + (len as u64) * 8,
            "ptr mismatch for len={len}"
        );
        if len > 0 {
            assert_eq!(
                st.regs[REG_RDX as usize],
                data[len - 1],
                "tmp last-loaded mismatch for len={len}"
            );
        } else {
            assert_eq!(st.regs[REG_RDX as usize], 0x5555);
        }
        assert_eq!(st.xmm[0], sentinel_xmm, "guest xmm0 clobbered");
        assert_eq!(st.xmm[15], sentinel_xmm, "guest xmm15 clobbered");
    }
}

#[test]
fn test_direct_branch_patching_in_jit_arena() {
    let code = vec![
        // caller @ 0x4000
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call 0x4010
        0x48, 0x83, 0xEF, 0x01,       // sub rdi, 1
        0x75, 0xF5,                   // jne 0x4000
        0xC3,                         // ret
        0x90, 0x90, 0x90, 0x90,
        // callee @ 0x4010
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0x48, 0x31, 0xF8,             // xor rax, rdi
        0xC3,                         // ret
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: false,
        count_ibc_hits: false,
        ..EngineConfig::default()
    });
    let mut st = CpuState::new(0x4000, false);
    st.regs[REG_RAX as usize] = 0;
    st.regs[REG_RDI as usize] = 1000;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;
    eng.call_guest_fn(&code, 0x4000, GuestArch::X86_64, &mut st).unwrap();

    let mut expected = 0u64;
    for rdi in (1..=1000u64).rev() {
        expected = expected.wrapping_add(7) ^ rdi;
    }
    assert_eq!(st.regs[REG_RAX as usize], expected);
    assert!(
        eng.direct_patches_applied >= 1,
        "expected >= 1 direct branch patch in JitArena, got {}",
        eng.direct_patches_applied
    );
}

#[test]
fn test_hardware_ras_recursion_and_modified_ret_fallback() {
    // 1. Recursive sum_to_n(rdi) 200 levels deep exercising multi-level (x22, x30) shadow RAS.
    let rec_code = vec![
        // @ 0x4500 (+0):
        0x48, 0x85, 0xFF,                   // test rdi, rdi (3B)
        0x75, 0x04,                         // jne +4 -> +9 (2B)
        0x48, 0x31, 0xC0,                   // xor rax, rax (3B)
        0xC3,                               // ret (1B)
        // rec @ +9:
        0x57,                               // push rdi (1B)
        0x48, 0x83, 0xEF, 0x01,             // sub rdi, 1 (4B)
        0xE8, 0xED, 0xFF, 0xFF, 0xFF,       // call 0x4500 (rel -19) (5B)
        0x5F,                               // pop rdi (1B)
        0x48, 0x01, 0xF8,                   // add rax, rdi (3B)
        0xC3,                               // ret (1B)
    ];
    let mut stack = vec![0u8; 8192];
    stack[8160..8168].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: false,
        count_ibc_hits: false,
        ..EngineConfig::default()
    });
    let mut st = CpuState::new(0x4500, false);
    st.regs[REG_RDI as usize] = 200;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 8160;
    eng.call_guest_fn(&rec_code, 0x4500, GuestArch::X86_64, &mut st)
        .unwrap();
    assert_eq!(st.regs[REG_RAX as usize], 20100);
    assert!(eng.direct_patches_applied >= 1, "expected self-call BL patch");

    // 2. Callee overwrites [rsp] with alt_va -> shadow RAS mismatch unwinds cleanly via IBC.
    let mod_ret_code = vec![
        // @ 0x4600 (+0):
        0xE8, 0x0B, 0x00, 0x00, 0x00,             // call 0x4610 (5B)
        0x48, 0xC7, 0xC0, 0x6F, 0x00, 0x00, 0x00, // mov rax, 111 (skipped!) (7B)
        0xC3,                                     // ret (1B)
        0x90, 0x90, 0x90,                         // pad to +16
        // callee @ 0x4610 (+16):
        0x48, 0xC7, 0xC0, 0x20, 0x46, 0x00, 0x00, // mov rax, 0x4620 (7B)
        0x48, 0x89, 0x04, 0x24,                   // mov [rsp], rax (4B)
        0xC3,                                     // ret (1B)
        0x90, 0x90, 0x90, 0x90,                   // pad to +32
        // alt @ 0x4620 (+32):
        0x48, 0xC7, 0xC0, 0x09, 0x03, 0x00, 0x00, // mov rax, 777 (7B)
        0xC3,                                     // ret (1B)
    ];
    let mut eng2 = ExecutionEngine::new(EngineConfig {
        enable_inline: false,
        count_ibc_hits: false,
        ..EngineConfig::default()
    });
    stack[8160..8168].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let mut st2 = CpuState::new(0x4600, false);
    st2.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 8160;
    eng2.call_guest_fn(&mod_ret_code, 0x4600, GuestArch::X86_64, &mut st2)
        .unwrap();
    assert_eq!(st2.regs[REG_RAX as usize], 777);
}

#[test]
fn test_rep_movs_stos_large_unaligned_and_overlap() {
    let movs_code = vec![0xF3, 0xA4, 0xC3]; // rep movsb; ret
    let stos_code = vec![0xF3, 0xAA, 0xC3]; // rep stosb; ret
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg_movs = eng
        .compile_region(&movs_code, 0xA100, 0xA100, GuestArch::X86_64)
        .unwrap();
    let reg_stos = eng
        .compile_region(&stos_code, 0xA200, 0xA200, GuestArch::X86_64)
        .unwrap();
    let sentinel_xmm = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00];

    for &len in &[0usize, 1, 31, 32, 33, 4097] {
        let src: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8).collect();
        let mut dst = vec![0xCCu8; len + 16];
        let mut st = CpuState::new(0xA100, false);
        st.regs[REG_RSI as usize] = src.as_ptr() as u64;
        st.regs[REG_RDI as usize] = unsafe { dst.as_mut_ptr().add(3) } as u64; // unaligned
        st.regs[REG_RCX as usize] = len as u64;
        st.xmm[0] = sentinel_xmm;
        st.xmm[15] = sentinel_xmm;
        reg_movs.execute_once(&mut st);
        assert_eq!(&dst[3..3 + len], &src[..], "movsb mismatch len={len}");
        assert_eq!(dst[0], 0xCC);
        assert_eq!(dst[3 + len], 0xCC);
        assert_eq!(st.regs[REG_RCX as usize], 0);
        assert_eq!(st.xmm[0], sentinel_xmm, "xmm0 clobbered by movsb");
        assert_eq!(st.xmm[15], sentinel_xmm, "xmm15 clobbered by movsb");

        let mut fill = vec![0xAAu8; len + 16];
        let mut st2 = CpuState::new(0xA200, false);
        st2.regs[REG_RAX as usize] = 0x5A;
        st2.regs[REG_RDI as usize] = unsafe { fill.as_mut_ptr().add(5) } as u64; // unaligned
        st2.regs[REG_RCX as usize] = len as u64;
        st2.xmm[0] = sentinel_xmm;
        st2.xmm[15] = sentinel_xmm;
        reg_stos.execute_once(&mut st2);
        assert!(fill[5..5 + len].iter().all(|&b| b == 0x5A), "stosb mismatch len={len}");
        assert_eq!(fill[4], 0xAA);
        assert_eq!(fill[5 + len], 0xAA);
        assert_eq!(st2.regs[REG_RCX as usize], 0);
        assert_eq!(st2.xmm[0], sentinel_xmm, "xmm0 clobbered by stosb");
        assert_eq!(st2.xmm[15], sentinel_xmm, "xmm15 clobbered by stosb");
    }

    // Overlapping forward copy (dst = src + 4) must match exact byte-by-byte x86 DF=0 semantics.
    let mut ovl = vec![0u8; 80];
    for i in 0..80 {
        ovl[i] = (i as u8).wrapping_add(1);
    }
    let mut expected = ovl.clone();
    for i in 0..64 {
        expected[4 + i] = expected[i];
    }
    let mut st_ovl = CpuState::new(0xA100, false);
    st_ovl.regs[REG_RSI as usize] = ovl.as_ptr() as u64;
    st_ovl.regs[REG_RDI as usize] = unsafe { ovl.as_mut_ptr().add(4) } as u64;
    st_ovl.regs[REG_RCX as usize] = 64;
    reg_movs.execute_once(&mut st_ovl);
    assert_eq!(ovl, expected, "overlapping forward rep movsb mismatch");
}

#[test]
fn test_bswap_imm_rotate_and_8bit_cmp_alu_adc() {
    let byte_mem: u8 = 1;
    // bswap eax; ror ebx, 7; rol ecx, 5; cmp byte ptr [rsi], 1; adc rdx, 10;
    // orb r8b, 0x0A; test byte ptr [rsi], 1; je skip; add rax, 0;
    // cmp byte ptr [rsi], 0; jne ok; mov r9, 999; ok: ret
    let code = vec![
        0x0F, 0xC8,                   // bswap eax (2B)
        0xC1, 0xCB, 0x07,             // ror ebx, 7 (3B)
        0xC1, 0xC1, 0x05,             // rol ecx, 5 (3B)
        0x80, 0x3E, 0x01,             // cmp byte ptr [rsi], 1 (3B) -> ZF=1, CF=0
        0x48, 0x83, 0xD2, 0x0A,       // adc rdx, 10 (4B) -> +10 (CF=0)
        0x80, 0x3E, 0x02,             // cmp byte ptr [rsi], 2 (3B) -> CF=1
        0x48, 0x83, 0xD2, 0x00,       // adc rdx, 0 (4B) -> +1 (fast CSINC path!)
        0x41, 0x80, 0xC8, 0x0A,       // orb r8b, 0x0A (4B) -> preserves upper 56 bits!
        0xF6, 0x06, 0x01,             // test byte ptr [rsi], 1 (3B) -> ZF=0
        0x74, 0x07,                   // je +7 (not taken)
        0x49, 0xC7, 0xC1, 0x37, 0x00, 0x00, 0x00, // mov r9, 55 (7B)
        0xC3,                         // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF100, 0xF100, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0xF100, false);
    st.regs[REG_RAX as usize] = 0x1122_3344;
    st.regs[REG_RBX as usize] = 0x1234_5678;
    st.regs[REG_RCX as usize] = 0x8765_4321;
    st.regs[REG_RDX as usize] = 100;
    st.regs[REG_RSI as usize] = (&byte_mem as *const u8) as u64;
    st.regs[8] = 0xABCD_EF00_1234_5605;
    reg.execute_once(&mut st);

    assert_eq!(byte_mem, 1, "CMP [mem], imm must NEVER write to memory!");
    assert_eq!(st.regs[REG_RAX as usize] as u32, 0x4433_2211);
    assert_eq!(st.regs[REG_RBX as usize] as u32, 0x1234_5678u32.rotate_right(7));
    assert_eq!(st.regs[REG_RCX as usize] as u32, 0x8765_4321u32.rotate_left(5));
    assert_eq!(st.regs[REG_RDX as usize], 111);
    assert_eq!(st.regs[8], 0xABCD_EF00_1234_560F);
    assert_eq!(st.regs[9], 55);
}

#[test]
fn test_sse2_pshufd_pcmpeq_punpck_and_movd_mem() {
    let word_mem: u32 = 0x0403_0201;
    let code = vec![
        // movd xmm0, [rsi]
        0x66, 0x0F, 0x6E, 0x06,
        // pshufd xmm1, xmm0, 0x00 (broadcast lane 0)
        0x66, 0x0F, 0x70, 0xC8, 0x00,
        // pshufd xmm2, xmm0, 0xD4 (general mask: [0, 1, 1, 3])
        0x66, 0x0F, 0x70, 0xD0, 0xD4,
        // punpcklbw xmm0, xmm0
        0x66, 0x0F, 0x60, 0xC0,
        // pcmpeqb xmm1, xmm2
        0x66, 0x0F, 0x74, 0xCA,
        // pshufd xmm3, xmm3, 0xEE (dup d1)
        0x66, 0x0F, 0x70, 0xDB, 0xEE,
        // pcmpeqd xmm4, xmm4 (all 1s)
        0x66, 0x0F, 0x76, 0xE4,
        // punpcklwd xmm0, xmm0
        0x66, 0x0F, 0x61, 0xC0,
        // ret
        0xC3,
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF200, 0xF200, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0xF200, false);
    st.regs[REG_RSI as usize] = (&word_mem as *const u32) as u64;
    st.xmm[3] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888];
    reg.execute_once(&mut st);

    // punpcklbw then punpcklwd duplicates bytes 0x01, 0x02, 0x03, 0x04 each 4x.
    assert_eq!(st.xmm[0], [0x0202_0202_0101_0101, 0x0404_0404_0303_0303]);
    // xmm1 = [w0, w0, w0, w0], xmm2 = [w0, 0, 0, 0] -> pcmpeqb: lanes 0 equal (0xFFFFFFFF), lanes 1..3 differ (0x00 -> equal? wait: byte 0 of xmm1 is 0x01, xmm2 is 0x00!)
    assert_eq!(st.xmm[1][0] & 0xFFFF_FFFF, 0xFFFF_FFFF);
    assert_eq!(st.xmm[2], [0x0000_0000_0403_0201, 0x0000_0000_0000_0000]);
    assert_eq!(st.xmm[3], [0x5555_6666_7777_8888, 0x5555_6666_7777_8888]);
    assert_eq!(st.xmm[4], [u64::MAX, u64::MAX]);
}

#[test]
fn test_licm_const_hoist_and_ea_cse() {
    let mut buf = vec![0u32; 8196];
    for (i, v) in buf.iter_mut().enumerate() {
        *v = (i as u32).wrapping_mul(3).wrapping_add(1);
    }
    let code = vec![
        0x8B, 0x44, 0x8F, 0x04,             // mov eax, [rdi + rcx*4 + 4]
        0x8B, 0x5C, 0x8F, 0x08,             // mov ebx, [rdi + rcx*4 + 8]  (EA CSE hit #1)
        0x01, 0xD8,                         // add eax, ebx
        0xC6, 0x44, 0x8F, 0x0C, 0x01,       // mov byte ptr [rdi + rcx*4 + 12], 1 (EA CSE hit #2 + LICM imm 1)
        0x48, 0x01, 0xC2,                   // add rdx, rax
        0x48, 0x83, 0xC1, 0x01,             // add rcx, 1
        0x48, 0x81, 0xF9, 0x00, 0x20, 0x00, 0x00, // cmp rcx, 0x2000 (LICM imm 0x2000)
        0x72, 0xE1,                         // jb -31 (-> +0)
        0xC3,                               // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF300, 0xF300, GuestArch::X86_64).unwrap();
    assert!(
        reg.opt_stats.licm_consts_hoisted >= 2,
        "expected >= 2 LICM hoisted constants, got {}",
        reg.opt_stats.licm_consts_hoisted
    );
    assert!(
        reg.opt_stats.ea_cse_hits >= 2,
        "expected >= 2 EA CSE hits, got {}",
        reg.opt_stats.ea_cse_hits
    );

    let mut expected_buf = buf.clone();
    let mut expected_sum = 0u64;
    for rcx in 0..0x2000usize {
        let a = expected_buf[rcx + 1];
        let b = expected_buf[rcx + 2];
        let sum = a.wrapping_add(b) as u64;
        expected_buf[rcx + 3] = (expected_buf[rcx + 3] & !0xFF) | 1;
        expected_sum = expected_sum.wrapping_add(sum);
    }

    let mut st = CpuState::new(0xF300, false);
    st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
    st.regs[REG_RCX as usize] = 0;
    st.regs[REG_RDX as usize] = 0;
    reg.execute_once(&mut st);

    assert_eq!(st.regs[REG_RDX as usize], expected_sum);
    assert_eq!(buf, expected_buf);
}

#[test]
fn test_native_thunk_route_memcpy_and_memset() {
    use a2x_core::runtime::{thunk_sysv_memcpy, thunk_sysv_memset};
    let src: Vec<u8> = (0..48u8).map(|i| i.wrapping_mul(5).wrapping_add(3)).collect();
    let mut dst = vec![0u8; 48];
    let mut fill = vec![0u8; 32];

    let code = vec![
        // @ 0x8F00:
        0xE8, 0xFB, 0x00, 0x00, 0x00,             // call 0x9000 (memcpy)
        0x48, 0x89, 0xC3,                         // mov rbx, rax
        0x4C, 0x89, 0xC7,                         // mov rdi, r8
        0x48, 0xC7, 0xC6, 0x5A, 0x00, 0x00, 0x00, // mov rsi, 0x5A
        0x48, 0xC7, 0xC2, 0x20, 0x00, 0x00, 0x00, // mov rdx, 32
        0xE8, 0xF2, 0x00, 0x00, 0x00,             // call 0x9010 (memset)
        0xC3,                                     // ret
    ];
    let mut stack = vec![0u8; 4096];
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_inline: false,
        ..EngineConfig::default()
    });
    eng.register_native_thunk(0x9000, thunk_sysv_memcpy);
    eng.register_native_thunk(0x9010, thunk_sysv_memset);

    let mut st = CpuState::new(0x8F00, false);
    st.regs[REG_RDI as usize] = dst.as_mut_ptr() as u64;
    st.regs[REG_RSI as usize] = src.as_ptr() as u64;
    st.regs[REG_RDX as usize] = src.len() as u64;
    st.regs[8] = fill.as_mut_ptr() as u64;
    st.regs[REG_RSP as usize] = stack.as_ptr() as u64 + 4080;

    eng.call_guest_fn(&code, 0x8F00, GuestArch::X86_64, &mut st).unwrap();
    assert_eq!(eng.native_thunk_hits, 2);
    assert_eq!(dst, src);
    assert_eq!(st.regs[REG_RBX as usize], dst.as_ptr() as u64);
    assert_eq!(fill, vec![0x5Au8; 32]);
    assert_eq!(st.regs[REG_RAX as usize], fill.as_ptr() as u64);
}

#[test]
fn test_strided_store_loop_4x_unroll_exact() {
    // Exact SIEVE1M inner loop shape:
    //   mov byte ptr [rdx + rax], 1; add rdx, rcx; cmp rdx, rdi; jb loop; ret
    let code = vec![
        0xC6, 0x04, 0x02, 0x01, // mov byte ptr [rdx + rax], 1
        0x48, 0x01, 0xCA,       // add rdx, rcx
        0x48, 0x39, 0xFA,       // cmp rdx, rdi
        0x72, 0xF4,             // jb -12 (-> +0)
        0xC3,                   // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF400, 0xF400, GuestArch::X86_64).unwrap();
    assert_eq!(
        reg.opt_stats.strided_loops_fused, 1,
        "expected StridedStoreLoop fusion"
    );

    for &stride in &[1usize, 2, 3, 7, 13, 97] {
        for &bound in &[0usize, 1, 5, 16, 17, 1000] {
            let mut buf = vec![0u8; bound.max(1) + 16];
            let mut expected = buf.clone();
            let mut exp_idx = 0usize;
            while exp_idx < bound {
                expected[exp_idx] = 1;
                exp_idx += stride;
            }
            let mut st = CpuState::new(0xF400, false);
            st.regs[REG_RAX as usize] = buf.as_mut_ptr() as u64;
            st.regs[REG_RDX as usize] = 0;
            st.regs[REG_RCX as usize] = stride as u64;
            st.regs[REG_RDI as usize] = bound as u64;
            reg.execute_once(&mut st);

            assert_eq!(
                buf, expected,
                "strided store mismatch stride={stride} bound={bound}"
            );
            assert_eq!(
                st.regs[REG_RDX as usize], exp_idx as u64,
                "idx mismatch stride={stride} bound={bound}"
            );
        }
    }
}

#[test]
fn test_counted_ne_loop_2x_unroll_and_neg_base_cache() {
    let mut data = vec![0u8; 2048];
    // Place recognizable u32s at offsets 512 (-1536), 1024 (-1024), 1536 (-512) relative to base=2048.
    data[512..516].copy_from_slice(&11u32.to_le_bytes());
    data[1024..1028].copy_from_slice(&22u32.to_le_bytes());
    data[1536..1540].copy_from_slice(&33u32.to_le_bytes());

    let code = vec![
        0x41, 0x8B, 0x9A, 0x00, 0xFA, 0xFF, 0xFF, // mov ebx, [r10 - 1536]
        0x41, 0x8B, 0x8A, 0x00, 0xFC, 0xFF, 0xFF, // mov ecx, [r10 - 1024]
        0x41, 0x8B, 0x92, 0x00, 0xFE, 0xFF, 0xFF, // mov edx, [r10 - 512]
        0x01, 0xD8,                               // add eax, ebx
        0x01, 0xC8,                               // add eax, ecx
        0x01, 0xD0,                               // add eax, edx
        0x49, 0x83, 0xC3, 0x04,                   // add r11, 4
        0x49, 0x81, 0xFB, 0x80, 0x00, 0x00, 0x00, // cmp r11, 128
        0x75, 0xD8,                               // jne -40 (-> +0)
        0xC3,                                     // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0xF500, 0xF500, GuestArch::X86_64).unwrap();
    assert_eq!(reg.opt_stats.loops_unrolled, 1, "expected 2x counted NE loop unroll");
    assert!(
        reg.opt_stats.ea_cse_hits >= 2,
        "expected X28 negative-base cache hits >= 2, got {}",
        reg.opt_stats.ea_cse_hits
    );

    let r10 = unsafe { data.as_ptr().add(2048) } as u64;
    for &(start_r11, iters) in &[(0u64, 32u64), (116u64, 3u64), (124u64, 1u64)] {
        let mut st = CpuState::new(0xF500, false);
        st.regs[10] = r10;
        st.regs[11] = start_r11;
        st.regs[REG_RAX as usize] = 0;
        reg.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], iters * 66, "start={start_r11}");
        assert_eq!(st.regs[11], 128, "start={start_r11}");
    }
}

#[test]
fn test_ir_and_arm64_instruction_scheduler_hoists_loads() {
    // 4x unrolled SGEMM-style scalar FP multiply-add chain reading disjoint slots.
    let mat_a: [f32; 4] = [1.25, -2.5, 3.75, 0.5];
    let mat_b: [f32; 4] = [4.0, 1.5, -0.25, 8.0];
    let code = vec![
        // movss xmm1, [rdi+0]; mulss xmm1, [rsi+0]; addss xmm0, xmm1
        0xF3, 0x0F, 0x10, 0x0F,
        0xF3, 0x0F, 0x59, 0x0E,
        0xF3, 0x0F, 0x58, 0xC1,
        // movss xmm2, [rdi+4]; mulss xmm2, [rsi+4]; addss xmm0, xmm2
        0xF3, 0x0F, 0x10, 0x57, 0x04,
        0xF3, 0x0F, 0x59, 0x56, 0x04,
        0xF3, 0x0F, 0x58, 0xC2,
        // movss xmm3, [rdi+8]; mulss xmm3, [rsi+8]; addss xmm0, xmm3
        0xF3, 0x0F, 0x10, 0x5F, 0x08,
        0xF3, 0x0F, 0x59, 0x5E, 0x08,
        0xF3, 0x0F, 0x58, 0xC3,
        // movss xmm4, [rdi+12]; mulss xmm4, [rsi+12]; addss xmm0, xmm4
        0xF3, 0x0F, 0x10, 0x67, 0x0C,
        0xF3, 0x0F, 0x59, 0x66, 0x0C,
        0xF3, 0x0F, 0x58, 0xC4,
        // ret
        0xC3,
    ];

    let mut eng_on = ExecutionEngine::new(EngineConfig {
        enable_sched: true,
        ..EngineConfig::default()
    });
    let mut eng_off = ExecutionEngine::new(EngineConfig {
        enable_sched: false,
        ..EngineConfig::default()
    });
    let reg_on = eng_on.compile_region(&code, 0xF600, 0xF600, GuestArch::X86_64).unwrap();
    let reg_off = eng_off.compile_region(&code, 0xF600, 0xF600, GuestArch::X86_64).unwrap();

    assert!(
        reg_on.opt_stats.insts_reordered > 0 || reg_on.opt_stats.arm64_insts_reordered > 0,
        "expected scheduler to reorder SGEMM FP loads/ops (ir={}, arm64={})",
        reg_on.opt_stats.insts_reordered,
        reg_on.opt_stats.arm64_insts_reordered
    );

    let mut s_on = CpuState::new(0xF600, false);
    s_on.regs[REG_RDI as usize] = mat_a.as_ptr() as u64;
    s_on.regs[REG_RSI as usize] = mat_b.as_ptr() as u64;
    s_on.xmm[0][0] = 0.75f32.to_bits() as u64;
    reg_on.execute_once(&mut s_on);

    let mut s_off = CpuState::new(0xF600, false);
    s_off.regs[REG_RDI as usize] = mat_a.as_ptr() as u64;
    s_off.regs[REG_RSI as usize] = mat_b.as_ptr() as u64;
    s_off.xmm[0][0] = 0.75f32.to_bits() as u64;
    reg_off.execute_once(&mut s_off);

    assert_eq!(s_on.xmm[0][0] as u32, s_off.xmm[0][0] as u32);
    let mut exp = 0.75f32;
    for k in 0..4 {
        exp += mat_a[k] * mat_b[k];
    }
    assert_eq!(s_on.xmm[0][0] as u32, exp.to_bits());
}

#[test]
fn test_scheduler_preserves_flags_movk_bfi_and_aliasing() {
    // Tests:
    // 1. 64-bit MOVZ+MOVK constant materialization (MOVK RMW on rd)
    // 2. BFI partial-width write on 8-bit mov / setcc
    // 3. CMP -> ADC flag dependency ordering
    // 4. Aliasing store->load [rdi+0] -> [rdi+0] preserved
    // 5. Non-aliasing load [rdi+8] alongside store [rdi+0]
    let mem = [0x1111_2222_3333_4444u64, 0xDEAD_BEEF_CAFE_BABEu64];
    let code = vec![
        // mov rax, 0x1234_5678_9ABC_DEF0  (emits MOVZ + 3x MOVK)
        0x48, 0xB8, 0xF0, 0xDE, 0xBC, 0x9A, 0x78, 0x56, 0x34, 0x12,
        // mov [rdi+0], rax                (store slot 0)
        0x48, 0x89, 0x07,
        // mov rbx, [rdi+0]                (aliasing load slot 0 — MUST see rax!)
        0x48, 0x8B, 0x1F,
        // mov rcx, [rdi+8]                (non-aliasing load slot 8 — safe to hoist!)
        0x48, 0x8B, 0x4F, 0x08,
        // cmp rbx, rcx                    (sets CF/ZF for ADC & SETE)
        0x48, 0x39, 0xCB,
        // mov r8, 0xAAAA_BBBB_CCCC_DD00
        0x49, 0xB8, 0x00, 0xDD, 0xCC, 0xCC, 0xBB, 0xBB, 0xAA, 0xAA,
        // sete r8b                        (BFI preserves upper 56 bits of r8!)
        0x41, 0x0F, 0x94, 0xC0,
        // adc rdx, 10                     (reads CF from cmp rbx, rcx!)
        0x48, 0x83, 0xD2, 0x0A,
        // mov r9, 0x5555_6666_7777_8899
        0x49, 0xB9, 0x99, 0x88, 0x77, 0x77, 0x66, 0x66, 0x55, 0x55,
        // mov r9b, al                     (BFI preserves upper 56 bits of r9!)
        0x41, 0x88, 0xC1,
        // ret
        0xC3,
    ];

    let mut eng_on = ExecutionEngine::new(EngineConfig {
        enable_sched: true,
        ..EngineConfig::default()
    });
    let mut eng_off = ExecutionEngine::new(EngineConfig {
        enable_sched: false,
        ..EngineConfig::default()
    });
    let reg_on = eng_on.compile_region(&code, 0xF700, 0xF700, GuestArch::X86_64).unwrap();
    let reg_off = eng_off.compile_region(&code, 0xF700, 0xF700, GuestArch::X86_64).unwrap();

    let mut mem_on = mem;
    let mut s_on = CpuState::new(0xF700, false);
    s_on.regs[REG_RDI as usize] = mem_on.as_mut_ptr() as u64;
    s_on.regs[REG_RDX as usize] = 100;
    reg_on.execute_once(&mut s_on);

    let mut mem_off = mem;
    let mut s_off = CpuState::new(0xF700, false);
    s_off.regs[REG_RDI as usize] = mem_off.as_mut_ptr() as u64;
    s_off.regs[REG_RDX as usize] = 100;
    reg_off.execute_once(&mut s_off);

    assert_eq!(mem_on, mem_off);
    assert_eq!(s_on.regs[REG_RAX as usize], 0x1234_5678_9ABC_DEF0);
    assert_eq!(s_on.regs[REG_RBX as usize], 0x1234_5678_9ABC_DEF0);
    assert_eq!(s_on.regs[REG_RCX as usize], 0xDEAD_BEEF_CAFE_BABE);
    // 0x1234... < 0xDEAD... unsigned -> CF=1 -> rdx = 100 + 10 + 1 = 111
    assert_eq!(s_on.regs[REG_RDX as usize], 111);
    assert_eq!(s_on.regs[8], 0xAAAA_BBBB_CCCC_DD00);
    assert_eq!(s_on.regs[9], 0x5555_6666_7777_88F0);
    for r in 0..16 {
        if r != REG_RDI as usize {
            assert_eq!(s_on.regs[r], s_off.regs[r], "reg {r} mismatch");
        }
    }
}
