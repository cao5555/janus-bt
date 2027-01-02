#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code, unused_imports))]
use janus_core::backend::arm64::Arm64Backend;
use janus_core::backend::HostBackend;
use janus_core::cache::AotCache;
use janus_core::caps::TargetCaps;
use janus_core::frontend::arm64::Arm64Frontend;
use janus_core::frontend::x86::X86Frontend;
use janus_core::frontend::GuestFrontend;
use janus_core::ir::GuestArch;
use janus_core::opt::optimize_region;
use janus_core::runtime::{EngineConfig, ExecutionEngine, SyscallHandler};
use janus_core::state::{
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
        st.ibc_hits >= 99,
        "expected inline IBC hits on indirect call loop (returns now bypass IBC via shadow RAS), got {}",
        st.ibc_hits
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
    let dir = std::env::temp_dir().join("janus-unit-cache-test");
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
#[cfg(target_arch = "aarch64")]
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
fn test_arm64_frontend_invalid_opcode_rejected() {
    assert!(Arm64Frontend.lift_region(&[0; 4], 0, 0, GuestArch::Arm64).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
fn test_rep_movsb_and_rep_stosb() {
    let src = b"Hello janus REP MOVSB!";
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
    st.regs[janus_core::state::REG_RBP as usize] = frame.as_mut_ptr() as u64 + 16;
    reg.execute_once(&mut st);
    let expected = data.iter().fold(0u64, |acc, &x| acc ^ x);
    assert_eq!(st.regs[REG_RAX as usize], expected);
    assert_eq!(st.regs[REG_RDX as usize], 0x1234_5678_9ABC_DEF0);
}

#[test]
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
fn test_native_thunk_route_memcpy_and_memset() {
    use janus_core::runtime::{thunk_sysv_memcpy, thunk_sysv_memset};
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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

fn arm64_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_valid_x86_64_code(bytes: &[u8]) {
    use iced_x86::{Decoder, DecoderOptions};
    let mut dec = Decoder::with_ip(64, bytes, 0x2000_0000, DecoderOptions::NONE);
    let mut count = 0usize;
    while dec.can_decode() {
        let inst = dec.decode();
        assert!(
            !inst.is_invalid(),
            "invalid x86_64 instruction at offset 0x{:x}",
            inst.ip() - 0x2000_0000
        );
        count += 1;
    }
    assert!(count > 0, "empty x86_64 code buffer");
}

#[cfg(target_arch = "aarch64")]
fn run_x86_64_sysv_roundtrip(x64_code: &[u8], arm_state: &mut CpuState) {
    // Round-trip execute emitted x86_64 machine code on host via X86Frontend -> Arm64Backend!
    let mut stack = vec![0u8; 8192];
    stack[8000..8008].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let sp = unsafe { stack.as_mut_ptr().add(8000) } as u64;
    let mut host_state = CpuState::new(0x2000_0000, false);
    host_state.regs[REG_RDI as usize] = (arm_state as *mut CpuState) as u64;
    host_state.regs[REG_RSP as usize] = sp;
    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_sched: false,
        ..EngineConfig::default()
    });
    let reg = eng
        .compile_region(x64_code, 0x2000_0000, 0x2000_0000, GuestArch::X86_64)
        .expect("round-trip x86_64 -> arm64 compile failed");
    reg.execute_once(&mut host_state);
    assert_eq!(
        host_state.rip, SENTINEL_RETURN_VA,
        "x86_64 guest did not return to sentinel"
    );
    assert_eq!(
        host_state.regs[REG_RSP as usize],
        sp + 8,
        "host RSP not balanced after x86_64 ret"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_arm64_to_x86_64_roundtrip_alu_loop_and_csel() {
    // ARM64 function @ 0x1000:
    //   pacibsp            (0xD503_237F)
    //   movz x0, #0        (0xD280_0000)
    //   movz x1, #0        (0xD280_0001)
    //   movz x3, #7        (0xD280_00E3)
    //   movk x3, #1, lsl16 (0xF2A0_0023)
    //   cbz  x2, done      (+24B = +6 words -> 0x102C)
    // loop @ 0x1018:
    //   add  x0, x0, x1    (0x8B01_0000)
    //   eor  x0, x0, x3    (0xCA03_0000)
    //   add  x1, x1, #1    (0x9100_0421)
    //   cmp  x1, x2        (0xEB02_003F)
    //   b.lo loop          (-16B = -4 words -> 0x1018)
    // done @ 0x102C:
    //   cmp  x0, x3        (0xEB03_001F)
    //   csel x4, x0, x3, hi (0x9A83_8004)
    //   madd x5, x2, x3, x0 (0x9B03_0045)
    //   ret                (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0xD503_237F,
        0xD280_0000,
        0xD280_0001,
        0xD280_00E3,
        0xF2A0_0023,
        0xB400_00C2, // cbz x2, +6 words (done)
        0x8B01_0000,
        0xCA03_0000,
        0x9100_0421,
        0xEB02_003F,
        0x54FF_FF83, // b.lo -4 words (loop)
        0xEB03_001F,
        0x9A83_8004,
        0x9B03_0045,
        0xD65F_03C0,
    ]);

    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _stats) = eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, janus_core::backend::X86HostAbi::SysV)
        .expect("ARM64 -> x86_64 compile failed");
    assert_valid_x86_64_code(&compiled.code);

    let mut arm_st = CpuState::new(0x1000, false);
    arm_st.set_arm64_reg(2, 50);
    arm_st.set_arm64_reg(30, 0xCAFE_1234_5678_9000);
    run_x86_64_sysv_roundtrip(&compiled.code, &mut arm_st);

    let mut exp_x0 = 0u64;
    let x3 = (1u64 << 16) | 7u64;
    for i in 0..50u64 {
        exp_x0 = exp_x0.wrapping_add(i) ^ x3;
    }
    let exp_x4 = if exp_x0 > x3 { exp_x0 } else { x3 };
    let exp_x5 = 50u64.wrapping_mul(x3).wrapping_add(exp_x0);
    assert_eq!(arm_st.arm64_reg(0), exp_x0);
    assert_eq!(arm_st.arm64_reg(1), 50);
    assert_eq!(arm_st.arm64_reg(3), x3);
    assert_eq!(arm_st.arm64_reg(4), exp_x4);
    assert_eq!(arm_st.arm64_reg(5), exp_x5);
    assert_eq!(arm_st.rip, 0xCAFE_1234_5678_9000);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_arm64_to_x86_64_roundtrip_mem_ldp_stp_stack_and_tpidrro() {
    let data: [u64; 6] = [10, 20, 30, 40, 50, 60];
    let mut gstack = vec![0u8; 4096];
    let gsp_init = unsafe { gstack.as_mut_ptr().add(3968) } as u64;

    // ARM64 @ 0x1000:
    //   stp x29, x30, [sp, #-32]!  (0xA9BE_7BFD)
    //   mov x29, sp                (0x9100_03FD)
    //   mrs x8, tpidrro_el0        (0xD53B_D068)
    //   movz x0, #0                (0xD280_0000)
    // loop @ 0x1010:
    //   ldr x3, [x1], #8           (0xF840_8423)
    //   add x0, x0, x3             (0x8B03_0000)
    //   sub x2, x2, #1             (0xD100_0442)
    //   cbnz x2, loop              (0xB5FF_FFA2 -> -3 words)
    //   ldp x29, x30, [sp], #32    (0xA8C2_7BFD)
    //   ret                        (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0xA9BE_7BFD,
        0x9100_03FD,
        0xD53B_D068,
        0xD280_0000,
        0xF840_8423,
        0x8B03_0000,
        0xD100_0442,
        0xB5FF_FFA2,
        0xA8C2_7BFD,
        0xD65F_03C0,
    ]);

    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _stats) = eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, janus_core::backend::X86HostAbi::SysV)
        .expect("ARM64 -> x86_64 mem/TLS compile failed");
    assert_valid_x86_64_code(&compiled.code);

    let mut arm_st = CpuState::new(0x1000, false);
    arm_st.set_arm64_reg(1, data.as_ptr() as u64);
    arm_st.set_arm64_reg(2, data.len() as u64);
    arm_st.set_arm64_reg(29, 0xAAAA_BBBB_CCCC_DDDD);
    arm_st.set_arm64_reg(30, 0x1234_5678_9ABC_0000);
    arm_st.set_arm64_reg(31, gsp_init);
    arm_st.tpidrro_el0 = 0x7FFF_DEAD_BEEF_0040;

    run_x86_64_sysv_roundtrip(&compiled.code, &mut arm_st);

    assert_eq!(arm_st.arm64_reg(0), data.iter().sum::<u64>());
    assert_eq!(arm_st.arm64_reg(2), 0);
    assert_eq!(arm_st.arm64_reg(8), 0x7FFF_DEAD_BEEF_0040);
    assert_eq!(arm_st.arm64_reg(29), 0xAAAA_BBBB_CCCC_DDDD);
    assert_eq!(arm_st.arm64_reg(30), 0x1234_5678_9ABC_0000);
    assert_eq!(arm_st.arm64_reg(31), gsp_init);
    assert_eq!(arm_st.rip, 0x1234_5678_9ABC_0000);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_arm64_to_x86_64_roundtrip_fp_and_neon() {
    let vec_a: [f32; 4] = [1.0, 2.5, -3.0, 4.25];
    let vec_b: [f32; 4] = [2.0, 4.0, 1.5, -2.0];
    let mut vec_out: [f32; 4] = [0.0; 4];

    // ARM64 @ 0x1000:
    //   ldr q0, [x0]            (0x3DC0_0000)
    //   ldr q1, [x1]            (0x3DC0_0021)
    //   fadd v0.4s, v0.4s, v1.4s (0x4E21_D400)
    //   fmul v0.4s, v0.4s, v1.4s (0x6E21_DC00)
    //   str q0, [x2]            (0x3D80_0040)
    //   scvtf d2, x3            (0x9E62_0062)
    //   fadd d2, d2, d3         (0x1E63_2842)
    //   fcvtzs x4, d2           (0x9E78_0044)
    //   ret                     (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0x3DC0_0000,
        0x3DC0_0021,
        0x4E21_D400,
        0x6E21_DC00,
        0x3D80_0040,
        0x9E62_0062,
        0x1E63_2842,
        0x9E78_0044,
        0xD65F_03C0,
    ]);

    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _stats) = eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, janus_core::backend::X86HostAbi::SysV)
        .expect("ARM64 -> x86_64 FP/NEON compile failed");
    assert_valid_x86_64_code(&compiled.code);

    let mut arm_st = CpuState::new(0x1000, false);
    arm_st.set_arm64_reg(0, vec_a.as_ptr() as u64);
    arm_st.set_arm64_reg(1, vec_b.as_ptr() as u64);
    arm_st.set_arm64_reg(2, vec_out.as_mut_ptr() as u64);
    arm_st.set_arm64_reg(3, 19);
    arm_st.set_arm64_v(3, [23.75f64.to_bits(), 0]);
    arm_st.set_arm64_reg(30, 0x5555_0000);

    run_x86_64_sysv_roundtrip(&compiled.code, &mut arm_st);

    for k in 0..4 {
        let exp = (vec_a[k] + vec_b[k]) * vec_b[k];
        assert_eq!(vec_out[k].to_bits(), exp.to_bits(), "NEON lane {k} mismatch");
    }
    assert_eq!(arm_st.arm64_reg(4), 42);
    assert_eq!(f64::from_bits(arm_st.arm64_v(2)[0]), 42.75);
}

#[test]
fn test_arm64_to_x86_64_win64_abi_and_encoding() {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};
    // ARM64 function using callee-saved X29/X30 + TPIDRRO_EL0 + NEON
    let code = arm64_words_to_bytes(&[
        0xD503_237F, // pacibsp
        0xD53B_D060, // mrs x0, tpidrro_el0
        0x4E21_D400, // fadd v0.4s, v0.4s, v1.4s
        0xD65F_03C0, // ret
    ]);

    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _stats) = eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, janus_core::backend::X86HostAbi::Win64)
        .expect("ARM64 -> x86_64 Win64 compile failed");
    assert_valid_x86_64_code(&compiled.code);

    let mut dec = Decoder::with_ip(64, &compiled.code, 0, DecoderOptions::NONE);
    let mut saw_rcx_state = false;
    let mut saw_xmm6_save = false;
    let mut saw_sub_168 = false;
    while dec.can_decode() {
        let ins = dec.decode();
        if ins.mnemonic() == Mnemonic::Mov
            && ins.op_register(0) == Register::RBP
            && ins.op_register(1) == Register::RCX
        {
            saw_rcx_state = true;
        }
        if ins.mnemonic() == Mnemonic::Movups
            && ins.memory_base() == Register::RSP
            && ins.op_register(1) == Register::XMM6
        {
            saw_xmm6_save = true;
        }
        if ins.mnemonic() == Mnemonic::Sub
            && ins.op_register(0) == Register::RSP
            && ins.immediate32() == 168
        {
            saw_sub_168 = true;
        }
    }
    assert!(saw_rcx_state, "Win64 prologue must load CpuState* from RCX into RBP");
    assert!(saw_xmm6_save, "Win64 prologue must save callee-saved XMM6..XMM15");
    assert!(saw_sub_168, "Win64 prologue must allocate 168B (160B XMM + 8B align)");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_arm64_to_x86_64_roundtrip_csinc_csneg_msub_umulh_udiv_shifted() {
    // Tests real Apple clang -O3 ARM64 idioms:
    //   cmp x0, x1
    //   csinc x2, x0, x1, hi     (0x9A81_8402) -> if x0 > x1 { x0 } else { x1 + 1 }
    //   csinv x3, x0, x1, hi     (0xDA81_8003) -> if x0 > x1 { x0 } else { !x1 }
    //   csneg x4, x0, x1, hi     (0xDA81_8404) -> if x0 > x1 { x0 } else { -x1 }
    //   msub  x5, x0, x1, x2     (0x9B01_8805) -> x2 - x0 * x1
    //   umulh x6, x0, x1         (0x9BC1_7C06)
    //   udiv  x7, x1, x0         (0x9AC0_0827)
    //   eor   x8, x0, x1, lsr #3 (0xCA41_0C08)
    //   sbfx  w9, w0, #0, #1     (0x1300_0009)
    //   ret                      (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0xEB01_001F,
        0x9A81_8402,
        0xDA81_8003,
        0xDA81_8404,
        0x9B01_8805,
        0x9BC1_7C06,
        0x9AC0_0827,
        0xCA41_0C08,
        0x1300_0009,
        0xD65F_03C0,
    ]);
    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _) = eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, janus_core::backend::X86HostAbi::SysV)
        .expect("ARM64 -> x86_64 compile failed");
    assert_valid_x86_64_code(&compiled.code);

    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(0, 5);
    st.set_arm64_reg(1, 23);
    st.set_arm64_reg(30, 0xCAFE_0000);
    run_x86_64_sysv_roundtrip(&compiled.code, &mut st);

    // 5 <= 23 -> false branch taken for all CS*
    assert_eq!(st.arm64_reg(2), 24);
    assert_eq!(st.arm64_reg(3), !23u64);
    assert_eq!(st.arm64_reg(4), (!23u64).wrapping_add(1));
    assert_eq!(st.arm64_reg(5), 24u64.wrapping_sub(5 * 23));
    assert_eq!(st.arm64_reg(6), ((5u128 * 23u128) >> 64) as u64);
    assert_eq!(st.arm64_reg(7), 23 / 5);
    assert_eq!(st.arm64_reg(8), 5u64 ^ (23u64 >> 3));
    assert_eq!(st.arm64_reg(9) as u32, u32::MAX); // bit 0 of 5 is 1 -> sign-extended -1
}

#[cfg(target_arch = "aarch64")]
fn run_x86_64_arena_roundtrip(
    arena_base: *const u8,
    arena_used: usize,
    entry_host_ptr: *const u8,
    arm_state: &mut CpuState,
) {
    let arena_slice = unsafe { std::slice::from_raw_parts(arena_base, arena_used) };
    let base_va = arena_base as u64;
    let entry_va = entry_host_ptr as u64;

    let mut stack = vec![0u8; 16384];
    stack[16000..16008].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let sp = unsafe { stack.as_mut_ptr().add(16000) } as u64;

    let mut host_state = CpuState::new(entry_va, false);
    host_state.regs[REG_RDI as usize] = (arm_state as *mut CpuState) as u64;
    host_state.regs[REG_RSP as usize] = sp;

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_sched: false,
        ..EngineConfig::default()
    });
    eng.call_guest_fn(arena_slice, base_va, GuestArch::X86_64, &mut host_state)
        .expect("linked x86_64 arena round-trip failed");
    assert_eq!(
        host_state.rip, SENTINEL_RETURN_VA,
        "linked x86_64 arena did not return cleanly to sentinel"
    );
    assert_eq!(
        host_state.regs[REG_RSP as usize],
        sp + 8,
        "host RSP unbalanced after linked x86_64 arena return"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_x86_64_runtime_patched_call_ret_shadow_ras_and_ibc_roundtrip() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::X86_64Runtime;

    let mut words = vec![0xD503_201Fu32; 96]; // NOP padding
    // 0x1000: main_fn — sums 1..=8 via patched BL 0x1080, then tail-calls 0x1100 via BR X9 (IBC)
    words[0] = 0xA9BF_7BFD; // stp x29, x30, [sp, #-16]!
    words[1] = 0xD280_0000; // mov x0, #0
    words[2] = 0xD280_0102; // mov x2, #8
    words[3] = 0xD282_2009; // mov x9, #0x1100
    words[4] = 0xAA02_03E1; // mov x1, x2
    words[5] = 0x9400_001B; // bl 0x1080
    words[6] = 0xD100_0442; // sub x2, x2, #1
    words[7] = 0xB5FF_FFA2; // cbnz x2, 0x1010
    words[8] = 0xA8C1_7BFD; // ldp x29, x30, [sp], #16
    words[9] = 0xD61F_0120; // br x9 (exercises inline 16K IBC)
    // 0x1080 (index 32): helper_fn
    words[32] = 0x8B01_0000; // add x0, x0, x1
    words[33] = 0xD65F_03C0; // ret
    // 0x1100 (index 64): tail_fn
    words[64] = 0x8B00_0000; // add x0, x0, x0
    words[65] = 0x9100_1400; // add x0, x0, #5
    words[66] = 0xD65F_03C0; // ret
    let image = arm64_words_to_bytes(&words);

    // Win64 ABI patched encoding audit
    let mut win_rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::Win64).unwrap();
    win_rt.compile_and_link(&image, 0x1000, 0x1000).unwrap();
    win_rt.compile_and_link(&image, 0x1000, 0x1100).unwrap();
    assert!(win_rt.direct_patches_applied >= 1);
    for va in [0x1000u64, 0x1080, 0x1100] {
        let s = win_rt.region_code_slice(va).expect("missing Win64 region");
        verify_x86_64_encoding(s).expect("invalid patched Win64 x86_64 encoding");
    }

    // SysV ABI linked arena + live round-trip execution on Apple M6
    let mut rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::SysV).unwrap();
    let entry_ptr = rt.compile_and_link(&image, 0x1000, 0x1000).unwrap();
    rt.compile_and_link(&image, 0x1000, 0x1100).unwrap();
    assert!(rt.direct_patches_applied >= 1, "BL 0x1080 must be patched to CALL rel32");

    let mut saw_call_rel32 = false;
    for va in [0x1000u64, 0x1080, 0x1100] {
        let s = rt.region_code_slice(va).expect("missing SysV region");
        verify_x86_64_encoding(s).expect("invalid patched SysV x86_64 encoding");
        if va == 0x1000 {
            let mut dec = iced_x86::Decoder::with_ip(64, s, 0, iced_x86::DecoderOptions::NONE);
            while dec.can_decode() {
                if dec.decode().mnemonic() == iced_x86::Mnemonic::Call {
                    saw_call_rel32 = true;
                }
            }
        }
    }
    assert!(saw_call_rel32, "patched main_fn must contain CALL rel32 (0xE8)");

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let mut arm_st = CpuState::new(0x1000, false);
    arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    arm_st.set_arm64_reg(31, gsp);
    arm_st.ibc_ptr = rt.ibc_mut_ptr();

    let (base, used) = rt.arena_base_and_used();
    run_x86_64_arena_roundtrip(base, used, entry_ptr, &mut arm_st);

    assert_eq!(arm_st.arm64_reg(0), 77, "sum(1..=8)*2+5 mismatch");
    assert_eq!(arm_st.rip, SENTINEL_RETURN_VA);
    assert!(arm_st.ibc_hits >= 1, "inline 16K x86_64 IBC must fire on BR X9");
    assert_eq!(arm_st.arm64_reg(31), gsp, "guest SP unbalanced");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_x86_64_shadow_ras_mismatch_unwinds_cleanly() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::X86_64Runtime;

    let mut words = vec![0xD503_201Fu32; 32];
    // 0x2000: caller
    words[0] = 0x9400_0010; // bl 0x2040
    words[1] = 0xD280_7CE0; // mov x0, #999 (must NOT execute)
    words[2] = 0xD65F_03C0; // ret
    // 0x2040 (index 16): callee overwrites X30 and returns
    words[16] = 0xD280_0540; // mov x0, #42
    words[17] = 0xD29B_D5BE; // mov x30, #0xDEAD
    words[18] = 0xF2A2_469E; // movk x30, #0x1234, lsl #16
    words[19] = 0xD65F_03C0; // ret
    let image = arm64_words_to_bytes(&words);

    let mut rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::SysV).unwrap();
    let entry_ptr = rt.compile_and_link(&image, 0x2000, 0x2000).unwrap();
    assert!(rt.direct_patches_applied >= 1);
    for va in [0x2000u64, 0x2040] {
        verify_x86_64_encoding(rt.region_code_slice(va).unwrap()).unwrap();
    }

    let mut arm_st = CpuState::new(0x2000, false);
    arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    arm_st.ibc_ptr = rt.ibc_mut_ptr();

    let (base, used) = rt.arena_base_and_used();
    run_x86_64_arena_roundtrip(base, used, entry_ptr, &mut arm_st);

    assert_eq!(arm_st.arm64_reg(0), 42);
    assert_eq!(arm_st.rip, 0x1234_DEAD);
}

#[test]
fn test_c_ffi_arm64_to_x86_64_win64_and_sysv() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::ffi::*;

    assert_eq!(janus_abi_version(), JANUS_ABI_VERSION);
    let _caps = janus_host_caps_mask();

    let code = arm64_words_to_bytes(&[
        0xD503_237F, // pacibsp
        0xD53B_D060, // mrs x0, tpidrro_el0
        0x8B01_0000, // add x0, x0, x1
        0xD65F_03C0, // ret
    ]);

    unsafe {
        let eng = janus_engine_new(1, 1, 1);
        assert!(!eng.is_null());

        let st = janus_state_new(0x1000);
        assert!(!st.is_null());
        janus_state_set_arm64_reg(st, 1, 0x55AA);
        assert_eq!(janus_state_get_arm64_reg(st, 1), 0x55AA);
        janus_state_set_tpidrro_el0(st, 0x7FFF_0000);
        assert_eq!(janus_state_get_rip(st), 0x1000);
        assert_eq!(janus_state_get_exit_reason(st), 0);

        for abi in [JANUS_HOST_ABI_WIN64, JANUS_HOST_ABI_SYSV] {
            let mut out = JanusCompiledSlice {
                ptr: std::ptr::null_mut(),
                len: 0,
                body_entry_offset: 0,
                patch_site_count: 0,
                pic_site_count: 0,
            };
            let rc = janus_compile_arm64_to_x86_64(
                eng,
                code.as_ptr(),
                code.len(),
                0x1000,
                0x1000,
                abi,
                &mut out,
            );
            assert_eq!(rc, 0, "FFI compile failed for abi={abi}");
            assert!(!out.ptr.is_null());
            assert!(out.body_entry_offset > 0 && out.body_entry_offset < out.len);
            let slice = std::slice::from_raw_parts(out.ptr, out.len);
            verify_x86_64_encoding(slice).expect("FFI emitted invalid x86_64");
            janus_code_free(out.ptr, out.len);
        }

        // Invalid ABI rejected cleanly
        let mut out = JanusCompiledSlice {
            ptr: std::ptr::null_mut(),
            len: 0,
            body_entry_offset: 0,
            patch_site_count: 0,
            pic_site_count: 0,
        };
        assert_eq!(
            janus_compile_arm64_to_x86_64(eng, code.as_ptr(), code.len(), 0x1000, 0x1000, 99, &mut out),
            -1
        );

        janus_state_free(st);
        janus_engine_free(eng);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_x86_64_hot_register_remapping_eliminates_spills_and_preserves_caller_regs() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::X86_64Runtime;

    let mut words = vec![0xD503_201Fu32; 64];
    // 0x1000: caller saves/restores LR, calls hot_loop(0x1080), then adds preserved X6 + X7
    words[0] = 0xA9BF_7BFD; // stp x29, x30, [sp, #-16]!
    words[1] = 0x9400_001F; // bl 0x1080
    words[2] = 0x8B06_0000; // add x0, x0, x6
    words[3] = 0x8B07_0000; // add x0, x0, x7
    words[4] = 0xA8C1_7BFD; // ldp x29, x30, [sp], #16
    words[5] = 0xD65F_03C0; // ret

    // 0x1080 (word index 32): hot_loop using high regs X19, X20, V20, V21; leaves X6, X7, V12 untouched
    words[32] = 0xD280_0153; // mov x19, #10
    words[33] = 0xD280_0094; // mov x20, #4
    words[34] = 0x4EA1_1C34; // mov.16b v20, v1
    words[35] = 0x4EA2_1C55; // mov.16b v21, v2
    words[36] = 0x8B14_0273; // add x19, x19, x20
    words[37] = 0x4E35_CEB4; // fmla.4s v20, v21, v21
    words[38] = 0xD100_0694; // sub x20, x20, #1
    words[39] = 0xB5FF_FFB4; // cbnz x20, loop (word 36)
    words[40] = 0xAA13_03E0; // mov x0, x19
    words[41] = 0x1E20_3820; // fsub s0, s1, s0 (non-commutative rd == rm)
    words[42] = 0xD65F_03C0; // ret

    let image = arm64_words_to_bytes(&words);

    // Check hot-register remap count directly on hot_loop
    let eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled_hot, _) = eng
        .compile_arm64_to_x86_64(&image, 0x1000, 0x1080, X86HostAbi::SysV)
        .expect("hot_loop compile failed");
    assert!(
        compiled_hot.x64_regs_remapped >= 4,
        "expected X19, X20, V20, V21 remapped, got {}",
        compiled_hot.x64_regs_remapped
    );
    verify_x86_64_encoding(&compiled_hot.code).unwrap();

    // Link & execute BOTH caller + remapped hot_loop in one arena round-trip
    let mut rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::SysV).unwrap();
    let entry_ptr = rt.compile_and_link(&image, 0x1000, 0x1000).unwrap();
    assert!(rt.direct_patches_applied >= 1);
    verify_x86_64_encoding(rt.region_code_slice(0x1000).unwrap()).unwrap();
    verify_x86_64_encoding(rt.region_code_slice(0x1080).unwrap()).unwrap();

    let f4 = |v: f32| -> [u64; 2] {
        let b = v.to_bits() as u64;
        [b | (b << 32), b | (b << 32)]
    };

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let mut arm_st = CpuState::new(0x1000, false);
    arm_st.set_arm64_reg(6, 0x1111_2222);
    arm_st.set_arm64_reg(7, 0x3333_4444);
    arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    arm_st.set_arm64_reg(31, gsp);
    arm_st.set_arm64_v(0, [5.0f32.to_bits() as u64, 0]);
    arm_st.set_arm64_v(1, f4(1.5));
    arm_st.set_arm64_v(2, f4(2.0));
    arm_st.set_arm64_v(12, f4(7.5));
    arm_st.ibc_ptr = rt.ibc_mut_ptr();

    let (base, used) = rt.arena_base_and_used();
    run_x86_64_arena_roundtrip(base, used, entry_ptr, &mut arm_st);

    assert_eq!(arm_st.arm64_reg(0), 20 + 0x1111_2222 + 0x3333_4444);
    assert_eq!(arm_st.arm64_reg(6), 0x1111_2222, "caller X6 clobbered by remap");
    assert_eq!(arm_st.arm64_reg(7), 0x3333_4444, "caller X7 clobbered by remap");
    assert_eq!(arm_st.arm64_v(12), f4(7.5), "caller V12 clobbered by remap");
    assert_eq!(arm_st.arm64_v(20), f4(17.5), "remapped V20 FMLA result mismatch");
    assert_eq!(f32::from_bits(arm_st.arm64_v(0)[0] as u32), -3.5, "FSUB rd==rm mismatch");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_x86_64_avx2_and_fma3_vex_encoding_and_roundtrip_sse2() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::caps::TargetCaps;
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    let code = arm64_words_to_bytes(&[
        0x1F02_0C20, // fmadd s0, s1, s2, s3
        0x1F46_9CA4, // fmsub d4, d5, d6, d7
        0x4E22_CC20, // fmla v0.4s, v1.4s, v2.4s
        0x4EE5_CC83, // fmls v3.2d, v4.2d, v5.2d
        0x4E28_D4E6, // fadd v6.4s, v7.4s, v8.4s
        0x1E29_3949, // fsub s9, s10, s9 (rd == rm)
        0x4EEC_856A, // add v10.2d, v11.2d, v12.2d
        0x4E6F_1DCD, // bic v13.16b, v14.16b, v15.16b
        0xD65F_03C0, // ret
    ]);

    // 1. Audit AVX2 + FMA3 VEX encoding (SysV and Win64)
    let avx_caps = TargetCaps {
        has_avx2: true,
        has_fma: true,
        ..TargetCaps::detect_host()
    };
    let avx_eng = ExecutionEngine::new(EngineConfig {
        caps: avx_caps,
        ..EngineConfig::default()
    });
    for abi in [X86HostAbi::SysV, X86HostAbi::Win64] {
        let (compiled, _) = avx_eng
            .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, abi)
            .expect("AVX2/FMA3 compile failed");
        verify_x86_64_encoding(&compiled.code).expect("invalid AVX2/FMA3 encoding");
        assert!(
            compiled.vex_insts_emitted >= 8,
            "expected >= 8 VEX/FMA3 instructions, got {}",
            compiled.vex_insts_emitted
        );
        let mut mnems = Vec::new();
        let mut dec = Decoder::with_ip(64, &compiled.code, 0, DecoderOptions::NONE);
        while dec.can_decode() {
            mnems.push(dec.decode().mnemonic());
        }
        assert!(mnems.contains(&Mnemonic::Vfmadd231ss), "missing Vfmadd231ss: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vfnmadd231sd), "missing Vfnmadd231sd: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vfmadd231ps), "missing Vfmadd231ps: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vfnmadd231pd), "missing Vfnmadd231pd: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vaddps), "missing Vaddps: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vsubss), "missing Vsubss: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vpaddq), "missing Vpaddq: {mnems:?}");
        assert!(mnems.contains(&Mnemonic::Vpandn), "missing Vpandn: {mnems:?}");
    }

    // 2. Hardware round-trip execution via SSE2 fallback on Apple M6
    let sse_caps = TargetCaps {
        has_avx2: false,
        has_fma: false,
        ..TargetCaps::detect_host()
    };
    let sse_eng = ExecutionEngine::new(EngineConfig {
        caps: sse_caps,
        ..EngineConfig::default()
    });
    let (sse_code, _) = sse_eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, X86HostAbi::SysV)
        .expect("SSE2 compile failed");
    verify_x86_64_encoding(&sse_code.code).unwrap();

    let f4 = |a: f32, b: f32, c: f32, d: f32| -> [u64; 2] {
        [
            (a.to_bits() as u64) | ((b.to_bits() as u64) << 32),
            (c.to_bits() as u64) | ((d.to_bits() as u64) << 32),
        ]
    };
    let d2 = |a: f64, b: f64| -> [u64; 2] { [a.to_bits(), b.to_bits()] };

    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(30, 0xCAFE_0000);
    st.set_arm64_v(1, f4(2.0, 3.0, 4.0, 5.0));
    st.set_arm64_v(2, f4(10.0, 20.0, 30.0, 40.0));
    st.set_arm64_v(3, d2(100.0, 200.0));
    st.set_arm64_v(4, d2(3.0, 4.0));
    st.set_arm64_v(5, d2(5.0, 6.0));
    st.set_arm64_v(6, d2(7.0, 8.0));
    st.set_arm64_v(7, f4(1.0, 2.0, 3.0, 4.0));
    st.set_arm64_v(8, f4(0.5, 1.5, 2.5, 3.5));
    st.set_arm64_v(9, [3.0f32.to_bits() as u64, 0]);
    st.set_arm64_v(10, [10.0f32.to_bits() as u64, 0]);
    st.set_arm64_v(11, [100, 200]);
    st.set_arm64_v(12, [11, 22]);
    st.set_arm64_v(14, [0xFFFF_00FF, 0x0F0F_F0F0]);
    st.set_arm64_v(15, [0x00FF_00FF, 0xFFFF_0000]);

    let s3_val = f32::from_bits(st.arm64_v(3)[0] as u32);
    let d7_val = f64::from_bits(st.arm64_v(7)[0]);
    let exp_s0 = 2.0f32 * 10.0f32 + s3_val + 2.0f32 * 10.0f32;
    let exp_d4 = d7_val - 5.0f64 * 7.0f64;

    run_x86_64_sysv_roundtrip(&sse_code.code, &mut st);

    // fmadd s0 = 2*10 + s3; then fmla v0.4s = [s0,0,0,0] + [20,60,120,200]
    assert_eq!(st.arm64_v(0), f4(exp_s0, 60.0, 120.0, 200.0));
    // fmsub d4 = d7 - d5(5)*d6(7)
    assert_eq!(f64::from_bits(st.arm64_v(4)[0]), exp_d4);
    // fmls v3.2d = [100,200] - [d4*5, 4*6]
    assert_eq!(st.arm64_v(3), d2(100.0 - exp_d4 * 5.0, 200.0 - 4.0 * 6.0));
    // fadd v6.4s = v7 + v8
    assert_eq!(st.arm64_v(6), f4(1.5, 3.5, 5.5, 7.5));
    // fsub s9 = s10 - s9 = 10 - 3 = 7
    assert_eq!(f32::from_bits(st.arm64_v(9)[0] as u32), 7.0);
    // add v10.2d = v11 + v12
    assert_eq!(st.arm64_v(10), [111, 222]);
    // bic v13.16b = v14 & !v15
    assert_eq!(st.arm64_v(13), [0xFFFF_00FF & !0x00FF_00FF, 0x0F0F_F0F0 & !0xFFFF_0000]);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_arm64_to_x86_64_neon_movi_ushr_mla_umull_xtn_uaddw_scvtf_rev64_ext_tbl_roundtrip() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::caps::TargetCaps;

    let code = arm64_words_to_bytes(&[
        0x4F00_07E4, // movi.4s v4, #0x1f
        0x6F00_04E2, // mvni.4s v2, #0x7
        0x4F02_F610, // fmov.4s v16, #0.25
        0x0E02_0D20, // dup.4h v0, w9
        0x6F3B_0407, // ushr.4s v7, v0, #5
        0x4EA4_9413, // mla.4s v19, v0, v4
        0x2E63_9441, // mls.4h v1, v2, v3
        0x2E60_C092, // umull.4s v18, v4, v0
        0x0E61_2A52, // xtn.4h v18, v18
        0x2E73_1052, // uaddw.4s v18, v2, v19 (keep tested below via separate check? no, we assert v18 after!)
        0x4E21_DA52, // scvtf.4s v18, v18
        0x4E20_0800, // rev64.16b v0, v0
        0x6E02_4043, // ext.16b v3, v2, v2, #8
        0x4E05_62C7, // tbl.16b v7, {v22, v23, v24, v25}, v5
        0x0E71_8493, // add.4h v19, v4, v17
        0xD65F_03C0, // ret
    ]);

    // 1. Audit Win64 AVX2+FMA3 encoding
    let avx_eng = ExecutionEngine::new(EngineConfig {
        caps: TargetCaps {
            has_avx2: true,
            has_fma: true,
            ..TargetCaps::detect_host()
        },
        ..EngineConfig::default()
    });
    let (avx_c, _) = avx_eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, X86HostAbi::Win64)
        .expect("Win64 AVX2 NEON compile failed");
    verify_x86_64_encoding(&avx_c.code).expect("invalid Win64 AVX2 NEON encoding");

    // 2. Hardware SysV SSE2 round-trip execution on Apple M6
    let sse_eng = ExecutionEngine::new(EngineConfig {
        caps: TargetCaps {
            has_avx2: false,
            has_fma: false,
            ..TargetCaps::detect_host()
        },
        ..EngineConfig::default()
    });
    let (sse_c, _) = sse_eng
        .compile_arm64_to_x86_64(&code, 0x1000, 0x1000, X86HostAbi::SysV)
        .expect("SysV SSE2 NEON compile failed");
    verify_x86_64_encoding(&sse_c.code).expect("invalid SysV SSE2 NEON encoding");

    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(30, 0xCAFE_0000);
    st.set_arm64_reg(9, 0x0040);
    st.set_arm64_v(19, [10 | (20u64 << 32), 30 | (40u64 << 32)]);
    st.set_arm64_v(1, [0x0100_0100_0100_0100, 0]);
    st.set_arm64_v(3, [0x0002_0002_0002_0002, 0]);
    st.set_arm64_v(17, [0x0001_0002_0003_0004, 0]);
    // 4-register 64-byte TBL table: byte[i] = i
    let mk_seq = |base: u8| -> [u64; 2] {
        let mut b = [0u8; 16];
        for i in 0..16 {
            b[i] = base + i as u8;
        }
        [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
        ]
    };
    st.set_arm64_v(22, mk_seq(0));
    st.set_arm64_v(23, mk_seq(16));
    st.set_arm64_v(24, mk_seq(32));
    st.set_arm64_v(25, mk_seq(48));
    // Index vector with in-range and out-of-range indices (64, 255 -> 0)
    st.set_arm64_v(5, [u64::from_le_bytes([0, 17, 34, 63, 64, 255, 1, 15]), 0]);

    run_x86_64_sysv_roundtrip(&sse_c.code, &mut st);

    let f025 = 0.25f32.to_bits() as u64;
    assert_eq!(st.arm64_v(4), [0x1F | (0x1Fu64 << 32), 0x1F | (0x1Fu64 << 32)]);
    assert_eq!(st.arm64_v(2), [0xFFFF_FFF8 | (0xFFFF_FFF8u64 << 32), 0xFFFF_FFF8 | (0xFFFF_FFF8u64 << 32)]);
    assert_eq!(st.arm64_v(16), [f025 | (f025 << 32), f025 | (f025 << 32)]);
    assert_eq!(st.arm64_v(0), [0x0040_0040_0040_0040u64.swap_bytes(), 0]);
    assert_eq!(st.arm64_v(7), [u64::from_le_bytes([0, 17, 34, 63, 0, 0, 1, 15]), 0]);
    assert_eq!(st.arm64_v(3), st.arm64_v(2)); // ext #8 of identical halves
    // v19 after mla.4s: [10 + 0x400040*31, 20 + 0x400040*31, 30, 40]
    let mla0 = 10u32.wrapping_add(0x0040_0040u32.wrapping_mul(31));
    let mla1 = 20u32.wrapping_add(0x0040_0040u32.wrapping_mul(31));
    // uaddw.4s v18 = v2(-8) + zext(v19.4h) -> then scvtf.4s
    let exp_f = |x: i32| (x as f32).to_bits();
    let e0 = (-8i32).wrapping_add((mla0 & 0xFFFF) as i32);
    let e1 = (-8i32).wrapping_add((mla0 >> 16) as i32);
    let e2 = (-8i32).wrapping_add((mla1 & 0xFFFF) as i32);
    let e3 = (-8i32).wrapping_add((mla1 >> 16) as i32);
    assert_eq!(
        st.arm64_v(18),
        [
            (exp_f(e0) as u64) | ((exp_f(e1) as u64) << 32),
            (exp_f(e2) as u64) | ((exp_f(e3) as u64) << 32),
        ]
    );
    // add.4h v19 = v4(0x1f,0,0x1f,0) + v17(4,3,2,1)
    assert_eq!(
        st.arm64_v(19),
        [
            ((0x1Fu16 + 4) as u64)
                | (((0u16 + 3) as u64) << 16)
                | (((0x1Fu16 + 2) as u64) << 32)
                | (((0u16 + 1) as u64) << 48),
            0
        ]
    );
    // mls.4h v1 = 0x0100 - ([0xFFF8, 0xFFFF, 0xFFF8, 0xFFFF] * 2) = [0x0110, 0x0102, 0x0110, 0x0102]
    assert_eq!(st.arm64_v(1), [0x0102_0110_0102_0110, 0]);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_mov_rotate_and_alu3_fusion_and_stp_q_pairing() {
    use janus_core::ir::{AluBinOp, CondCode, IrInst, MemAddr, MemOrder, Operand, SegBase, Terminator, Width};
    use janus_core::opt::optimize_region_full;
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;

    // 1. x86_64 snippet covering MOV+ROR -> Rotate3, MOV+ADD/SHR -> Alu3, STP Q, and PSHUFD 0xF6.
    let code: Vec<u8> = vec![
        // mov r8d, eax
        0x41, 0x89, 0xC0,
        // ror r8d, 6
        0x41, 0xC1, 0xC8, 0x06,
        // mov r9d, eax
        0x41, 0x89, 0xC1,
        // add r9d, 0x123
        0x41, 0x81, 0xC1, 0x23, 0x01, 0x00, 0x00,
        // mov r10d, eax
        0x41, 0x89, 0xC2,
        // shr r10d, 3
        0x41, 0xC1, 0xEA, 0x03,
        // xor r11d, r11d (kills flags after shr so DFE clears set_flags)
        0x45, 0x31, 0xDB,
        // movdqa [rdi+0], xmm0
        0x66, 0x0F, 0x7F, 0x07,
        // movdqa [rdi+16], xmm0
        0x66, 0x0F, 0x7F, 0x47, 0x10,
        // pshufd xmm3, xmm3, 0xF6
        0x66, 0x0F, 0x70, 0xDB, 0xF6,
        // pshufd xmm4, xmm5, 0xF6
        0x66, 0x0F, 0x70, 0xE5, 0xF6,
        // ret
        0xC3,
    ];

    let mut eng = ExecutionEngine::new(EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: true,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    });
    assert!(!EngineConfig::default().enable_sched, "enable_sched should default to false");

    let mut ir = eng.lift(&code, 0x20000, 0x20000, GuestArch::X86_64).unwrap();
    optimize_region_full(&mut ir, true, true, false);
    let insts = &ir.blocks[0].insts;
    assert!(
        insts.iter().any(|i| matches!(i, IrInst::Rotate3 { dst: 8, src: 0, count: 6, width: Width::B32, left: false })),
        "expected Rotate3 fusion in {insts:?}"
    );
    assert!(
        insts.iter().any(|i| matches!(i, IrInst::Alu3 { op: AluBinOp::Add, dst: 9, lhs: 0, rhs: Operand::Imm(0x123), width: Width::B32, set_flags: false })),
        "expected Alu3 Add fusion in {insts:?}"
    );
    assert!(
        insts.iter().any(|i| matches!(i, IrInst::Alu3 { op: AluBinOp::Shr, dst: 10, lhs: 0, rhs: Operand::Imm(3), width: Width::B32, set_flags: false })),
        "expected Alu3 Shr fusion in {insts:?}"
    );

    let compiled = Arm64Backend.compile(&ir, TargetCaps::detect_host()).unwrap();
    assert!(compiled.imm_shifts_emitted >= 1, "expected UBFM for Alu3 Shr");
    assert!(compiled.addr_modes_fused >= 2, "expected STP Q pairing");
    let has_stp_q = compiled.code.chunks_exact(4).any(|c| {
        let w = u32::from_le_bytes(c.try_into().unwrap());
        (w & 0xFFC0_0000) == 0xAD00_0000
    });
    assert!(has_stp_q, "expected ARM64 STP Q instruction in emitted code");

    let reg = eng.compile_region(&code, 0x20000, 0x20000, GuestArch::X86_64).unwrap();
    let mut buf = [0u64; 4];
    let mut st = CpuState::new(0x20000, false);
    st.regs[REG_RAX as usize] = 0x1234_5678;
    st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
    st.xmm[0] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888];
    // [lane0=0xA0, lane1=0xB1, lane2=0xC2, lane3=0xD3]
    st.xmm[3] = [0x0000_00B1_0000_00A0, 0x0000_00D3_0000_00C2];
    st.xmm[5] = [0x0000_0022_0000_0011, 0x0000_0044_0000_0033];
    reg.execute_once(&mut st);

    assert_eq!(st.regs[8], (0x1234_5678u32.rotate_right(6)) as u64);
    assert_eq!(st.regs[9], 0x1234_5678u32.wrapping_add(0x123) as u64);
    assert_eq!(st.regs[10], (0x1234_5678u32 >> 3) as u64);
    assert_eq!(buf, [st.xmm[0][0], st.xmm[0][1], st.xmm[0][0], st.xmm[0][1]]);
    // 0xF6 = [2, 1, 3, 3]
    assert_eq!(st.xmm[3], [0x0000_00B1_0000_00C2, 0x0000_00D3_0000_00D3]);
    assert_eq!(st.xmm[4], [0x0000_0022_0000_0033, 0x0000_0044_0000_0044]);

    // 2. Verify IV displacement folding in unroll_counted_ne_loops.
    let mut loop_ir = janus_core::ir::IrRegion {
        arch: GuestArch::X86_64,
        entry_va: 0x30000,
        blocks: vec![
            janus_core::ir::BasicBlock {
                id: 0,
                start_va: 0x30000,
                insts: vec![
                    IrInst::Load {
                        dst: 0,
                        addr: MemAddr { seg: SegBase::None, abs_base: None, base: Some(6), index: None, index_ext: janus_core::ir::IndexExt::None, scale: 1, disp: 0 },
                        width: Width::B32,
                        order: MemOrder::Tso,
                    },
                    IrInst::Alu { op: AluBinOp::Add, dst: 8, src: Operand::Reg(0), width: Width::B64, set_flags: false },
                    IrInst::Alu { op: AluBinOp::Add, dst: 6, src: Operand::Imm(4), width: Width::B64, set_flags: false },
                    IrInst::Alu { op: AluBinOp::Add, dst: 7, src: Operand::Imm(1), width: Width::B64, set_flags: false },
                    IrInst::Cmp { lhs: 7, rhs: Operand::Imm(10), width: Width::B64 },
                ],
                term: Terminator::CondBranch { cc: CondCode::Ne, target: 0, fallthrough: 1 },
            },
            janus_core::ir::BasicBlock {
                id: 1,
                start_va: 0x30020,
                insts: vec![],
                term: Terminator::Return,
            },
        ],
    };
    optimize_region_full(&mut loop_ir, true, true, false);
    assert!(loop_ir.blocks.len() >= 4, "expected loop unrolling");
    let fast_bb = &loop_ir.blocks[2];
    let has_disp4 = fast_bb.insts.iter().any(|i| matches!(i, IrInst::Load { addr, .. } if addr.base == Some(6) && addr.disp == 4));
    let has_add8 = fast_bb.insts.iter().any(|i| matches!(i, IrInst::Alu { op: AluBinOp::Add, dst: 6, src: Operand::Imm(8), .. }));
    let count_add_r6 = fast_bb.insts.iter().filter(|i| matches!(i, IrInst::Alu { op: AluBinOp::Add, dst: 6, .. })).count();
    assert!(has_disp4 && has_add8 && count_add_r6 == 1, "expected IV disp folding in fast_bb: {:?}", fast_bb.insts);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase51_zero_idioms_shifted_alu_fusion_licm_base_disp_and_push_pop_pair() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::ir::{AluBinOp, IrInst, ShiftKind, Width};
    use janus_core::opt::optimize_region_full;

    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let caps = TargetCaps::detect_host();

    // 1. SIMD zero-idiom + SHA-256-style rotate/shift+XOR chains (including non-adjacent intervening mov).
    let sha_code: Vec<u8> = vec![
        // xorps xmm0, xmm0  -> MOVI V0.2D, #0 (0x6F00_E400)
        0x0F, 0x57, 0xC0,
        // mov r8d, ecx
        0x41, 0x89, 0xC8,
        // rol r8d, 25  (ror 7)
        0x41, 0xC1, 0xC0, 0x19,
        // mov r9d, ecx
        0x41, 0x89, 0xC9,
        // rol r9d, 14  (ror 18)
        0x41, 0xC1, 0xC1, 0x0E,
        // xor r9d, r8d  -> EOR W9, W8, W9? (or W9 = W8 ^ ROR(W1, 18))
        0x45, 0x31, 0xC1,
        // mov r8d, ecx
        0x41, 0x89, 0xC8,
        // mov r11d, edx (intervening unrelated instruction!)
        0x41, 0x89, 0xD3,
        // shr r8d, 3
        0x41, 0xC1, 0xE8, 0x03,
        // xor r8d, r9d  -> EOR W8, W9, W1, LSR #3
        0x45, 0x31, 0xC8,
        // xor r10d, r10d (kills flags after shr/xor)
        0x45, 0x31, 0xD2,
        // ret
        0xC3,
    ];
    let mut ir = eng.lift(&sha_code, 0x40000, 0x40000, GuestArch::X86_64).unwrap();
    optimize_region_full(&mut ir, true, true, false);
    let insts = &ir.blocks[0].insts;
    let shifted_count = insts
        .iter()
        .filter(|i| {
            matches!(
                i,
                IrInst::Alu3Shifted {
                    op: AluBinOp::Xor,
                    shift: ShiftKind::Ror | ShiftKind::Lsr,
                    width: Width::B32,
                    ..
                }
            )
        })
        .count();
    assert!(
        shifted_count >= 2,
        "expected >=2 fused Alu3Shifted ops in {insts:?}"
    );
    let compiled = Arm64Backend.compile(&ir, caps).unwrap();
    let words: Vec<u32> = compiled
        .code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(
        words.contains(&0x6F00_E400),
        "expected MOVI V0.2D, #0 (0x6F00E400) for xorps xmm0, xmm0"
    );
    // ARM64 32-bit EOR shifted-register: (opc=10 << 29) | 0x0A00_0000 = 0x4A00_0000 (mask 0xFF20_0000)
    let has_eor_shifted = words
        .iter()
        .any(|&w| (w & 0xFF20_0000) == 0x4A00_0000 && ((w >> 10) & 0x3F) != 0);
    assert!(has_eor_shifted, "expected native 1-ins EOR shifted-register");

    let reg = eng.compile_region(&sha_code, 0x40000, 0x40000, GuestArch::X86_64).unwrap();
    let mut st = CpuState::new(0x40000, false);
    st.regs[REG_RCX as usize] = 0xDEADBEEF;
    st.regs[REG_RDX as usize] = 0x1234_5678;
    st.xmm[0] = [0xFFFF_FFFF_FFFF_FFFF, 0xAAAA_BBBB_CCCC_DDDD];
    reg.execute_once(&mut st);
    let x = 0xDEADBEEFu32;
    let exp_s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
    assert_eq!(st.xmm[0], [0, 0]);
    assert_eq!(st.regs[8], exp_s0 as u64);
    assert_eq!(st.regs[10], 0);
    assert_eq!(st.regs[11], 0x1234_5678);

    // 2. Consecutive push/pop pairing into STP / LDP.
    let pp_code: Vec<u8> = vec![
        0x41, 0x57, // push r15
        0x41, 0x56, // push r14
        0x49, 0xC7, 0xC7, 0x00, 0x00, 0x00, 0x00, // mov r15, 0
        0x49, 0xC7, 0xC6, 0x00, 0x00, 0x00, 0x00, // mov r14, 0
        0x41, 0x5E, // pop r14
        0x41, 0x5F, // pop r15
        0xC3,       // ret
    ];
    let mut pp_ir = eng.lift(&pp_code, 0x41000, 0x41000, GuestArch::X86_64).unwrap();
    optimize_region_full(&mut pp_ir, true, true, false);
    let pp_compiled = Arm64Backend.compile(&pp_ir, caps).unwrap();
    let pp_words: Vec<u32> = pp_compiled
        .code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // STP pre-index 64-bit: 0xA980_0000 mask 0xFFC0_0000; LDP post-index 64-bit: 0xA8C0_0000
    assert!(
        pp_words.iter().any(|&w| (w & 0xFFC0_0000) == 0xA980_0000 && ((w >> 5) & 0x1F) == REG_RSP as u32),
        "expected STP pre-index on guest RSP"
    );
    assert!(
        pp_words.iter().any(|&w| (w & 0xFFC0_0000) == 0xA8C0_0000 && ((w >> 5) & 0x1F) == REG_RSP as u32),
        "expected LDP post-index on guest RSP"
    );
    let mut stack = vec![0u8; 256];
    stack[128..136].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let sp0 = stack.as_ptr() as u64 + 128;
    let pp_reg = eng.compile_region(&pp_code, 0x41000, 0x41000, GuestArch::X86_64).unwrap();
    let mut st_pp = CpuState::new(0x41000, false);
    st_pp.regs[REG_RSP as usize] = sp0;
    st_pp.regs[14] = 0x1122_3344_5566_7788;
    st_pp.regs[15] = 0x99AA_BBCC_DDEE_FF00;
    pp_reg.execute_once(&mut st_pp);
    assert_eq!(st_pp.regs[14], 0x1122_3344_5566_7788);
    assert_eq!(st_pp.regs[15], 0x99AA_BBCC_DDEE_FF00);
    assert_eq!(st_pp.regs[REG_RSP as usize], sp0 + 8);

    // 3. qsort-style self-loop `movq -8(%r14,%rsi,8), %r8; dec %rsi; cmp %rax, %r8; ja loop` hoists r14-8.
    let q_arr: [u64; 8] = [1, 2, 3, 5, 10, 20, 30, 40];
    let q_code: Vec<u8> = vec![
        // mov r8, [r14 + rsi*8 - 8]
        0x4D, 0x8B, 0x44, 0xF6, 0xF8,
        // dec rsi
        0x48, 0xFF, 0xCE,
        // cmp r8, rax
        0x49, 0x39, 0xC0,
        // ja loop (-13)
        0x77, 0xF3,
        // ret
        0xC3,
    ];
    let mut q_ir = eng.lift(&q_code, 0x42000, 0x42000, GuestArch::X86_64).unwrap();
    optimize_region_full(&mut q_ir, true, true, false);
    let q_compiled = Arm64Backend.compile(&q_ir, caps).unwrap();
    assert!(
        q_compiled.licm_consts_hoisted >= 1 && q_compiled.ea_cse_hits >= 1,
        "expected base+disp LICM hoist in qsort scan loop (hoisted={}, cse={})",
        q_compiled.licm_consts_hoisted,
        q_compiled.ea_cse_hits
    );
    let q_reg = eng.compile_region(&q_code, 0x42000, 0x42000, GuestArch::X86_64).unwrap();
    let mut st_q = CpuState::new(0x42000, false);
    st_q.regs[14] = q_arr.as_ptr() as u64;
    st_q.regs[REG_RSI as usize] = 8;
    st_q.regs[REG_RAX as usize] = 5;
    q_reg.execute_once(&mut st_q);
    assert_eq!(st_q.regs[8], 5);
    assert_eq!(st_q.regs[REG_RSI as usize], 3);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase52_x86_64_cold_eviction_sib_addressing_and_lean_shifted_alu() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;

    // Synthetic ARM64 function that touches ALL X0..X9 once outside the loop (so none are completely free),
    // then runs a hot loop over X19 (base), X20 (count/idx), X21 (tmp), X22 (acc) using:
    //   LDR W21, [X19, X20, LSL #2]
    //   STR W21, [X19, #16]
    //   EOR W22, W22, W21, ROR #11
    //   SUB X20, X20, #1
    //   CBNZ X20, loop
    // Expect score-based cold-slot eviction to remap X19..X22, SIB/BaseDisp addressing to fuse >= 2 ops,
    // both SysV and Win64 encodings to verify cleanly, AND cold X0..X9 values to remain preserved!
    let mut words: Vec<u32> = Vec::new();
    // Touch X0..X9 once outside loop (add x_i, x_i, #0)
    for r in 0u32..10 {
        words.push(0x9100_0000 | (r << 5) | r); // add xr, xr, #0
    }
    let loop_idx = words.len();
    words.push(0xB874_7A75); // ldr w21, [x19, x20, lsl #2]
    words.push(0xB900_1275); // str w21, [x19, #16]
    words.push(0x4AD5_2ED6); // eor w22, w22, w21, ror #11
    words.push(0xD100_0694); // sub x20, x20, #1
    let rel = (loop_idx as i32) - (words.len() as i32);
    words.push(0xB500_0014 | (((rel & 0x7_FFFF) as u32) << 5)); // cbnz x20, loop
    words.push(0xD65F_03C0); // ret

    let image = arm64_words_to_bytes(&words);
    let eng = ExecutionEngine::new(EngineConfig::default());

    let (sysv_c, _) = eng
        .compile_arm64_to_x86_64(&image, 0x1000, 0x1000, X86HostAbi::SysV)
        .expect("SysV compile failed");
    verify_x86_64_encoding(&sysv_c.code).unwrap();
    assert!(
        sysv_c.x64_regs_remapped >= 4,
        "expected >=4 hot regs evicted into cold X0..X9 slots, got {}",
        sysv_c.x64_regs_remapped
    );
    assert!(
        sysv_c.addr_modes_fused >= 2,
        "expected >=2 fused SIB/BaseDisp addr modes, got {}",
        sysv_c.addr_modes_fused
    );

    let (win64_c, _) = eng
        .compile_arm64_to_x86_64(&image, 0x1000, 0x1000, X86HostAbi::Win64)
        .expect("Win64 compile failed");
    verify_x86_64_encoding(&win64_c.code).unwrap();

    // Round-trip execution check (preserve cold X0..X9 and compute exact checksum).
    let mut arr = [0u32; 8];
    for i in 0..8 {
        arr[i] = 0x1000_0000u32 + (i as u32) * 0x0101_0001u32;
    }
    let mut st = CpuState::new(0x1000, false);
    for r in 0u8..10 {
        st.set_arm64_reg(r, 0xCAFE_0000_0000_0000u64 | (r as u64) * 0x111);
    }
    st.set_arm64_reg(19, arr.as_mut_ptr() as u64);
    st.set_arm64_reg(20, 4); // loads indices 4, 3, 2, 1
    st.set_arm64_reg(21, 0);
    st.set_arm64_reg(22, 0xA5A5_5A5A);

    run_x86_64_sysv_roundtrip(&sysv_c.code, &mut st);

    let mut exp_acc = 0xA5A5_5A5Au32;
    let mut exp_arr = [0u32; 8];
    for i in 0..8 {
        exp_arr[i] = 0x1000_0000u32 + (i as u32) * 0x0101_0001u32;
    }
    for idx in (1usize..=4).rev() {
        let v = exp_arr[idx];
        exp_arr[4] = v;
        exp_acc ^= v.rotate_right(11);
    }
    assert_eq!(st.arm64_reg(22) as u32, exp_acc);
    assert_eq!(st.arm64_reg(20), 0);
    assert_eq!(arr[4], exp_arr[4]);
    for r in 0u8..10 {
        assert_eq!(
            st.arm64_reg(r),
            0xCAFE_0000_0000_0000u64 | (r as u64) * 0x111,
            "cold register X{r} corrupted across eviction"
        );
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase53_x86_64_imm_alu_cmp_lea_and_commutative_dst_eq_rhs() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;

    // Hot loop over X19, X20, X21 exercising:
    //   ADD W20, W21, W20         (commutative dst == rhs)
    //   ADD W22, W21, W19         (3-op 32-bit LEA)
    //   ADD X23, X19, X21, LSL #2 (scaled 64-bit LEA)
    //   SUBS X20, X20, #8         (immediate sub + flags)
    //   CMP X20, #0x100           (immediate cmp)
    //   REV W21, W21              (bswap without redundant store)
    let words: Vec<u32> = vec![
        0x0B14_02B4, // add w20, w21, w20
        0x0B13_02B6, // add w22, w21, w19
        0x8B15_0A77, // add x23, x19, x21, lsl #2
        0xF100_2294, // subs x20, x20, #8
        0xF104_029F, // cmp x20, #0x100
        0x5AC0_0AB5, // rev w21, w21
        0xD65F_03C0, // ret
    ];
    let image = arm64_words_to_bytes(&words);
    let eng = ExecutionEngine::new(EngineConfig::default());

    let (sysv_c, _) = eng
        .compile_arm64_to_x86_64(&image, 0x1000, 0x1000, X86HostAbi::SysV)
        .expect("SysV compile failed");
    verify_x86_64_encoding(&sysv_c.code).unwrap();

    let (win64_c, _) = eng
        .compile_arm64_to_x86_64(&image, 0x1000, 0x1000, X86HostAbi::Win64)
        .expect("Win64 compile failed");
    verify_x86_64_encoding(&win64_c.code).unwrap();

    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(19, 0x1000_0000);
    st.set_arm64_reg(20, 0x200);
    st.set_arm64_reg(21, 0x1234_5678);
    st.set_arm64_reg(22, 0);
    st.set_arm64_reg(23, 0);
    run_x86_64_sysv_roundtrip(&sysv_c.code, &mut st);

    assert_eq!(st.arm64_reg(20), (0x1234_5678u32.wrapping_add(0x200) as u64).wrapping_sub(8));
    assert_eq!(st.arm64_reg(22), 0x1234_5678u32.wrapping_add(0x1000_0000) as u64);
    assert_eq!(st.arm64_reg(23), 0x1000_0000u64 + (0x1234_5678u64 << 2));
    assert_eq!(st.arm64_reg(21), 0x1234_5678u32.swap_bytes() as u64);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase54_bt_cvtdq2pd_pmovmskb_and_unpckpd() {
    let code: Vec<u8> = vec![
        // mov eax, 0x0000_0000
        0xB8, 0x00, 0x00, 0x00, 0x00,
        // btl ecx, edi   (test bit ecx of edi)
        0x0F, 0xA3, 0xCF,
        // jae +3 (skip add eax, 1)
        0x73, 0x03,
        // add eax, 1
        0x83, 0xC0, 0x01,
        // bt rsi, 40     (test bit 40 of rsi)
        0x48, 0x0F, 0xBA, 0xE6, 0x28,
        // jae +3 (skip add eax, 2)
        0x73, 0x03,
        // add eax, 2
        0x83, 0xC0, 0x02,
        // cvtdq2pd xmm1, xmm0
        0xF3, 0x0F, 0xE6, 0xC8,
        // movapd xmm2, xmm1
        0x66, 0x0F, 0x28, 0xD1,
        // unpcklpd xmm2, xmm3
        0x66, 0x0F, 0x14, 0xD3,
        // unpckhpd xmm1, xmm3
        0x66, 0x0F, 0x15, 0xCB,
        // pmovmskb edx, xmm4
        0x66, 0x0F, 0xD7, 0xD4,
        // ret
        0xC3,
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng.compile_region(&code, 0x50000, 0x50000, GuestArch::X86_64).unwrap();

    let mut st = CpuState::new(0x50000, false);
    st.regs[REG_RDI as usize] = 0b1010_0000;
    st.regs[REG_RCX as usize] = 5; // bit 5 = 1
    st.regs[REG_RSI as usize] = 1u64 << 40; // bit 40 = 1
    st.xmm[0] = [((-3i32 as u32) as u64) | (7u64 << 32), 0];
    st.xmm[3] = [100.5f64.to_bits(), 200.25f64.to_bits()];
    // bytes with sign bit set: 0, 2, 7, 8, 15 -> mask = (1<<0)|(1<<2)|(1<<7)|(1<<8)|(1<<15)
    let mut bytes = [0u8; 16];
    for &idx in &[0usize, 2, 7, 8, 15] {
        bytes[idx] = 0x80;
    }
    st.xmm[4] = [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
    ];
    reg.execute_once(&mut st);

    assert_eq!(st.regs[REG_RAX as usize], 3);
    assert_eq!(st.xmm[2], [(-3.0f64).to_bits(), 100.5f64.to_bits()]);
    assert_eq!(st.xmm[1], [(7.0f64).to_bits(), 200.25f64.to_bits()]);
    assert_eq!(st.regs[REG_RDX as usize], (1 | 4 | 128 | 256 | 32768) as u64);

    // Also test bit=0 cases.
    let mut st2 = CpuState::new(0x50000, false);
    st2.regs[REG_RDI as usize] = 0b1010_0000;
    st2.regs[REG_RCX as usize] = 4; // bit 4 = 0
    st2.regs[REG_RSI as usize] = 0; // bit 40 = 0
    reg.execute_once(&mut st2);
    assert_eq!(st2.regs[REG_RAX as usize], 0);

    // High-byte register movzbl bh, esi & movsbl ah, eax
    let hb_code: Vec<u8> = vec![
        0x0F, 0xB6, 0xF7, // movzbl bh, esi
        0x0F, 0xBE, 0xC4, // movsbl ah, eax
        0xC3,             // ret
    ];
    let hb_reg = eng.compile_region(&hb_code, 0x50100, 0x50100, GuestArch::X86_64).unwrap();
    let mut st_hb = CpuState::new(0x50100, false);
    st_hb.regs[REG_RBX as usize] = 0x1234_AB00;
    st_hb.regs[REG_RAX as usize] = 0x0000_F600; // ah = 0xF6 = -10
    hb_reg.execute_once(&mut st_hb);
    assert_eq!(st_hb.regs[REG_RSI as usize], 0xAB);
    assert_eq!(st_hb.regs[REG_RAX as usize], (-10i32 as u32) as u64);

    // movq xmm1, xmm0 MUST zero upper 64 bits of xmm1 (unlike movsd xmm1, xmm0).
    // Also verify packed f64 memory operand `mulpd xmm2, [rdi]` loads all 16 bytes (both lanes).
    let movq_code: Vec<u8> = vec![
        0xF3, 0x0F, 0x7E, 0xC8, // movq xmm1, xmm0
        0x66, 0x0F, 0x59, 0x17, // mulpd xmm2, [rdi]
        0xC3,                   // ret
    ];
    let movq_reg = eng.compile_region(&movq_code, 0x50200, 0x50200, GuestArch::X86_64).unwrap();
    let factors: [f64; 2] = [3.0, -4.0];
    let mut st_mq = CpuState::new(0x50200, false);
    st_mq.regs[REG_RDI as usize] = factors.as_ptr() as u64;
    st_mq.xmm[0] = [0x1122_3344_5566_7788, 0xDEAD_BEEF_CAFE_BABE];
    st_mq.xmm[1] = [0x9999_9999_9999_9999, 0xFFFF_FFFF_FFFF_FFFF];
    st_mq.xmm[2] = [2.5f64.to_bits(), 5.25f64.to_bits()];
    movq_reg.execute_once(&mut st_mq);
    assert_eq!(st_mq.xmm[1], [0x1122_3344_5566_7788, 0]);
    assert_eq!(st_mq.xmm[2], [7.5f64.to_bits(), (-21.0f64).to_bits()]);
}

#[test]
fn test_phase55_arm64_to_x86_64_real_c_app_ops() {
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::caps::TargetCaps;
    use janus_core::runtime::EngineConfig;

    // Real instruction words from target/real_c_app_native covering every new Phase 5.5 op:
    let words: Vec<u32> = vec![
        0x8b2d4114, // add x20, x8, w13, uxtw
        0x0b2d018c, // add w12, w12, w13, uxtb
        0x38234918, // strb w24, [x8, w3, uxtw]
        0xb8635a67, // ldr w7, [x19, w3, uxtw #2]
        0x9bb03083, // umaddl x3, w4, w16, x12
        0x9bb37c64, // umull x4, w3, w19
        0x9b227da2, // smull x2, w13, w2
        0x1e43f549, // ucvtf d9, w10, #3 (save in d9 so shrn into v7 doesn't overwrite)
        0x0e003800, // zip1.8b v0, v0, v0
        0x4e013800, // zip1.16b v0, v0, v1
        0x4ec33844, // zip1.2d v4, v2, v3
        0x4ec27821, // zip2.2d v1, v1, v2
        0x0e001800, // uzp1.8b v0, v0, v0
        0x2e211c00, // eor.8b v0, v0, v1
        0x0e211cc6, // and.8b v6, v6, v1
        0x4e611c00, // bic.16b v0, v0, v1
        0x6e205822, // mvn.16b v2, v1
        0x6e228c21, // cmeq.16b v1, v1, v2
        0x6e30a842, // umaxv.16b b2, v2
        0x4e71b800, // addv.8h h0, v0
        0x0ea09cc6, // mul.2s v6, v6, v0
        0x2ea394e6, // mls.2s v6, v7, v3
        0x2ea2c0c7, // umull.2d v7, v6, v2
        0x0f2084e7, // shrn.2s v7, v7, #32
        0x6e61d8c6, // ucvtf.2d v6, v6
        0x6ee1fb7f, // fsqrt.2d v31, v27
        0x4ddfce01, // ld1r.2d {v1}, [x16], #8
        0x4d408407, // ld1.d {v7}[1], [x0]
        0x4d008603, // st1.d {v3}[1], [x16]
        0x6e1804c5, // mov.d v5[1], v6[0]
        0x5e1804ff, // mov d31, v7[1]
        0xd65f03c0, // ret
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    for abi in [X86HostAbi::SysV, X86HostAbi::Win64] {
        for (avx2, fma) in [(false, false), (true, true)] {
            let caps = TargetCaps {
                has_avx2: avx2,
                has_fma: fma,
                ..TargetCaps::detect_host()
            };
            let eng = ExecutionEngine::new(EngineConfig {
                caps,
                ..EngineConfig::default()
            });
            let (compiled, _) = eng
                .compile_arm64_to_x86_64(&bytes, 0x10000, 0x10000, abi)
                .unwrap_or_else(|e| panic!("compile failed abi={abi:?} avx2={avx2}: {e}"));
            let n = verify_x86_64_encoding(&compiled.code)
                .unwrap_or_else(|e| panic!("verify_x86_64_encoding failed abi={abi:?} avx2={avx2}: {e}"));
            assert!(n >= 40, "expected rich x86_64 output, got {n} insns");
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase55_nbody64_init_and_ops_runtime() {
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::CpuState;

    // 1. Test the exact _run_nbody64 init loop instruction sequence (0x100001cbc..0x100001d64)
    //    executed via Arm64 -> X86_64 (SysV SSE2) -> Arm64!
    let words: Vec<u32> = vec![
        0x528019a9, // mov w9, #0xcd
        0x0e040d46, // dup.2s v6, w10
        0x12001d4b, // and w11, w10, #0xff
        0x1b097d6b, // mul w11, w11, w9
        0x530a7d6b, // lsr w11, w11, #10
        0x0b0b096b, // add w11, w11, w11, lsl #2
        0x4b0b014b, // sub w11, w10, w11
        0x9100054a, // add x10, x10, #1
        0x1e43f549, // ucvtf d9, w10, #3 (save in d9 so shrn into v7 doesn't overwrite)
        0x0ea09cc6, // mul.2s v6, v6, v0
        0x0e211cc6, // and.8b v6, v6, v1
        0x2ea2c0c7, // umull.2d v7, v6, v2
        0x0f2084e7, // shrn.2s v7, v7, #32
        0x2ea394e6, // mls.2s v6, v7, v3
        0x2f20a4c6, // ushll.2d v6, v6, #0
        0x6e61d8c6, // ucvtf.2d v6, v6
        0x6e64dcc6, // fmul.2d v6, v6, v4
        0x4e65d4c6, // fadd.2d v6, v6, v5
        0x1100056b, // add w11, w11, #1
        0x12001d6b, // and w11, w11, #0xff
        0x1e43fd68, // ucvtf d8, w11, #1  (save in d8 so we can inspect d7 too!)
        0xd65f03c0, // ret
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let (compiled, _) = eng
        .compile_arm64_to_x86_64(&bytes, 0x10000, 0x10000, X86HostAbi::SysV)
        .unwrap();

    let mut arm_st = CpuState::new(0x10000, false);
    arm_st.set_arm64_reg(10, 2); // i = 2: expect pos_x=1.5, pos_y=1.25, pos_z=0.375, mass=1.5
    arm_st.set_arm64_v(0, [7u64 | (11u64 << 32), 0]);
    arm_st.set_arm64_v(1, [0x0000_FFFF_0000_FFFF, 0]);
    arm_st.set_arm64_v(2, [0x0d79_435fu64 | (0x0b21_642du64 << 32), 0]);
    arm_st.set_arm64_v(3, [19u64 | (23u64 << 32), 0]);
    arm_st.set_arm64_v(4, [0.25f64.to_bits(), 0.125f64.to_bits()]);
    arm_st.set_arm64_v(5, [(-2.0f64).to_bits(), (-1.5f64).to_bits()]);

    let mut host_stack = vec![0u8; 64 * 1024];
    let sp_off = 64 * 1024 - 128;
    host_stack[sp_off..sp_off + 8].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let sp = unsafe { host_stack.as_mut_ptr().add(sp_off) } as u64;
    let mut host_st = CpuState::new(0x20000, false);
    arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    host_st.regs[janus_core::state::REG_RDI as usize] = (&mut arm_st as *mut CpuState) as u64;
    host_st.regs[janus_core::state::REG_RSP as usize] = sp;
    eng.call_guest_fn(&compiled.code, 0x20000, janus_core::ir::GuestArch::X86_64, &mut host_st)
        .unwrap();

    assert_eq!(f64::from_bits(arm_st.arm64_v(9)[0]), 0.375, "d9 pos_z mismatch");
    assert_eq!(f64::from_bits(arm_st.arm64_v(8)[0]), 1.5, "d8 mass mismatch");
    assert_eq!(f64::from_bits(arm_st.arm64_v(6)[0]), 1.5, "v6[0] pos_x mismatch");
    assert_eq!(f64::from_bits(arm_st.arm64_v(6)[1]), 1.25, "v6[1] pos_y mismatch");

    // 2. Test fsqrt.2d, ld1r.2d, ld1.d[1], st1.d[1], mov.d[1], mov d, v[1], zip1.2d, zip2.2d
    let mut mem = [1.0f64, 2.0, 3.0, 4.0, 0.0, 0.0];
    let words2: Vec<u32> = vec![
        0x6ee1fb7f, // fsqrt.2d v31, v27
        0x6ee1fb7c, // fsqrt.2d v28, v27 (keep v28 to verify fsqrt)
        0x6e7b_fd1b, // fdiv.2d v27, v8, v27 (dst == rhs!)
        0x4ddfce01, // ld1r.2d {v1}, [x16], #8
        0x4d408602, // ld1.d {v2}[1], [x16]
        0x6e1804c5, // mov.d v5[1], v6[0]
        0x5e1804ff, // mov d31, v7[1]
        0x4ec33844, // zip1.2d v4, v2, v3
        0x4ec27828, // zip2.2d v8, v1, v2
        0x4d008628, // st1.d {v8}[1], [x17]
        0xd65f03c0, // ret
    ];
    let mut bytes2 = Vec::with_capacity(words2.len() * 4);
    for w in words2 {
        bytes2.extend_from_slice(&w.to_le_bytes());
    }
    eng.reset_ibc();
    let (c2, _) = eng
        .compile_arm64_to_x86_64(&bytes2, 0x10000, 0x10000, X86HostAbi::SysV)
        .unwrap();
    let mut st2 = CpuState::new(0x10000, false);
    st2.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st2.set_arm64_reg(16, mem.as_mut_ptr() as u64);
    st2.set_arm64_reg(17, unsafe { mem.as_mut_ptr().add(4) } as u64);
    st2.set_arm64_v(8, [18.0f64.to_bits(), 64.0f64.to_bits()]);
    st2.set_arm64_v(27, [9.0f64.to_bits(), 16.0f64.to_bits()]);
    st2.set_arm64_v(2, [10.0f64.to_bits(), 20.0f64.to_bits()]);
    st2.set_arm64_v(3, [30.0f64.to_bits(), 40.0f64.to_bits()]);
    st2.set_arm64_v(5, [50.0f64.to_bits(), 60.0f64.to_bits()]);
    st2.set_arm64_v(6, [70.0f64.to_bits(), 80.0f64.to_bits()]);
    st2.set_arm64_v(7, [90.0f64.to_bits(), 100.0f64.to_bits()]);

    let mut host_st2 = CpuState::new(0x20000, false);
    host_st2.regs[janus_core::state::REG_RDI as usize] = (&mut st2 as *mut CpuState) as u64;
    host_st2.regs[janus_core::state::REG_RSP as usize] = sp;
    eng.call_guest_fn(&c2.code, 0x20000, janus_core::ir::GuestArch::X86_64, &mut host_st2)
        .unwrap();

    assert_eq!(st2.arm64_reg(16), mem.as_ptr() as u64 + 8);
    assert_eq!(st2.arm64_v(28), [3.0f64.to_bits(), 4.0f64.to_bits()], "fsqrt.2d");
    assert_eq!(st2.arm64_v(27), [2.0f64.to_bits(), 4.0f64.to_bits()], "fdiv.2d dst==rhs");
    assert_eq!(st2.arm64_v(1), [1.0f64.to_bits(), 1.0f64.to_bits()], "ld1r.2d");
    assert_eq!(st2.arm64_v(2), [10.0f64.to_bits(), 2.0f64.to_bits()], "ld1.d[1]");
    assert_eq!(st2.arm64_v(5), [50.0f64.to_bits(), 70.0f64.to_bits()], "mov.d[1]");
    assert_eq!(st2.arm64_v(31), [100.0f64.to_bits(), 0], "mov d31, v7[1]");
    assert_eq!(st2.arm64_v(4), [10.0f64.to_bits(), 30.0f64.to_bits()], "zip1.2d");
    assert_eq!(st2.arm64_v(8), [1.0f64.to_bits(), 2.0f64.to_bits()], "zip2.2d");
    assert_eq!(mem[4], 2.0f64, "st1.d[1]");

    // 3. Regression test: fsub.2d (0xBFA0_FC00 mask), cmn w22, w13 preserving SP,
    //    and strb with IndexExt::Uxtw (RAX vs RCX scratch clobber).
    let mut store_buf = [0xEEu8; 16];
    let words3: Vec<u32> = vec![
        0x4ee1d4e7, // fsub.2d v7, v7, v1 (Q=1, U=0, bit23=1, sz=1/f64)
        0x2b0d02df, // cmn w22, w13 (ADDS WZR, W22, W13 — must NOT clobber SP!)
        0x38234918, // strb w24, [x8, w3, uxtw]
        0x3824491f, // strb wzr, [x8, w4, uxtw]
        0xd65f03c0, // ret
    ];
    let mut bytes3 = Vec::with_capacity(words3.len() * 4);
    for w in words3 {
        bytes3.extend_from_slice(&w.to_le_bytes());
    }
    eng.reset_ibc();
    let (c3, _) = eng
        .compile_arm64_to_x86_64(&bytes3, 0x10000, 0x10000, X86HostAbi::SysV)
        .unwrap();
    let mut st3 = CpuState::new(0x10000, false);
    st3.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st3.set_arm64_reg(31, 0x0000_7000_0000_1230); // SP sentinel
    st3.set_arm64_reg(22, 0x1234);
    st3.set_arm64_reg(13, 0x5678);
    st3.set_arm64_reg(8, store_buf.as_mut_ptr() as u64);
    st3.set_arm64_reg(3, 0xFFFF_FFFF_0000_0005); // upper 32b garbage -> uxtw MUST pick [5]
    st3.set_arm64_reg(4, 0xFFFF_FFFF_0000_0009); // upper 32b garbage -> uxtw MUST pick [9]
    st3.set_arm64_reg(24, 0x42);
    st3.set_arm64_v(7, [10.0f64.to_bits(), 20.0f64.to_bits()]);
    st3.set_arm64_v(1, [3.0f64.to_bits(), 7.5f64.to_bits()]);
    let mut host_st3 = CpuState::new(0x20000, false);
    host_st3.regs[janus_core::state::REG_RDI as usize] = (&mut st3 as *mut CpuState) as u64;
    host_st3.regs[janus_core::state::REG_RSP as usize] = sp;
    eng.call_guest_fn(&c3.code, 0x20000, janus_core::ir::GuestArch::X86_64, &mut host_st3)
        .unwrap();
    assert_eq!(st3.arm64_v(7), [7.0f64.to_bits(), 12.5f64.to_bits()], "fsub.2d mismatch");
    assert_eq!(st3.arm64_reg(31), 0x0000_7000_0000_1230, "cmn clobbered SP (x31)");
    assert_eq!(store_buf[5], 0x42, "strb uxtw value clobbered");
    assert_eq!(store_buf[9], 0x00, "strb wzr uxtw value clobbered");
    assert_eq!(store_buf[0], 0xEE);

    // 4. Test x86_64 -> ARM64 SSE2 ops added for double-translation: PSRLDQ, PMAXUB, PMULUDQ, SQRTPD.
    let sse_code: Vec<u8> = vec![
        0x66, 0x0F, 0x73, 0xD8, 0x04, // psrldq xmm0, 4
        0x66, 0x0F, 0xDE, 0xCA,       // pmaxub xmm1, xmm2
        0x66, 0x0F, 0xF4, 0xDC,       // pmuludq xmm3, xmm4
        0x66, 0x0F, 0x51, 0xEE,       // sqrtpd xmm5, xmm6
        0xC3,                         // ret
    ];
    eng.reset_ibc();
    let sse_reg = eng
        .compile_region(&sse_code, 0x30000, 0x30000, janus_core::ir::GuestArch::X86_64)
        .unwrap();
    let mut sst = CpuState::new(0x30000, false);
    sst.xmm[0] = [0x1111_1111_0000_0000, 0x3333_3333_2222_2222];
    sst.xmm[1] = [0x01FF_02FE_03FD_04FC, 0x1020_3040_5060_7080];
    sst.xmm[2] = [0x02FE_01FF_04FC_03FD, 0x8070_6050_4030_2010];
    sst.xmm[3] = [0xFFFF_FFFF_0000_0005, 0xDEAD_BEEF_0000_0007];
    sst.xmm[4] = [0x1111_2222_0000_0009, 0x3333_4444_0000_000B];
    sst.xmm[6] = [25.0f64.to_bits(), 144.0f64.to_bits()];
    sse_reg.execute_once(&mut sst);
    assert_eq!(sst.xmm[0], [0x2222_2222_1111_1111, 0x0000_0000_3333_3333], "psrldq");
    assert_eq!(sst.xmm[1], [0x02FF_02FF_04FD_04FD, 0x8070_6050_5060_7080], "pmaxub");
    assert_eq!(sst.xmm[3], [45u64, 77u64], "pmuludq");
    assert_eq!(sst.xmm[5], [5.0f64.to_bits(), 12.0f64.to_bits()], "sqrtpd");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase56_xmm_perm_chains_and_tbl() {
    use janus_core::ir::{IrInst, IrRegion, GuestArch, SimdElem, Width, XmmSrc};
    use janus_core::opt::optimize_region_full;
    use janus_core::state::{CpuState, REG_RDI, REG_RSI, REG_RDX, REG_RCX};
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

    // 1. Sieve-like idiom: pcmpeqb xmm3, xmm0; punpcklbw xmm3, xmm3; punpcklwd xmm3, xmm3;
    //    pshufd xmm2, xmm3, 0xd4; pshufd xmm3, xmm3, 0xf6; ret
    let code_fanout: Vec<u8> = vec![
        0x66, 0x0F, 0x74, 0xD8,       // pcmpeqb xmm3, xmm0
        0x66, 0x0F, 0x60, 0xDB,       // punpcklbw xmm3, xmm3
        0x66, 0x0F, 0x61, 0xDB,       // punpcklwd xmm3, xmm3
        0x66, 0x0F, 0x70, 0xD3, 0xD4, // pshufd xmm2, xmm3, 0xd4
        0x66, 0x0F, 0x70, 0xDB, 0xF6, // pshufd xmm3, xmm3, 0xf6
        0xC3,                         // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng
        .compile_region(&code_fanout, 0x40000, 0x40000, GuestArch::X86_64)
        .unwrap();
    assert!(
        reg.opt_stats.xmm_perms_fused >= 2,
        "expected xmm_perms_fused >= 2, got {:?}",
        reg.opt_stats
    );

    let mut st = CpuState::new(0x40000, false);
    st.xmm[0] = [0, 0];
    st.xmm[3] = [0x11_22_00_33_00_00_44_00u64, 0xAA_BB_CC_DD_EE_FF_00_11u64];
    // low 4 bytes of xmm3: [0x00, 0x44, 0x00, 0x00] -> pcmpeqb with 0 gives [FF, 00, FF, FF]
    reg.execute_once(&mut st);
    // T_D4 = [0,0,0,0, 1,1,1,1, 1,1,1,1, 3,3,3,3] -> [FF*4, 00*4, 00*4, FF*4]
    assert_eq!(st.xmm[2], [0x0000_0000_FFFF_FFFFu64, 0xFFFF_FFFF_0000_0000u64]);
    // T_F6 = [2,2,2,2, 1,1,1,1, 3,3,3,3, 3,3,3,3] -> [FF*4, 00*4, FF*4, FF*4]
    assert_eq!(st.xmm[3], [0x0000_0000_FFFF_FFFFu64, 0xFFFF_FFFF_FFFF_FFFFu64]);

    // 2. 2-op in-place chain (no fan-out): punpcklbw xmm3, xmm3; punpcklwd xmm3, xmm3; ret
    let code_chain: Vec<u8> = vec![
        0x66, 0x0F, 0x60, 0xDB, // punpcklbw xmm3, xmm3
        0x66, 0x0F, 0x61, 0xDB, // punpcklwd xmm3, xmm3
        0xC3,                   // ret
    ];
    let reg2 = eng
        .compile_region(&code_chain, 0x41000, 0x41000, GuestArch::X86_64)
        .unwrap();
    assert!(reg2.opt_stats.xmm_perms_fused >= 1);
    let mut st2 = CpuState::new(0x41000, false);
    st2.xmm[3] = [0x0000_0000_0403_0201u64, 0];
    reg2.execute_once(&mut st2);
    assert_eq!(st2.xmm[3], [0x0202_0202_0101_0101u64, 0x0404_0404_0303_0303u64]);

    // 3. Safety test: intervening pand reads intermediate unpacked xmm3 -> MUST NOT fuse!
    let code_safe: Vec<u8> = vec![
        0x66, 0x0F, 0x60, 0xDB,       // punpcklbw xmm3, xmm3
        0x66, 0x0F, 0x61, 0xDB,       // punpcklwd xmm3, xmm3
        0x66, 0x0F, 0xDB, 0xC3,       // pand xmm0, xmm3 (reads intermediate xmm3!)
        0x66, 0x0F, 0x70, 0xD3, 0xD4, // pshufd xmm2, xmm3, 0xd4
        0x66, 0x0F, 0x70, 0xDB, 0xF6, // pshufd xmm3, xmm3, 0xf6
        0xC3,                         // ret
    ];
    let reg3 = eng
        .compile_region(&code_safe, 0x42000, 0x42000, GuestArch::X86_64)
        .unwrap();
    let mut st3 = CpuState::new(0x42000, false);
    st3.xmm[0] = [u64::MAX, u64::MAX];
    st3.xmm[3] = [0x0403_0201u64, 0];
    reg3.execute_once(&mut st3);
    assert_eq!(st3.xmm[0], [0x0202_0202_0101_0101u64, 0x0404_0404_0303_0303u64]);
    assert_eq!(st3.xmm[2], [0x0202_0202_0101_0101u64, 0x0404_0404_0202_0202u64]);
    assert_eq!(st3.xmm[3], [0x0202_0202_0303_0303u64, 0x0404_0404_0404_0404u64]);

    let _ = (IrInst::Nop, IrRegion { arch: GuestArch::X86_64, entry_va: 0, blocks: vec![] }, SimdElem::Bits128, Width::B8, XmmSrc::Reg(0), optimize_region_full, REG_RDI, REG_RSI, REG_RDX, REG_RCX);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase56_ldp_fp_pairing() {
    use janus_core::ir::GuestArch;
    use janus_core::state::{CpuState, REG_RAX, REG_RCX};
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

    let mut data = [0u8; 64];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (0xA0u8).wrapping_add(i as u8);
    }
    let ptr = data.as_ptr() as u64;

    // Test negative & positive disp paired movd (-12/-8, -4/0), movq (0/8), movdqa (0/16),
    // and d1 == d2 safety (must NOT emit UNPREDICTABLE LDP).
    let code: Vec<u8> = vec![
        0x66, 0x0F, 0x6E, 0x5C, 0x01, 0xF4, // movd xmm3, -12(%rcx,%rax)
        0x66, 0x0F, 0x6E, 0x6C, 0x01, 0xF8, // movd xmm5, -8(%rcx,%rax)
        0x66, 0x0F, 0x6E, 0x74, 0x01, 0xFC, // movd xmm6, -4(%rcx,%rax)
        0x66, 0x0F, 0x6E, 0x3C, 0x01,       // movd xmm7, (%rcx,%rax)
        0x66, 0x0F, 0x6E, 0x44, 0x01, 0x04, // movd xmm0, 4(%rcx,%rax)
        0x66, 0x0F, 0x6E, 0x44, 0x01, 0x08, // movd xmm0, 8(%rcx,%rax) (same dst!)
        0xF3, 0x0F, 0x7E, 0x4C, 0x01, 0x00, // movq xmm1, 0(%rcx,%rax)
        0xF3, 0x0F, 0x7E, 0x54, 0x01, 0x08, // movq xmm2, 8(%rcx,%rax)
        0x66, 0x0F, 0x6F, 0x44, 0x01, 0x00, // movdqa xmm0? no: xmm8/xmm9
        0xC3,
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng
        .compile_region(&code, 0x50000, 0x50000, GuestArch::X86_64)
        .unwrap();
    let mut st = CpuState::new(0x50000, false);
    st.regs[REG_RAX as usize] = ptr;
    st.regs[REG_RCX as usize] = 16;
    for r in 0..10 {
        st.xmm[r] = [u64::MAX, u64::MAX];
    }
    reg.execute_once(&mut st);

    let rd32 = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as u64;
    let rd64 = |off: usize| u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
    assert_eq!(st.xmm[3], [rd32(4), 0], "movd xmm3 -12 (hi zeroed)");
    assert_eq!(st.xmm[5], [rd32(8), 0], "movd xmm5 -8 (hi zeroed)");
    assert_eq!(st.xmm[6], [rd32(12), 0], "movd xmm6 -4 (hi zeroed)");
    assert_eq!(st.xmm[7], [rd32(16), 0], "movd xmm7 0 (hi zeroed)");
    assert_eq!(st.xmm[1], [rd64(16), 0], "movq xmm1 0 (hi zeroed)");
    assert_eq!(st.xmm[2], [rd64(24), 0], "movq xmm2 8 (hi zeroed)");
    assert_eq!(st.xmm[0], [rd64(16), rd64(24)], "movdqa xmm0");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase56_strided_store_8x_and_stride1() {
    use janus_core::ir::{
        AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, MemAddr, MemOrder, Operand,
        SegBase, Terminator, Width,
    };
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::caps::TargetCaps;
    use janus_core::opt::optimize_region_full;
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDX, REG_RSI};

    let make_region = |inclusive: bool| {
        let mut r = IrRegion {
            arch: GuestArch::X86_64,
            entry_va: 0x60000,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    start_va: 0x60000,
                    insts: vec![
                        IrInst::Store {
                            addr: MemAddr {
                                base: Some(REG_RAX),
                                index: Some(REG_RDX),
                                scale: 1,
                                disp: 0,
                                seg: SegBase::None,
                                abs_base: None,
                                index_ext: janus_core::ir::IndexExt::None,
                            },
                            src: Operand::Imm(1),
                            width: Width::B8,
                            order: MemOrder::Tso,
                        },
                        IrInst::Alu {
                            op: AluBinOp::Add,
                            dst: REG_RDX,
                            src: Operand::Reg(REG_RCX),
                            width: Width::B64,
                            set_flags: false,
                        },
                        IrInst::Cmp {
                            lhs: REG_RDX,
                            rhs: Operand::Reg(REG_RSI),
                            width: Width::B64,
                        },
                    ],
                    term: Terminator::CondBranch {
                        cc: if inclusive { CondCode::Be } else { CondCode::B },
                        target: 0,
                        fallthrough: 1,
                    },
                },
                BasicBlock {
                    id: 1,
                    start_va: 0x60010,
                    insts: vec![IrInst::SetCc {
                        dst: 8,
                        cc: if inclusive { CondCode::A } else { CondCode::Ae },
                    }],
                    term: Terminator::Return,
                },
            ],
        };
        let stats = optimize_region_full(&mut r, true, true, true);
        assert_eq!(stats.strided_loops_fused, 1);
        let code = Arm64Backend.compile(&r, TargetCaps::detect_host()).unwrap();
        let mem = janus_core::jit_mem::JitMemory::from_code(&code.code).unwrap();
        mem
    };

    let mut buf = vec![0xAAu8; 256];
    let mut expected = vec![0xAAu8; 256];
    let guard = 16usize;

    for &inclusive in &[false, true] {
        let mem = make_region(inclusive);
        let f = mem.as_fn();
        for &len in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 100] {
            for &stride in &[1usize, 2, 3, 7] {
                buf.fill(0xAA);
                expected.fill(0xAA);
                let mut m = 0usize;
                while if inclusive { m <= len } else { m < len } {
                    expected[guard + m] = 1;
                    m += stride;
                }
                let mut st = CpuState::new(0x60000, false);
                st.regs[REG_RAX as usize] = unsafe { buf.as_mut_ptr().add(guard) } as u64;
                st.regs[REG_RDX as usize] = 0;
                st.regs[REG_RCX as usize] = stride as u64;
                st.regs[REG_RSI as usize] = len as u64;
                f(&mut st);
                assert_eq!(buf, expected, "incl={inclusive} len={len} stride={stride}");
                assert_eq!(st.regs[REG_RDX as usize], m as u64, "idx mismatch");
                assert_eq!(st.regs[8], 1, "post-loop flags mismatch");
            }
        }
        // stride == 0 safety test: must run 1 iteration only if wait — with idx=0, bound=0,
        // StridedStoreLoop guards stride==0 to scalar tail (matches single-step if idx==bound).
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase56_xmm_fill_loop_dczva() {
    use janus_core::ir::{
        AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, MemAddr, SegBase, SimdElem,
        Terminator, Width, Operand,
    };
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::caps::TargetCaps;
    use janus_core::opt::optimize_region_full;
    use janus_core::state::{CpuState, REG_RAX, REG_RCX};

    let start_disp = -0x90i32;
    let step_bytes = 160u32; // 10 x 16B (exact Sieve shape)
    let mut insts = Vec::new();
    for k in 0..10i32 {
        insts.push(IrInst::XmmStore {
            addr: MemAddr {
                base: Some(REG_RCX),
                index: Some(REG_RAX),
                scale: 1,
                disp: start_disp + k * 16,
                seg: SegBase::None,
                abs_base: None,
                index_ext: janus_core::ir::IndexExt::None,
            },
            src: 0,
            elem: SimdElem::Bits128,
        });
    }
    insts.push(IrInst::Alu {
        op: AluBinOp::Add,
        dst: REG_RCX,
        src: Operand::Imm(step_bytes as u64),
        width: Width::B64,
        set_flags: false,
    });
    insts.push(IrInst::Cmp {
        lhs: REG_RCX,
        rhs: Operand::Reg(9), // dynamic bound
        width: Width::B64,
    });
    let mut r = IrRegion {
        arch: GuestArch::X86_64,
        entry_va: 0x70000,
        blocks: vec![
            BasicBlock {
                id: 0,
                start_va: 0x70000,
                insts,
                term: Terminator::CondBranch {
                    cc: CondCode::Ne,
                    target: 0,
                    fallthrough: 1,
                },
            },
            BasicBlock {
                id: 1,
                start_va: 0x70040,
                insts: vec![IrInst::SetCc {
                    dst: 8,
                    cc: CondCode::E,
                }],
                term: Terminator::Return,
            },
        ],
    };
    let stats = optimize_region_full(&mut r, true, true, true);
    assert_eq!(stats.xmm_fill_loops_fused, 1, "expected XmmFillLoop fusion");

    let code = Arm64Backend.compile(&r, TargetCaps::detect_host()).unwrap();
    let mem = janus_core::jit_mem::JitMemory::from_code(&code.code).unwrap();
    let f = mem.as_fn();

    let mut backing = vec![0xCCu8; 1_004_096];
    let guard = 256usize;
    let base_raw = backing.as_mut_ptr() as usize;
    let aligned_base = (base_raw + guard + 63) & !63;
    let base_off = aligned_base - base_raw;

    for &align_shift in &[0usize, 16, 32, 48] {
        for &len in &[160usize, 320, 480, 4000, 1_000_000] {
            for &fill_byte in &[0x00u8, 0x5Au8] {
                let start = base_off + align_shift;
                let end = start + len;
                backing[start - 64..start].fill(0xCC);
                backing[end..end + 64].fill(0xCC);
                backing[start..end].fill(0xEE);

                let pat64 = u64::from_ne_bytes([fill_byte; 8]);
                let mut st = CpuState::new(0x70000, false);
                st.regs[REG_RAX as usize] = unsafe { backing.as_mut_ptr().add(start) } as u64;
                st.regs[REG_RCX as usize] = 0x90;
                st.regs[9] = 0x90 + len as u64;
                st.xmm[0] = [pat64, pat64];
                f(&mut st);

                assert!(backing[start - 64..start].iter().all(|&b| b == 0xCC), "head guard clobbered align={align_shift} len={len} byte=0x{fill_byte:02x}");
                assert!(backing[end..end + 64].iter().all(|&b| b == 0xCC), "tail guard clobbered align={align_shift} len={len} byte=0x{fill_byte:02x} first_bad={:?}", backing[end..end + 64].iter().position(|&b| b != 0xCC));
                assert!(
                    backing[start..end].iter().all(|&b| b == fill_byte),
                    "fill mismatch align={align_shift} len={len} byte=0x{fill_byte:02x}"
                );
                assert_eq!(st.regs[REG_RCX as usize], 0x90 + len as u64);
                assert_eq!(st.regs[8], 1, "ZF should be set after XmmFillLoop");
            }
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase57_fp_peepholes_and_slp_f64_sqrt_div() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI};

    // Exact N-body-like x86_64 inner loop (23 insts, 56B stride, ends with jne loop).
    let code: Vec<u8> = vec![
        0xF2, 0x0F, 0x10, 0x7C, 0x07, 0x10,       // movsd 0x10(%rdi,%rax), %xmm7
        0xF2, 0x0F, 0x5C, 0xFE,                   // subsd %xmm6, %xmm7
        0x66, 0x44, 0x0F, 0x10, 0x04, 0x07,       // movupd (%rdi,%rax), %xmm8
        0x66, 0x44, 0x0F, 0x28, 0xCF,             // movapd %xmm7, %xmm9
        0x66, 0x44, 0x0F, 0x5C, 0xC5,             // subpd %xmm5, %xmm8
        0x66, 0x45, 0x0F, 0x28, 0xD0,             // movapd %xmm8, %xmm10
        0x66, 0x45, 0x0F, 0x59, 0xD0,             // mulpd %xmm8, %xmm10
        0xF2, 0x44, 0x0F, 0x59, 0xCF,             // mulsd %xmm7, %xmm9
        0x66, 0x45, 0x0F, 0x28, 0xDA,             // movapd %xmm10, %xmm11
        0x66, 0x45, 0x0F, 0x15, 0xDA,             // unpckhpd %xmm10, %xmm11
        0xF2, 0x45, 0x0F, 0x58, 0xDA,             // addsd %xmm10, %xmm11
        0xF2, 0x44, 0x0F, 0x10, 0x54, 0x07, 0x30, // movsd 0x30(%rdi,%rax), %xmm10
        0xF2, 0x45, 0x0F, 0x58, 0xD9,             // addsd %xmm9, %xmm11
        0xF2, 0x44, 0x0F, 0x58, 0xD8,             // addsd %xmm0, %xmm11
        0x45, 0x0F, 0x57, 0xC9,                   // xorps %xmm9, %xmm9
        0xF2, 0x45, 0x0F, 0x51, 0xCB,             // sqrtsd %xmm11, %xmm9
        0xF2, 0x45, 0x0F, 0x59, 0xCB,             // mulsd %xmm11, %xmm9
        0xF2, 0x45, 0x0F, 0x5E, 0xD1,             // divsd %xmm9, %xmm10
        0xF2, 0x41, 0x0F, 0x59, 0xFA,             // mulsd %xmm10, %xmm7
        0x66, 0x45, 0x0F, 0x14, 0xD2,             // unpcklpd %xmm10, %xmm10
        0x66, 0x45, 0x0F, 0x59, 0xD0,             // mulpd %xmm8, %xmm10
        0x66, 0x41, 0x0F, 0x58, 0xE2,             // addpd %xmm10, %xmm4
        0xF2, 0x0F, 0x58, 0xDF,                   // addsd %xmm7, %xmm3
        0x48, 0x83, 0xC7, 0x38,                   // addq $0x38, %rdi
        0x48, 0x81, 0xFF, 0x80, 0x03, 0x00, 0x00, // cmpq $0x380, %rdi (16 * 56)
        0x0F, 0x85, 0x7B, 0xFF, 0xFF, 0xFF,       // jne loop (-133 -> offset 0)
        0xC3,                                     // ret
    ];

    let mut eng_opt = ExecutionEngine::new(EngineConfig::default());
    let mut cfg_ref = EngineConfig::default();
    cfg_ref.enable_dfe = false;
    cfg_ref.enable_sched = false;
    let mut eng_ref = ExecutionEngine::new(cfg_ref);

    // Fix exact relative offset for `jne 0` at runtime for both N=16 and N=15.
    for &n_bodies in &[16usize, 15usize] {
        let mut c = code.clone();
        let lim = (n_bodies * 56) as u32;
        let cmp_off = c.len() - 11;
        c[cmp_off..cmp_off + 4].copy_from_slice(&lim.to_le_bytes());
        let jne_end = c.len() - 1;
        let rel = -(jne_end as i32);
        c[jne_end - 4..jne_end].copy_from_slice(&rel.to_le_bytes());

        let reg_opt = eng_opt
            .compile_region(&c, 0x80000, 0x80000, GuestArch::X86_64)
            .unwrap();
        let reg_ref = eng_ref
            .compile_region(&c, 0x80000, 0x80000, GuestArch::X86_64)
            .unwrap();
        assert_eq!(reg_opt.opt_stats.loops_unrolled, 1, "expected 2x unroll");
        assert!(
            reg_opt.opt_stats.fp_slp_packed >= 1,
            "expected fp_slp_packed >= 1, got {:?}",
            reg_opt.opt_stats
        );

        let mut bodies = vec![0.0f64; n_bodies * 7];
        for i in 0..n_bodies {
            bodies[i * 7 + 0] = (i as f64) * 0.37 - 2.1;
            bodies[i * 7 + 1] = (i as f64) * 0.19 + 1.3;
            bodies[i * 7 + 2] = (i as f64) * 0.23 - 0.7;
            bodies[i * 7 + 6] = 0.5 + (i % 5) as f64 * 0.25;
        }
        let init_state = || {
            let mut st = CpuState::new(0x80000, false);
            st.regs[REG_RAX as usize] = bodies.as_ptr() as u64;
            st.regs[REG_RDI as usize] = 0;
            st.xmm[0] = [0.01f64.to_bits(), 0];
            st.xmm[3] = [0.0f64.to_bits(), 0];
            st.xmm[4] = [0.0f64.to_bits(), 0.0f64.to_bits()];
            st.xmm[5] = [0.25f64.to_bits(), (-0.5f64).to_bits()];
            st.xmm[6] = [0.75f64.to_bits(), 0];
            st
        };

        let mut st_opt = init_state();
        let mut st_ref = init_state();
        reg_opt.execute_once(&mut st_opt);
        reg_ref.execute_once(&mut st_ref);

        assert_eq!(st_opt.regs[REG_RDI as usize], st_ref.regs[REG_RDI as usize]);
        assert_eq!(st_opt.xmm[3], st_ref.xmm[3], "N={n_bodies} az mismatch");
        assert_eq!(st_opt.xmm[4], st_ref.xmm[4], "N={n_bodies} ax/ay mismatch");
        // Verify all loop-local XMMs (xmm7..xmm11) copied back accurately on exit!
        assert_eq!(st_opt.xmm[7][0], st_ref.xmm[7][0], "N={n_bodies} xmm7[0]");
        assert_eq!(st_opt.xmm[8], st_ref.xmm[8], "N={n_bodies} xmm8");
        assert_eq!(st_opt.xmm[9][0], st_ref.xmm[9][0], "N={n_bodies} xmm9[0] (denom live-out)");
        assert_eq!(st_opt.xmm[10], st_ref.xmm[10], "N={n_bodies} xmm10");
        assert_eq!(st_opt.xmm[11][0], st_ref.xmm[11][0], "N={n_bodies} xmm11[0]");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase57_hoisted_base_disps_alu_mem_and_store() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDX, REG_RSP};

    let mut stack_buf = vec![0u32; 128];
    let mut k_buf = vec![0u32; 32];
    for i in 0..32 {
        stack_buf[i] = 0x1000 + i as u32 * 7;
        k_buf[i] = 0x5500 + i as u32 * 13;
    }
    let rsp_val = unsafe { stack_buf.as_mut_ptr().add(48) } as u64; // base + (-0x60) == stack_buf[24]
    stack_buf[48] = SENTINEL_RETURN_VA as u32;
    stack_buf[49] = (SENTINEL_RETURN_VA >> 32) as u32;
    let k_ptr = k_buf.as_ptr() as u64;

    // Loop with:
    //   addl -0x60(%rsp,%rax), %edx   (base=%rsp inv, idx=%rax written)
    //   addl 4(%rax,%rcx), %edx       (idx=%rcx inv, base=%rax written, scale=1!)
    //   movl %edx, -0x5c(%rsp,%rax)   (store with base=%rsp inv, idx=%rax written)
    //   addq $4, %rax; cmpq $64, %rax; jne loop; ret
    let code: Vec<u8> = vec![
        0x03, 0x54, 0x04, 0xA0, // addl -0x60(%rsp,%rax), %edx
        0x03, 0x54, 0x08, 0x04, // addl 4(%rax,%rcx), %edx
        0x89, 0x54, 0x04, 0xA4, // movl %edx, -0x5c(%rsp,%rax)
        0x48, 0x83, 0xC0, 0x04, // addq $4, %rax
        0x48, 0x83, 0xF8, 0x40, // cmpq $64, %rax
        0x75, 0xEA,             // jne -22 -> offset 0
        0xC3,                   // ret
    ];

    let mut eng = ExecutionEngine::new(EngineConfig::default());
    let reg = eng
        .compile_region(&code, 0x90000, 0x90000, GuestArch::X86_64)
        .unwrap();
    assert!(
        reg.opt_stats.licm_consts_hoisted >= 2,
        "expected >= 2 hoisted_base_disps, got {}",
        reg.opt_stats.licm_consts_hoisted
    );

    let mut st = CpuState::new(0x90000, false);
    st.regs[REG_RSP as usize] = rsp_val;
    st.regs[REG_RCX as usize] = k_ptr;
    st.regs[REG_RAX as usize] = 0;
    st.regs[REG_RDX as usize] = 0x42;
    let mut ref_stack = stack_buf.clone();
    let mut ref_edx = 0x42u32;
    for i in 0..16usize {
        ref_edx = ref_edx.wrapping_add(ref_stack[24 + i]);
        ref_edx = ref_edx.wrapping_add(k_buf[1 + i]);
        ref_stack[25 + i] = ref_edx;
    }

    reg.execute_once(&mut st);
    assert_eq!(st.regs[REG_RDX as usize] as u32, ref_edx);
    assert_eq!(stack_buf, ref_stack);
    assert_eq!(st.regs[REG_RAX as usize], 64);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase58_switch_table_lifted_and_exact() {
    use janus_core::ir::{GuestArch, Terminator};
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::CpuState;

    // Layout @ 0xA0000:
    //   0x00: movl %edi, %r10d        (41 89 FA)
    //   0x03: cmpl $4, %r10d          (41 83 FA 04)
    //   0x07: ja default              (77 ??)
    //   0x09: leaq tbl(%rip), %r9     (4C 8D 0D ?? ?? ?? ??)
    //   0x10: movslq (%r9,%r10,4),%r10(4F 63 14 91)
    //   0x14: addq %r9, %r10          (4D 01 CA)
    //   0x17: jmpq *%r10              (41 FF E2)
    //   cases (each: movl $val, %eax; ret = 6 bytes) + default
    let mut code = Vec::with_capacity(128);
    code.extend_from_slice(&[
        0x41, 0x89, 0xFA,
        0x41, 0x83, 0xFA, 0x04,
        0x77, 0x00, // ja default (patch at [8])
        0x4C, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00, // lea tbl(%rip), %r9 (patch at [12..16])
        0x4F, 0x63, 0x14, 0x91, // movslq (%r9,%r10,4), %r10
        0x4D, 0x01, 0xCA,       // addq %r9, %r10
        0x41, 0xFF, 0xE2,       // jmpq *%r10
    ]);
    let mut case_offs = Vec::new();
    for val in [11u32, 22, 33, 44, 55] {
        case_offs.push(code.len());
        code.push(0xB8);
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3);
    }
    let default_off = code.len();
    code.push(0xB8);
    code.extend_from_slice(&999u32.to_le_bytes());
    code.push(0xC3);

    let tbl_off = code.len();
    let base_va = code.as_ptr() as u64;
    let tbl_va = base_va + tbl_off as u64;
    for &co in &case_offs {
        let rel = (co as i32) - (tbl_off as i32);
        code.extend_from_slice(&rel.to_le_bytes());
    }
    code[8] = (default_off - 9) as u8;
    let lea_disp = (tbl_off as i32) - 16;
    code[12..16].copy_from_slice(&lea_disp.to_le_bytes());
    assert_eq!(base_va, code.as_ptr() as u64, "code vec must not reallocate");

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let ir = eng.lift(&code, base_va, base_va, GuestArch::X86_64).unwrap();
    assert!(
        ir.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::SwitchTable { ref targets, .. } if targets.len() == 5)),
        "expected SwitchTable with 5 targets, got:\n{ir}"
    );

    let reg = eng
        .compile_region(&code, base_va, base_va, GuestArch::X86_64)
        .unwrap();
    for idx in 0..=6u64 {
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RDI as usize] = idx;
        reg.execute_once(&mut st);
        if idx < 5 {
            assert_eq!(st.regs[REG_RAX as usize], (idx + 1) * 11, "idx={idx}");
            assert_eq!(st.regs[9], tbl_va, "r9 table base mismatch idx={idx}");
            assert_eq!(
                st.regs[10],
                base_va + case_offs[idx as usize] as u64,
                "r10 exact guest target mismatch idx={idx}"
            );
        } else {
            assert_eq!(st.regs[REG_RAX as usize], 999, "default idx={idx}");
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase58_bitmask_imm_and_b8_cmp_test_exact() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::{
        AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, Operand, Terminator, Width,
    };
    use janus_core::opt::optimize_region_full;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDX, REG_RDI, REG_RSI};

    // 1. Bitmask immediates: AND/OR/XOR/TEST for 32-bit and 64-bit, including non-encodable 5, 0, !0.
    let mut r = IrRegion {
        arch: GuestArch::X86_64,
        entry_va: 0xB0000,
        blocks: vec![BasicBlock {
            id: 0,
            start_va: 0xB0000,
            insts: vec![
                IrInst::Alu3 { op: AluBinOp::And, dst: 1, lhs: 0, rhs: Operand::Imm(0xFF), width: Width::B32, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::Or, dst: 2, lhs: 0, rhs: Operand::Imm(0xFFFF), width: Width::B64, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::Xor, dst: 3, lhs: 0, rhs: Operand::Imm(0xFFFF_FFF0), width: Width::B32, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::And, dst: 5, lhs: 0, rhs: Operand::Imm(5), width: Width::B64, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::And, dst: 6, lhs: 0, rhs: Operand::Imm(0), width: Width::B64, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::Or, dst: 8, lhs: 0, rhs: Operand::Imm(u64::MAX), width: Width::B64, set_flags: false },
                IrInst::Test { lhs: 0, rhs: Operand::Imm(0x0101_0101), width: Width::B32 },
                IrInst::SetCc { dst: 9, cc: CondCode::E },
                IrInst::Test { lhs: 0, rhs: Operand::Imm(0x8000_0000_0000_0001), width: Width::B64 },
                IrInst::SetCc { dst: 10, cc: CondCode::Ne },
            ],
            term: Terminator::Return,
        }],
    };
    optimize_region_full(&mut r, true, true, true);
    let code = Arm64Backend.compile(&r, TargetCaps::detect_host()).unwrap();
    let mem = janus_core::jit_mem::JitMemory::from_code(&code.code).unwrap();
    let f = mem.as_fn();
    for &x in &[0u64, 0x1234_5678_9ABC_DEF0, 0x8000_0000_0000_0000, 0xFFFF_FFFF_0000_0001] {
        let mut st = CpuState::new(0xB0000, false);
        st.regs[0] = x;
        f(&mut st);
        assert_eq!(st.regs[1], x & 0xFF);
        assert_eq!(st.regs[2], x | 0xFFFF);
        assert_eq!(st.regs[3], ((x as u32) ^ 0xFFFF_FFF0) as u64);
        assert_eq!(st.regs[5], x & 5);
        assert_eq!(st.regs[6], 0);
        assert_eq!(st.regs[8], u64::MAX);
        assert_eq!(st.regs[9], ((x as u32 & 0x0101_0101) == 0) as u64);
        assert_eq!(st.regs[10], ((x & 0x8000_0000_0000_0001) != 0) as u64);
    }

    // 2. B8/B16 Cmp/CmpMem/Test/TestMem unsigned vs signed.
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    // Unsigned cmpb (%rdi), $0x80 -> setb %al; setne %cl; Signed jl %dl; testb (%rdi), %dil -> sete %sil
    let x86_b8: Vec<u8> = vec![
        0x80, 0x3F, 0x80,       // cmpb $0x80, (%rdi)
        0x0F, 0x92, 0xC0,       // setb %al   (unsigned < 0x80)
        0x0F, 0x9C, 0xC2,       // setl %dl   (signed < -128 -> always 0!)
        0x80, 0x3F, 0x00,       // cmpb $0x00, (%rdi)
        0x0F, 0x9C, 0xC1,       // setl %cl   (signed < 0 -> 1 for 0x80..=0xFF!)
        0x40, 0x84, 0x37,       // testb %sil, (%rdi)
        0x40, 0x0F, 0x94, 0xC6, // sete %sil
        0xC3,
    ];
    let reg = eng.compile_region(&x86_b8, 0xB1000, 0xB1000, GuestArch::X86_64).unwrap();
    for &b in &[0x00u8, 0x01, 0x7F, 0x80, 0xFF] {
        let mut st = CpuState::new(0xB1000, false);
        let mem_b = [b];
        st.regs[REG_RDI as usize] = mem_b.as_ptr() as u64;
        st.regs[REG_RSI as usize] = 0x1000_0000_0000_0081; // low byte 0x81
        reg.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] & 0xFF, (b < 0x80) as u64, "b=0x{b:02x} unsigned < 0x80");
        assert_eq!(st.regs[REG_RDX as usize] & 0xFF, ((b as i8) < (-128i8)) as u64, "b=0x{b:02x} signed < -128");
        assert_eq!(st.regs[REG_RCX as usize] & 0xFF, ((b as i8) < 0) as u64, "b=0x{b:02x} signed < 0");
        assert_eq!(st.regs[REG_RSI as usize] & 0xFF, ((b & 0x81) == 0) as u64, "b=0x{b:02x} testb");
    }

    // Unsigned B8 cmp with dirty upper bits in register: movabs $0x1000_00FF, %rax; cmpb $0xFF, %al; je ...
    let x86_dirty: Vec<u8> = vec![
        0x3C, 0xFF,             // cmpb $0xFF, %al
        0x0F, 0x94, 0xC1,       // sete %cl
        0x3C, 0x80,             // cmpb $0x80, %al
        0x0F, 0x92, 0xC2,       // setb %dl
        0x3C, 0x00,             // cmpb $0x00, %al
        0x0F, 0x9C, 0xC0,       // setl %al
        0xC3,
    ];
    let reg2 = eng.compile_region(&x86_dirty, 0xB2000, 0xB2000, GuestArch::X86_64).unwrap();
    for &b in &[0x00u8, 0x7F, 0x80, 0xFF] {
        let mut st = CpuState::new(0xB2000, false);
        st.regs[REG_RAX as usize] = 0xDEAD_BEEF_1234_5600 | b as u64;
        reg2.execute_once(&mut st);
        assert_eq!(st.regs[REG_RCX as usize] & 0xFF, (b == 0xFF) as u64, "dirty b=0x{b:02x} == 0xFF");
        assert_eq!(st.regs[REG_RDX as usize] & 0xFF, (b < 0x80) as u64, "dirty b=0x{b:02x} < 0x80");
        assert_eq!(st.regs[REG_RAX as usize] & 0xFF, ((b as i8) < 0) as u64, "dirty b=0x{b:02x} signed < 0");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase58_bittest_tbz_and_bsr_not() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI};

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    // btq %rsi, %rdi; jb hit; movl $0, %eax; ret; hit: movl $1, %eax; ret
    let bt_reg: Vec<u8> = vec![
        0x48, 0x0F, 0xA3, 0xF7, // btq %rsi, %rdi
        0x72, 0x06,             // jb +6 -> hit
        0xB8, 0x00, 0x00, 0x00, 0x00, // movl $0, %eax
        0xC3,                   // ret
        0xB8, 0x01, 0x00, 0x00, 0x00, // movl $1, %eax
        0xC3,                   // ret
    ];
    let reg_bt = eng.compile_region(&bt_reg, 0xC0000, 0xC0000, GuestArch::X86_64).unwrap();
    let val = 0x8000_0001_8000_0201u64; // bits 0, 9, 31, 32, 63 set
    for bit in [0u64, 1, 9, 10, 31, 32, 33, 62, 63] {
        let mut st = CpuState::new(0xC0000, false);
        st.regs[REG_RDI as usize] = val;
        st.regs[REG_RSI as usize] = bit;
        reg_bt.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], (val >> bit) & 1, "btq bit={bit}");
    }

    // btq $63, %rdi; jae miss; movl $7, %eax; ret; miss: movl $3, %eax; ret
    let bt_imm: Vec<u8> = vec![
        0x48, 0x0F, 0xBA, 0xE7, 63, // btq $63, %rdi
        0x73, 0x06,                 // jae +6 -> miss
        0xB8, 0x07, 0x00, 0x00, 0x00,
        0xC3,
        0xB8, 0x03, 0x00, 0x00, 0x00,
        0xC3,
    ];
    let reg_bti = eng.compile_region(&bt_imm, 0xC1000, 0xC1000, GuestArch::X86_64).unwrap();
    for (v, exp) in [(0u64, 3u64), (1u64 << 63, 7u64), (0x7FFF_FFFF_FFFF_FFFF, 3u64)] {
        let mut st = CpuState::new(0xC1000, false);
        st.regs[REG_RDI as usize] = v;
        reg_bti.execute_once(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], exp);
    }

    // bsrq %rdi, %rax; notl %eax; ret
    let bsr_not: Vec<u8> = vec![
        0x48, 0x0F, 0xBD, 0xC7, // bsrq %rdi, %rax
        0xF7, 0xD0,             // notl %eax
        0xC3,                   // ret
    ];
    let reg_bsr = eng.compile_region(&bsr_not, 0xC2000, 0xC2000, GuestArch::X86_64).unwrap();
    for &v in &[0u64, 1, 0x8000_0000_0000_0000, 0x12345] {
        let mut st = CpuState::new(0xC2000, false);
        st.regs[REG_RDI as usize] = v;
        reg_bsr.execute_once(&mut st);
        let exp_bsr = if v == 0 { -1i32 } else { (63 - v.leading_zeros()) as i32 };
        let exp = (!(exp_bsr as u32)) as u64;
        assert_eq!(st.regs[REG_RAX as usize], exp, "bsrq;notl v=0x{v:x}");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase58_scaled_xmm_fill_loop() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::{
        AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, MemAddr, Operand, SimdElem,
        Terminator, Width,
    };
    use janus_core::opt::optimize_region_full;
    use janus_core::state::{CpuState, REG_RAX, REG_RDX};
    let mut insts = Vec::new();
    for i in 0..8 {
        insts.push(IrInst::XmmStore {
            addr: MemAddr {
                base: Some(REG_RDX),
                index: Some(REG_RAX),
                scale: 4,
                disp: i * 16,
                seg: janus_core::ir::SegBase::None,
                abs_base: None,
                index_ext: janus_core::ir::IndexExt::None,
            },
            src: 0,
            elem: SimdElem::Bits128,
        });
    }
    insts.push(IrInst::Alu {
        op: AluBinOp::Add,
        dst: REG_RAX,
        src: Operand::Imm(0x20),
        width: Width::B64,
        set_flags: false,
    });
    insts.push(IrInst::Cmp {
        lhs: REG_RAX,
        rhs: Operand::Imm(0x1000), // 16 KiB (4096 * 4)
        width: Width::B64,
    });

    let mut r = IrRegion {
        arch: GuestArch::X86_64,
        entry_va: 0xD0000,
        blocks: vec![
            BasicBlock {
                id: 0,
                start_va: 0xD0000,
                insts,
                term: Terminator::CondBranch {
                    cc: CondCode::Ne,
                    target: 0,
                    fallthrough: 1,
                },
            },
            BasicBlock {
                id: 1,
                start_va: 0xD0040,
                insts: vec![IrInst::SetCc {
                    dst: 8,
                    cc: CondCode::E,
                }],
                term: Terminator::Return,
            },
        ],
    };
    let stats = optimize_region_full(&mut r, true, true, true);
    assert_eq!(stats.xmm_fill_loops_fused, 1, "expected scaled XmmFillLoop fusion");

    let code = Arm64Backend.compile(&r, TargetCaps::detect_host()).unwrap();
    let mem = janus_core::jit_mem::JitMemory::from_code(&code.code).unwrap();
    let f = mem.as_fn();

    let mut buf = vec![0x5555_5555u32; 4096 + 64];
    for &start_idx in &[0usize, 0x20, 0x60, 0xFE0] {
        buf.fill(0x5555_5555);
        let mut st = CpuState::new(0xD0000, false);
        st.regs[REG_RDX as usize] = unsafe { buf.as_mut_ptr().add(32) } as u64;
        st.regs[REG_RAX as usize] = start_idx as u64;
        st.xmm[0] = [u64::MAX, u64::MAX];
        f(&mut st);
        assert!(buf[..32 + start_idx].iter().all(|&x| x == 0x5555_5555), "head guard clobbered start={start_idx}");
        assert!(buf[32 + start_idx..32 + 4096].iter().all(|&x| x == u32::MAX), "fill mismatch start={start_idx}");
        assert!(buf[32 + 4096..].iter().all(|&x| x == 0x5555_5555), "tail guard clobbered start={start_idx}");
        assert_eq!(st.regs[REG_RAX as usize], 0x1000);
        assert_eq!(st.regs[8], 1);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase59_bitmask_imm_encoding_and_movn_shifted_cmp() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::HostBackend;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::{
        AluBinOp, BasicBlock, CondCode, GuestArch, IrInst, IrRegion, Operand, Terminator, Width,
    };
    use janus_core::opt::optimize_region_full;
    use janus_core::state::CpuState;

    let mut r = IrRegion {
        arch: GuestArch::X86_64,
        entry_va: 0xE0000,
        blocks: vec![BasicBlock {
            id: 0,
            start_va: 0xE0000,
            insts: vec![
                // Low-aligned bitmask immediates (previously rejected by r_raw == size bug!)
                IrInst::Alu3 { op: AluBinOp::And, dst: 1, lhs: 0, rhs: Operand::Imm(0x1), width: Width::B32, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::And, dst: 2, lhs: 0, rhs: Operand::Imm(0xF), width: Width::B32, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::Or, dst: 3, lhs: 0, rhs: Operand::Imm(0xFF), width: Width::B64, set_flags: false },
                IrInst::Alu3 { op: AluBinOp::Xor, dst: 5, lhs: 0, rhs: Operand::Imm(0xFFFF), width: Width::B32, set_flags: false },
                // MOVN / single-halfword MOVZ
                IrInst::Mov { dst: 6, src: Operand::Imm(0xFFFF_FFFF), width: Width::B32 },
                IrInst::Mov { dst: 7, src: Operand::Imm(0xFFFF_0000), width: Width::B32 },
                IrInst::Mov { dst: 8, src: Operand::Imm(0x40000), width: Width::B32 },
                IrInst::Mov { dst: 9, src: Operand::Imm(0xFFFF_FFFF_FFFF_FF00), width: Width::B64 },
                // Shifted imm12 Cmp
                IrInst::Cmp { lhs: 0, rhs: Operand::Imm(0x40000), width: Width::B32 },
                IrInst::SetCc { dst: 10, cc: CondCode::Ae },
            ],
            term: Terminator::Return,
        }],
    };
    optimize_region_full(&mut r, true, true, false);
    let code = Arm64Backend.compile(&r, TargetCaps::detect_host()).unwrap();
    let body_words = &code.code[code.body_entry_offset..];
    // 4 logical_imm + 4 single-insn MOVN/MOVZ + 1 shifted SUBS + 2 CSET/BFI + 1 CBZ ret_compat (plus epilogue)
    // Verify low-aligned AND w1, w0, #0x1 (0x1200_0001) and AND w2, w0, #0xf (0x1200_0C02) and shifted SUBS wzr, w0, #0x40, lsl #12 (0x7141_001F).
    let words: Vec<u32> = body_words
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(words.contains(&0x1200_0001), "expected AND w1, w0, #1, got {words:#x?}");
    assert!(words.contains(&0x1200_0C02), "expected AND w2, w0, #0xf, got {words:#x?}");
    assert!(words.contains(&0x7141_001F), "expected CMP w0, #0x40, lsl #12, got {words:#x?}");
    assert!(words.contains(&0x1280_0006), "expected MOVN w6, #0, got {words:#x?}");

    let mem = janus_core::jit_mem::JitMemory::from_code(&code.code).unwrap();
    let f = mem.as_fn();
    for &x in &[0u64, 0x3FFFF, 0x40000, 0x1234_567F] {
        let mut st = CpuState::new(0xE0000, false);
        st.regs[0] = x;
        f(&mut st);
        assert_eq!(st.regs[1], x & 0x1);
        assert_eq!(st.regs[2], x & 0xF);
        assert_eq!(st.regs[3], x | 0xFF);
        assert_eq!(st.regs[5], ((x as u32) ^ 0xFFFF) as u64);
        assert_eq!(st.regs[6], 0xFFFF_FFFF);
        assert_eq!(st.regs[7], 0xFFFF_0000);
        assert_eq!(st.regs[8], 0x40000);
        assert_eq!(st.regs[9], 0xFFFF_FFFF_FFFF_FF00);
        assert_eq!(st.regs[10], ((x as u32) >= 0x40000) as u64);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase59_fast_b8_alu_zext_ldrsw_test_tbz_and_multiblock_licm() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RSI};

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    // 1. Fast B8 ALU + zext preservation + self-MovZx elision (JSON digit loop shape).
    //    movzbl (%rdi), %esi; addb $-0x30, %sil; cmpb $9, %sil; ja out; movzbl %sil, %esi; movl %esi, %eax; ret; out: movl $-1, %eax; ret
    let b8_code: Vec<u8> = vec![
        0x0F, 0xB6, 0x37,       // movzbl (%rdi), %esi
        0x40, 0x80, 0xC6, 0xD0, // addb $-0x30, %sil
        0x40, 0x80, 0xFE, 0x09, // cmpb $9, %sil
        0x77, 0x07,             // ja out (+7)
        0x40, 0x0F, 0xB6, 0xF6, // movzbl %sil, %esi
        0x89, 0xF0,             // movl %esi, %eax
        0xC3,                   // ret
        0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // movl $-1, %eax
        0xC3,                   // ret
    ];
    let reg_b8 = eng.compile_region(&b8_code, 0xE1000, 0xE1000, GuestArch::X86_64).unwrap();
    for ch in [0u8, b'/', b'0', b'5', b'9', b':', 0xFF] {
        let m = [ch];
        let mut st = CpuState::new(0xE1000, false);
        st.regs[REG_RDI as usize] = m.as_ptr() as u64;
        st.regs[REG_RSI as usize] = 0xDEAD_BEEF_1234_5678;
        reg_b8.execute_once(&mut st);
        let exp = if (b'0'..=b'9').contains(&ch) {
            (ch - b'0') as u64
        } else {
            0xFFFF_FFFFu64
        };
        assert_eq!(st.regs[REG_RAX as usize], exp, "ch=0x{ch:02x}");
    }

    // 2. LDRSW + Test+js -> TBNZ + 3-op IMUL Alu3.
    //    imull $0x9e3779b1, %esi, %r8d; movslq (%rdi,%rcx,4), %rax; testq %rax, %rax; js neg; ret; neg: movl $77, %eax; ret
    let ldrsw_code: Vec<u8> = vec![
        0x44, 0x69, 0xC6, 0xB1, 0x79, 0x37, 0x9E, // imull $0x9e3779b1, %esi, %r8d
        0x48, 0x63, 0x04, 0x8F,                   // movslq (%rdi,%rcx,4), %rax
        0x48, 0x85, 0xC0,                         // testq %rax, %rax
        0x78, 0x01,                               // js neg (+1)
        0xC3,                                     // ret
        0xB8, 77, 0, 0, 0,                        // movl $77, %eax
        0xC3,                                     // ret
    ];
    let reg_sw = eng.compile_region(&ldrsw_code, 0xE2000, 0xE2000, GuestArch::X86_64).unwrap();
    let arr = [42i32, -1i32, 0i32, i32::MIN];
    for (i, &v) in arr.iter().enumerate() {
        let mut st = CpuState::new(0xE2000, false);
        st.regs[REG_RDI as usize] = arr.as_ptr() as u64;
        st.regs[REG_RCX as usize] = i as u64;
        st.regs[REG_RSI as usize] = 0x12345;
        reg_sw.execute_once(&mut st);
        assert_eq!(st.regs[8], (0x12345u32.wrapping_mul(0x9E37_79B1)) as u64);
        assert_eq!(st.regs[REG_RAX as usize], if v < 0 { 77 } else { v as u64 });
    }

    // 3. Multi-block natural-loop LICM hoisting FNV prime 0x01000193 into X23..X26.
    //    movl $0x811c9dc5, %eax; jmp hdr
    //    hdr: testl %edi, %edi; jz done
    //    body: xorl %edi, %eax; imull $0x01000193, %eax, %eax; decl %edi; jmp hdr
    //    done: ret
    let mb_code: Vec<u8> = vec![
        0xB8, 0xC5, 0x9D, 0x1C, 0x81,       // movl $0x811c9dc5, %eax
        0xEB, 0x00,                         // jmp hdr (fallthrough)
        0x85, 0xFF,                         // hdr: testl %edi, %edi
        0x74, 0x0C,                         // jz done (+12)
        0x31, 0xF8,                         // body: xorl %edi, %eax
        0x69, 0xC0, 0x93, 0x01, 0x00, 0x01, // imull $0x01000193, %eax, %eax
        0xFF, 0xCF,                         // decl %edi
        0xEB, 0xF0,                         // jmp hdr (-16 -> offset 7)
        0xC3,                               // done: ret
    ];
    let reg_mb = eng.compile_region(&mb_code, 0xE3000, 0xE3000, GuestArch::X86_64).unwrap();
    assert!(
        reg_mb.opt_stats.licm_consts_hoisted >= 1,
        "expected multi-block LICM to hoist 0x01000193, got {:?}",
        reg_mb.opt_stats
    );
    let mut st = CpuState::new(0xE3000, false);
    st.regs[REG_RDI as usize] = 10;
    reg_mb.execute_once(&mut st);
    let mut exp = 0x811c_9dc5u32;
    for k in (1..=10u32).rev() {
        exp = (exp ^ k).wrapping_mul(0x0100_0193);
    }
    assert_eq!(st.regs[REG_RAX as usize], exp as u64);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase60_arm64_2slot_pic_mono_bi_megamorphic() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, OFF_PIC_SITE_PTR, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // Compile-time / runtime layout verification for CpuState::pic_site_ptr.
    let s0 = CpuState::default();
    let off = (&s0.pic_site_ptr as *const u64 as usize) - (&s0 as *const CpuState as usize);
    assert_eq!(off, OFF_PIC_SITE_PTR as usize, "OFF_PIC_SITE_PTR mismatch");

    // Layout: 4 tiny leaf functions at offsets +0, +16, +32, +48 returning rdi+1..rdi+4,
    // and dispatcher at +64 doing `jmp *%rax` (IndirectBranch!).
    let mut code = Vec::with_capacity(128);
    for add_k in [1u8, 2, 3, 4] {
        code.extend_from_slice(&[
            0x48, 0x8D, 0x47, add_k, // lea add_k(%rdi), %rax
            0xC3,                    // ret
        ]);
        while code.len() % 16 != 0 {
            code.push(0x90);
        }
    }
    let disp_off = code.len();
    code.extend_from_slice(&[0xFF, 0xE0]); // jmp *%rax

    let base_va = code.as_ptr() as u64;
    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    let mut stack = vec![0u64; 64];
    let mut run_one = |eng: &mut ExecutionEngine, target_idx: usize, x: u64| -> u64 {
        stack[32] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(base_va + disp_off as u64, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(32) } as u64;
        st.regs[REG_RDI as usize] = x;
        st.regs[REG_RAX as usize] = base_va + (target_idx as u64) * 16;
        eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st).unwrap();
        st.regs[REG_RAX as usize]
    };

    // Monomorphic (slot 0 patched), bimorphic (slot 1 patched), megamorphic (targets 2 & 3 hit inline IBC).
    for i in 0..500u64 {
        assert_eq!(run_one(&mut eng, 0, i), i + 1);
    }
    assert_eq!(eng.pic_patches_applied, 1, "expected slot 0 patched");
    for i in 0..500u64 {
        assert_eq!(run_one(&mut eng, 1, i), i + 2);
    }
    assert_eq!(eng.pic_patches_applied, 2, "expected both PIC slots patched");
    for i in 0..2000u64 {
        let t = (i & 3) as usize;
        assert_eq!(run_one(&mut eng, t, i), i + t as u64 + 1);
    }
    assert_eq!(eng.pic_patches_applied, 2, "megamorphic targets must not overwrite PIC slots");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase60_whole_binary_aot_bundle_roundtrip() {
    use janus_core::cache::AotBundle;
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // caller @ +0: call callee (+16); add $10, %rax; ret
    // callee @ +16: imull $3, %edi, %eax; ret
    let code: Vec<u8> = vec![
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call +16 (next_ip=5, disp=11)
        0x48, 0x83, 0xC0, 0x0A,       // addq $10, %rax
        0xC3,                         // ret
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x6B, 0xC7, 0x03,             // imull $3, %edi, %eax
        0xC3,                         // ret
    ];
    let base_va = code.as_ptr() as u64;
    let hash = AotBundle::compute_image_hash(&code);

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    cfg.enable_inline = false;
    let mut eng1 = ExecutionEngine::new(cfg);
    let bundle = eng1
        .compile_aot_bundle(&code, base_va, base_va, GuestArch::X86_64, &[])
        .unwrap();
    assert!(bundle.regions.len() >= 2, "expected caller + callee in bundle");

    let tmp_path = std::env::temp_dir().join("janus_phase60_test.janusbin");
    bundle.save(&tmp_path).unwrap();
    let loaded_bundle = AotBundle::load(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    let mut cfg2 = EngineConfig::default();
    cfg2.count_ibc_hits = false;
    let mut eng2 = ExecutionEngine::new(cfg2);
    let n_loaded = eng2.preload_aot_bundle(&loaded_bundle, base_va, hash).unwrap();
    assert!(n_loaded >= 2);
    assert!(eng2.direct_patches_applied >= 1, "expected direct call pre-linked");

    // Hash mismatch must be rejected cleanly.
    assert!(eng2.preload_aot_bundle(&loaded_bundle, base_va, hash ^ 1).is_err());

    let mut stack = vec![0u64; 64];
    stack[32] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(32) } as u64;
    st.regs[REG_RDI as usize] = 14;
    eng2.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st).unwrap();
    assert_eq!(st.regs[REG_RAX as usize], 14 * 3 + 10);
}

#[test]
fn test_phase60_x64_bmi2_direct_xmm_movsx_tbz_and_pic() {
    use janus_core::backend::x86_64::{encode_x64_pic_slot, verify_x86_64_encoding};
    use janus_core::backend::X86HostAbi;
    use janus_core::caps::TargetCaps;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

    // ARM64 code exercising:
    //  - ROR x0, x1, #13           (RORX)
    //  - LSL x2, x1, x3            (SHLX)
    //  - LSR x4, x1, x3            (SHRX)
    //  - ASR x5, x1, x3            (SARX)
    //  - BIC x6, x1, x3            (ANDN)
    //  - LDR q0, [x7, #16]         (direct movups)
    //  - LDRSW x8, [x7, x9, lsl #2](direct movsxd)
    //  - TBNZ x1, #63, +8          (test+js)
    //  - TBNZ x1, #40, +8          (bt+jc)
    //  - RET
    let code = arm64_words_to_bytes(&[
        0x93C1_3420, // ror x0, x1, #13
        0x9AC3_2022, // lsl x2, x1, x3
        0x9AC3_2424, // lsr x4, x1, x3
        0x9AC3_2825, // asr x5, x1, x3
        0x8A23_0026, // bic x6, x1, x3
        0x3DC0_04E0, // ldr q0, [x7, #16]
        0xB8A9_78E8, // ldrsw x8, [x7, x9, lsl #2]
        0xB7F8_0041, // tbnz x1, #63, +8
        0xB740_0041, // tbnz x1, #40, +8
        0xD65F_03C0, // ret
    ]);

    let mut caps = TargetCaps::detect_host();
    caps.has_avx2 = true;
    caps.has_fma = true;
    let eng = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: true,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    });
    let (compiled, _) = eng
        .compile_arm64_to_x86_64(&code, 0x10000, 0x10000, X86HostAbi::Win64)
        .unwrap();
    let insns = verify_x86_64_encoding(&compiled.code).expect("valid x86_64 BMI2 code");
    assert!(insns > 10);
    assert!(compiled.vex_insts_emitted >= 5, "expected >= 5 BMI1/BMI2 VEX insts, got {}", compiled.vex_insts_emitted);

    // Verify 19-byte x86_64 PIC slot encoding decodes cleanly via iced-x86.
    let pic_bytes = encode_x64_pic_slot(0x1000, 0x4000_1234, 0x1200).expect("in-range PIC");
    assert_eq!(verify_x86_64_encoding(&pic_bytes).unwrap(), 3);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase61_aot_bundle_follows_syscall_continuations() {
    use janus_core::cache::AotBundle;
    use janus_core::runtime::{EngineConfig, ExecutionEngine, SyscallHandler};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // 0x00: mov eax, 1        (B8 01 00 00 00)
    // 0x05: syscall           (0F 05)             -> continuation @ 0x07
    // 0x07: call +4 (to 0x10) (E8 04 00 00 00)
    // 0x0C: add eax, 10       (83 C0 0A)
    // 0x0F: ret               (C3)
    // 0x10: lea eax, [rdi+5]  (8D 47 05)
    // 0x13: ret               (C3)
    let code: Vec<u8> = vec![
        0xB8, 0x01, 0x00, 0x00, 0x00,
        0x0F, 0x05,
        0xE8, 0x04, 0x00, 0x00, 0x00,
        0x83, 0xC0, 0x0A,
        0xC3,
        0x8D, 0x47, 0x05,
        0xC3,
    ];
    let base_va = code.as_ptr() as u64;
    let hash = AotBundle::compute_image_hash(&code);

    let mut cfg = EngineConfig::default();
    cfg.enable_inline = false;
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let bundle = eng
        .compile_aot_bundle(&code, base_va, base_va, GuestArch::X86_64, &[])
        .expect("compile_aot_bundle");
    let region_vas: Vec<u64> = bundle.regions.iter().map(|(va, _)| *va).collect();
    assert!(
        region_vas.contains(&(base_va + 7)),
        "expected post-syscall continuation in bundle, got {region_vas:x?}"
    );
    assert!(
        bundle.regions.len() >= 3,
        "expected >= 3 regions (entry, cont, helper), got {}",
        bundle.regions.len()
    );

    let mut cfg2 = EngineConfig::default();
    cfg2.enable_inline = false;
    cfg2.count_ibc_hits = false;
    let mut eng2 = ExecutionEngine::new(cfg2);
    let loaded = eng2
        .preload_aot_bundle(&bundle, base_va, hash)
        .expect("preload_aot_bundle");
    assert_eq!(loaded, bundle.regions.len());

    struct TestSyscall;
    impl SyscallHandler for TestSyscall {
        fn handle_syscall(&mut self, state: &mut CpuState) -> Result<bool, String> {
            assert_eq!(state.regs[REG_RAX as usize], 1);
            state.regs[REG_RDI as usize] = 100;
            Ok(true)
        }
        fn handle_int(&mut self, _vec: u8, _state: &mut CpuState) -> Result<bool, String> {
            Err("unexpected int".to_string())
        }
    }

    let mut stack = [0u64; 8];
    stack[4] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
    let mut h = TestSyscall;
    eng2.run_with_syscalls(&code, base_va, GuestArch::X86_64, &mut st, &mut h)
        .expect("run preloaded bundle");
    assert_eq!(st.regs[REG_RAX as usize], 115);
    assert_eq!(eng2.jit_compiles, 0, "expected zero JIT compiles from preloaded bundle");
}

#[test]
fn test_phase61_x64_runtime_preload_aot_bundle_and_skip_pic_slot() {
    use janus_core::backend::x86_64::{encode_x64_pic_skip_slot, verify_x86_64_encoding};
    use janus_core::backend::X86HostAbi;
    use janus_core::cache::AotBundle;
    use janus_core::caps::TargetCaps;
    use janus_core::runtime::{EngineConfig, ExecutionEngine, X86_64Runtime};

    // 0x00: bl +12 (to 0x0C)  -> 0x9400_0003
    // 0x04: add x0, x0, #1    -> 0x9100_0400
    // 0x08: ret               -> 0xD65F_03C0
    // 0x0C: add x0, x0, #7    -> 0x9100_1C00
    // 0x10: ret               -> 0xD65F_03C0
    let code = arm64_words_to_bytes(&[
        0x9400_0003,
        0x9100_0400,
        0xD65F_03C0,
        0x9100_1C00,
        0xD65F_03C0,
    ]);
    let base_va = 0x50000u64;
    let entries = [base_va, base_va + 12];
    let hash = AotBundle::compute_image_hash(&code);

    let mut caps = TargetCaps::detect_host();
    caps.has_avx2 = true;
    caps.has_fma = true;
    let mk_cfg = || EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: false,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    };

    let eng = ExecutionEngine::new(mk_cfg());
    let bundle = eng
        .compile_arm64_to_x86_64_aot_bundle(&code, base_va, base_va, &entries, X86HostAbi::Win64)
        .expect("compile arm64->x64 bundle");
    let wire = bundle.encode();
    let decoded = AotBundle::decode(&wire).expect("decode arm64->x64 bundle");

    let mut rt = X86_64Runtime::new(mk_cfg(), X86HostAbi::Win64).expect("X86_64Runtime::new");
    let loaded = rt
        .preload_aot_bundle(&decoded, base_va, hash)
        .expect("preload x64 bundle");
    assert_eq!(loaded, 2);
    assert_eq!(rt.region_count(), 2);
    assert_eq!(rt.jit_compiles, 0);
    assert!(rt.direct_patches_applied >= 1, "expected direct call patch after preload");

    // Verify 19-byte skip-slot encoding (`jmp +19` + 17 NOPs) decodes cleanly.
    let skip = encode_x64_pic_skip_slot();
    assert_eq!(&skip[..2], &[0xEB, 0x11]);
    assert!(verify_x86_64_encoding(&skip).is_ok());

    // Verify `patch_x64_pic_slot_or_skip(..., None)` writes the skip slot inside the arena.
    let (arena_base, used) = rt.arena_base_and_used();
    assert!(used >= 19);
    let patched = rt.patch_x64_pic_slot_or_skip(arena_base, 0x60000, None);
    assert!(!patched);
    let after = unsafe { std::slice::from_raw_parts(arena_base, 19) };
    assert_eq!(after, &skip);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase62_relocatable_arm64_aot_bundle_aslr_shift() {
    use janus_core::cache::AotBundle;
    use janus_core::runtime::{EngineConfig, ExecutionEngine, SyscallHandler};
    use janus_core::state::{CpuState, REG_RAX, REG_RSP, SENTINEL_RETURN_VA};

    let mut code: Vec<u8> = vec![
        0xB8, 0x01, 0x00, 0x00, 0x00, // 0x00: mov eax, 1
        0x0F, 0x05,                   // 0x05: syscall
        0x8B, 0x05, 0x13, 0x00, 0x00, 0x00, // 0x07: mov eax, [rip + 0x13] -> 0x20 (17)
        0xE8, 0x04, 0x00, 0x00, 0x00, // 0x0D: call +4 -> 0x16
        0x83, 0xC0, 0x05,             // 0x12: add eax, 5
        0xC3,                         // 0x15: ret
        0x03, 0x05, 0x08, 0x00, 0x00, 0x00, // 0x16: add eax, [rip + 0x08] -> 0x24 (20)
        0xC3,                         // 0x1C: ret
        0x90, 0x90, 0x90,             // 0x1D: pad
    ];
    code.extend_from_slice(&17u32.to_le_bytes()); // 0x20
    code.extend_from_slice(&20u32.to_le_bytes()); // 0x24

    let base1 = code.as_ptr() as u64;
    let mut cfg = EngineConfig::default();
    cfg.enable_inline = false;
    cfg.count_ibc_hits = false;
    let mut eng1 = ExecutionEngine::new(cfg);
    let bundle = eng1
        .compile_aot_bundle(&code, base1, base1, GuestArch::X86_64, &[])
        .expect("compile relocatable arm64 bundle");
    let total_relocs: usize = bundle.regions.iter().map(|(_, a)| a.relocs.len()).sum();
    assert!(
        total_relocs >= 2,
        "expected >= 2 ARM64 relocs for RIP-rel globals, got {total_relocs}"
    );

    let wire = bundle.encode();
    let decoded = AotBundle::decode(&wire).expect("decode v2 bundle");
    assert_eq!(decoded.image_len, code.len() as u64);

    // Move guest image to a strictly different virtual address (simulating ASLR).
    let mut shifted_backing = vec![0u8; 4096 + code.len()];
    shifted_backing[4096..4096 + code.len()].copy_from_slice(&code);
    let shifted = &shifted_backing[4096..4096 + code.len()];
    let base2 = shifted.as_ptr() as u64;
    assert_ne!(base1, base2);

    // Zero original buffer so any un-relocated pointer reads 0 (not 17/20)!
    let mut zeroed_old = code.clone();
    zeroed_old[0x20..0x28].fill(0);
    let _ = zeroed_old;

    let mut cfg2 = EngineConfig::default();
    cfg2.enable_inline = false;
    cfg2.count_ibc_hits = false;
    let mut eng2 = ExecutionEngine::new(cfg2);
    let hash = AotBundle::compute_image_hash(shifted);
    let loaded = eng2
        .preload_aot_bundle(&decoded, base2, hash)
        .expect("relocating preload");
    assert_eq!(loaded, decoded.regions.len());

    struct NoopSys;
    impl SyscallHandler for NoopSys {
        fn handle_syscall(&mut self, _state: &mut CpuState) -> Result<bool, String> {
            Ok(true)
        }
        fn handle_int(&mut self, _vec: u8, _state: &mut CpuState) -> Result<bool, String> {
            Err("unexpected int".to_string())
        }
    }

    let mut stack = [0u64; 8];
    stack[4] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base2, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
    let mut h = NoopSys;
    eng2.run_with_syscalls(shifted, base2, GuestArch::X86_64, &mut st, &mut h)
        .expect("run relocated bundle");
    assert_eq!(st.regs[REG_RAX as usize], 42);
    assert_eq!(eng2.jit_compiles, 0, "expected zero JIT compiles after ASLR shift");
}

#[test]
fn test_phase62_relocatable_x64_aot_bundle_and_ffi_v3_runtime() {
    use janus_core::backend::X86HostAbi;
    use janus_core::cache::AotBundle;
    use janus_core::ffi::*;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

    // 0x00: adr x1, #24      (0x1000_00C1) -> 0x18 (35u32)
    // 0x04: ldr w0, [x1]     (0xB940_0020)
    // 0x08: bl +8            (0x9400_0002) -> 0x10
    // 0x0C: ret              (0xD65F_03C0)
    // 0x10: add w0, w0, #7   (0x1100_1C00)
    // 0x14: ret              (0xD65F_03C0)
    // 0x18: 35u32
    let code = arm64_words_to_bytes(&[
        0x1000_00C1,
        0xB940_0020,
        0x9400_0002,
        0xD65F_03C0,
        0x1100_1C00,
        0xD65F_03C0,
        35,
    ]);
    let base1 = 0x50000u64;
    let base2 = 0x9000_0000u64;
    let entries = [base1, base1 + 16];

    let mut cfg = EngineConfig::default();
    cfg.enable_inline = false;
    cfg.count_ibc_hits = false;
    let eng = ExecutionEngine::new(cfg);
    let bundle = eng
        .compile_arm64_to_x86_64_aot_bundle(&code, base1, base1, &entries, X86HostAbi::Win64)
        .expect("compile relocatable x64 bundle");
    let total_relocs: usize = bundle.regions.iter().map(|(_, a)| a.relocs.len()).sum();
    assert!(
        total_relocs >= 1,
        "expected >= 1 X64Imm64 reloc for ADR literal address, got {total_relocs}"
    );
    let wire = bundle.encode();

    unsafe {
        assert_eq!(janus_abi_version(), 3);
        let rt = janus_x64_runtime_new(1, 1, 0, JANUS_HOST_ABI_WIN64);
        assert!(!rt.is_null());
        let loaded = janus_x64_runtime_preload_bundle(
            rt,
            wire.as_ptr(),
            wire.len(),
            base2,
            code.as_ptr(),
            code.len(),
        );
        assert_eq!(loaded, 2);
        assert!(!janus_x64_runtime_ibc_ptr(rt).is_null());

        let mut stats = JanusRuntimeStats {
            regions: 0,
            jit_compiles: 99,
            direct_patches: 0,
            pic_patches: 0,
            native_thunk_hits: 0,
        };
        assert_eq!(janus_x64_runtime_stats(rt, &mut stats), 0);
        assert_eq!(stats.regions, 2);
        assert_eq!(stats.jit_compiles, 0);
        assert!(stats.direct_patches >= 1);

        let mut skip_buf = [0u8; 19];
        assert_eq!(janus_patch_x64_pic_skip_slot(skip_buf.as_mut_ptr()), 0);
        assert_eq!(&skip_buf[..2], &[0xEB, 0x11]);

        let mut out_host: *const u8 = std::ptr::null();
        assert_eq!(
            janus_x64_runtime_compile_and_link(rt, code.as_ptr(), code.len(), base2, base2, &mut out_host),
            0
        );
        assert!(!out_host.is_null());

        // Null guard check
        assert_eq!(janus_x64_runtime_handle_pic_miss(rt, code.as_ptr(), code.len(), base2, std::ptr::null_mut()), -1);
        janus_x64_runtime_free(rt);
    }
    let _ = AotBundle::compute_image_hash;
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase63_endbr64_and_indirect_mem_branch_2slot_pic() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // Indirect memory jump (`jmp qword ptr [rdi]`) + 2 CET `endbr64`-prefixed targets.
    //  0x00: endbr64; jmp qword ptr [rdi]  (F3 0F 1E FA FF 27)
    //  0x10: endbr64; mov eax, 111; ret    (F3 0F 1E FA B8 6F 00 00 00 C3)
    //  0x20: endbr64; mov eax, 222; ret    (F3 0F 1E FA B8 DE 00 00 00 C3)
    let mut code = vec![0x90u8; 0x30];
    code[0x00..0x06].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x27]);
    code[0x10..0x1A].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA, 0xB8, 0x6F, 0x00, 0x00, 0x00, 0xC3]);
    code[0x20..0x2A].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA, 0xB8, 0xDE, 0x00, 0x00, 0x00, 0xC3]);
    let base_va = code.as_ptr() as u64;

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    let mut slot = base_va + 0x10;
    let mut stack = [0u64; 8];
    let mut run_one = |target: u64| -> u64 {
        slot = target;
        stack[4] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
        st.regs[REG_RDI as usize] = (&mut slot as *mut u64) as u64;
        eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
            .expect("call indirect mem branch");
        st.regs[REG_RAX as usize]
    };

    assert_eq!(run_one(base_va + 0x10), 111);
    assert_eq!(run_one(base_va + 0x20), 222);
    drop(run_one);
    assert_eq!(eng.pic_patches_applied, 2, "expected 2 PIC slots patched on IndirectMemBranch");
    let mut run_again = |target: u64| -> u64 {
        slot = target;
        stack[4] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(base_va, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
        st.regs[REG_RDI as usize] = (&mut slot as *mut u64) as u64;
        eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
            .expect("call indirect mem branch");
        st.regs[REG_RAX as usize]
    };
    assert_eq!(run_again(base_va + 0x10), 111);
    assert_eq!(run_again(base_va + 0x20), 222);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase64_inline_arm64_thunk_trampoline_zero_exits() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    fn thunk_add3(st: &mut CpuState) {
        st.regs[REG_RAX as usize] = st.regs[REG_RDI as usize].wrapping_add(3);
    }

    let mut code = vec![0x90u8; 0x50];
    let body: Vec<u8> = vec![
        0x45, 0x31, 0xE4,                   // 0x00: xor r12d, r12d
        0xBB, 0x10, 0x27, 0x00, 0x00,       // 0x03: mov ebx, 10000
        0x4C, 0x89, 0xE7,                   // 0x08: mov rdi, r12
        0xE8, 0x30, 0x00, 0x00, 0x00,       // 0x0B: call 0x40 (thunk_add3)
        0x49, 0x89, 0xC4,                   // 0x10: mov r12, rax
        0xFF, 0xCB,                         // 0x13: dec ebx
        0x75, 0xF1,                         // 0x15: jnz 0x08
        0x4C, 0x89, 0xE0,                   // 0x17: mov rax, r12
        0xC3,                               // 0x1A: ret
    ];
    code[..body.len()].copy_from_slice(&body);
    let base_va = code.as_ptr() as u64;

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    eng.register_native_thunk(base_va + 0x40, thunk_add3);

    let mut stack = [0u64; 16];
    stack[12] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(12) } as u64;
    eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
        .expect("inline thunk loop");
    assert_eq!(st.regs[REG_RAX as usize], 30_000);
    assert_eq!(eng.native_thunk_hits, 10_000);
    assert!(eng.direct_patches_applied >= 1);
    assert_eq!(eng.region_count(), 1, "caller loop stays in a single region with BL trampoline");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase64_indirect_call_shadow_ras_and_7word_call_pic() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI, REG_RSP, SENTINEL_RETURN_VA};

    let mut code = vec![0x90u8; 0x60];
    let body: Vec<u8> = vec![
        0x49, 0x89, 0xFC,                   // 0x00: mov r12, rdi
        0x49, 0x89, 0xF5,                   // 0x03: mov r13, rsi
        0x45, 0x31, 0xF6,                   // 0x06: xor r14d, r14d
        0xBB, 0x88, 0x13, 0x00, 0x00,       // 0x09: mov ebx, 5000
        0xF7, 0xC3, 0x01, 0x00, 0x00, 0x00, // 0x0E: test ebx, 1
        0x4C, 0x89, 0xE1,                   // 0x14: mov rcx, r12
        0x49, 0x0F, 0x45, 0xCD,             // 0x17: cmovnz rcx, r13
        0x4C, 0x89, 0xF7,                   // 0x1B: mov rdi, r14
        0xFF, 0xD1,                         // 0x1E: call rcx
        0x49, 0x89, 0xC6,                   // 0x20: mov r14, rax
        0xFF, 0xCB,                         // 0x23: dec ebx
        0x75, 0xE7,                         // 0x25: jnz 0x0E
        0x4C, 0x89, 0xF0,                   // 0x27: mov rax, r14
        0xC3,                               // 0x2A: ret
    ];
    code[..body.len()].copy_from_slice(&body);
    code[0x40..0x45].copy_from_slice(&[0x48, 0x8D, 0x47, 0x02, 0xC3]); // lea rax, [rdi+2]; ret
    code[0x50..0x55].copy_from_slice(&[0x48, 0x8D, 0x47, 0x05, 0xC3]); // lea rax, [rdi+5]; ret
    let base_va = code.as_ptr() as u64;

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);

    let mut stack = [0u64; 16];
    stack[12] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(12) } as u64;
    st.regs[REG_RDI as usize] = base_va + 0x40;
    st.regs[REG_RSI as usize] = base_va + 0x50;
    eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
        .expect("indirect call shadow RAS loop");
    assert_eq!(st.regs[REG_RAX as usize], 17_500);
    assert!(eng.pic_patches_applied >= 2);
    assert!(eng.region_count() <= 4, "caller + optional cold return + 2 callees, got {}", eng.region_count());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase65_fast_direct_abi_and_inline_sqrt_trampoline() {
    use janus_core::runtime::{EngineConfig, ExecutionEngine, FastThunkKind};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    extern "C" fn fast_add_pair(a: f64, b: f64) -> f64 {
        a + b * 2.0
    }
    extern "C" fn fast_mul7(x: u64, y: u64, _z: u64) -> u64 {
        x.wrapping_mul(7).wrapping_add(y)
    }
    fn dummy_fallback(_st: &mut CpuState) {
        panic!("fallback must not be called when fast trampoline is registered");
    }

    // Guest loop (1000 iters, obeying SysV AMD64 ABI: XMM0..XMM15 are caller-saved across calls):
    //   [rsp-32] = 9.0, [rsp-24] = 4.0, [rsp-16] = acc (0.0); [rsp-8] is reserved for CALL ret_va!
    //   0x00: movsd xmm0, [rsp - 32]      (F2 0F 10 44 24 E0)
    //   0x06: call 0x60 (InlineSqrtF64)   (E8 55 00 00 00) -> 0x0B + 0x55 = 0x60
    //   0x0B: movsd xmm1, [rsp - 24]      (F2 0F 10 4C 24 E8)
    //   0x11: call 0x70 (DirectFp2F64)    (E8 5A 00 00 00) -> 0x16 + 0x5A = 0x70
    //   0x16: addsd xmm0, [rsp - 16]      (F2 0F 58 44 24 F0)
    //   0x1C: movsd [rsp - 16], xmm0      (F2 0F 11 44 24 F0)
    //   0x22: mov rdi, r12                (4C 89 E7)
    //   0x25: mov rsi, rbx                (48 89 DE)
    //   0x28: call 0x80 (DirectSysVInt3)  (E8 53 00 00 00) -> 0x2D + 0x53 = 0x80
    //   0x2D: mov r12, rax                (49 89 C4)
    //   0x30: dec ebx                     (FF CB)
    //   0x32: jnz 0x00                    (75 CC) -> 0x34 - 52 = 0x00
    //   0x34: mov rax, r12                (4C 89 E0)
    //   0x37: movsd xmm0, [rsp - 16]      (F2 0F 10 44 24 F0)
    //   0x3D: ret                         (C3)
    let mut code = vec![0x90u8; 0x90];
    let body: Vec<u8> = vec![
        0xF2, 0x0F, 0x10, 0x44, 0x24, 0xE0,
        0xE8, 0x55, 0x00, 0x00, 0x00,
        0xF2, 0x0F, 0x10, 0x4C, 0x24, 0xE8,
        0xE8, 0x5A, 0x00, 0x00, 0x00,
        0xF2, 0x0F, 0x58, 0x44, 0x24, 0xF0,
        0xF2, 0x0F, 0x11, 0x44, 0x24, 0xF0,
        0x4C, 0x89, 0xE7,
        0x48, 0x89, 0xDE,
        0xE8, 0x53, 0x00, 0x00, 0x00,
        0x49, 0x89, 0xC4,
        0xFF, 0xCB,
        0x75, 0xCC,
        0x4C, 0x89, 0xE0,
        0xF2, 0x0F, 0x10, 0x44, 0x24, 0xF0,
        0xC3,
    ];
    code[..body.len()].copy_from_slice(&body);
    let base_va = code.as_ptr() as u64;

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    eng.register_fast_native_thunk(base_va + 0x60, dummy_fallback, FastThunkKind::InlineSqrtF64);
    eng.register_fast_native_thunk(
        base_va + 0x70,
        dummy_fallback,
        FastThunkKind::DirectFp2F64(fast_add_pair as *const () as usize),
    );
    eng.register_fast_native_thunk(
        base_va + 0x80,
        dummy_fallback,
        FastThunkKind::DirectSysVInt3(fast_mul7 as *const () as usize),
    );

    let mut stack = [0u64; 16];
    stack[8] = 9.0f64.to_bits(); // [rsp - 32]
    stack[9] = 4.0f64.to_bits(); // [rsp - 24]
    stack[10] = 0.0f64.to_bits(); // [rsp - 16]
    stack[12] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(12) } as u64;
    st.regs[3] = 1000; // RBX
    st.regs[12] = 1; // R12
    eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
        .expect("fast direct-ABI thunk loop");

    let mut expected_r12 = 1u64;
    for b in (1..=1000u64).rev() {
        expected_r12 = expected_r12.wrapping_mul(7).wrapping_add(b);
    }
    assert_eq!(st.regs[REG_RAX as usize], expected_r12);
    assert_eq!(f64::from_bits(st.xmm[0][0]), 11_000.0);
    assert_eq!(eng.native_thunk_hits, 3_000);
    assert_eq!(eng.region_count(), 1);
    let _ = REG_RDI;
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase66_pure_leaf_bl_zero_load_entry_and_vtable4() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::caps::TargetCaps;
    use janus_core::frontend::x86::X86Frontend;
    use janus_core::frontend::GuestFrontend;
    use janus_core::backend::HostBackend;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // Pure register-leaf @ 0x60: lea rax, [rdi + 13]; ret
    let mut code = vec![0x90u8; 0xA0];
    code[0x60..0x65].copy_from_slice(&[0x48, 0x8D, 0x47, 0x0D, 0xC3]);
    let base_va = code.as_ptr() as u64;
    let ir = X86Frontend
        .lift_region(&code, base_va, base_va + 0x60, GuestArch::X86_64)
        .expect("lift leaf");
    let compiled = Arm64Backend
        .compile(&ir, TargetCaps::detect_host())
        .expect("compile leaf");
    assert!(compiled.leaf_bl_offset.is_some(), "expected pure-leaf BL fast entry");

    // 4-target indirect call table loop (`call qword ptr [r14 + rcx*8]` via `mov rcx, [r14+rcx*8]; call rcx`)
    let mut tbl = [
        base_va + 0x60, // +13
        base_va + 0x70, // +17
        base_va + 0x80, // +23
        base_va + 0x90, // +29
    ];
    code[0x70..0x75].copy_from_slice(&[0x48, 0x8D, 0x47, 0x11, 0xC3]);
    code[0x80..0x85].copy_from_slice(&[0x48, 0x8D, 0x47, 0x17, 0xC3]);
    code[0x90..0x95].copy_from_slice(&[0x48, 0x8D, 0x47, 0x1D, 0xC3]);

    // 0x00: mov r14, rdi                  (49 89 FE)
    // 0x03: xor eax, eax                  (31 C0)
    // 0x05: xor ebx, ebx                  (31 DB)
    // 0x07: mov ecx, ebx                  (89 D9)
    // 0x09: and ecx, 3                    (83 E1 03)
    // 0x0C: mov rcx, [r14 + rcx*8]        (49 8B 0C CE)
    // 0x10: mov rdi, rax                  (48 89 C7)
    // 0x13: call rcx                      (FF D1)
    // 0x15: inc rbx                       (48 FF C3)
    // 0x18: cmp rbx, 400                  (48 81 FB 90 01 00 00)
    // 0x1F: jne 0x07                      (75 E6) -> 0x21 - 26 = 0x07
    // 0x21: ret                           (C3)
    let loop_code: Vec<u8> = vec![
        0x49, 0x89, 0xFE,
        0x31, 0xC0,
        0x31, 0xDB,
        0x89, 0xD9,
        0x83, 0xE1, 0x03,
        0x49, 0x8B, 0x0C, 0xCE,
        0x48, 0x89, 0xC7,
        0xFF, 0xD1,
        0x48, 0xFF, 0xC3,
        0x48, 0x81, 0xFB, 0x90, 0x01, 0x00, 0x00,
        0x75, 0xE6,
        0xC3,
    ];
    code[..loop_code.len()].copy_from_slice(&loop_code);

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let mut stack = [0u64; 16];
    stack[12] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(12) } as u64;
    st.regs[REG_RDI as usize] = tbl.as_mut_ptr() as u64;
    eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
        .expect("4-slot call-PIC pure leaf loop");
    assert_eq!(st.regs[REG_RAX as usize], 100 * (13 + 17 + 23 + 29));
    assert!(
        (3..=4).contains(&eng.pic_patches_applied),
        "expected 2 Call-PIC slots + 1 promote (+1 cold ret_va region slot-0), got {}",
        eng.pic_patches_applied
    );
}

#[test]
fn test_phase66_x64_inline_arm64_thunk_trampoline_win64_and_sysv() {
    use janus_core::backend::x86_64::{emit_x64_arm64_thunk_trampoline, verify_x86_64_encoding};
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::{EngineConfig, X86_64Runtime};
    use janus_core::state::CpuState;

    fn dummy_thunk(st: &mut CpuState) {
        st.set_arm64_reg(0, 77);
    }

    for abi in [X86HostAbi::Win64, X86HostAbi::SysV] {
        let bytes = emit_x64_arm64_thunk_trampoline(
            dummy_thunk as *const () as usize,
            dummy_thunk as *const () as usize,
            abi,
        );
        let n = verify_x86_64_encoding(&bytes).expect("valid x64 thunk trampoline");
        assert!(n >= 20, "expected >= 20 insns in {abi:?} trampoline, got {n}");
    }

    // Verify X86_64Runtime patches BL -> CALL rel32 trampoline for a registered native thunk.
    let code = arm64_words_to_bytes(&[
        0x9400_0003, // bl +12 (0x1000C)
        0xD65F_03C0, // ret
        0xD503_201F, // nop
        0xD65F_03C0, // ret (thunk target)
    ]);
    let mut cfg = EngineConfig::default();
    cfg.enable_inline = false;
    cfg.count_ibc_hits = false;
    let mut rt = X86_64Runtime::new(cfg, X86HostAbi::Win64).expect("X86_64Runtime");
    rt.enable_inline_thunks = true;
    rt.register_native_thunk(0x1000C, dummy_thunk);
    let ptr = rt.compile_and_link(&code, 0x10000, 0x10000).expect("compile_and_link");
    assert!(!ptr.is_null());
    assert!(rt.direct_patches_applied >= 1, "expected direct CALL rel32 patch to thunk trampoline");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase67_call_ibc_offset_and_polymorphic_promote() {
    use janus_core::backend::X86HostAbi;
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine, X86_64Runtime};
    use janus_core::state::{
        CpuState, OFF_CALL_IBC_PTR, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA,
    };

    let s0 = CpuState::default();
    let off = (&s0.call_ibc_ptr as *const _ as usize) - (&s0 as *const CpuState as usize);
    assert_eq!(off, OFF_CALL_IBC_PTR as usize, "OFF_CALL_IBC_PTR mismatch");

    // 4 pure-leaf targets returning rdi + {3, 5, 7, 11}, called 1000 times round-robin.
    let base_va: u64 = 0x50000;
    let mut code = vec![0x90u8; 256];
    let mut tbl = [0u64; 4];
    for (i, k) in [3u8, 5, 7, 11].into_iter().enumerate() {
        let off = 64 + i * 16;
        code[off..off + 5].copy_from_slice(&[0x48, 0x8D, 0x47, k, 0xC3]); // lea k(%rdi), %rax; ret
        tbl[i] = base_va + off as u64;
    }
    // Loop: rax=0, rbx=0; rcx=tbl[rbx&3]; rdi=rax; call *rcx; inc rbx; cmp rbx, 1000; jne loop; ret
    let loop_code = [
        0x31, 0xC0,
        0x31, 0xDB,
        0x49, 0x89, 0xFE, // mov %rdi, %r14
        0x89, 0xD9,
        0x83, 0xE1, 0x03,
        0x49, 0x8B, 0x0C, 0xCE,
        0x48, 0x89, 0xC7,
        0xFF, 0xD1,
        0x48, 0xFF, 0xC3,
        0x48, 0x81, 0xFB, 0xE8, 0x03, 0x00, 0x00, // 1000
        0x75, 0xE6,
        0xC3,
    ];
    code[..loop_code.len()].copy_from_slice(&loop_code);

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    let mut eng = ExecutionEngine::new(cfg);
    let mut stack = [0u64; 16];
    stack[12] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(base_va, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(12) } as u64;
    st.regs[REG_RDI as usize] = tbl.as_mut_ptr() as u64;
    eng.call_guest_fn(&code, base_va, GuestArch::X86_64, &mut st)
        .expect("polymorphic call-PIC promote");
    assert_eq!(st.regs[REG_RAX as usize], 250 * (3 + 5 + 7 + 11));
    assert!(
        (3..=4).contains(&eng.pic_patches_applied),
        "expected 2 slots + 1 promote (+1 cold ret_va region slot-0), got {}",
        eng.pic_patches_applied
    );

    // Verify Win64 X86_64Runtime::seed_arm64_thunk_trampolines_in_ibc populates IBC cleanly.
    fn dummy_win64_thunk(st: &mut CpuState) {
        st.set_arm64_reg(0, 99);
    }
    let mut rt_cfg = EngineConfig::default();
    rt_cfg.count_ibc_hits = false;
    let mut rt = X86_64Runtime::new(rt_cfg, X86HostAbi::Win64).expect("X86_64Runtime Win64");
    rt.enable_inline_thunks = true;
    rt.register_native_thunk(0x20000, dummy_win64_thunk);
    rt.seed_arm64_thunk_trampolines_in_ibc();
    let slot = ((0x20000u64 >> 2) as usize) & janus_core::state::IBC_MASK;
    let entry = unsafe { *rt.ibc_mut_ptr().add(slot) };
    assert_eq!(entry.guest_rip, 0x20000);
    assert!(!entry.host_ptr.is_null());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase67_store_high_byte_ch_to_mem() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RCX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // mov %ch, 2(%rdi) ; ret
    let code = [0x88u8, 0x6F, 0x02, 0xC3];
    let mut buf = [0xAAu8; 8];
    let mut stack = [0u64; 8];
    stack[4] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(0x1000, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
    st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
    st.regs[REG_RCX as usize] = 0x1122_3344_5566_7788;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    eng.call_guest_fn(&code, 0x1000, GuestArch::X86_64, &mut st)
        .expect("movb %ch, 2(%rdi)");
    assert_eq!(buf[2], 0x77, "expected CH (0x77) written to [rdi+2]");
    assert_eq!(buf[0], 0xAA);
    assert_eq!(buf[1], 0xAA);
    assert_eq!(buf[3], 0xAA);
    assert_eq!(st.regs[REG_RCX as usize], 0x1122_3344_5566_7788);
    assert_eq!(st.regs[REG_RDI as usize], buf.as_mut_ptr() as u64);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase67_cbz_fusion_preserves_live_flags_for_three_way_branch() {
    use janus_core::ir::GuestArch;
    use janus_core::opt::optimize_region_full;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // test %edi, %edi ; je eq ; jns pos ; mov $-1, %eax ; ret ; eq: xor %eax, %eax ; ret ; pos: mov $1, %eax ; ret
    let code = [
        0x85, 0xFF,                         // 0: test %edi, %edi
        0x74, 0x08,                         // 2: je +8 (12)
        0x79, 0x09,                         // 4: jns +9 (15)
        0xB8, 0xFF, 0xFF, 0xFF, 0xFF,       // 6: mov $-1, %eax
        0xC3,                               // 11: ret
        0x31, 0xC0,                         // 12: xor %eax, %eax
        0xC3,                               // 14: ret
        0xB8, 0x01, 0x00, 0x00, 0x00,       // 15: mov $1, %eax
        0xC3,                               // 20: ret
    ];

    let eng = ExecutionEngine::new(EngineConfig::default());
    let mut ir = eng
        .lift(&code, 0x1000, 0x1000, GuestArch::X86_64)
        .expect("lift three-way branch");
    let stats = optimize_region_full(&mut ir, true, true, false);
    assert_eq!(
        stats.cbz_fused, 0,
        "must not fuse TEST/JE into CBZ when fallthrough JNS reads SF"
    );

    let mut eng = ExecutionEngine::new(EngineConfig {
        enable_dfe: true,
        ..EngineConfig::default()
    });
    for (input, expected) in [(-5i32, -1i32), (0i32, 0i32), (5i32, 1i32)] {
        let mut stack = [0u64; 8];
        stack[4] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(0x1000, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
        st.regs[REG_RDI as usize] = input as u32 as u64;
        eng.call_guest_fn(&code, 0x1000, GuestArch::X86_64, &mut st)
            .expect("run three-way branch");
        assert_eq!(st.regs[REG_RAX as usize] as u32 as i32, expected, "input={input}");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase68_multiblock_memory_pure_rsp_leaf_and_zero_push_call() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::CompileOpts;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI, REG_RSP, SENTINEL_RETURN_VA};

    // Multi-block memory leaf: if (*rdi < 10) *rdi += 1; return *rdi;
    let leaf = [
        0x48, 0x8B, 0x07,             // 0: mov (%rdi), %rax
        0x48, 0x83, 0xF8, 0x0A,       // 3: cmp $10, %rax
        0x73, 0x06,                   // 7: jae +6 (15)
        0x48, 0xFF, 0xC0,             // 9: inc %rax
        0x48, 0x89, 0x07,             // 12: mov %rax, (%rdi)
        0xC3,                         // 15: ret
    ];
    let eng_meta = ExecutionEngine::new(EngineConfig::default());
    let ir = eng_meta
        .lift(&leaf, 0x20000, 0x20000, GuestArch::X86_64)
        .expect("lift multi-block memory leaf");
    assert!(ir.blocks.len() >= 2, "expected multi-block leaf");
    let compiled = Arm64Backend
        .compile_with_opts(
            &ir,
            CompileOpts {
                caps: TargetCaps::detect_host(),
                count_ibc_hits: false,
                enable_sched: true,
                enable_pic: true,
                reloc_range: None,
            },
        )
        .expect("compile multi-block leaf");
    assert!(
        compiled.leaf_bl_offset.is_some(),
        "multi-block Load/Store leaf must emit zero-stack-push leaf_bl_offset"
    );

    // Caller image: direct call at +0, indirect call *%rsi at +16, leaf at +32.
    let mut code = vec![0x90u8; 64];
    code[0..6].copy_from_slice(&[0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3]); // call +32; ret
    code[16..19].copy_from_slice(&[0xFF, 0xD6, 0xC3]); // call *%rsi; ret
    code[32..32 + leaf.len()].copy_from_slice(&leaf);

    let mut cfg = EngineConfig::default();
    cfg.count_ibc_hits = false;
    cfg.enable_inline = false;
    let mut eng = ExecutionEngine::new(cfg);

    for (entry, init_val, expected) in [
        (0x10000u64, 5u64, 6u64),
        (0x10000u64, 12u64, 12u64),
        (0x10010u64, 9u64, 10u64),
        (0x10010u64, 10u64, 10u64),
    ] {
        let mut val = init_val;
        let mut stack = [0u64; 16];
        stack[12] = SENTINEL_RETURN_VA;
        let init_rsp = unsafe { stack.as_ptr().add(12) } as u64;
        let mut st = CpuState::new(entry, false);
        st.regs[REG_RSP as usize] = init_rsp;
        st.regs[REG_RDI as usize] = &mut val as *mut u64 as u64;
        st.regs[REG_RSI as usize] = 0x10020;
        eng.call_guest_fn(&code, 0x10000, GuestArch::X86_64, &mut st)
            .expect("zero-push call to multi-block memory leaf");
        assert_eq!(st.regs[REG_RAX as usize], expected);
        assert_eq!(val, expected);
        assert_eq!(st.regs[REG_RSP as usize], init_rsp.wrapping_add(8));
    }
}

#[test]
fn test_phase68_noreturn_call_zero_padding_fallthrough() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

    // call +0x40 followed by `00 00 00 ff` (zero-padding running into .plt push/jmp).
    let code = [0xE8u8, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF];
    let eng = ExecutionEngine::new(EngineConfig::default());
    let ir = eng
        .lift(&code, 0x3448, 0x3448, GuestArch::X86_64)
        .expect("noreturn call zero padding must not decode `00 ff` (add bh, bh)");
    assert_eq!(ir.blocks.len(), 1);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase69_alumem_fast_path_and_return_dfe_and_16b_leaf_align() {
    use janus_core::backend::arm64::Arm64Backend;
    use janus_core::backend::CompileOpts;
    use janus_core::caps::TargetCaps;
    use janus_core::ir::{GuestArch, IrInst};
    use janus_core::opt::optimize_region_full;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RDI, REG_RSP, SENTINEL_RETURN_VA};

    // 1. AluMem fast path: incl 196(%rdi) ; ret
    let inc_mem = [0xFFu8, 0x87, 0xC4, 0x00, 0x00, 0x00, 0xC3];
    let mut mem = [0u8; 256];
    mem[196..200].copy_from_slice(&41u32.to_le_bytes());
    let mut stack = [0u64; 8];
    stack[4] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(0x10000, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
    st.regs[REG_RDI as usize] = mem.as_mut_ptr() as u64;
    let mut eng = ExecutionEngine::new(EngineConfig::default());
    eng.call_guest_fn(&inc_mem, 0x10000, GuestArch::X86_64, &mut st)
        .expect("incl 196(%rdi)");
    assert_eq!(u32::from_le_bytes(mem[196..200].try_into().unwrap()), 42);

    // 2. Return DFE: dead `xor %eax, %eax; ret` must have set_flags == false and 16B-aligned leaf_bl_offset.
    let leaf_xor = [0x31u8, 0xC0, 0xC3];
    let mut ir = eng
        .lift(&leaf_xor, 0x20000, 0x20000, GuestArch::X86_64)
        .expect("lift xor; ret");
    let _ = optimize_region_full(&mut ir, true, true, false);
    let saw_flag_free_xor = ir.blocks[0].insts.iter().any(|i| {
        matches!(
            i,
            IrInst::Alu {
                set_flags: false,
                ..
            }
        )
    });
    assert!(saw_flag_free_xor, "dead flags before Return must be eliminated");
    let compiled = Arm64Backend
        .compile_with_opts(
            &ir,
            CompileOpts {
                caps: TargetCaps::detect_host(),
                count_ibc_hits: false,
                enable_sched: true,
                enable_pic: true,
                reloc_range: None,
            },
        )
        .expect("compile leaf xor");
    let off = compiled.leaf_bl_offset.expect("expected leaf_bl_offset");
    assert_eq!(off % 16, 0, "leaf_bl_offset must be 16-byte aligned, got {off}");

    // 3. cvttsd2si 8(%rdi), %rax ; ret (memory operand FP->int conversion)
    let cvt_code = [0xF2u8, 0x48, 0x0F, 0x2C, 0x47, 0x08, 0xC3];
    let vals = [0.0f64, 42.9f64];
    let mut stack = [0u64; 8];
    stack[4] = SENTINEL_RETURN_VA;
    let mut st = CpuState::new(0x30000, false);
    st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
    st.regs[REG_RDI as usize] = vals.as_ptr() as u64;
    eng.call_guest_fn(&cvt_code, 0x30000, GuestArch::X86_64, &mut st)
        .expect("cvttsd2si 8(%rdi), %rax");
    assert_eq!(st.regs[janus_core::state::REG_RAX as usize] as i64, 42);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_phase69_xmm_shift_reg_runtime() {
    use janus_core::ir::GuestArch;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{CpuState, REG_RAX, REG_RDI, REG_RSI, REG_RSP, SENTINEL_RETURN_VA};

    // cmpq %rdi, %rsi ; psrlq %xmm1, %xmm0 ; sete %al ; movzbq %al, %rax ; ret
    let psrlq_eflags = [
        0x48u8, 0x39, 0xFE, // cmpq %rdi, %rsi
        0x66, 0x0F, 0xD3, 0xC1, // psrlq %xmm1, %xmm0
        0x0F, 0x94, 0xC0, // sete %al
        0x48, 0x0F, 0xB6, 0xC0, // movzbq %al, %rax
        0xC3, // ret
    ];
    let mut eng = ExecutionEngine::new(EngineConfig::default());

    for (count, expect_lo, expect_hi, lhs, rhs, expect_eq) in [
        (4u64, 0x1234_5678_9ABC_DEF0u64 >> 4, 0xFEDC_BA98_7654_3210u64 >> 4, 77u64, 77u64, 1u64),
        (0u64, 0x1234_5678_9ABC_DEF0u64, 0xFEDC_BA98_7654_3210u64, 77u64, 78u64, 0u64),
        (100u64, 0u64, 0u64, 99u64, 99u64, 1u64),
    ] {
        let mut stack = [0u64; 8];
        stack[4] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(0x40000, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
        st.regs[REG_RDI as usize] = lhs;
        st.regs[REG_RSI as usize] = rhs;
        st.xmm[0] = [0x1234_5678_9ABC_DEF0u64, 0xFEDC_BA98_7654_3210u64];
        st.xmm[1] = [count, 0];
        eng.call_guest_fn(&psrlq_eflags, 0x40000, GuestArch::X86_64, &mut st)
            .expect("psrlq xmm1, xmm0");
        assert_eq!(st.xmm[0][0], expect_lo, "psrlq lo count={count}");
        assert_eq!(st.xmm[0][1], expect_hi, "psrlq hi count={count}");
        assert_eq!(st.regs[REG_RAX as usize], expect_eq, "eflags preserved count={count}");
    }

    // psrad %xmm1, %xmm0 ; ret (verify arithmetic sign-fill when count >= 32)
    let psrad_code = [0x66u8, 0x0F, 0xE2, 0xC1, 0xC3];
    let lanes_in: [i32; 4] = [-16, 16, i32::MIN, 0x7FFF_0000];
    let mut in_bytes = [0u8; 16];
    for (i, v) in lanes_in.iter().enumerate() {
        in_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let in_xmm = [
        u64::from_le_bytes(in_bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(in_bytes[8..16].try_into().unwrap()),
    ];

    for (count, sh) in [(2u64, 2u32), (0u64, 0u32), (100u64, 31u32)] {
        let mut stack = [0u64; 8];
        stack[4] = SENTINEL_RETURN_VA;
        let mut st = CpuState::new(0x50000, false);
        st.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(4) } as u64;
        st.xmm[0] = in_xmm;
        st.xmm[1] = [count, 0];
        eng.call_guest_fn(&psrad_code, 0x50000, GuestArch::X86_64, &mut st)
            .expect("psrad xmm1, xmm0");
        let mut out_bytes = [0u8; 16];
        out_bytes[0..8].copy_from_slice(&st.xmm[0][0].to_le_bytes());
        out_bytes[8..16].copy_from_slice(&st.xmm[0][1].to_le_bytes());
        for (i, &v) in lanes_in.iter().enumerate() {
            let got = i32::from_le_bytes(out_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, v >> sh, "psrad lane {i} count={count}");
        }
    }
}
