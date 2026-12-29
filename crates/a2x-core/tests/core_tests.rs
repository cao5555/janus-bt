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
use a2x_core::state::{CpuState, REG_RAX, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI};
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
fn test_tso_vs_ldar_encoding() {
    let code = vec![
        0x48, 0x8B, 0x06, // mov rax, [rsi]
        0xC3,             // ret
    ];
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
    // mov eax, 20; int 0x80; mov ebx, eax; mov eax, 1; int 0x80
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
    let code = vec![0x48, 0x8B, 0x06, 0xC3]; // mov rax, [rsi]; ret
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
