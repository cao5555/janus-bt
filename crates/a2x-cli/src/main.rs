use a2x_core::cache::AotCache;
use a2x_core::caps::TargetCaps;
use a2x_core::ir::GuestArch;
use a2x_core::runtime::{EngineConfig, ExecutionEngine};
use a2x_core::state::{CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI};
use a2x_os::linux_elf::{parse_static_elf, LinuxSyscallHandler};
use a2x_thunk::{BuiltinThunk, ThunkRegistry};
use std::env;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "info" => cmd_info(),
        "bench" => {
            let mut iters: u64 = 50_000_000;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--iters" && i + 1 < args.len() {
                    iters = args[i + 1].parse().unwrap_or(iters);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            cmd_bench(iters);
        }
        "run" => cmd_run(&args[2..]),
        _ => print_usage(),
    }
}

fn print_usage() {
    println!("a2x — Apple Silicon-first decoupled bidirectional binary translator (Phase 1)");
    println!("Usage:");
    println!("  a2x info");
    println!("  a2x bench [--iters N]");
    println!("  a2x run [--no-dfe] [--no-tso] [--aot-cache <dir>] [--dump-ir] <elf>");
}

fn cmd_info() {
    let caps = TargetCaps::detect_host();
    println!("Host CPU  : {}", TargetCaps::host_brand());
    println!("Host Arch : {}", env::consts::ARCH);
    println!("TargetCaps: {caps}");
    println!("Backends  : arm64 (active), x86_64 (Phase 4 placeholder)");
    println!("Frontends : x86_64 + i386 via iced-x86 (active), arm64 (Phase 4 placeholder)");
}

/// Real x86_64 machine-code compute loop:
///   xor rax, rax
///   loop:
///     add rax, rcx
///     xor rax, rdx
///     add rcx, 1
///     add rdx, 3
///     cmp rcx, rdi
///     jb loop
///   ret
fn x86_64_alu_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,                   // xor rax, rax
        // loop @ +3:
        0x48, 0x01, 0xC8,                   // add rax, rcx
        0x48, 0x31, 0xD0,                   // xor rax, rdx
        0x48, 0x83, 0xC1, 0x01,             // add rcx, 1
        0x48, 0x83, 0xC2, 0x03,             // add rdx, 3
        0x48, 0x39, 0xF9,                   // cmp rcx, rdi
        0x72, 0xED,                         // jb -19 (-> +3)
        0xC3,                               // ret
    ]
}

/// Real x86_64 memory-sum loop (tests TSO plain LDR vs weak-memory LDAR):
///   xor rax, rax
///   loop:
///     add rax, [rsi]
///     add rsi, 8
///     sub rdi, 1
///     jne loop
///   ret
fn x86_64_mem_sum_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,                   // xor rax, rax
        // loop @ +3:
        0x48, 0x8B, 0x16,                   // mov rdx, [rsi]
        0x48, 0x01, 0xD0,                   // add rax, rdx
        0x48, 0x83, 0xC6, 0x08,             // add rsi, 8
        0x48, 0x83, 0xEF, 0x01,             // sub rdi, 1
        0x75, 0xF0,                         // jne -16 (-> +3)
        0xC3,                               // ret
    ]
}

fn native_alu_loop(iters: u64) -> u64 {
    let mut rax: u64 = 0;
    let mut rcx: u64 = 0;
    let mut rdx: u64 = 1;
    while rcx < iters {
        rax = rax.wrapping_add(rcx);
        rax ^= rdx;
        rcx = rcx.wrapping_add(1);
        rdx = rdx.wrapping_add(3);
    }
    black_box(rax)
}

fn native_mem_sum(buf: &[u64]) -> u64 {
    let mut sum = 0u64;
    for &x in buf {
        sum = sum.wrapping_add(x);
    }
    black_box(sum)
}

fn cmd_bench(iters: u64) {
    let caps = TargetCaps::detect_host();
    println!("=== a2x Phase 1 Apple Silicon Benchmark ===");
    println!("Host: {} | {caps}", TargetCaps::host_brand());
    println!("ALU loop iterations: {iters}");

    let alu_code = x86_64_alu_loop();
    let t0 = Instant::now();
    let expected = native_alu_loop(iters);
    let native_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1. a2x Optimized (DFE=on, TSO=host, cold + hot .a2xcache)
    let cache_dir = std::env::temp_dir().join("a2x-bench-cache");
    let _ = fs::remove_dir_all(&cache_dir);
    let mut eng_opt = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        aot_cache: Some(AotCache::new(&cache_dir)),
    });
    let tc = Instant::now();
    let reg_cold = eng_opt
        .compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64)
        .expect("compile alu opt");
    let cold_compile_us = tc.elapsed().as_secs_f64() * 1e6;

    let th = Instant::now();
    let reg_hot = eng_opt
        .compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64)
        .expect("compile alu hot");
    let hot_load_us = th.elapsed().as_secs_f64() * 1e6;

    let mut st = CpuState::new(0x1000, false);
    st.regs[REG_RCX as usize] = 0;
    st.regs[REG_RDX as usize] = 1;
    st.regs[REG_RDI as usize] = iters;
    let t1 = Instant::now();
    reg_hot.execute_once(&mut st);
    let a2x_opt_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st.regs[REG_RAX as usize], expected, "ALU loop mismatch!");

    // 2. a2x Ablation (DFE=off, TSO=off)
    let mut no_tso = caps;
    no_tso.has_tso = false;
    let mut eng_base = ExecutionEngine::new(EngineConfig {
        caps: no_tso,
        enable_dfe: false,
        aot_cache: None,
    });
    let reg_base = eng_base
        .compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64)
        .expect("compile alu base");
    let mut st2 = CpuState::new(0x1000, false);
    st2.regs[REG_RCX as usize] = 0;
    st2.regs[REG_RDX as usize] = 1;
    st2.regs[REG_RDI as usize] = iters;
    let t2 = Instant::now();
    reg_base.execute_once(&mut st2);
    let a2x_base_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st2.regs[REG_RAX as usize], expected, "ALU base mismatch!");

    println!(
        "  [ALU] Native ARM64         : {:8.2} ms (result=0x{:x})",
        native_ms, expected
    );
    println!(
        "  [ALU] a2x (DFE+TSO)        : {:8.2} ms ({:.2}x native time | code={}B | flags_elim={}/{})",
        a2x_opt_ms,
        a2x_opt_ms / native_ms.max(0.001),
        reg_cold.code_len,
        reg_cold.opt_stats.flags_eliminated,
        reg_cold.opt_stats.flags_before
    );
    println!(
        "  [ALU] a2x (no-DFE, no-TSO) : {:8.2} ms ({:.2}x native time | code={}B)",
        a2x_base_ms,
        a2x_base_ms / native_ms.max(0.001),
        reg_base.code_len
    );
    println!(
        "  [AOT] cold compile={cold_compile_us:.1} us | hot .a2xcache load={hot_load_us:.1} us (cache_hit={})",
        reg_hot.cache_hit
    );

    // 3. Memory-sum loop: TSO plain LDR vs weak-memory LDAR
    let mem_len: usize = 16_384;
    let data: Vec<u64> = (0..mem_len as u64).map(|i| i.wrapping_mul(31).wrapping_add(7)).collect();
    let expected_sum = native_mem_sum(&data);
    let mem_code = x86_64_mem_sum_loop();
    let repeats = 500u32;

    let reg_mem_tso = eng_opt
        .compile_region(&mem_code, 0x2000, 0x2000, GuestArch::X86_64)
        .expect("compile mem tso");
    let tm1 = Instant::now();
    for _ in 0..repeats {
        let mut s = CpuState::new(0x2000, false);
        s.regs[REG_RSI as usize] = data.as_ptr() as u64;
        s.regs[REG_RDI as usize] = data.len() as u64;
        reg_mem_tso.execute_once(&mut s);
        assert_eq!(s.regs[REG_RAX as usize], expected_sum);
    }
    let mem_tso_ms = tm1.elapsed().as_secs_f64() * 1000.0;

    let reg_mem_ldar = eng_base
        .compile_region(&mem_code, 0x2000, 0x2000, GuestArch::X86_64)
        .expect("compile mem ldar");
    let tm2 = Instant::now();
    for _ in 0..repeats {
        let mut s = CpuState::new(0x2000, false);
        s.regs[REG_RSI as usize] = data.as_ptr() as u64;
        s.regs[REG_RDI as usize] = data.len() as u64;
        reg_mem_ldar.execute_once(&mut s);
        assert_eq!(s.regs[REG_RAX as usize], expected_sum);
    }
    let mem_ldar_ms = tm2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "  [MEM] a2x TSO plain LDR    : {:8.2} ms (plain_loads={}, ldar={})",
        mem_tso_ms, reg_mem_tso.tso_plain_loads, reg_mem_tso.ordered_loads
    );
    println!(
        "  [MEM] a2x non-TSO LDAR     : {:8.2} ms ({:.2}x slower | plain_loads={}, ldar={})",
        mem_ldar_ms,
        mem_ldar_ms / mem_tso_ms.max(0.001),
        reg_mem_ldar.tso_plain_loads,
        reg_mem_ldar.ordered_loads
    );

    // 4. Native Thunk smoke check
    let mut thunks = ThunkRegistry::new();
    thunks.bind_symbol("memcpy", 0x9000);
    let src = vec![0xABu8; 64];
    let mut dst = vec![0u8; 64];
    let tk = thunks.lookup_addr(0x9000).expect("thunk bound");
    unsafe {
        thunks.invoke(tk, dst.as_mut_ptr() as usize, src.as_ptr() as usize, dst.len());
    }
    assert_eq!(src, dst);
    let _ = BuiltinThunk::Memcpy;
    println!("  [THUNK] native memcpy verified (calls={})", thunks.calls_memcpy);
    let _ = fs::remove_dir_all(&cache_dir);
}

fn cmd_run(args: &[String]) {
    let mut enable_dfe = true;
    let mut caps = TargetCaps::detect_host();
    let mut cache_dir: Option<String> = None;
    let mut dump_ir = false;
    let mut path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-dfe" => enable_dfe = false,
            "--no-tso" => caps.has_tso = false,
            "--dump-ir" => dump_ir = true,
            "--aot-cache" if i + 1 < args.len() => {
                cache_dir = Some(args[i + 1].clone());
                i += 1;
            }
            s => path = Some(s.to_string()),
        }
        i += 1;
    }

    let Some(path) = path else {
        print_usage();
        std::process::exit(2);
    };
    let data = fs::read(&path).expect("failed to read ELF");
    let elf = parse_static_elf(&data).expect("failed to parse ELF");
    let mut eng = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe,
        aot_cache: cache_dir.map(AotCache::new),
    });

    if dump_ir {
        let ir = eng
            .lift(&elf.flat_code, elf.base_va, elf.entry_va, elf.arch)
            .expect("lift failed");
        println!("{ir}");
    }

    let mut state = CpuState::new(elf.entry_va, elf.arch == GuestArch::I386);
    let mut handler = LinuxSyscallHandler::new();
    eng.run_with_syscalls(&elf.flat_code, elf.base_va, elf.arch, &mut state, &mut handler)
        .expect("execution failed");
    std::process::exit(handler.exit_code.unwrap_or(0));
}
