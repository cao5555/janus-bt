use a2x_core::cache::AotCache;
use a2x_core::caps::TargetCaps;
use a2x_core::ir::GuestArch;
use a2x_core::runtime::{EngineConfig, ExecutionEngine};
use a2x_core::state::{
    CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP, SENTINEL_RETURN_VA,
};
use a2x_os::linux_elf::{LinuxSyscallHandler, MappedElf};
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
        "-h" | "--help" => print_usage(),
        _ => cmd_run(&args[1..]),
    }
}

fn print_usage() {
    println!("a2x — Apple Silicon-first decoupled bidirectional binary translator (Phase 2.2)");
    println!("Usage:");
    println!("  a2x info");
    println!("  a2x bench [--iters N]");
    println!("  a2x [run] [--no-dfe] [--no-tso] [--no-ibc] [--aot-cache <dir>] [--dump-ir] <elf>");
}

fn cmd_info() {
    let caps = TargetCaps::detect_host();
    println!("Host CPU  : {}", TargetCaps::host_brand());
    println!("Host Arch : {}", env::consts::ARCH);
    println!("TargetCaps: {caps}");
    println!("Backends  : arm64 (active + inline IBC + 1:1 NEON/SSE2), x86_64 (Phase 4 placeholder)");
    println!("Frontends : x86_64 + i386 (GPR + SSE/SSE2) via iced-x86, arm64 (Phase 4 placeholder)");
}

fn x86_64_alu_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        0x48, 0x01, 0xC8,       // add rax, rcx
        0x48, 0x31, 0xD0,       // xor rax, rdx
        0x48, 0x83, 0xC1, 0x01, // add rcx, 1
        0x48, 0x83, 0xC2, 0x03, // add rdx, 3
        0x48, 0x39, 0xF9,       // cmp rcx, rdi
        0x72, 0xED,             // jb -19 (-> +3)
        0xC3,                   // ret
    ]
}

fn x86_64_mem_sum_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        0x48, 0x8B, 0x16,       // mov rdx, [rsi]
        0x48, 0x01, 0xD0,       // add rax, rdx
        0x48, 0x83, 0xC6, 0x08, // add rsi, 8
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF0,             // jne -16 (-> +3)
        0xC3,                   // ret
    ]
}

/// Multi-function x86_64 CALL/RET workload for inline IBC benchmark:
///   caller @ +0:
///     call +13 (callee @ +16)
///     sub rdi, 1
///     jne caller
///     ret
///   callee @ +16:
///     add rax, 7
///     xor rax, rdi
///     ret
fn x86_64_call_ret_code() -> Vec<u8> {
    vec![
        // caller @ +0 (11 bytes)
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call +11 -> +16
        0x48, 0x83, 0xEF, 0x01,       // sub rdi, 1
        0x75, 0xF5,                   // jne -11 -> +0
        0xC3,                         // ret @ +11
        0x90, 0x90, 0x90, 0x90,       // pad to +16
        // callee @ +16
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0x48, 0x31, 0xF8,             // xor rax, rdi
        0xC3,                         // ret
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

#[inline(never)]
fn native_callee(rax: u64, rdi: u64) -> u64 {
    black_box(rax.wrapping_add(7) ^ rdi)
}

fn native_call_ret_loop(iters: u64) -> u64 {
    let mut rax: u64 = 0;
    let mut rdi = iters;
    while rdi > 0 {
        rax = native_callee(rax, rdi);
        rdi -= 1;
    }
    black_box(rax)
}

/// x86_64 SSE2 scalar f64 loop:
///   loop:
///     addsd xmm0, xmm1
///     mulsd xmm0, xmm2
///     sub rdi, 1
///     jne loop
///   ret
fn x86_64_sse2_scalar_f64_loop() -> Vec<u8> {
    vec![
        0xF2, 0x0F, 0x58, 0xC1, // addsd xmm0, xmm1
        0xF2, 0x0F, 0x59, 0xC2, // mulsd xmm0, xmm2
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF2,             // jne -14 (-> +0)
        0xC3,                   // ret
    ]
}

/// x86_64 SSE 128-bit packed 4xf32 SIMD loop:
///   loop:
///     addps xmm0, xmm1
///     mulps xmm0, xmm2
///     sub rdi, 1
///     jne loop
///   ret
fn x86_64_sse_simd_4xf32_loop() -> Vec<u8> {
    vec![
        0x0F, 0x58, 0xC1,       // addps xmm0, xmm1
        0x0F, 0x59, 0xC2,       // mulps xmm0, xmm2
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF4,             // jne -12 (-> +0)
        0xC3,                   // ret
    ]
}

fn native_scalar_f64_loop(iters: u64) -> f64 {
    let mut x = 1.0f64;
    let a = 0.5f64;
    let b = 0.999999f64;
    for _ in 0..iters {
        x = black_box((x + a) * b);
    }
    x
}

fn native_simd_4xf32_loop(iters: u64) -> [f32; 4] {
    let mut x = [1.0f32, 2.0, 3.0, 4.0];
    let a = [0.25f32, 0.5, 0.75, 1.0];
    let b = [0.999f32, 0.998, 0.997, 0.996];
    for _ in 0..iters {
        for k in 0..4 {
            x[k] = (x[k] + a[k]) * b[k];
        }
        black_box(&mut x);
    }
    x
}

fn cmd_bench(iters: u64) {
    let caps = TargetCaps::detect_host();
    println!("=== a2x Phase 2.1 Apple Silicon Benchmark ===");
    println!("Host: {} | {caps}", TargetCaps::host_brand());
    println!("ALU loop iterations: {iters}");

    let alu_code = x86_64_alu_loop();
    let t0 = Instant::now();
    let expected = native_alu_loop(iters);
    let native_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cache_dir = std::env::temp_dir().join("a2x-bench-cache");
    let _ = fs::remove_dir_all(&cache_dir);
    let mut eng_opt = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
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

    let mut no_tso = caps;
    no_tso.has_tso = false;
    let mut eng_base = ExecutionEngine::new(EngineConfig {
        caps: no_tso,
        enable_dfe: false,
        enable_ibc: false,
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

    // 2. Memory-sum loop: TSO plain LDR vs weak-memory LDAR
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

    // 3. Multi-function CALL/RET inline IBC benchmark
    let call_iters: u64 = 2_000_000;
    let tc_nat = Instant::now();
    let expected_call = native_call_ret_loop(call_iters);
    let call_nat_ms = tc_nat.elapsed().as_secs_f64() * 1000.0;

    let call_code = x86_64_call_ret_code();
    let mut stack_buf = vec![0u8; 4096];
    let sp_init = stack_buf.as_ptr() as u64 + 4080;
    stack_buf[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());

    let mut eng_ibc = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
        aot_cache: None,
    });
    let mut s_ibc = CpuState::new(0x3000, false);
    s_ibc.regs[REG_RAX as usize] = 0;
    s_ibc.regs[REG_RDI as usize] = call_iters;
    s_ibc.regs[REG_RSP as usize] = sp_init;
    let tc_ibc = Instant::now();
    eng_ibc
        .call_guest_fn(&call_code, 0x3000, GuestArch::X86_64, &mut s_ibc)
        .expect("call/ret ibc on");
    let call_ibc_ms = tc_ibc.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_ibc.regs[REG_RAX as usize], expected_call, "CALL/RET IBC mismatch!");

    stack_buf[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let mut eng_noibc = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: false,
        aot_cache: None,
    });
    let mut s_noibc = CpuState::new(0x3000, false);
    s_noibc.regs[REG_RAX as usize] = 0;
    s_noibc.regs[REG_RDI as usize] = call_iters;
    s_noibc.regs[REG_RSP as usize] = sp_init;
    let tc_noibc = Instant::now();
    eng_noibc
        .call_guest_fn(&call_code, 0x3000, GuestArch::X86_64, &mut s_noibc)
        .expect("call/ret ibc off");
    let call_noibc_ms = tc_noibc.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_noibc.regs[REG_RAX as usize], expected_call, "CALL/RET no-IBC mismatch!");

    println!("  [CALL/IBC] ({call_iters} CALL+RET pairs across 2 x86_64 functions)");
    println!("    Native ARM64 (no-inline) : {:8.2} ms", call_nat_ms);
    println!(
        "    a2x Inline IBC ON        : {:8.2} ms ({:.2}x native | ibc_hits={})",
        call_ibc_ms,
        call_ibc_ms / call_nat_ms.max(0.001),
        s_ibc.ibc_hits
    );
    println!(
        "    a2x IBC OFF (dispatcher) : {:8.2} ms ({:.2}x slower than IBC ON)",
        call_noibc_ms,
        call_noibc_ms / call_ibc_ms.max(0.001)
    );

    // 4. SSE2 scalar f64 & 128-bit 4xf32 SIMD benchmarks
    let fp_iters: u64 = 20_000_000;
    let tf_nat = Instant::now();
    let exp_f64 = native_scalar_f64_loop(fp_iters);
    let f64_nat_ms = tf_nat.elapsed().as_secs_f64() * 1000.0;

    let f64_code = x86_64_sse2_scalar_f64_loop();
    let reg_f64 = eng_opt
        .compile_region(&f64_code, 0x4000, 0x4000, GuestArch::X86_64)
        .expect("compile sse2 f64");
    let mut sf = CpuState::new(0x4000, false);
    sf.regs[REG_RDI as usize] = fp_iters;
    sf.xmm[0][0] = 1.0f64.to_bits();
    sf.xmm[1][0] = 0.5f64.to_bits();
    sf.xmm[2][0] = 0.999999f64.to_bits();
    let tf_a2x = Instant::now();
    reg_f64.execute_once(&mut sf);
    let f64_a2x_ms = tf_a2x.elapsed().as_secs_f64() * 1000.0;
    let got_f64 = f64::from_bits(sf.xmm[0][0]);
    assert_eq!(got_f64.to_bits(), exp_f64.to_bits(), "SSE2 f64 bit mismatch!");

    let ts_nat = Instant::now();
    let exp_simd = native_simd_4xf32_loop(fp_iters);
    let simd_nat_ms = ts_nat.elapsed().as_secs_f64() * 1000.0;

    let simd_code = x86_64_sse_simd_4xf32_loop();
    let reg_simd = eng_opt
        .compile_region(&simd_code, 0x5000, 0x5000, GuestArch::X86_64)
        .expect("compile sse 4xf32");
    let pack4 = |v: [f32; 4]| -> [u64; 2] {
        [
            (v[0].to_bits() as u64) | ((v[1].to_bits() as u64) << 32),
            (v[2].to_bits() as u64) | ((v[3].to_bits() as u64) << 32),
        ]
    };
    let unpack4 = |q: [u64; 2]| -> [f32; 4] {
        [
            f32::from_bits(q[0] as u32),
            f32::from_bits((q[0] >> 32) as u32),
            f32::from_bits(q[1] as u32),
            f32::from_bits((q[1] >> 32) as u32),
        ]
    };
    let mut ss = CpuState::new(0x5000, false);
    ss.regs[REG_RDI as usize] = fp_iters;
    ss.xmm[0] = pack4([1.0, 2.0, 3.0, 4.0]);
    ss.xmm[1] = pack4([0.25, 0.5, 0.75, 1.0]);
    ss.xmm[2] = pack4([0.999, 0.998, 0.997, 0.996]);
    let ts_a2x = Instant::now();
    reg_simd.execute_once(&mut ss);
    let simd_a2x_ms = ts_a2x.elapsed().as_secs_f64() * 1000.0;
    let got_simd = unpack4(ss.xmm[0]);
    for k in 0..4 {
        assert_eq!(got_simd[k].to_bits(), exp_simd[k].to_bits(), "SSE lane {k} mismatch!");
    }

    println!("  [SSE2/FP] ({fp_iters} iters, BIT-EXACT)");
    println!("    Scalar f64 Native ARM64  : {:8.2} ms", f64_nat_ms);
    println!(
        "    Scalar f64 a2x (V0..V15) : {:8.2} ms ({:.2}x native)",
        f64_a2x_ms,
        f64_a2x_ms / f64_nat_ms.max(0.001)
    );
    println!("    SIMD 4xf32 Native ARM64  : {:8.2} ms", simd_nat_ms);
    println!(
        "    SIMD 4xf32 a2x (NEON)    : {:8.2} ms ({:.2}x native)",
        simd_a2x_ms,
        simd_a2x_ms / simd_nat_ms.max(0.001)
    );

    // 5. Native Thunk smoke check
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
    let mut enable_ibc = true;
    let mut caps = TargetCaps::detect_host();
    let mut cache_dir: Option<String> = None;
    let mut dump_ir = false;
    let mut path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-dfe" => enable_dfe = false,
            "--no-tso" => caps.has_tso = false,
            "--no-ibc" => enable_ibc = false,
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
    let mapped = MappedElf::from_bytes(&data).expect("failed to map ELF");
    let mut eng = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe,
        enable_ibc,
        aot_cache: cache_dir.map(AotCache::new),
    });

    if dump_ir {
        let ir = eng
            .lift(
                &mapped.image,
                mapped.guest_base,
                mapped.initial_rip,
                mapped.elf.arch,
            )
            .expect("lift failed");
        println!("{ir}");
    }

    let mut state = CpuState::new(mapped.initial_rip, mapped.elf.arch == GuestArch::I386);
    state.regs[REG_RSP as usize] = mapped.initial_rsp;
    let mut handler = LinuxSyscallHandler::new();
    eng.run_with_syscalls(
        &mapped.image,
        mapped.guest_base,
        mapped.elf.arch,
        &mut state,
        &mut handler,
    )
    .expect("execution failed");
    std::process::exit(handler.exit_code.unwrap_or(0));
}
