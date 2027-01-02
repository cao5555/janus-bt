use janus_core::backend::x86_64::verify_x86_64_encoding;
use janus_core::backend::X86HostAbi;
use janus_core::cache::{AotBundle, AotCache};
use janus_core::caps::TargetCaps;
use janus_core::ir::GuestArch;
use janus_core::runtime::{EngineConfig, ExecutionEngine};
use janus_core::state::{
    CpuState, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP, SENTINEL_RETURN_VA,
};
use janus_os::darwin_macho::{run_macho_arm64, MappedMachO};
use janus_os::linux_elf::{LinuxSyscallHandler, MappedElf};
use janus_thunk::darwin_arm64::{
    collect_darwin_stub_thunks, darwin_arm64_thunk_count, lookup_darwin_arm64_thunk,
};
use janus_thunk::{BuiltinThunk, ThunkRegistry};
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
        "macho-info" => cmd_macho_info(&args[2..]),
        "macho-audit" => cmd_macho_audit(&args[2..]),
        "run-macho" => cmd_run_macho(&args[2..]),
        "aot-compile" => cmd_aot_compile(&args[2..]),
        "-h" | "--help" => print_usage(),
        _ => cmd_run(&args[1..]),
    }
}

fn print_usage() {
    println!("janus — bidirectional binary translator (x86_64/i386 <-> ARM64, Phase 4.6)");
    println!("Usage:");
    println!("  janus info");
    println!("  janus bench [--iters N]");
    println!("  janus macho-info <mach-o>");
    println!("  janus macho-audit [--abi win64|sysv] [--avx2] <mach-o>");
    println!("  janus run-macho [--no-dfe] [--no-ibc] [--sched|--no-sched] <mach-o>");
    println!("  janus aot-compile [--arch arm64|x86_64] [--abi win64|sysv] [--avx2] [-o <out.janusbin>] <elf|mach-o>");
    println!("  janus [run] [--no-dfe] [--no-tso] [--no-ibc] [--sched|--no-sched] [--no-thunks] [--stats] [--aot-cache <dir>] [--aot-bundle <file.janusbin>] [--dump-ir] <elf>");
}

fn cmd_info() {
    let caps = TargetCaps::detect_host();
    println!("Host CPU  : {}", TargetCaps::host_brand());
    println!("Host Arch : {}", env::consts::ARCH);
    println!("TargetCaps: {caps}");
    println!("Backends  : arm64 (active + 16MiB JitArena + BL/RET RAS + NEON + IBC), x86_64 (SysV+Win64 + AVX2/FMA3 + hot-reg remap + inline IBC/RAS + C FFI)");
    println!("Frontends : x86_64 + i386 (GPR + LSE + TLS + REP + SSE/SSE2) via iced-x86, arm64 (AArch64 + arm64e hints + 3-op SIMD/FMA + TPIDRRO_EL0)");
    println!(
        "Thunks    : {} Darwin libSystem ARM64 + {} SysV x86_64 symbols registered",
        darwin_arm64_thunk_count(),
        janus_thunk::sysv_x86_64::sysv_x86_64_thunk_count()
    );
}

// --- Guest x86_64 benchmarks ---

/// ALU + immediate shifts loop (50M iters):
///   add rax, rcx; xor rax, rdx; shl rdx, 1; add rcx, 1; cmp rcx, rdi; jb loop; ret
fn x86_64_alu_shift_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        // loop @ +3:
        0x48, 0x01, 0xC8,       // add rax, rcx (3B)
        0x48, 0x31, 0xD0,       // xor rax, rdx (3B)
        0x48, 0xC1, 0xE2, 0x01, // shl rdx, 1   (4B)
        0x48, 0x83, 0xC1, 0x01, // add rcx, 1   (4B)
        0x48, 0x39, 0xF9,       // cmp rcx, rdi (3B)
        0x72, 0xED,             // jb -19 (-> +3)
        0xC3,                   // ret
    ]
}

/// Memory array sum loop (tests TSO + Post-Index LDR [X6], #8 fusion):
fn x86_64_mem_sum_loop() -> Vec<u8> {
    vec![
        0x48, 0x31, 0xC0,       // xor rax, rax
        // loop @ +3:
        0x48, 0x8B, 0x16,       // mov rdx, [rsi]
        0x48, 0x83, 0xC6, 0x08, // add rsi, 8      <- fused with mov into LDR [X6], #8!
        0x48, 0x01, 0xD0,       // add rax, rdx
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF0,             // jne -16 (-> +3)
        0xC3,                   // ret
    ]
}

/// Multi-function CALL/RET workload (tests Leaf Inlining vs Zero-Write Fast IBC vs IBC OFF):
fn x86_64_call_ret_code() -> Vec<u8> {
    vec![
        // caller @ +0:
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call +11 -> +16
        0x48, 0x83, 0xEF, 0x01,       // sub rdi, 1
        0x75, 0xF5,                   // jne -11 -> +0
        0xC3,                         // ret
        0x90, 0x90, 0x90, 0x90,       // pad to +16
        // callee @ +16 (safe leaf helper):
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0x48, 0x31, 0xF8,             // xor rax, rdi
        0xC3,                         // ret
    ]
}

fn x86_64_sse2_scalar_f64_loop() -> Vec<u8> {
    vec![
        0xF2, 0x0F, 0x58, 0xC1, // addsd xmm0, xmm1
        0xF2, 0x0F, 0x59, 0xC2, // mulsd xmm0, xmm2
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF2,             // jne -14 (-> +0)
        0xC3,                   // ret
    ]
}

fn x86_64_sse_simd_4xf32_loop() -> Vec<u8> {
    vec![
        0x0F, 0x58, 0xC1,       // addps xmm0, xmm1
        0x0F, 0x59, 0xC2,       // mulps xmm0, xmm2
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1
        0x75, 0xF4,             // jne -12 (-> +0)
        0xC3,                   // ret
    ]
}

// --- Honest native -O3 ARM64 baselines (NO black_box inside loops!) ---

#[inline(never)]
fn native_alu_shift_loop(iters: u64, mut rdx: u64) -> u64 {
    let mut rax: u64 = 0;
    let mut rcx: u64 = 0;
    while rcx < iters {
        rax = rax.wrapping_add(rcx);
        rax ^= rdx;
        rdx = rdx.wrapping_shl(1);
        rcx = rcx.wrapping_add(1);
    }
    rax
}

#[inline(never)]
fn native_mem_sum(buf: &[u64]) -> u64 {
    let mut sum = 0u64;
    for &x in buf {
        sum = sum.wrapping_add(x);
    }
    sum
}

#[inline(never)]
fn native_call_ret_loop(iters: u64) -> u64 {
    let mut rax: u64 = 0;
    let mut rdi = iters;
    while rdi > 0 {
        rax = rax.wrapping_add(7) ^ rdi;
        rdi -= 1;
    }
    rax
}

#[inline(never)]
fn native_scalar_f64_loop(iters: u64, mut x: f64, a: f64, b: f64) -> f64 {
    for _ in 0..iters {
        x = (x + a) * b;
    }
    x
}

#[inline(never)]
fn native_simd_4xf32_loop(iters: u64, mut x: [f32; 4], a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    for _ in 0..iters {
        x[0] = (x[0] + a[0]) * b[0];
        x[1] = (x[1] + a[1]) * b[1];
        x[2] = (x[2] + a[2]) * b[2];
        x[3] = (x[3] + a[3]) * b[3];
    }
    x
}

fn pct(native_ms: f64, janus_ms: f64) -> f64 {
    (native_ms / janus_ms.max(0.0001)) * 100.0
}

fn cmd_bench(iters: u64) {
    let caps = TargetCaps::detect_host();
    println!("=== janus Phase 2.6 Honest Apples-to-Apples Benchmark ===");
    println!("Host: {} | {caps}", TargetCaps::host_brand());
    println!("(Native baselines use -O3 with NO black_box inside loops; higher % = closer to native)\n");

    let cache_dir = std::env::temp_dir().join("janus-bench-cache");
    let _ = fs::remove_dir_all(&cache_dir);
    let mut eng_opt = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: true,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: Some(AotCache::new(&cache_dir)),
    });
    let mut no_tso = caps;
    no_tso.has_tso = false;
    let mut eng_unopt = ExecutionEngine::new(EngineConfig {
        caps: no_tso,
        enable_dfe: false,
        enable_ibc: false,
        enable_inline: false,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    });

    // 1. ALU + Immediate Shifts
    let alu_code = x86_64_alu_shift_loop();
    let t0 = Instant::now();
    let exp_alu = black_box(native_alu_shift_loop(black_box(iters), black_box(1)));
    let nat_alu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tc = Instant::now();
    let reg_alu_cold = eng_opt.compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64).unwrap();
    let cold_us = tc.elapsed().as_secs_f64() * 1e6;
    let th = Instant::now();
    let reg_alu_hot = eng_opt.compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64).unwrap();
    let hot_us = th.elapsed().as_secs_f64() * 1e6;
    let reg_alu_unopt = eng_unopt.compile_region(&alu_code, 0x1000, 0x1000, GuestArch::X86_64).unwrap();

    let mut s1 = CpuState::new(0x1000, false);
    s1.regs[REG_RDX as usize] = 1;
    s1.regs[REG_RDI as usize] = iters;
    let ta1 = Instant::now();
    reg_alu_hot.execute_once(&mut s1);
    let janus_alu_ms = ta1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s1.regs[REG_RAX as usize], exp_alu);

    let mut s2 = CpuState::new(0x1000, false);
    s2.regs[REG_RDX as usize] = 1;
    s2.regs[REG_RDI as usize] = iters;
    let ta2 = Instant::now();
    reg_alu_unopt.execute_once(&mut s2);
    let unopt_alu_ms = ta2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s2.regs[REG_RAX as usize], exp_alu);

    println!("[1. ALU + Imm Shifts] ({iters} iters)");
    println!("  Native ARM64 (-O3)       : {:7.2} ms (100.0%)", nat_alu_ms);
    println!(
        "  janus Optimized (DFE+UBFM) : {:7.2} ms ({:5.1}% of native | flags_elim={}/{} | imm_shifts={})",
        janus_alu_ms,
        pct(nat_alu_ms, janus_alu_ms),
        reg_alu_cold.opt_stats.flags_eliminated,
        reg_alu_cold.opt_stats.flags_before,
        reg_alu_cold.imm_shifts_emitted
    );
    println!(
        "  janus Unoptimized          : {:7.2} ms ({:5.1}% of native)",
        unopt_alu_ms,
        pct(nat_alu_ms, unopt_alu_ms)
    );
    println!("  .januscache cold -> hot    : {cold_us:.1} us -> {hot_us:.1} us ({:.1}x faster)", cold_us / hot_us.max(0.1));

    // 2. Memory Array Sum (TSO + Post-Index LDR [X6], #8 vs LDAR)
    let data: Vec<u64> = (0..16_384u64).map(|i| i.wrapping_mul(31).wrapping_add(7)).collect();
    let repeats = 1000u32;
    let tm_nat = Instant::now();
    let mut exp_sum = 0u64;
    for _ in 0..repeats {
        exp_sum = black_box(native_mem_sum(black_box(&data)));
    }
    let nat_mem_ms = tm_nat.elapsed().as_secs_f64() * 1000.0;

    let mem_code = x86_64_mem_sum_loop();
    let reg_mem_opt = eng_opt.compile_region(&mem_code, 0x2000, 0x2000, GuestArch::X86_64).unwrap();
    let tm1 = Instant::now();
    for _ in 0..repeats {
        let mut s = CpuState::new(0x2000, false);
        s.regs[REG_RSI as usize] = data.as_ptr() as u64;
        s.regs[REG_RDI as usize] = data.len() as u64;
        reg_mem_opt.execute_once(&mut s);
        assert_eq!(s.regs[REG_RAX as usize], exp_sum);
    }
    let opt_mem_ms = tm1.elapsed().as_secs_f64() * 1000.0;

    let reg_mem_unopt = eng_unopt.compile_region(&mem_code, 0x2000, 0x2000, GuestArch::X86_64).unwrap();
    let tm2 = Instant::now();
    for _ in 0..repeats {
        let mut s = CpuState::new(0x2000, false);
        s.regs[REG_RSI as usize] = data.as_ptr() as u64;
        s.regs[REG_RDI as usize] = data.len() as u64;
        reg_mem_unopt.execute_once(&mut s);
        assert_eq!(s.regs[REG_RAX as usize], exp_sum);
    }
    let unopt_mem_ms = tm2.elapsed().as_secs_f64() * 1000.0;

    println!("\n[2. Memory Array Sum] (16.4M u64 loads)");
    println!("  Native ARM64 (-O3)       : {:7.2} ms (100.0%)", nat_mem_ms);
    println!(
        "  janus NEON VecSumU64 (8x)  : {:7.2} ms ({:5.1}% of native | vec_loops_fused={})",
        opt_mem_ms,
        pct(nat_mem_ms, opt_mem_ms),
        reg_mem_opt.opt_stats.vec_loops_fused
    );
    println!(
        "  janus non-TSO LDAR         : {:7.2} ms ({:5.1}% of native | ldar={})",
        unopt_mem_ms,
        pct(nat_mem_ms, unopt_mem_ms),
        reg_mem_unopt.ordered_loads
    );

    // 3. Multi-function CALL/RET (Leaf Inlined vs Zero-Write Fast IBC vs IBC OFF)
    let call_iters = 5_000_000u64;
    let tc_nat = Instant::now();
    let exp_call = black_box(native_call_ret_loop(black_box(call_iters)));
    let nat_call_ms = tc_nat.elapsed().as_secs_f64() * 1000.0;

    let call_code = x86_64_call_ret_code();
    let mut stack = vec![0u8; 4096];
    let sp_init = stack.as_ptr() as u64 + 4080;

    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let mut s_inl = CpuState::new(0x3000, false);
    s_inl.regs[REG_RDI as usize] = call_iters;
    s_inl.regs[REG_RSP as usize] = sp_init;
    let tc_inl = Instant::now();
    eng_opt.call_guest_fn(&call_code, 0x3000, GuestArch::X86_64, &mut s_inl).unwrap();
    let inl_call_ms = tc_inl.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_inl.regs[REG_RAX as usize], exp_call);

    let mut eng_fast_ibc = ExecutionEngine::new(EngineConfig {
        caps,
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: false,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    });
    stack[4080..4088].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
    let mut s_ibc = CpuState::new(0x3000, false);
    s_ibc.regs[REG_RDI as usize] = call_iters;
    s_ibc.regs[REG_RSP as usize] = sp_init;
    let tc_ibc = Instant::now();
    eng_fast_ibc.call_guest_fn(&call_code, 0x3000, GuestArch::X86_64, &mut s_ibc).unwrap();
    let fast_ibc_ms = tc_ibc.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(s_ibc.regs[REG_RAX as usize], exp_call);

    println!("\n[3. Multi-Fn CALL/RET] ({call_iters} pairs)");
    println!("  Native ARM64 (-O3)       : {:7.2} ms (100.0%)", nat_call_ms);
    println!(
        "  janus Leaf-Inlined         : {:7.2} ms ({:5.1}% of native)",
        inl_call_ms,
        pct(nat_call_ms, inl_call_ms)
    );
    println!(
        "  janus Hardware BL/RET RAS  : {:7.2} ms ({:5.1}% of native | direct_patches_applied={})",
        fast_ibc_ms,
        pct(nat_call_ms, fast_ibc_ms),
        eng_fast_ibc.direct_patches_applied
    );

    // 4. SSE2 Scalar f64 & 128-bit 4xf32 SIMD (BIT-EXACT)
    let fp_iters = 20_000_000u64;
    let tf_nat = Instant::now();
    let exp_f64 = black_box(native_scalar_f64_loop(black_box(fp_iters), black_box(1.0), black_box(0.5), black_box(0.999999)));
    let nat_f64_ms = tf_nat.elapsed().as_secs_f64() * 1000.0;

    let f64_code = x86_64_sse2_scalar_f64_loop();
    let reg_f64 = eng_opt.compile_region(&f64_code, 0x4000, 0x4000, GuestArch::X86_64).unwrap();
    let mut sf = CpuState::new(0x4000, false);
    sf.regs[REG_RDI as usize] = fp_iters;
    sf.xmm[0][0] = 1.0f64.to_bits();
    sf.xmm[1][0] = 0.5f64.to_bits();
    sf.xmm[2][0] = 0.999999f64.to_bits();
    let tf_a = Instant::now();
    reg_f64.execute_once(&mut sf);
    let janus_f64_ms = tf_a.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(sf.xmm[0][0], exp_f64.to_bits());

    let ts_nat = Instant::now();
    let exp_simd = black_box(native_simd_4xf32_loop(
        black_box(fp_iters),
        black_box([1.0, 2.0, 3.0, 4.0]),
        black_box([0.25, 0.5, 0.75, 1.0]),
        black_box([0.999, 0.998, 0.997, 0.996]),
    ));
    let nat_simd_ms = ts_nat.elapsed().as_secs_f64() * 1000.0;

    let simd_code = x86_64_sse_simd_4xf32_loop();
    let reg_simd = eng_opt.compile_region(&simd_code, 0x5000, 0x5000, GuestArch::X86_64).unwrap();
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
    let ts_a = Instant::now();
    reg_simd.execute_once(&mut ss);
    let janus_simd_ms = ts_a.elapsed().as_secs_f64() * 1000.0;
    let got_simd = unpack4(ss.xmm[0]);
    for k in 0..4 {
        assert_eq!(got_simd[k].to_bits(), exp_simd[k].to_bits());
    }

    println!("\n[4. SSE2 Scalar f64] ({fp_iters} iters, BIT-EXACT)");
    println!("  Native ARM64 (-O3)       : {:7.2} ms (100.0%)", nat_f64_ms);
    println!("  janus (pinned V0..V15)     : {:7.2} ms ({:5.1}% of native)", janus_f64_ms, pct(nat_f64_ms, janus_f64_ms));

    println!("\n[5. SSE2 SIMD 4xf32] ({fp_iters} iters, BIT-EXACT)");
    println!("  Native ARM64 (-O3)       : {:7.2} ms (100.0%)", nat_simd_ms);
    println!("  janus (128-bit NEON)       : {:7.2} ms ({:5.1}% of native)", janus_simd_ms, pct(nat_simd_ms, janus_simd_ms));

    // 6. Bulk REP MOVSB + REP STOSB (1 MiB copy + 1 MiB fill x 100 = 200 MB total)
    let bulk_len = 1024 * 1024usize;
    let bulk_reps = 100usize;
    let src_buf = vec![0x3Cu8; bulk_len];
    let mut dst_nat = vec![0u8; bulk_len];
    let mut dst_janus = vec![0u8; bulk_len];

    let tb_nat = Instant::now();
    for r in 0..bulk_reps {
        let fill_byte = black_box((r as u8).wrapping_add(1));
        dst_nat.copy_from_slice(black_box(&src_buf));
        dst_nat.fill(fill_byte);
        black_box(&dst_nat);
    }
    let nat_rep_ms = tb_nat.elapsed().as_secs_f64() * 1000.0;

    let movs_code = vec![0xF3, 0xA4, 0xC3]; // rep movsb; ret
    let stos_code = vec![0xF3, 0xAA, 0xC3]; // rep stosb; ret
    let reg_movs = eng_opt
        .compile_region(&movs_code, 0x6000, 0x6000, GuestArch::X86_64)
        .unwrap();
    let reg_stos = eng_opt
        .compile_region(&stos_code, 0x6100, 0x6100, GuestArch::X86_64)
        .unwrap();
    let tb_janus = Instant::now();
    for r in 0..bulk_reps {
        let fill_byte = (r as u8).wrapping_add(1);
        let mut sm = CpuState::new(0x6000, false);
        sm.regs[REG_RSI as usize] = src_buf.as_ptr() as u64;
        sm.regs[REG_RDI as usize] = dst_janus.as_mut_ptr() as u64;
        sm.regs[REG_RCX as usize] = bulk_len as u64;
        reg_movs.execute_once(&mut sm);

        let mut sf2 = CpuState::new(0x6100, false);
        sf2.regs[REG_RAX as usize] = fill_byte as u64;
        sf2.regs[REG_RDI as usize] = dst_janus.as_mut_ptr() as u64;
        sf2.regs[REG_RCX as usize] = bulk_len as u64;
        reg_stos.execute_once(&mut sf2);
    }
    let janus_rep_ms = tb_janus.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(dst_janus, dst_nat);

    let total_mb = ((bulk_len * 2 * bulk_reps) as f64) / (1024.0 * 1024.0);
    println!("\n[6. Bulk REP MOVSB + STOSB] ({total_mb:.0} MiB total)");
    println!(
        "  Native ARM64 (-O3)       : {:7.2} ms (100.0% | {:.1} GiB/s)",
        nat_rep_ms,
        (total_mb / 1024.0) / (nat_rep_ms / 1000.0).max(0.0001)
    );
    println!(
        "  janus NEON 32B/iter        : {:7.2} ms ({:5.1}% of native | {:.1} GiB/s)",
        janus_rep_ms,
        pct(nat_rep_ms, janus_rep_ms),
        (total_mb / 1024.0) / (janus_rep_ms / 1000.0).max(0.0001)
    );

    // Native Thunk smoke check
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
    println!("\n[THUNK] native memcpy verified (calls={})", thunks.calls_memcpy);
    let _ = fs::remove_dir_all(&cache_dir);
}

fn cmd_macho_info(args: &[String]) {
    let Some(path) = args.first() else {
        print_usage();
        std::process::exit(2);
    };
    let data = fs::read(path).expect("failed to read Mach-O");
    let mapped = MappedMachO::from_bytes(&data).expect("failed to parse/map Mach-O");
    let m = &mapped.macho;
    println!("Mach-O    : {path}");
    println!("Arch      : {:?} (arm64e={})", m.arch, m.is_arm64e);
    println!("Entry VA  : 0x{:x} (mapped=0x{:x})", m.entry_va, mapped.initial_pc);
    println!(
        "VM Range  : 0x{:x}..0x{:x} (guest_base=0x{:x}, align=0x{:x})",
        m.min_vmaddr,
        m.max_vmaddr,
        mapped.guest_base,
        mapped.guest_base & 0xFFF
    );
    println!("Segments  : {}", m.segments.len());
    for s in &m.segments {
        println!(
            "  {:<14} vm=0x{:09x}..0x{:09x} file=0x{:x} ({} B)",
            s.name,
            s.vmaddr,
            s.vmaddr + s.vmsize,
            s.fileoff,
            s.filesize
        );
    }
    println!("Symbols   : {}", m.symbols.len());
    if let Some((ts, te)) = m.text_range {
        println!("__text    : 0x{ts:x}..0x{te:x} ({} B)", te - ts);
    }
    println!("__stubs   : {}", m.stubs.len());
    let mut stubs: Vec<_> = m.stubs.iter().collect();
    stubs.sort_by_key(|&(_, &va)| va);
    for (name, &va) in stubs {
        let tag = if lookup_darwin_arm64_thunk(name).is_some() {
            "thunk"
        } else {
            "unmapped"
        };
        println!("  0x{va:09x}  {name:<24} [{tag}]");
    }
    println!("__got     : {}", m.got_symbols.len());
    let mut gots: Vec<_> = m.got_symbols.iter().collect();
    gots.sort_by_key(|&(_, &va)| va);
    for (name, &va) in gots {
        println!("  0x{va:09x}  {name}");
    }
    println!("Dylibs    : {}", m.dylibs.len());
    for d in &m.dylibs {
        println!("  - {d}");
    }
}

fn cmd_macho_audit(args: &[String]) {
    let mut abi = X86HostAbi::Win64;
    let mut use_avx2 = false;
    let mut path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--abi" if i + 1 < args.len() => {
                abi = match args[i + 1].as_str() {
                    "win64" => X86HostAbi::Win64,
                    "sysv" => X86HostAbi::SysV,
                    other => {
                        eprintln!("unknown --abi value: {other} (expected win64 or sysv)");
                        std::process::exit(2);
                    }
                };
                i += 1;
            }
            "--avx2" => use_avx2 = true,
            s => path = Some(s.to_string()),
        }
        i += 1;
    }

    let Some(path) = path else {
        print_usage();
        std::process::exit(2);
    };

    let data = fs::read(&path).expect("failed to read Mach-O");
    let mapped = MappedMachO::from_bytes(&data).expect("failed to parse/map Mach-O");
    let mut caps = TargetCaps::detect_host();
    if use_avx2 {
        caps.has_avx2 = true;
        caps.has_fma = true;
    }
    let eng = ExecutionEngine::new(EngineConfig {
        caps,
        ..EngineConfig::default()
    });
    let bound = collect_darwin_stub_thunks(&mapped.mapped_stubs());
    let funcs = mapped.text_function_symbols();

    println!(
        "=== janus macho-audit: {path} | ABI={abi:?} | AVX2/FMA={use_avx2} | bound_stubs={} ===",
        bound.len()
    );
    let mut ok_count = 0usize;
    let mut total_bytes = 0usize;
    let mut total_remapped = 0usize;
    let mut total_vex = 0usize;
    for (name, va) in &funcs {
        match eng.compile_arm64_to_x86_64(mapped.image(), mapped.guest_base, *va, abi) {
            Ok((compiled, _)) => match verify_x86_64_encoding(&compiled.code) {
                Ok(insns) => {
                    ok_count += 1;
                    total_bytes += compiled.code.len();
                    total_remapped += compiled.x64_regs_remapped;
                    total_vex += compiled.vex_insts_emitted;
                    println!(
                        "  [OK ] {:<22} 0x{:x} | {:5} B | {:4} insns | remap={} | vex={} | patches={}",
                        name,
                        va,
                        compiled.code.len(),
                        insns,
                        compiled.x64_regs_remapped,
                        compiled.vex_insts_emitted,
                        compiled.patch_sites.len()
                    );
                }
                Err(e) => {
                    println!("  [BAD] {:<22} 0x{:x} | encoding error: {e}", name, va);
                }
            },
            Err(e) => {
                println!("  [ERR] {:<22} 0x{:x} | {e}", name, va);
            }
        }
    }
    println!(
        "Summary: {ok_count}/{} functions verified | {total_bytes} B x86_64 | remapped={total_remapped} | vex={total_vex} | bound_stubs={}/{}",
        funcs.len(),
        bound.len(),
        mapped.macho.stubs.len()
    );
}

fn cmd_run_macho(args: &[String]) {
    let mut enable_dfe = true;
    let mut enable_ibc = true;
    let mut enable_sched = false;
    let mut path: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "--no-dfe" => enable_dfe = false,
            "--no-ibc" => enable_ibc = false,
            "--sched" => enable_sched = true,
            "--no-sched" => enable_sched = false,
            s => path = Some(s.to_string()),
        }
    }

    let Some(path) = path else {
        print_usage();
        std::process::exit(2);
    };
    let data = fs::read(&path).expect("failed to read Mach-O");
    let mapped = MappedMachO::from_bytes(&data).expect("failed to parse/map Mach-O");
    let cfg = EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe,
        enable_ibc,
        enable_inline: true,
        enable_sched,
        count_ibc_hits: false,
        aot_cache: None,
    };
    let rc = run_macho_arm64(&mapped, cfg).expect("Mach-O execution failed");
    std::process::exit(rc as i32);
}

fn cmd_aot_compile(args: &[String]) {
    let mut target_arch = "arm64";
    let mut abi = X86HostAbi::Win64;
    let mut use_avx2 = false;
    let mut out_path: Option<String> = None;
    let mut in_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => {
                target_arch = match args[i + 1].as_str() {
                    "arm64" => "arm64",
                    "x86_64" => "x86_64",
                    other => {
                        eprintln!("unknown --arch value: {other}");
                        std::process::exit(2);
                    }
                };
                i += 1;
            }
            "--abi" if i + 1 < args.len() => {
                abi = match args[i + 1].as_str() {
                    "win64" => X86HostAbi::Win64,
                    "sysv" => X86HostAbi::SysV,
                    other => {
                        eprintln!("unknown --abi value: {other}");
                        std::process::exit(2);
                    }
                };
                i += 1;
            }
            "--avx2" => use_avx2 = true,
            "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 1;
            }
            s => in_path = Some(s.to_string()),
        }
        i += 1;
    }

    let Some(in_path) = in_path else {
        print_usage();
        std::process::exit(2);
    };
    let out_path = out_path.unwrap_or_else(|| format!("{in_path}.janusbin"));
    let data = fs::read(&in_path).expect("failed to read input binary");
    let mut caps = TargetCaps::detect_host();
    if use_avx2 {
        caps.has_avx2 = true;
        caps.has_fma = true;
    }
    let t0 = Instant::now();
    let is_elf = data.len() >= 4 && &data[0..4] == b"\x7fELF";
    let bundle = if is_elf {
        let mapped = MappedElf::from_bytes(&data).expect("failed to map ELF");
        let syms = mapped.all_thunk_symbols();
        let extra_entries: Vec<u64> = mapped.function_symbols().into_iter().map(|(_, va)| va).collect();
        let mut eng = ExecutionEngine::new(EngineConfig {
            caps,
            enable_dfe: true,
            enable_ibc: true,
            enable_inline: true,
            enable_sched: false,
            count_ibc_hits: false,
            aot_cache: None,
        });
        if mapped.elf.arch == GuestArch::X86_64 {
            janus_thunk::sysv_x86_64::bind_sysv_x86_64_thunks(&mut eng, &syms);
        }
        eng.compile_aot_bundle(
            &mapped.image,
            mapped.guest_base,
            mapped.initial_rip,
            mapped.elf.arch,
            &extra_entries,
        )
        .expect("ELF AOT bundle compile failed")
    } else {
        let mapped = MappedMachO::from_bytes(&data).expect("failed to map Mach-O");
        let entries: Vec<u64> = mapped
            .text_function_symbols()
            .into_iter()
            .map(|(_, va)| va)
            .collect();
        let entry_va = entries.first().copied().unwrap_or(mapped.guest_base);
        let eng = ExecutionEngine::new(EngineConfig {
            caps,
            enable_dfe: true,
            enable_ibc: true,
            enable_inline: true,
            enable_sched: false,
            count_ibc_hits: false,
            aot_cache: None,
        });
        if target_arch != "x86_64" {
            eprintln!("Mach-O ARM64 AOT compilation currently targets --arch x86_64");
            std::process::exit(2);
        }
        eng.compile_arm64_to_x86_64_aot_bundle(
            mapped.image(),
            mapped.guest_base,
            entry_va,
            &entries,
            abi,
        )
        .expect("Mach-O AOT bundle compile failed")
    };
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_code: usize = bundle.regions.iter().map(|(_, a)| a.code.len()).sum();
    bundle
        .save(std::path::Path::new(&out_path))
        .expect("failed to save .janusbin bundle");
    let file_len = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "AOT bundle saved: {out_path} ({file_len} B) | {} regions | {total_code} B code | base=0x{:x} | {dt_ms:.2} ms",
        bundle.regions.len(),
        bundle.base_va
    );
}

fn cmd_run(args: &[String]) {
    let mut enable_dfe = true;
    let mut enable_ibc = true;
    let mut enable_sched = false;
    let mut enable_thunks = true;
    let mut show_stats = false;
    let mut caps = TargetCaps::detect_host();
    let mut cache_dir: Option<String> = None;
    let mut bundle_path: Option<String> = None;
    let mut dump_ir = false;
    let mut path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-dfe" => enable_dfe = false,
            "--no-tso" => caps.has_tso = false,
            "--no-ibc" => enable_ibc = false,
            "--sched" => enable_sched = true,
            "--no-sched" => enable_sched = false,
            "--no-thunks" => enable_thunks = false,
            "--stats" => show_stats = true,
            "--dump-ir" => dump_ir = true,
            "--aot-cache" if i + 1 < args.len() => {
                cache_dir = Some(args[i + 1].clone());
                i += 1;
            }
            "--aot-bundle" if i + 1 < args.len() => {
                bundle_path = Some(args[i + 1].clone());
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
        enable_inline: true,
        enable_sched,
        count_ibc_hits: false,
        aot_cache: cache_dir.map(AotCache::new),
    });

    if enable_thunks && mapped.elf.arch == GuestArch::X86_64 {
        janus_thunk::sysv_x86_64::bind_sysv_x86_64_thunks(&mut eng, &mapped.all_thunk_symbols());
    }

    let mut preloaded = 0usize;
    if let Some(bp) = bundle_path {
        let bundle = AotBundle::load(std::path::Path::new(&bp)).expect("failed to load .janusbin");
        let hash = AotBundle::compute_image_hash(&mapped.image);
        match eng.preload_aot_bundle(&bundle, mapped.guest_base, hash) {
            Ok(n) => {
                preloaded = n;
                eprintln!("[janus] preloaded {n} regions from {bp} (direct_patches={})", eng.direct_patches_applied);
            }
            Err(e) => eprintln!("[janus] AOT bundle skipped: {e}"),
        }
    }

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
    state.fs_base = mapped.initial_fs_base;
    let mut handler = LinuxSyscallHandler::new();
    let t0 = Instant::now();
    eng.run_with_syscalls(
        &mapped.image,
        mapped.guest_base,
        mapped.elf.arch,
        &mut state,
        &mut handler,
    )
    .expect("execution failed");
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if show_stats {
        eprintln!(
            "[janus-stats] regions={} preloaded={} jit_compiles={} direct_patches={} pic_patches={} native_thunks={} wall_ms={wall_ms:.2}",
            eng.region_count(),
            preloaded,
            eng.jit_compiles,
            eng.direct_patches_applied,
            eng.pic_patches_applied,
            eng.native_thunk_hits
        );
    }
    let rc = handler
        .exit_code
        .unwrap_or_else(|| (state.regs[REG_RAX as usize] & 0xFF) as i32);
    std::process::exit(rc);
}
