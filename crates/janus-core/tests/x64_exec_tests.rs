#![cfg(target_arch = "x86_64")]

//! Native x86_64 CPU execution tests for Janus `ARM64 -> x86_64` translation.
//!
//! Runs directly on real x86_64 hardware (`ubuntu-latest` SysV AMD64 and
//! `windows-latest` Microsoft Win64) via `X86_64Runtime::run_arm64_native`.

use janus_core::backend::x86_64::verify_x86_64_encoding;
use janus_core::backend::X86HostAbi;
use janus_core::cache::AotBundle;
use janus_core::caps::TargetCaps;
use janus_core::runtime::{EngineConfig, ExecutionEngine, X86_64Runtime};
use janus_core::state::{CpuState, SENTINEL_RETURN_VA};

fn host_abi() -> X86HostAbi {
    #[cfg(target_os = "windows")]
    {
        X86HostAbi::Win64
    }
    #[cfg(not(target_os = "windows"))]
    {
        X86HostAbi::SysV
    }
}

fn arm64_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn x64_native_alu_loop_csel_bl_ret_shadow_ras_and_ibc() {
    let abi = host_abi();
    let mut words = vec![0xD503_201Fu32; 96]; // NOP padding

    // 0x1000 (word 0): main_fn(x2 = count)
    //   stp  x29, x30, [sp, #-16]!
    //   movz x0, #0
    //   movz x1, #0
    //   movz x3, #7
    //   movk x3, #1, lsl #16      ; x3 = 0x10007
    //   cbz  x2, done (+6 words -> word 11)
    // loop (word 6, 0x1018):
    //   bl   helper_step (+26 words -> word 32, 0x1080)
    //   add  x1, x1, #1
    //   cmp  x1, x2
    //   b.lo loop (-3 words -> word 6)
    //   nop
    // done (word 11, 0x102C):
    //   cmp  x0, x3
    //   csel x4, x0, x3, hi       ; x4 = (x0 > x3) ? x0 : x3
    //   madd x5, x2, x3, x0       ; x5 = x2 * x3 + x0
    //   movz x9, #0x1100
    //   ldp  x29, x30, [sp], #16
    //   br   x9                   ; tail-call 0x1100 via inline 16K IBC
    words[0] = 0xA9BF_7BFD;
    words[1] = 0xD280_0000;
    words[2] = 0xD280_0001;
    words[3] = 0xD280_00E3;
    words[4] = 0xF2A0_0023;
    words[5] = 0xB400_00C2;
    words[6] = 0x9400_001A;
    words[7] = 0x9100_0421;
    words[8] = 0xEB02_003F;
    words[9] = 0x54FF_FFA3;
    words[10] = 0xD503_201F;
    words[11] = 0xEB03_001F;
    words[12] = 0x9A83_8004;
    words[13] = 0x9B03_0045;
    words[14] = 0xD282_2009;
    words[15] = 0xA8C1_7BFD;
    words[16] = 0xD61F_0120;

    // 0x1080 (word 32): helper_step -> x0 = (x0 + x1) ^ x3; ret
    words[32] = 0x8B01_0000;
    words[33] = 0xCA03_0000;
    words[34] = 0xD65F_03C0;

    // 0x1100 (word 64): tail_fn -> x0 = x0 * 2 + 5; ret
    words[64] = 0x8B00_0000;
    words[65] = 0x9100_1400;
    words[66] = 0xD65F_03C0;

    let image = arm64_words_to_bytes(&words);
    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    rt.compile_and_link(&image, 0x1000, 0x1000)
        .expect("compile main_fn");
    rt.compile_and_link(&image, 0x1000, 0x1100)
        .expect("compile tail_fn");
    assert!(
        rt.direct_patches_applied >= 1,
        "BL 0x1080 must be patched to CALL rel32"
    );

    let mut saw_call_rel32 = false;
    for va in [0x1000u64, 0x1080, 0x1100] {
        let slice = rt.region_code_slice(va).expect("compiled region missing");
        verify_x86_64_encoding(slice).expect("invalid x86_64 encoding");
        if va == 0x1000 {
            let mut dec = iced_x86::Decoder::with_ip(64, slice, 0, iced_x86::DecoderOptions::NONE);
            while dec.can_decode() {
                if dec.decode().mnemonic() == iced_x86::Mnemonic::Call {
                    saw_call_rel32 = true;
                }
            }
        }
    }
    assert!(saw_call_rel32, "patched main_fn must contain CALL rel32");

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(2, 50);
    st.set_arm64_reg(29, 0x1111_2222_3333_4444);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st.set_arm64_reg(31, gsp);

    rt.run_arm64_native(&image, 0x1000, &mut st)
        .expect("run_arm64_native ALU/loop/CSEL/BL/RET");

    let mut exp_acc = 0u64;
    let x3 = (1u64 << 16) | 7u64;
    for i in 0..50u64 {
        exp_acc = exp_acc.wrapping_add(i) ^ x3;
    }
    let exp_x4 = if exp_acc > x3 { exp_acc } else { x3 };
    let exp_x5 = 50u64.wrapping_mul(x3).wrapping_add(exp_acc);
    let exp_x0 = exp_acc.wrapping_mul(2).wrapping_add(5);

    assert_eq!(st.arm64_reg(0), exp_x0);
    assert_eq!(st.arm64_reg(1), 50);
    assert_eq!(st.arm64_reg(3), x3);
    assert_eq!(st.arm64_reg(4), exp_x4);
    assert_eq!(st.arm64_reg(5), exp_x5);
    assert_eq!(st.arm64_reg(29), 0x1111_2222_3333_4444);
    assert_eq!(st.arm64_reg(30), SENTINEL_RETURN_VA);
    assert_eq!(st.arm64_reg(31), gsp);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);
    assert!(st.ibc_hits >= 1, "expected inline 16K IBC hit on BR X9");

    println!(
        "[x64_exec:{abi:?}] alu_loop_csel_bl_ret PASS: x0=0x{:x} x4=0x{:x} x5=0x{:x} direct_patches={} ibc_hits={}",
        st.arm64_reg(0),
        st.arm64_reg(4),
        st.arm64_reg(5),
        rt.direct_patches_applied,
        st.ibc_hits
    );
}

#[test]
fn x64_native_shadow_ras_mismatch_unwinds_cleanly() {
    let abi = host_abi();
    let mut words = vec![0xD503_201Fu32; 32];
    // 0x2000: caller -> bl 0x2040; mov x0, #999 (skipped); ret
    words[0] = 0x9400_0010;
    words[1] = 0xD280_7CE0;
    words[2] = 0xD65F_03C0;
    // 0x2040 (word 16): callee overwrites X30 with SENTINEL_RETURN_VA (0xDEAD_0000_0000_0000) and returns
    words[16] = 0xD280_0540; // movz x0, #42
    words[17] = 0xD2FB_D5BE; // movz x30, #0xDEAD, lsl #48
    words[18] = 0xD65F_03C0; // ret
    let image = arm64_words_to_bytes(&words);

    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    let mut st = CpuState::new(0x2000, false);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);

    rt.run_arm64_native(&image, 0x2000, &mut st)
        .expect("shadow-RAS mismatch unwind");
    assert!(rt.direct_patches_applied >= 1);
    assert_eq!(st.arm64_reg(0), 42, "caller post-BL code must not execute");
    assert_eq!(st.rip, SENTINEL_RETURN_VA);

    println!(
        "[x64_exec:{abi:?}] shadow_ras_mismatch PASS: x0={} rip=0x{:x}",
        st.arm64_reg(0),
        st.rip
    );
}

#[test]
fn x64_native_memory_ldr_str_ldp_stp_stack_frame() {
    let abi = host_abi();
    let data: [u64; 6] = [10, 20, 30, 40, 50, 60];
    let mut prefix_out: [u64; 6] = [0; 6];
    let mut gstack = vec![0u8; 4096];
    let gsp_init = unsafe { gstack.as_mut_ptr().add(3968) } as u64;

    // 0x1000:
    //   0: stp  x29, x30, [sp, #-32]!   (0xA9BE_7BFD)
    //   1: mov  x29, sp                 (0x9100_03FD)
    //   2: stp  x1, x2, [sp, #16]       (0xA901_0BE1)
    //   3: mrs  x8, tpidrro_el0         (0xD53B_D068)
    //   4: movz x0, #0                  (0xD280_0000)
    // loop (word 5):
    //   5: ldr  x3, [x1], #8            (0xF840_8423)
    //   6: add  x0, x0, x3              (0x8B03_0000)
    //   7: str  x0, [x4], #8            (0xF800_8480)
    //   8: sub  x2, x2, #1              (0xD100_0442)
    //   9: cbnz x2, loop (-4 words)     (0xB5FF_FF82)
    //  10: ldp  x5, x6, [sp, #16]       (0xA941_1BE5)
    //  11: ldp  x29, x30, [sp], #32     (0xA8C2_7BFD)
    //  12: ret                          (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0xA9BE_7BFD,
        0x9100_03FD,
        0xA901_0BE1,
        0xD53B_D068,
        0xD280_0000,
        0xF840_8423,
        0x8B03_0000,
        0xF800_8480,
        0xD100_0442,
        0xB5FF_FF82,
        0xA941_1BE5,
        0xA8C2_7BFD,
        0xD65F_03C0,
    ]);

    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(1, data.as_ptr() as u64);
    st.set_arm64_reg(2, data.len() as u64);
    st.set_arm64_reg(4, prefix_out.as_mut_ptr() as u64);
    st.set_arm64_reg(29, 0xAAAA_BBBB_CCCC_DDDD);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st.set_arm64_reg(31, gsp_init);
    st.tpidrro_el0 = 0x7FFF_DEAD_BEEF_0040;

    rt.run_arm64_native(&code, 0x1000, &mut st)
        .expect("run_arm64_native mem/LDP/STP");

    assert_eq!(st.arm64_reg(0), 210);
    assert_eq!(prefix_out, [10, 30, 60, 100, 150, 210]);
    assert_eq!(st.arm64_reg(2), 0);
    assert_eq!(st.arm64_reg(5), data.as_ptr() as u64);
    assert_eq!(st.arm64_reg(6), data.len() as u64);
    assert_eq!(st.arm64_reg(8), 0x7FFF_DEAD_BEEF_0040);
    assert_eq!(st.arm64_reg(29), 0xAAAA_BBBB_CCCC_DDDD);
    assert_eq!(st.arm64_reg(30), SENTINEL_RETURN_VA);
    assert_eq!(st.arm64_reg(31), gsp_init);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);

    println!(
        "[x64_exec:{abi:?}] mem_ldr_str_ldp_stp PASS: sum={} prefix={:?} sp_roundtrip=ok",
        st.arm64_reg(0),
        prefix_out
    );
}

#[test]
fn x64_native_scalar_fp_and_neon() {
    let abi = host_abi();
    let vec_a: [f32; 4] = [1.0, 2.5, -3.0, 4.25];
    let vec_b: [f32; 4] = [2.0, 4.0, 1.5, -2.0];
    let int_a: [u32; 4] = [10, 200, 3000, 40000];
    let int_b: [u32; 4] = [5, 15, 25, 35];

    // ARM64 @ 0x1000:
    //   ldr    q0, [x0]            (0x3DC0_0000)
    //   ldr    q1, [x1]            (0x3DC0_0021)
    //   fadd   v0.4s, v0.4s, v1.4s (0x4E21_D400)
    //   fmul   v0.4s, v0.4s, v1.4s (0x6E21_DC00)
    //   str    q0, [x2]            (0x3D80_0040)
    //   scvtf  d2, x3              (0x9E62_0062)
    //   fadd   d2, d2, d3          (0x1E63_2842)
    //   fmul   d2, d2, d6          (0x1E66_0842)
    //   fcvtzs x4, d2              (0x9E78_0044)
    //   ldr    q4, [x5]            (0x3DC0_00A4)
    //   ldr    q5, [x6]            (0x3DC0_00C5)
    //   add    v4.4s, v4.4s, v5.4s (0x4EA5_8484)
    //   str    q4, [x7]            (0x3D80_00E4)
    //   ret                        (0xD65F_03C0)
    let code = arm64_words_to_bytes(&[
        0x3DC0_0000,
        0x3DC0_0021,
        0x4E21_D400,
        0x6E21_DC00,
        0x3D80_0040,
        0x9E62_0062,
        0x1E63_2842,
        0x1E66_0842,
        0x9E78_0044,
        0x3DC0_00A4,
        0x3DC0_00C5,
        0x4EA5_8484,
        0x3D80_00E4,
        0xD65F_03C0,
    ]);

    let host_caps = TargetCaps::detect_host();
    let sse2_caps = TargetCaps {
        has_avx2: false,
        has_fma: false,
        ..host_caps
    };

    for (label, caps) in [("host_caps", host_caps), ("sse2_only", sse2_caps)] {
        let mut vec_out: [f32; 4] = [0.0; 4];
        let mut int_out: [u32; 4] = [0; 4];

        let cfg = EngineConfig {
            caps,
            ..EngineConfig::default()
        };
        let mut rt = X86_64Runtime::new(cfg, abi).expect("X86_64Runtime::new");
        let mut st = CpuState::new(0x1000, false);
        st.set_arm64_reg(0, vec_a.as_ptr() as u64);
        st.set_arm64_reg(1, vec_b.as_ptr() as u64);
        st.set_arm64_reg(2, vec_out.as_mut_ptr() as u64);
        st.set_arm64_reg(3, 19);
        st.set_arm64_v(3, [23.75f64.to_bits(), 0]);
        st.set_arm64_v(6, [2.0f64.to_bits(), 0]);
        st.set_arm64_reg(5, int_a.as_ptr() as u64);
        st.set_arm64_reg(6, int_b.as_ptr() as u64);
        st.set_arm64_reg(7, int_out.as_mut_ptr() as u64);
        st.set_arm64_reg(30, SENTINEL_RETURN_VA);

        rt.run_arm64_native(&code, 0x1000, &mut st)
            .expect("run_arm64_native FP/NEON");

        for k in 0..4 {
            let exp_f = (vec_a[k] + vec_b[k]) * vec_b[k];
            assert_eq!(
                vec_out[k].to_bits(),
                exp_f.to_bits(),
                "{label}: NEON f32 lane {k} mismatch"
            );
            assert_eq!(
                int_out[k],
                int_a[k] + int_b[k],
                "{label}: NEON ADD.4S lane {k} mismatch"
            );
        }
        // (19.0 + 23.75) * 2.0 = 85.5 -> fcvtzs = 85
        assert_eq!(f64::from_bits(st.arm64_v(2)[0]), 85.5);
        assert_eq!(st.arm64_reg(4), 85);
        assert_eq!(st.rip, SENTINEL_RETURN_VA);

        println!(
            "[x64_exec:{abi:?}] fp_neon({label}, avx2={}) PASS: d2={} x4={} add4s={:?}",
            caps.has_avx2,
            f64::from_bits(st.arm64_v(2)[0]),
            st.arm64_reg(4),
            int_out
        );
    }
}

#[test]
fn x64_native_inline_thunk_trampoline() {
    let abi = host_abi();

    fn add_mul_thunk(st: &mut CpuState) {
        let acc = st.arm64_reg(0);
        let inc = st.arm64_reg(1);
        st.set_arm64_reg(0, acc.wrapping_mul(2).wrapping_add(inc));
    }

    let mut words = vec![0xD503_201Fu32; 20];
    // 0x10000 (word 0):
    //   0: stp  x29, x30, [sp, #-16]!  (0xA9BF_7BFD)
    //   1: movz x0, #0                 (0xD280_0000)
    //   2: movz x1, #1                 (0xD280_0021)
    //   3: movz x2, #10                (0xD280_0142)
    //   4: movz x3, #150               (0xD280_12C3)
    // loop (word 5, 0x10014):
    //   5: bl   +11 words -> 0x10040   (0x9400_000B)
    //   6: sub  x2, x2, #1             (0xD100_0442)
    //   7: cbnz x2, loop (-2 words)    (0xB5FF_FFC2)
    //   8: add  x0, x0, x3             (0x8B03_0000)
    //   9: ldp  x29, x30, [sp], #16    (0xA8C1_7BFD)
    //  10: ret                         (0xD65F_03C0)
    words[0] = 0xA9BF_7BFD;
    words[1] = 0xD280_0000;
    words[2] = 0xD280_0021;
    words[3] = 0xD280_0142;
    words[4] = 0xD280_12C3;
    words[5] = 0x9400_000B;
    words[6] = 0xD100_0442;
    words[7] = 0xB5FF_FFC2;
    words[8] = 0x8B03_0000;
    words[9] = 0xA8C1_7BFD;
    words[10] = 0xD65F_03C0;
    words[16] = 0xD65F_03C0; // 0x10040: thunk VA placeholder (must not be JITted)

    let image = arm64_words_to_bytes(&words);
    let mut cfg = EngineConfig::default();
    cfg.enable_inline = false;
    cfg.count_ibc_hits = false;
    let mut rt = X86_64Runtime::new(cfg, abi).expect("X86_64Runtime::new");
    rt.enable_inline_thunks = true;
    rt.register_native_thunk(0x10040, add_mul_thunk);

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let v0_sentinel = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00u64];

    let mut st = CpuState::new(0x10000, false);
    st.set_arm64_reg(29, 0x5555_6666_7777_8888);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st.set_arm64_reg(31, gsp);
    st.set_arm64_v(0, v0_sentinel);

    rt.run_arm64_native(&image, 0x10000, &mut st)
        .expect("run_arm64_native inline thunk trampoline");

    // 10 iterations of acc = acc * 2 + 1 starting from 0 => 1023, plus x3=150 => 1173
    assert_eq!(st.arm64_reg(0), 1173);
    assert_eq!(st.arm64_reg(2), 0);
    assert_eq!(st.arm64_reg(3), 150);
    assert_eq!(st.arm64_v(0), v0_sentinel, "V0 must survive inline thunk calls");
    assert_eq!(st.arm64_reg(29), 0x5555_6666_7777_8888);
    assert_eq!(st.arm64_reg(30), SENTINEL_RETURN_VA);
    assert_eq!(st.arm64_reg(31), gsp);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);
    assert!(
        rt.direct_patches_applied >= 1,
        "BL must be direct-patched to inline CALL rel32 thunk trampoline"
    );
    assert_eq!(rt.native_thunk_hits, 10);
    assert_eq!(rt.region_count(), 1, "thunk target VA must not be JITted");

    println!(
        "[x64_exec:{abi:?}] inline_thunk_trampoline PASS: x0={} thunk_hits={} direct_patches={} regions={}",
        st.arm64_reg(0),
        rt.native_thunk_hits,
        rt.direct_patches_applied,
        rt.region_count()
    );
}

#[test]
fn x64_native_aslr_relocated_aot_bundle_exec() {
    let abi = host_abi();

    // Relocatable 2-function ARM64 image with embedded data loaded via ADR:
    //   0x00 (word 0):  stp x29, x30, [sp, #-16]!   (0xA9BF_7BFD)
    //   0x04 (word 1):  adr x1, #44 -> 0x30         (0x1000_0161)
    //   0x08 (word 2):  ldr w0, [x1]                (0xB940_0020)
    //   0x0C (word 3):  bl  +4 words -> 0x1C        (0x9400_0004)
    //   0x10 (word 4):  ldp x29, x30, [sp], #16     (0xA8C1_7BFD)
    //   0x14 (word 5):  ret                         (0xD65F_03C0)
    //   0x18 (word 6):  nop                         (0xD503_201F)
    //   0x1C (word 7):  adr x2, #24 -> 0x34         (0x1000_00C2)
    //   0x20 (word 8):  ldr w3, [x2]                (0xB940_0043)
    //   0x24 (word 9):  add w0, w0, w3              (0x0B03_0000)
    //   0x28 (word 10): ret                         (0xD65F_03C0)
    //   0x2C (word 11): nop                         (0xD503_201F)
    //   0x30 (word 12): 35u32
    //   0x34 (word 13): 7u32
    let code = arm64_words_to_bytes(&[
        0xA9BF_7BFD,
        0x1000_0161,
        0xB940_0020,
        0x9400_0004,
        0xA8C1_7BFD,
        0xD65F_03C0,
        0xD503_201F,
        0x1000_00C2,
        0xB940_0043,
        0x0B03_0000,
        0xD65F_03C0,
        0xD503_201F,
        35,
        7,
    ]);

    // Compile AOT bundle at an unmapped compile-time base VA (0x50000).
    let base1 = 0x50000u64;
    let entries = [base1, base1 + 0x1C];
    let mk_cfg = || EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: true,
        enable_ibc: true,
        enable_inline: false,
        enable_sched: false,
        count_ibc_hits: false,
        aot_cache: None,
    };

    let eng = ExecutionEngine::new(mk_cfg());
    let bundle = eng
        .compile_arm64_to_x86_64_aot_bundle(&code, base1, base1, &entries, abi)
        .expect("compile_arm64_to_x86_64_aot_bundle");
    let total_relocs: usize = bundle.regions.iter().map(|(_, a)| a.relocs.len()).sum();
    assert!(
        total_relocs >= 2,
        "expected >= 2 X64Imm64 relocs (ADR + BL ret_va), got {total_relocs}"
    );

    let wire = bundle.encode();
    let decoded = AotBundle::decode(&wire).expect("decode .janusbin bundle");

    // Place image at a real ASLR-shifted address in process memory.
    let mut shifted_backing = vec![0u8; 4096 + code.len()];
    shifted_backing[4096..4096 + code.len()].copy_from_slice(&code);
    let shifted = &shifted_backing[4096..4096 + code.len()];
    let base2 = shifted.as_ptr() as u64;
    assert_ne!(base1, base2);

    let mut rt = X86_64Runtime::new(mk_cfg(), abi).expect("X86_64Runtime::new");
    let hash = AotBundle::compute_image_hash(shifted);
    let loaded = rt
        .preload_aot_bundle(&decoded, base2, hash)
        .expect("preload_aot_bundle with ASLR shift");
    assert_eq!(loaded, 2);
    assert_eq!(rt.jit_compiles, 0);
    assert!(
        rt.direct_patches_applied >= 1,
        "expected direct CALL rel32 patch after AOT preload"
    );

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let mut st = CpuState::new(base2, false);
    st.set_arm64_reg(29, 0xCAFE_BABE_1234_5678);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st.set_arm64_reg(31, gsp);

    rt.run_arm64_native(shifted, base2, &mut st)
        .expect("run_arm64_native ASLR-relocated AOT bundle");

    assert_eq!(st.arm64_reg(0), 42, "35 + 7 from relocated ADR literals");
    assert_eq!(st.arm64_reg(29), 0xCAFE_BABE_1234_5678);
    assert_eq!(st.arm64_reg(30), SENTINEL_RETURN_VA);
    assert_eq!(st.arm64_reg(31), gsp);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);
    assert_eq!(
        rt.jit_compiles, 0,
        "expected zero JIT compiles when executing preloaded AOT bundle"
    );

    println!(
        "[x64_exec:{abi:?}] aslr_aot_bundle PASS: base1=0x{base1:x} -> base2=0x{base2:x} relocs={total_relocs} x0={} jit_compiles={}",
        st.arm64_reg(0),
        rt.jit_compiles
    );
}

#[test]
fn x64_native_carry_polarity_cmn_adds_blo_bhs_bhi_bls_csel() {
    let abi = host_abi();

    // ARM64 kernel assembled via `llvm-mc -triple=aarch64-apple-darwin`:
    //   Input:  w0 = value
    //   Output: w1 = bitmask:
    //     bit 0: cmn w0, #10 -> b.lo  (C==0, i.e. w0 < 0xFFFF_FFF6)
    //     bit 1: cmn w0, #10 -> b.hs  (C==1, i.e. w0 >= 0xFFFF_FFF6)
    //     bit 2: adds w2, w0, #10 -> b.hi (C==1 && Z==0)
    //     bit 3: adds w2, w0, #10 -> b.ls (!(C==1 && Z==0))
    //     bit 4: cmn w0, #10 -> csel w5, #16, #0, hs
    let code = arm64_words_to_bytes(&[
        0x5280_0001, // mov w1, #0
        0x3100_281F, // cmn w0, #10
        0x5400_0043, // b.lo +8
        0x1400_0002, // b +8
        0x3200_0021, // orr w1, w1, #1
        0x3100_281F, // cmn w0, #10
        0x5400_0042, // b.hs +8
        0x1400_0002, // b +8
        0x321F_0021, // orr w1, w1, #2
        0x3100_2802, // adds w2, w0, #10
        0x5400_0048, // b.hi +8
        0x1400_0002, // b +8
        0x321E_0021, // orr w1, w1, #4
        0x3100_2802, // adds w2, w0, #10
        0x5400_0049, // b.ls +8
        0x1400_0002, // b +8
        0x321D_0021, // orr w1, w1, #8
        0x5280_0203, // mov w3, #16
        0x5280_0004, // mov w4, #0
        0x3100_281F, // cmn w0, #10
        0x1A84_2065, // csel w5, w3, w4, hs
        0x2A05_0021, // orr w1, w1, w5
        0xD65F_03C0, // ret
    ]);

    let cases: &[(u32, u32)] = &[
        // val, expected mask
        (0, 0x09),           // C=0, Z=0 -> b.lo(1) | b.ls(8)
        (0xFFFF_FFF5, 0x09), // +10 = 0xFFFF_FFFF, C=0, Z=0 -> b.lo(1) | b.ls(8)
        (0xFFFF_FFF6, 0x1A), // +10 = 0x0000_0000, C=1, Z=1 -> b.hs(2) | b.ls(8) | csel(16)
        (0xFFFF_FFF7, 0x16), // +10 = 0x0000_0001, C=1, Z=0 -> b.hs(2) | b.hi(4) | csel(16)
        (0xFFFF_FFFF, 0x16), // +10 = 0x0000_0009, C=1, Z=0 -> b.hs(2) | b.hi(4) | csel(16)
    ];

    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    for &(val, exp_mask) in cases {
        let mut st = CpuState::new(0x1000, false);
        st.set_arm64_reg(0, val as u64);
        st.set_arm64_reg(30, SENTINEL_RETURN_VA);
        rt.run_arm64_native(&code, 0x1000, &mut st)
            .expect("run_arm64_native carry polarity");
        assert_eq!(
            st.arm64_reg(1) as u32,
            exp_mask,
            "carry polarity mismatch for w0=0x{val:08x}: got 0x{:x}, expected 0x{exp_mask:x}",
            st.arm64_reg(1)
        );
        assert_eq!(st.arm64_reg(2) as u32, val.wrapping_add(10));
        assert_eq!(st.rip, SENTINEL_RETURN_VA);
    }

    println!(
        "[x64_exec:{abi:?}] carry_polarity_cmn_adds PASS: {} cases verified",
        cases.len()
    );
}

#[test]
fn x64_native_crc32_ieee_byte_loop_256b() {
    let abi = host_abi();
    let mut data = [0u8; 256];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i as u32).wrapping_mul(37).wrapping_add(13) & 0xFF) as u8;
    }

    let ref_crc32 = |buf: &[u8]| -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in buf {
            crc ^= byte as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    };
    let expected = ref_crc32(&data);

    // ARM64 IEEE CRC32 byte-loop kernel assembled via `llvm-mc`:
    //   x0 = ptr, x1 = len -> w0 = crc32
    let code = arm64_words_to_bytes(&[
        0x529F_FFE2, // mov w2, #0xffff
        0x72BF_FFE2, // movk w2, #0xffff, lsl #16
        0x5290_6405, // mov w5, #0x8320
        0x72BD_B705, // movk w5, #0xedb8, lsl #16
        0xB400_01C1, // cbz x1, .done (+14 words -> word 18)
        0x3940_0003, // ldrb w3, [x0]
        0x9100_0400, // add x0, x0, #1
        0x4A03_0042, // eor w2, w2, w3
        0x5280_0104, // mov w4, #8
        0x5301_7C46, // lsr w6, w2, #1
        0x1200_0047, // and w7, w2, #1
        0x3400_0047, // cbz w7, .no_poly
        0x4A05_00C6, // eor w6, w6, w5
        0x2A06_03E2, // mov w2, w6
        0x5100_0484, // sub w4, w4, #1
        0x35FF_FF44, // cbnz w4, .bit_loop
        0xD100_0421, // sub x1, x1, #1
        0xB5FF_FE81, // cbnz x1, .byte_loop
        0x529F_FFE8, // mov w8, #0xffff
        0x72BF_FFE8, // movk w8, #0xffff, lsl #16
        0x4A08_0040, // eor w0, w2, w8
        0xD65F_03C0, // ret
    ]);

    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(0, data.as_ptr() as u64);
    st.set_arm64_reg(1, data.len() as u64);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    rt.run_arm64_native(&code, 0x1000, &mut st)
        .expect("run_arm64_native CRC32");

    assert_eq!(
        st.arm64_reg(0) as u32,
        expected,
        "CRC32 mismatch: got 0x{:08x}, expected 0x{expected:08x}",
        st.arm64_reg(0) as u32
    );
    assert_eq!(st.arm64_reg(1), 0);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);

    println!(
        "[x64_exec:{abi:?}] crc32_ieee_256b PASS: crc=0x{:08x}",
        st.arm64_reg(0) as u32
    );
}

#[test]
fn x64_native_insertion_sort_i32_with_bl_swap_helper() {
    let abi = host_abi();
    let mut arr: [i32; 16] = [
        42, -17, 0, 1024, -1024, 7, 7, -3, 999, -1, 1, 128, -256, 15, 3, -42,
    ];
    let mut expected = arr;
    expected.sort();

    // ARM64 insertion sort with BL helper swap_i32 (assembled via `llvm-mc`):
    //   0x1000: sort(x0 = &mut [i32], x1 = len)
    //   0x1060: swap_i32(x9 = &arr[j-1], x10 = &arr[j])
    let code = arm64_words_to_bytes(&[
        0xA9BF_7BFD, // 0x00: stp x29, x30, [sp, #-16]!
        0x9100_03FD, // 0x04: mov x29, sp
        0xF100_083F, // 0x08: cmp x1, #2
        0x5400_0263, // 0x0c: b.lo .sort_done (0x58)
        0xD280_0022, // 0x10: mov x2, #1
        0xAA02_03E3, // 0x14: mov x3, x2
        0xB400_01A3, // 0x18: cbz x3, .next_i (0x4c)
        0xD100_0464, // 0x1c: sub x4, x3, #1
        0xD37E_F485, // 0x20: lsl x5, x4, #2
        0xD37E_F466, // 0x24: lsl x6, x3, #2
        0x8B05_0009, // 0x28: add x9, x0, x5
        0x8B06_000A, // 0x2c: add x10, x0, x6
        0xB940_0127, // 0x30: ldr w7, [x9]
        0xB940_0148, // 0x34: ldr w8, [x10]
        0x6B08_00FF, // 0x38: cmp w7, w8
        0x5400_008D, // 0x3c: b.le .next_i (0x4c)
        0x9400_0008, // 0x40: bl .swap_i32 (0x60)
        0xD100_0463, // 0x44: sub x3, x3, #1
        0x17FF_FFF4, // 0x48: b .inner (0x18)
        0x9100_0442, // 0x4c: add x2, x2, #1
        0xEB01_005F, // 0x50: cmp x2, x1
        0x54FF_FE03, // 0x54: b.lo .outer (0x14)
        0xA8C1_7BFD, // 0x58: ldp x29, x30, [sp], #16
        0xD65F_03C0, // 0x5c: ret
        0xB940_0127, // 0x60: ldr w7, [x9]
        0xB940_0148, // 0x64: ldr w8, [x10]
        0xB900_0128, // 0x68: str w8, [x9]
        0xB900_0147, // 0x6c: str w7, [x10]
        0xD65F_03C0, // 0x70: ret
    ]);

    let mut gstack = vec![0u8; 4096];
    let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
    let mut rt = X86_64Runtime::new(EngineConfig::default(), abi).expect("X86_64Runtime::new");
    let mut st = CpuState::new(0x1000, false);
    st.set_arm64_reg(0, arr.as_mut_ptr() as u64);
    st.set_arm64_reg(1, arr.len() as u64);
    st.set_arm64_reg(29, 0x2222_3333_4444_5555);
    st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    st.set_arm64_reg(31, gsp);

    rt.run_arm64_native(&code, 0x1000, &mut st)
        .expect("run_arm64_native insertion sort");

    assert_eq!(arr, expected, "sorted i32 array mismatch");
    assert!(rt.direct_patches_applied >= 1, "BL swap_i32 must be patched");
    assert_eq!(st.arm64_reg(29), 0x2222_3333_4444_5555);
    assert_eq!(st.arm64_reg(30), SENTINEL_RETURN_VA);
    assert_eq!(st.arm64_reg(31), gsp);
    assert_eq!(st.rip, SENTINEL_RETURN_VA);

    println!(
        "[x64_exec:{abi:?}] sort_i32_bl_swap PASS: len={} direct_patches={} out={:?}",
        arr.len(),
        rt.direct_patches_applied,
        arr
    );
}

#[test]
fn x64_native_simd_fp_dot_product_avx2_fma_and_sse2() {
    let abi = host_abi();
    let zeros: [f32; 4] = [0.0; 4];
    // Use exact dyadic rationals so FMLA (fused) and FMUL+FADD (unfused) agree bit-for-bit.
    let a: [f32; 16] = [
        1.0, -2.5, 3.25, 0.5, 4.0, 1.5, -0.75, 2.0, 0.25, -4.0, 3.0, 1.25, -2.0, 0.5, 1.0, -1.5,
    ];
    let b: [f32; 16] = [
        2.0, 4.0, -2.0, 8.0, 0.5, -2.0, 4.0, 1.5, 8.0, 0.25, -1.0, 4.0, -3.0, 6.0, 2.5, -2.0,
    ];
    let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    // ARM64 SIMD + scalar FP dot-product kernel (assembled via `llvm-mc`):
    //   x0 = a_ptr, x1 = b_ptr, x2 = vec_count (4 vectors = 16 floats), x8 = zeros_ptr
    //   returns s1 = scalar dot product, s2 = NEON FMLA.4S reduced dot product
    let code = arm64_words_to_bytes(&[
        0x3DC0_0100, // ldr q0, [x8]
        0x3DC0_0101, // ldr q1, [x8]
        0xAA00_03E3, // mov x3, x0
        0xAA01_03E4, // mov x4, x1
        0xAA02_03E5, // mov x5, x2
        0xB400_0105, // cbz x5, .reduce
        0x3DC0_0062, // ldr q2, [x3]
        0x3DC0_0083, // ldr q3, [x4]
        0x4E23_CC40, // fmla.4s v0, v2, v3
        0x9100_4063, // add x3, x3, #16
        0x9100_4084, // add x4, x4, #16
        0xD100_04A5, // sub x5, x5, #1
        0xB5FF_FF45, // cbnz x5, .vec_loop
        0xD37E_F446, // lsl x6, x2, #2
        0xB400_0266, // cbz x6, .done
        0xBD40_0004, // ldr s4, [x0]
        0xBD40_0025, // ldr s5, [x1]
        0x1E25_0886, // fmul s6, s4, s5
        0x1E26_2821, // fadd s1, s1, s6
        0x9100_1000, // add x0, x0, #4
        0x9100_1021, // add x1, x1, #4
        0xD100_04C6, // sub x6, x6, #1
        0xB5FF_FF26, // cbnz x6, .sc_loop
        0xD100_43FF, // sub sp, sp, #16
        0x3D80_03E0, // str q0, [sp]
        0xBD40_03E2, // ldr s2, [sp]
        0xBD40_07E3, // ldr s3, [sp, #4]
        0x1E23_2842, // fadd s2, s2, s3
        0xBD40_0BE3, // ldr s3, [sp, #8]
        0x1E23_2842, // fadd s2, s2, s3
        0xBD40_0FE3, // ldr s3, [sp, #12]
        0x1E23_2842, // fadd s2, s2, s3
        0x9100_43FF, // add sp, sp, #16
        0xD65F_03C0, // ret
    ]);

    let host_caps = TargetCaps::detect_host();
    let sse2_caps = TargetCaps {
        has_avx2: false,
        has_fma: false,
        ..host_caps
    };

    for (label, caps) in [("host_caps", host_caps), ("sse2_only", sse2_caps)] {
        let mut gstack = vec![0u8; 4096];
        let gsp = unsafe { gstack.as_mut_ptr().add(3840) } as u64;
        let cfg = EngineConfig {
            caps,
            ..EngineConfig::default()
        };
        let mut rt = X86_64Runtime::new(cfg, abi).expect("X86_64Runtime::new");
        let mut st = CpuState::new(0x1000, false);
        st.set_arm64_reg(0, a.as_ptr() as u64);
        st.set_arm64_reg(1, b.as_ptr() as u64);
        st.set_arm64_reg(2, 4);
        st.set_arm64_reg(8, zeros.as_ptr() as u64);
        st.set_arm64_reg(30, SENTINEL_RETURN_VA);
        st.set_arm64_reg(31, gsp);

        rt.run_arm64_native(&code, 0x1000, &mut st)
            .expect("run_arm64_native SIMD dot product");

        let got_scalar = f32::from_bits(st.arm64_v(1)[0] as u32);
        let got_neon = f32::from_bits(st.arm64_v(2)[0] as u32);
        assert_eq!(
            got_scalar.to_bits(),
            expected.to_bits(),
            "{label}: scalar dot mismatch: got {got_scalar}, expected {expected}"
        );
        assert_eq!(
            got_neon.to_bits(),
            expected.to_bits(),
            "{label}: NEON FMLA.4S dot mismatch: got {got_neon}, expected {expected}"
        );
        assert_eq!(st.arm64_reg(31), gsp);
        assert_eq!(st.rip, SENTINEL_RETURN_VA);

        println!(
            "[x64_exec:{abi:?}] simd_dot({label}, avx2={}, fma={}) PASS: scalar={got_scalar} neon={got_neon}",
            caps.has_avx2, caps.has_fma
        );
    }
}
