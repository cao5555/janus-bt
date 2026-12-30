//! Portable SysV x86_64 native host thunk suite (`libc` memory/string + `libm`).
//!
//! Operates directly on `a2x_core::state::CpuState` using the System V AMD64 ABI:
//! - Integer/pointer args: `RDI`, `RSI`, `RDX`, `RCX`; return in `RAX`.
//! - Scalar floating-point args: low lane of `XMM0`, `XMM1`; return in low lane of `XMM0`.
//!
//! Portable across macOS, Linux/musl, and Windows x64 hosts without linking target `libc`/`libm`.

use a2x_core::runtime::{ExecutionEngine, NativeThunkFn};
use a2x_core::state::{CpuState, REG_RAX, REG_RDI, REG_RDX, REG_RSI};
use std::cmp::Ordering;
use std::ptr;

#[inline]
fn arg_ptr(st: &CpuState, reg: u8) -> *mut u8 {
    st.regs[reg as usize] as *mut u8
}

#[inline]
fn arg_u64(st: &CpuState, reg: u8) -> u64 {
    st.regs[reg as usize]
}

#[inline]
fn set_ret(st: &mut CpuState, val: u64) {
    st.regs[REG_RAX as usize] = val;
}

#[inline]
fn xmm_f64(st: &CpuState, idx: usize) -> f64 {
    f64::from_bits(st.xmm[idx][0])
}

#[inline]
fn set_xmm0_f64(st: &mut CpuState, v: f64) {
    st.xmm[0][0] = v.to_bits();
}

#[inline]
fn xmm_f32(st: &CpuState, idx: usize) -> f32 {
    f32::from_bits(st.xmm[idx][0] as u32)
}

#[inline]
fn set_xmm0_f32(st: &mut CpuState, v: f32) {
    st.xmm[0][0] = v.to_bits() as u64;
}

// --- Memory & String Thunks (15) ---

pub fn thunk_x64_memcpy(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let src = arg_ptr(st, REG_RSI) as *const u8;
    let len = arg_u64(st, REG_RDX) as usize;
    if !dst.is_null() && !src.is_null() && len > 0 {
        // Overlap-safe copy handles both `memcpy` and `memmove` safely.
        unsafe { ptr::copy(src, dst, len) };
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_memmove(st: &mut CpuState) {
    thunk_x64_memcpy(st);
}

pub fn thunk_x64_memset(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let val = (arg_u64(st, REG_RSI) & 0xFF) as u8;
    let len = arg_u64(st, REG_RDX) as usize;
    if !dst.is_null() && len > 0 {
        unsafe { ptr::write_bytes(dst, val, len) };
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_bzero(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let len = arg_u64(st, REG_RSI) as usize;
    if !dst.is_null() && len > 0 {
        unsafe { ptr::write_bytes(dst, 0, len) };
    }
}

pub fn thunk_x64_memcmp(st: &mut CpuState) {
    let a = arg_ptr(st, REG_RDI) as *const u8;
    let b = arg_ptr(st, REG_RSI) as *const u8;
    let len = arg_u64(st, REG_RDX) as usize;
    let res = if len == 0 || a.is_null() || b.is_null() {
        0i64
    } else {
        let sa = unsafe { std::slice::from_raw_parts(a, len) };
        let sb = unsafe { std::slice::from_raw_parts(b, len) };
        match sa.cmp(sb) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    };
    set_ret(st, res as u64);
}

pub fn thunk_x64_memchr(st: &mut CpuState) {
    let p = arg_ptr(st, REG_RDI) as *const u8;
    let needle = (arg_u64(st, REG_RSI) & 0xFF) as u8;
    let len = arg_u64(st, REG_RDX) as usize;
    let mut found = 0u64;
    if !p.is_null() && len > 0 {
        let s = unsafe { std::slice::from_raw_parts(p, len) };
        if let Some(idx) = s.iter().position(|&b| b == needle) {
            found = unsafe { p.add(idx) } as u64;
        }
    }
    set_ret(st, found);
}

pub fn thunk_x64_strlen(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let mut n = 0usize;
    if !s.is_null() {
        unsafe {
            while *s.add(n) != 0 {
                n += 1;
            }
        }
    }
    set_ret(st, n as u64);
}

pub fn thunk_x64_strnlen(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let max_len = arg_u64(st, REG_RSI) as usize;
    let mut n = 0usize;
    if !s.is_null() {
        unsafe {
            while n < max_len && *s.add(n) != 0 {
                n += 1;
            }
        }
    }
    set_ret(st, n as u64);
}

pub fn thunk_x64_strcmp(st: &mut CpuState) {
    let a = arg_ptr(st, REG_RDI) as *const u8;
    let b = arg_ptr(st, REG_RSI) as *const u8;
    if a.is_null() || b.is_null() {
        set_ret(st, 0);
        return;
    }
    let mut i = 0usize;
    let res = unsafe {
        loop {
            let ca = *a.add(i);
            let cb = *b.add(i);
            if ca != cb || ca == 0 {
                break (ca as i32 - cb as i32) as i64;
            }
            i += 1;
        }
    };
    set_ret(st, res as u64);
}

pub fn thunk_x64_strncmp(st: &mut CpuState) {
    let a = arg_ptr(st, REG_RDI) as *const u8;
    let b = arg_ptr(st, REG_RSI) as *const u8;
    let n = arg_u64(st, REG_RDX) as usize;
    if a.is_null() || b.is_null() || n == 0 {
        set_ret(st, 0);
        return;
    }
    let mut i = 0usize;
    let res = unsafe {
        loop {
            if i == n {
                break 0i64;
            }
            let ca = *a.add(i);
            let cb = *b.add(i);
            if ca != cb || ca == 0 {
                break (ca as i32 - cb as i32) as i64;
            }
            i += 1;
        }
    };
    set_ret(st, res as u64);
}

pub fn thunk_x64_strcpy(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let src = arg_ptr(st, REG_RSI) as *const u8;
    if !dst.is_null() && !src.is_null() {
        let mut i = 0usize;
        unsafe {
            loop {
                let c = *src.add(i);
                *dst.add(i) = c;
                if c == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_strncpy(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let src = arg_ptr(st, REG_RSI) as *const u8;
    let n = arg_u64(st, REG_RDX) as usize;
    if !dst.is_null() && !src.is_null() && n > 0 {
        let mut i = 0usize;
        unsafe {
            while i < n {
                let c = *src.add(i);
                *dst.add(i) = c;
                i += 1;
                if c == 0 {
                    break;
                }
            }
            while i < n {
                *dst.add(i) = 0;
                i += 1;
            }
        }
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_strchr(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let needle = (arg_u64(st, REG_RSI) & 0xFF) as u8;
    let mut found = 0u64;
    if !s.is_null() {
        let mut i = 0usize;
        unsafe {
            loop {
                let c = *s.add(i);
                if c == needle {
                    found = s.add(i) as u64;
                    break;
                }
                if c == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    set_ret(st, found);
}

pub fn thunk_x64_strrchr(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let needle = (arg_u64(st, REG_RSI) & 0xFF) as u8;
    let mut found = 0u64;
    if !s.is_null() {
        let mut i = 0usize;
        unsafe {
            loop {
                let c = *s.add(i);
                if c == needle {
                    found = s.add(i) as u64;
                }
                if c == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    set_ret(st, found);
}

pub fn thunk_x64_strstr(st: &mut CpuState) {
    let hay = arg_ptr(st, REG_RDI) as *const u8;
    let needle = arg_ptr(st, REG_RSI) as *const u8;
    if hay.is_null() || needle.is_null() {
        set_ret(st, 0);
        return;
    }
    unsafe {
        if *needle == 0 {
            set_ret(st, hay as u64);
            return;
        }
        let mut nlen = 0usize;
        while *needle.add(nlen) != 0 {
            nlen += 1;
        }
        let mut hlen = 0usize;
        while *hay.add(hlen) != 0 {
            hlen += 1;
        }
        let hs = std::slice::from_raw_parts(hay, hlen);
        let ns = std::slice::from_raw_parts(needle, nlen);
        if nlen <= hlen {
            for i in 0..=(hlen - nlen) {
                if &hs[i..i + nlen] == ns {
                    set_ret(st, hay.add(i) as u64);
                    return;
                }
            }
        }
    }
    set_ret(st, 0);
}

// --- Portable `libm` Scalar SSE Thunks (18) ---

pub fn thunk_x64_sqrt(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).sqrt());
}

pub fn thunk_x64_sqrtf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).sqrt());
}

pub fn thunk_x64_sin(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).sin());
}

pub fn thunk_x64_cos(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).cos());
}

pub fn thunk_x64_tan(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).tan());
}

pub fn thunk_x64_atan2(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).atan2(xmm_f64(st, 1)));
}

pub fn thunk_x64_exp(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).exp());
}

pub fn thunk_x64_log(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).ln());
}

pub fn thunk_x64_log2(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).log2());
}

pub fn thunk_x64_pow(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).powf(xmm_f64(st, 1)));
}

pub fn thunk_x64_sinf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).sin());
}

pub fn thunk_x64_cosf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).cos());
}

pub fn thunk_x64_expf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).exp());
}

pub fn thunk_x64_logf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).ln());
}

pub fn thunk_x64_powf(st: &mut CpuState) {
    set_xmm0_f32(st, xmm_f32(st, 0).powf(xmm_f32(st, 1)));
}

pub fn thunk_x64_floor(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).floor());
}

pub fn thunk_x64_ceil(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).ceil());
}

pub fn thunk_x64_fmod(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0) % xmm_f64(st, 1));
}

const SYSV_X86_64_THUNKS: &[(&str, NativeThunkFn)] = &[
    ("memcpy", thunk_x64_memcpy),
    ("memmove", thunk_x64_memmove),
    ("memset", thunk_x64_memset),
    ("bzero", thunk_x64_bzero),
    ("memcmp", thunk_x64_memcmp),
    ("memchr", thunk_x64_memchr),
    ("strlen", thunk_x64_strlen),
    ("strnlen", thunk_x64_strnlen),
    ("strcmp", thunk_x64_strcmp),
    ("strncmp", thunk_x64_strncmp),
    ("strcpy", thunk_x64_strcpy),
    ("strncpy", thunk_x64_strncpy),
    ("strchr", thunk_x64_strchr),
    ("strrchr", thunk_x64_strrchr),
    ("strstr", thunk_x64_strstr),
    ("sqrt", thunk_x64_sqrt),
    ("sqrtf", thunk_x64_sqrtf),
    ("sin", thunk_x64_sin),
    ("cos", thunk_x64_cos),
    ("tan", thunk_x64_tan),
    ("atan2", thunk_x64_atan2),
    ("exp", thunk_x64_exp),
    ("log", thunk_x64_log),
    ("log2", thunk_x64_log2),
    ("pow", thunk_x64_pow),
    ("sinf", thunk_x64_sinf),
    ("cosf", thunk_x64_cosf),
    ("expf", thunk_x64_expf),
    ("logf", thunk_x64_logf),
    ("powf", thunk_x64_powf),
    ("floor", thunk_x64_floor),
    ("ceil", thunk_x64_ceil),
    ("fmod", thunk_x64_fmod),
];

/// Strip optional leading `_` and `@GLIBC_...` / `@@GLIBC_...` symbol version suffix.
fn normalize_sym(name: &str) -> &str {
    let no_ver = name.split('@').next().unwrap_or(name);
    no_ver.strip_prefix('_').unwrap_or(no_ver)
}

pub fn lookup_sysv_x86_64_thunk(name: &str) -> Option<NativeThunkFn> {
    let norm = normalize_sym(name);
    SYSV_X86_64_THUNKS
        .iter()
        .find(|&&(sym, _)| sym == norm)
        .map(|&(_, f)| f)
}

pub fn sysv_x86_64_thunk_count() -> usize {
    SYSV_X86_64_THUNKS.len()
}

pub fn bind_sysv_x86_64_thunks(eng: &mut ExecutionEngine, symbols: &[(String, u64)]) -> usize {
    let mut bound = 0usize;
    for (name, va) in symbols {
        if let Some(thunk) = lookup_sysv_x86_64_thunk(name) {
            eng.register_native_thunk(*va, thunk);
            bound += 1;
        }
    }
    bound
}

#[cfg(test)]
mod tests {
    use super::*;
    use a2x_core::state::REG_RCX;

    #[test]
    fn test_sysv_x64_mem_and_string_thunks() {
        assert_eq!(sysv_x86_64_thunk_count(), 33);
        assert!(lookup_sysv_x86_64_thunk("memcpy@GLIBC_2.14").is_some());
        assert!(lookup_sysv_x86_64_thunk("pow@@GLIBC_2.29").is_some());
        assert!(lookup_sysv_x86_64_thunk("_strlen").is_some());
        assert!(lookup_sysv_x86_64_thunk("not_a_real_libc_fn").is_none());

        let mut st = CpuState::default();
        // Overlap-safe memmove / memcpy
        let mut buf = *b"abcdefghij\0\0\0\0\0\0";
        st.regs[REG_RDI as usize] = unsafe { buf.as_mut_ptr().add(2) } as u64;
        st.regs[REG_RSI as usize] = buf.as_ptr() as u64;
        st.regs[REG_RDX as usize] = 6;
        thunk_x64_memmove(&mut st);
        assert_eq!(&buf[..8], b"ababcdef");
        assert_eq!(st.regs[REG_RAX as usize], unsafe { buf.as_ptr().add(2) } as u64);

        // memset & bzero & memcmp & memchr
        st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = b'Z' as u64;
        st.regs[REG_RDX as usize] = 4;
        thunk_x64_memset(&mut st);
        assert_eq!(&buf[..4], b"ZZZZ");

        st.regs[REG_RDI as usize] = unsafe { buf.as_mut_ptr().add(2) } as u64;
        st.regs[REG_RSI as usize] = 2;
        thunk_x64_bzero(&mut st);
        assert_eq!(&buf[..4], b"ZZ\0\0");

        let a = b"abc";
        let b = b"abd";
        st.regs[REG_RDI as usize] = a.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b.as_ptr() as u64;
        st.regs[REG_RDX as usize] = 3;
        thunk_x64_memcmp(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i64, -1);

        st.regs[REG_RDI as usize] = b"hello world".as_ptr() as u64;
        st.regs[REG_RSI as usize] = b'w' as u64;
        st.regs[REG_RDX as usize] = 11;
        thunk_x64_memchr(&mut st);
        assert_eq!(
            unsafe { (st.regs[REG_RAX as usize] as *const u8).read() },
            b'w'
        );

        // strlen / strnlen / strcmp / strncmp
        let s = b"abracadabra\0";
        st.regs[REG_RDI as usize] = s.as_ptr() as u64;
        thunk_x64_strlen(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 11);
        st.regs[REG_RSI as usize] = 5;
        thunk_x64_strnlen(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 5);

        st.regs[REG_RDI as usize] = b"foo\0".as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"fop\0".as_ptr() as u64;
        thunk_x64_strcmp(&mut st);
        assert!((st.regs[REG_RAX as usize] as i64) < 0);
        st.regs[REG_RDX as usize] = 2;
        thunk_x64_strncmp(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 0);

        // strcpy / strncpy / strchr / strrchr / strstr
        let mut out = [0xAAu8; 12];
        st.regs[REG_RDI as usize] = out.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = b"hi\0".as_ptr() as u64;
        thunk_x64_strcpy(&mut st);
        assert_eq!(&out[..3], b"hi\0");

        st.regs[REG_RDI as usize] = out.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = b"xy\0".as_ptr() as u64;
        st.regs[REG_RDX as usize] = 6;
        thunk_x64_strncpy(&mut st);
        assert_eq!(&out[..6], b"xy\0\0\0\0");

        st.regs[REG_RDI as usize] = s.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b'r' as u64;
        thunk_x64_strchr(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], unsafe { s.as_ptr().add(2) } as u64);
        thunk_x64_strrchr(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], unsafe { s.as_ptr().add(9) } as u64);

        st.regs[REG_RDI as usize] = s.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"cada\0".as_ptr() as u64;
        thunk_x64_strstr(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], unsafe { s.as_ptr().add(4) } as u64);
        st.regs[REG_RSI as usize] = b"nope\0".as_ptr() as u64;
        thunk_x64_strstr(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 0);
        let _ = REG_RCX;
    }

    #[test]
    fn test_sysv_x64_libm_thunks() {
        let mut st = CpuState::default();
        let approx = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} != {b}");
        let approx_f = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");

        st.xmm[0][0] = 9.0f64.to_bits();
        thunk_x64_sqrt(&mut st);
        approx(xmm_f64(&st, 0), 3.0);

        st.xmm[0][0] = 16.0f32.to_bits() as u64;
        thunk_x64_sqrtf(&mut st);
        approx_f(xmm_f32(&st, 0), 4.0);

        st.xmm[0][0] = 1.0f64.to_bits();
        st.xmm[1][0] = 1.0f64.to_bits();
        thunk_x64_atan2(&mut st);
        approx(xmm_f64(&st, 0), std::f64::consts::FRAC_PI_4);

        st.xmm[0][0] = 2.0f64.to_bits();
        st.xmm[1][0] = 10.0f64.to_bits();
        thunk_x64_pow(&mut st);
        approx(xmm_f64(&st, 0), 1024.0);

        st.xmm[0][0] = 5.5f64.to_bits();
        st.xmm[1][0] = 2.0f64.to_bits();
        thunk_x64_fmod(&mut st);
        approx(xmm_f64(&st, 0), 1.5);

        st.xmm[0][0] = 0.0f64.to_bits();
        thunk_x64_sin(&mut st);
        approx(xmm_f64(&st, 0), 0.0);
        st.xmm[0][0] = 0.0f64.to_bits();
        thunk_x64_cos(&mut st);
        approx(xmm_f64(&st, 0), 1.0);
        st.xmm[0][0] = 0.0f64.to_bits();
        thunk_x64_tan(&mut st);
        approx(xmm_f64(&st, 0), 0.0);

        st.xmm[0][0] = 0.0f64.to_bits();
        thunk_x64_exp(&mut st);
        approx(xmm_f64(&st, 0), 1.0);
        st.xmm[0][0] = std::f64::consts::E.to_bits();
        thunk_x64_log(&mut st);
        approx(xmm_f64(&st, 0), 1.0);
        st.xmm[0][0] = 8.0f64.to_bits();
        thunk_x64_log2(&mut st);
        approx(xmm_f64(&st, 0), 3.0);

        st.xmm[0][0] = 3.7f64.to_bits();
        thunk_x64_floor(&mut st);
        approx(xmm_f64(&st, 0), 3.0);
        st.xmm[0][0] = 3.1f64.to_bits();
        thunk_x64_ceil(&mut st);
        approx(xmm_f64(&st, 0), 4.0);

        st.xmm[0][0] = 0.0f32.to_bits() as u64;
        thunk_x64_sinf(&mut st);
        approx_f(xmm_f32(&st, 0), 0.0);
        st.xmm[0][0] = 0.0f32.to_bits() as u64;
        thunk_x64_cosf(&mut st);
        approx_f(xmm_f32(&st, 0), 1.0);
        st.xmm[0][0] = 0.0f32.to_bits() as u64;
        thunk_x64_expf(&mut st);
        approx_f(xmm_f32(&st, 0), 1.0);
        st.xmm[0][0] = std::f32::consts::E.to_bits() as u64;
        thunk_x64_logf(&mut st);
        approx_f(xmm_f32(&st, 0), 1.0);
        st.xmm[0][0] = 3.0f32.to_bits() as u64;
        st.xmm[1][0] = 4.0f32.to_bits() as u64;
        thunk_x64_powf(&mut st);
        approx_f(xmm_f32(&st, 0), 81.0);
    }
}
