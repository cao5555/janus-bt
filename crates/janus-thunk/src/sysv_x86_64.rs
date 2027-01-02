//! Portable SysV x86_64 native host thunk suite (`libc` memory/string/stdio/alloc/time/runtime + `libm`).
//!
//! Operates directly on `janus_core::state::CpuState` using the System V AMD64 ABI:
//! - Integer/pointer args: `RDI`, `RSI`, `RDX`, `RCX`, `R8`, `R9`, then `[RSP+8..]`; return in `RAX`.
//! - Scalar floating-point args: low lane of `XMM0..XMM7`; return in low lane of `XMM0`.
//!
//! Portable across macOS, Linux/musl, and Windows x64 hosts without linking target `libc`/`libm`.

use janus_core::runtime::{ExecutionEngine, FastThunkKind, NativeThunkFn};
use janus_core::state::{
    CpuState, EXIT_HALT, REG_R8, REG_R9, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP,
    SENTINEL_RETURN_VA,
};
use std::cmp::Ordering;
use std::ffi::c_void;
use std::io::Write;
use std::ptr;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const SYSV_FAKE_STDIN: u64 = 0x7FFF_B200_0000_0000;
pub const SYSV_FAKE_STDOUT: u64 = 0x7FFF_B200_0000_0001;
pub const SYSV_FAKE_STDERR: u64 = 0x7FFF_B200_0000_0002;
pub const SYSV_IMPORT_STUB_BASE: u64 = 0x7FFF_B300_0000_0000;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

static BOOT_INSTANT: OnceLock<Instant> = OnceLock::new();

#[inline]
fn monotonic_nanos() -> u64 {
    BOOT_INSTANT.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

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

/// Exact IEEE-754 `x * 2^exp` without platform `libm` dependency.
fn exact_ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    // Scale in chunks within normal exponent range so subnormals and overflow round per IEEE-754.
    const MAX_STEP: i32 = 1022;
    const MIN_STEP: i32 = -1022;
    let step_hi = f64::from_bits(((MAX_STEP + 1023) as u64) << 52);
    let step_lo = f64::from_bits(((MIN_STEP + 1023) as u64) << 52);
    while exp > MAX_STEP {
        x *= step_hi;
        if !x.is_finite() {
            return x;
        }
        exp -= MAX_STEP;
    }
    while exp < MIN_STEP {
        x *= step_lo;
        if x == 0.0 {
            return x;
        }
        exp -= MIN_STEP;
    }
    x * f64::from_bits(((exp + 1023) as u64) << 52)
}

fn exact_ldexp_f32(x: f32, exp: i32) -> f32 {
    exact_ldexp_f64(x as f64, exp) as f32
}

pub fn thunk_x64_ldexp(st: &mut CpuState) {
    let x = xmm_f64(st, 0);
    let exp = arg_u64(st, REG_RDI) as i32;
    set_xmm0_f64(st, exact_ldexp_f64(x, exp));
}

pub fn thunk_x64_ldexpf(st: &mut CpuState) {
    let x = xmm_f32(st, 0);
    let exp = arg_u64(st, REG_RDI) as i32;
    set_xmm0_f32(st, exact_ldexp_f32(x, exp));
}

pub fn thunk_x64_frexp(st: &mut CpuState) {
    let x = xmm_f64(st, 0);
    let exp_ptr = arg_ptr(st, REG_RDI) as *mut i32;
    let (m, e) = if x == 0.0 || !x.is_finite() {
        (x, 0i32)
    } else {
        let bits = x.to_bits();
        let sign = bits & (1u64 << 63);
        let biased = ((bits >> 52) & 0x7FF) as i32;
        if biased == 0 {
            // Subnormal: scale up by 2^64 into normal range.
            let scaled = x.abs() * f64::from_bits(((64 + 1023) as u64) << 52);
            let sb = scaled.to_bits();
            let sexp = ((sb >> 52) & 0x7FF) as i32;
            let mant = f64::from_bits(sign | (sb & ((1u64 << 52) - 1)) | (1022u64 << 52));
            (mant, sexp - 1022 - 64)
        } else {
            let mant = f64::from_bits(sign | (bits & ((1u64 << 52) - 1)) | (1022u64 << 52));
            (mant, biased - 1022)
        }
    };
    if !exp_ptr.is_null() {
        unsafe { ptr::write_unaligned(exp_ptr, e) };
    }
    set_xmm0_f64(st, m);
}

pub fn thunk_x64_acos(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).acos());
}

pub fn thunk_x64_asin(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).asin());
}

pub fn thunk_x64_log10(st: &mut CpuState) {
    set_xmm0_f64(st, xmm_f64(st, 0).log10());
}

// --- Locale, Errno, Time, String, Ctype, Stdio Stubs & setjmp/longjmp (Lua 5.4.7) ---

thread_local! {
    static GUEST_ERRNO: std::cell::UnsafeCell<i32> = const { std::cell::UnsafeCell::new(0) };
}

#[repr(C)]
struct LinuxLconv {
    decimal_point: *const u8,
    thousands_sep: *const u8,
    grouping: *const u8,
    int_curr_symbol: *const u8,
    currency_symbol: *const u8,
    mon_decimal_point: *const u8,
    mon_thousands_sep: *const u8,
    mon_grouping: *const u8,
    positive_sign: *const u8,
    negative_sign: *const u8,
    int_frac_digits: u8,
    frac_digits: u8,
    p_cs_precedes: u8,
    p_sep_by_space: u8,
    n_cs_precedes: u8,
    n_sep_by_space: u8,
    p_sign_posn: u8,
    n_sign_posn: u8,
    int_p_cs_precedes: u8,
    int_p_sep_by_space: u8,
    int_n_cs_precedes: u8,
    int_n_sep_by_space: u8,
    int_p_sign_posn: u8,
    int_n_sign_posn: u8,
}

unsafe impl Send for LinuxLconv {}
unsafe impl Sync for LinuxLconv {}

static C_DOT: &[u8] = b".\0";
static C_EMPTY: &[u8] = b"\0";
static C_ERR_MSG: &[u8] = b"unknown error\0";
static C_LCONV: OnceLock<LinuxLconv> = OnceLock::new();

pub fn thunk_x64_errno_location(st: &mut CpuState) {
    let ptr = GUEST_ERRNO.with(|c| c.get());
    set_ret(st, ptr as u64);
}

pub fn thunk_x64_localeconv(st: &mut CpuState) {
    let lc = C_LCONV.get_or_init(|| LinuxLconv {
        decimal_point: C_DOT.as_ptr(),
        thousands_sep: C_EMPTY.as_ptr(),
        grouping: C_EMPTY.as_ptr(),
        int_curr_symbol: C_EMPTY.as_ptr(),
        currency_symbol: C_EMPTY.as_ptr(),
        mon_decimal_point: C_EMPTY.as_ptr(),
        mon_thousands_sep: C_EMPTY.as_ptr(),
        mon_grouping: C_EMPTY.as_ptr(),
        positive_sign: C_EMPTY.as_ptr(),
        negative_sign: C_EMPTY.as_ptr(),
        int_frac_digits: 127,
        frac_digits: 127,
        p_cs_precedes: 127,
        p_sep_by_space: 127,
        n_cs_precedes: 127,
        n_sep_by_space: 127,
        p_sign_posn: 127,
        n_sign_posn: 127,
        int_p_cs_precedes: 127,
        int_p_sep_by_space: 127,
        int_n_cs_precedes: 127,
        int_n_sep_by_space: 127,
        int_p_sign_posn: 127,
        int_n_sign_posn: 127,
    });
    set_ret(st, (lc as *const LinuxLconv) as u64);
}

pub fn thunk_x64_strerror(st: &mut CpuState) {
    let errnum = arg_u64(st, REG_RDI) as i32;
    let msg: &'static [u8] = match errnum {
        0 => b"Success\0",
        1 => b"Operation not permitted\0",
        2 => b"No such file or directory\0",
        5 => b"Input/output error\0",
        9 => b"Bad file descriptor\0",
        12 => b"Cannot allocate memory\0",
        13 => b"Permission denied\0",
        22 => b"Invalid argument\0",
        33 => b"Numerical argument out of domain\0",
        34 => b"Numerical result out of range\0",
        _ => C_ERR_MSG,
    };
    set_ret(st, msg.as_ptr() as u64);
}

pub fn thunk_x64_time(st: &mut CpuState) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let tloc = arg_ptr(st, REG_RDI) as *mut i64;
    if !tloc.is_null() {
        unsafe { ptr::write_unaligned(tloc, secs) };
    }
    set_ret(st, secs as u64);
}

pub fn thunk_x64_clock(st: &mut CpuState) {
    // POSIX/glibc CLOCKS_PER_SEC == 1_000_000
    let micros = monotonic_nanos() / 1_000;
    set_ret(st, micros);
}

pub fn thunk_x64_strpbrk(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let accept = arg_ptr(st, REG_RSI) as *const u8;
    if s.is_null() || accept.is_null() {
        set_ret(st, 0);
        return;
    }
    unsafe {
        let ab = read_cstr_bytes(accept);
        let mut i = 0usize;
        loop {
            let c = *s.add(i);
            if c == 0 {
                set_ret(st, 0);
                return;
            }
            if ab.contains(&c) {
                set_ret(st, s.add(i) as u64);
                return;
            }
            i += 1;
        }
    }
}

pub fn thunk_x64_strspn(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let accept = arg_ptr(st, REG_RSI) as *const u8;
    if s.is_null() || accept.is_null() {
        set_ret(st, 0);
        return;
    }
    unsafe {
        let ab = read_cstr_bytes(accept);
        let mut i = 0usize;
        while {
            let c = *s.add(i);
            c != 0 && ab.contains(&c)
        } {
            i += 1;
        }
        set_ret(st, i as u64);
    }
}

#[inline]
fn ctype_ret(st: &mut CpuState, pred: bool) {
    set_ret(st, pred as u64);
}

pub fn thunk_x64_isalnum(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_alphanumeric());
}
pub fn thunk_x64_isalpha(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_alphabetic());
}
pub fn thunk_x64_iscntrl(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_control());
}
pub fn thunk_x64_islower(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_lowercase());
}
pub fn thunk_x64_ispunct(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_punctuation());
}
pub fn thunk_x64_isgraph(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0x21..=0x7E).contains(&c));
}
pub fn thunk_x64_isspace(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, matches!(c, 0x20 | 0x09..=0x0D));
}
pub fn thunk_x64_isupper(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_uppercase());
}
pub fn thunk_x64_isxdigit(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    ctype_ret(st, (0..=255).contains(&c) && (c as u8).is_ascii_hexdigit());
}

// Minimal file stdio stubs (referenced by Lua lauxlib.c luaL_loadfilex).
pub fn thunk_x64_ret_eof(st: &mut CpuState) {
    set_ret(st, (-1i32) as i64 as u64);
}
pub fn thunk_x64_ret1(st: &mut CpuState) {
    set_ret(st, 1);
}

/// SysV x86_64 `setjmp(jmp_buf env = RDI) -> 0`:
/// Saves callee-saved GPRs `[RBX, RBP, R12, R13, R14, R15]`, caller `RSP = RSP+8`, and `ret_va = *(u64*)RSP`.
pub fn thunk_x64_setjmp(st: &mut CpuState) {
    let env = arg_ptr(st, REG_RDI) as *mut u64;
    if !env.is_null() {
        let rsp = st.regs[REG_RSP as usize];
        let ret_va = if rsp != 0 {
            unsafe { (rsp as *const u64).read_unaligned() }
        } else {
            0
        };
        unsafe {
            ptr::write_unaligned(env.add(0), st.regs[janus_core::state::REG_RBX as usize]);
            ptr::write_unaligned(env.add(1), st.regs[janus_core::state::REG_RBP as usize]);
            ptr::write_unaligned(env.add(2), st.regs[janus_core::state::REG_R12 as usize]);
            ptr::write_unaligned(env.add(3), st.regs[janus_core::state::REG_R13 as usize]);
            ptr::write_unaligned(env.add(4), st.regs[janus_core::state::REG_R14 as usize]);
            ptr::write_unaligned(env.add(5), st.regs[janus_core::state::REG_R15 as usize]);
            ptr::write_unaligned(env.add(6), rsp.wrapping_add(8));
            ptr::write_unaligned(env.add(7), ret_va);
        }
    }
    set_ret(st, 0);
}

/// SysV x86_64 `longjmp(jmp_buf env = RDI, int val = ESI)`:
/// Restores `[RBX, RBP, R12, R13, R14, R15]`, sets guest `RSP = env[6] - 8` with `*(u64*)RSP = env[7]`
/// (so standard thunk epilogue pops `ret_va = env[7]`, fails shadow-RAS compare `SCR0 != X22`,
/// and cleanly unwinds to the Rust runtime loop at `state.rip = env[7]`!), and sets `RAX = val?val:1`.
pub fn thunk_x64_longjmp(st: &mut CpuState) {
    let env = arg_ptr(st, REG_RDI) as *const u64;
    let val = arg_u64(st, REG_RSI) as i32;
    let ret = if val == 0 { 1i64 } else { val as i64 };
    if !env.is_null() {
        unsafe {
            st.regs[janus_core::state::REG_RBX as usize] = ptr::read_unaligned(env.add(0));
            st.regs[janus_core::state::REG_RBP as usize] = ptr::read_unaligned(env.add(1));
            st.regs[janus_core::state::REG_R12 as usize] = ptr::read_unaligned(env.add(2));
            st.regs[janus_core::state::REG_R13 as usize] = ptr::read_unaligned(env.add(3));
            st.regs[janus_core::state::REG_R14 as usize] = ptr::read_unaligned(env.add(4));
            st.regs[janus_core::state::REG_R15 as usize] = ptr::read_unaligned(env.add(5));
            let caller_rsp = ptr::read_unaligned(env.add(6));
            let ret_va = ptr::read_unaligned(env.add(7));
            // Push ret_va at caller_rsp - 8 so BOTH the out-of-line runtime dispatch AND the
            // inline ARM64 thunk trampoline pop ret_va cleanly and restore RSP == caller_rsp.
            // (If the caller is inside a nested BL frame, SCR0 != X22 triggers slow_exit unwind!)
            let new_rsp = caller_rsp.wrapping_sub(8);
            if new_rsp != 0 {
                ptr::write_unaligned(new_rsp as *mut u64, ret_va);
            }
            st.regs[REG_RSP as usize] = new_rsp;
            st.rip = ret_va;
        }
    }
    set_ret(st, ret as u64);
}

// --- Allocator Thunks (4) ---

pub fn thunk_x64_malloc(st: &mut CpuState) {
    let sz = arg_u64(st, REG_RDI) as usize;
    let p = unsafe { malloc(sz) };
    set_ret(st, p as u64);
}

pub fn thunk_x64_calloc(st: &mut CpuState) {
    let n = arg_u64(st, REG_RDI) as usize;
    let sz = arg_u64(st, REG_RSI) as usize;
    let p = unsafe { calloc(n, sz) };
    set_ret(st, p as u64);
}

pub fn thunk_x64_realloc(st: &mut CpuState) {
    let p = arg_ptr(st, REG_RDI) as *mut c_void;
    let sz = arg_u64(st, REG_RSI) as usize;
    let np = unsafe { realloc(p, sz) };
    set_ret(st, np as u64);
}

pub fn thunk_x64_free(st: &mut CpuState) {
    let p = arg_ptr(st, REG_RDI) as *mut c_void;
    if !p.is_null() {
        unsafe { free(p) };
    }
}

// --- Time Thunks (2) ---

pub fn thunk_x64_clock_gettime(st: &mut CpuState) {
    let clk_id = arg_u64(st, REG_RDI) as i32;
    let tp = arg_ptr(st, REG_RSI);
    if tp.is_null() {
        set_ret(st, u64::MAX);
        return;
    }
    let (sec, nsec) = if clk_id == 0 {
        let d = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        (d.as_secs() as i64, d.subsec_nanos() as i64)
    } else {
        let ns = monotonic_nanos();
        ((ns / 1_000_000_000) as i64, (ns % 1_000_000_000) as i64)
    };
    unsafe {
        ptr::write_unaligned(tp as *mut i64, sec);
        ptr::write_unaligned(tp.add(8) as *mut i64, nsec);
    }
    set_ret(st, 0);
}

pub fn thunk_x64_gettimeofday(st: &mut CpuState) {
    let tv = arg_ptr(st, REG_RDI);
    if !tv.is_null() {
        let d = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        unsafe {
            ptr::write_unaligned(tv as *mut i64, d.as_secs() as i64);
            ptr::write_unaligned(tv.add(8) as *mut i64, d.subsec_micros() as i64);
        }
    }
    set_ret(st, 0);
}

// --- Stdio & Formatted Output Thunks (11) ---

unsafe fn read_cstr_bytes<'a>(p: *const u8) -> &'a [u8] {
    if p.is_null() {
        return b"(null)";
    }
    let mut n = 0usize;
    while *p.add(n) != 0 {
        n += 1;
    }
    std::slice::from_raw_parts(p, n)
}

fn write_stream_bytes(stream: u64, bytes: &[u8]) {
    if stream == SYSV_FAKE_STDERR {
        let _ = std::io::stderr().write_all(bytes);
    } else {
        let _ = std::io::stdout().write_all(bytes);
    }
}

fn sysv_int_arg(st: &CpuState, idx: usize) -> u64 {
    match idx {
        0 => st.regs[REG_RDI as usize],
        1 => st.regs[REG_RSI as usize],
        2 => st.regs[REG_RDX as usize],
        3 => st.regs[REG_RCX as usize],
        4 => st.regs[REG_R8 as usize],
        5 => st.regs[REG_R9 as usize],
        n => {
            let rsp = st.regs[REG_RSP as usize];
            if rsp == 0 {
                0
            } else {
                unsafe { ((rsp + 8 + ((n - 6) as u64) * 8) as *const u64).read_unaligned() }
            }
        }
    }
}

fn format_c_float(
    v: f64,
    spec: u8,
    precision: Option<usize>,
    width: usize,
    zero_pad: bool,
    left_align: bool,
    plus_sign: bool,
    space_sign: bool,
    alt_form: bool,
) -> String {
    let upper = matches!(spec, b'F' | b'E' | b'G');
    if v.is_nan() || v.is_infinite() {
        let sign = if v.is_sign_negative() && !v.is_nan() {
            "-"
        } else if !v.is_nan() && plus_sign {
            "+"
        } else if !v.is_nan() && space_sign {
            " "
        } else {
            ""
        };
        let word = if v.is_nan() {
            if upper { "NAN" } else { "nan" }
        } else if upper {
            "INF"
        } else {
            "inf"
        };
        let s = format!("{sign}{word}");
        if width > s.len() {
            let pad = " ".repeat(width - s.len());
            return if left_align {
                format!("{s}{pad}")
            } else {
                format!("{pad}{s}")
            };
        }
        return s;
    }

    let neg = v.is_sign_negative();
    let abs = v.abs();
    let sign_prefix = if neg {
        "-"
    } else if plus_sign {
        "+"
    } else if space_sign {
        " "
    } else {
        ""
    };
    let fmt_exp = |e_ch: char, exp: i32| -> String {
        let esign = if exp < 0 { '-' } else { '+' };
        let eabs = exp.unsigned_abs();
        format!("{e_ch}{esign}{eabs:02}")
    };
    let e_ch = if upper { 'E' } else { 'e' };

    let body = match spec {
        b'f' | b'F' => {
            let prec = precision.unwrap_or(6);
            let mut s = format!("{abs:.prec$}");
            if alt_form && prec == 0 {
                s.push('.');
            }
            s
        }
        b'e' | b'E' => {
            let prec = precision.unwrap_or(6);
            let raw = format!("{abs:.prec$e}");
            let (mant, exp_str) = raw.split_once('e').unwrap_or((raw.as_str(), "0"));
            let exp: i32 = exp_str.parse().unwrap_or(0);
            let mut s = mant.to_string();
            if alt_form && prec == 0 {
                s.push('.');
            }
            s.push_str(&fmt_exp(e_ch, exp));
            s
        }
        b'g' | b'G' => {
            // C99 7.21.6.1: precision 0 is taken as 1; default precision is 6.
            let p = precision.unwrap_or(6).max(1);
            let raw = format!("{abs:.prec$e}", prec = p - 1);
            let (mant, exp_str) = raw.split_once('e').unwrap_or((raw.as_str(), "0"));
            let exp: i32 = exp_str.parse().unwrap_or(0);
            let digits: String = mant
                .bytes()
                .filter(|&b| b != b'.')
                .map(|b| b as char)
                .collect();
            let mut s = String::with_capacity(p + 8);
            if exp < -4 || exp >= p as i32 {
                s.push_str(&digits[..1]);
                let frac = &digits[1..];
                let frac_out = if alt_form {
                    frac
                } else {
                    frac.trim_end_matches('0')
                };
                if !frac_out.is_empty() || alt_form {
                    s.push('.');
                    s.push_str(frac_out);
                }
                s.push_str(&fmt_exp(e_ch, exp));
            } else if exp >= 0 {
                let split = (exp as usize) + 1;
                s.push_str(&digits[..split]);
                let frac = &digits[split..];
                let frac_out = if alt_form {
                    frac
                } else {
                    frac.trim_end_matches('0')
                };
                if !frac_out.is_empty() || alt_form {
                    s.push('.');
                    s.push_str(frac_out);
                }
            } else {
                let leading_zeros = (-exp - 1) as usize;
                let mut frac = String::with_capacity(leading_zeros + digits.len());
                for _ in 0..leading_zeros {
                    frac.push('0');
                }
                frac.push_str(&digits);
                let frac_out = if alt_form {
                    frac.as_str()
                } else {
                    frac.trim_end_matches('0')
                };
                s.push('0');
                if !frac_out.is_empty() || alt_form {
                    s.push('.');
                    s.push_str(frac_out);
                }
            }
            s
        }
        _ => format!("{abs}"),
    };

    let total = sign_prefix.len() + body.len();
    if width > total {
        let pad = width - total;
        if left_align {
            format!("{sign_prefix}{body}{}", " ".repeat(pad))
        } else if zero_pad {
            format!("{sign_prefix}{}{body}", "0".repeat(pad))
        } else {
            format!("{}{sign_prefix}{body}", " ".repeat(pad))
        }
    } else {
        format!("{sign_prefix}{body}")
    }
}

fn format_sysv_varargs(st: &CpuState, fmt_ptr: *const u8, mut int_idx: usize) -> Vec<u8> {
    if fmt_ptr.is_null() {
        return Vec::new();
    }
    let fmt = unsafe { read_cstr_bytes(fmt_ptr) };
    let mut out = Vec::with_capacity(fmt.len().saturating_add(32));
    let mut fp_idx = 0usize;
    let mut i = 0usize;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() {
            break;
        }
        if fmt[i] == b'%' {
            out.push(b'%');
            i += 1;
            continue;
        }
        let mut zero_pad = false;
        let mut left_align = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        while i < fmt.len() {
            match fmt[i] {
                b'0' => zero_pad = true,
                b'-' => left_align = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                _ => break,
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < fmt.len() && fmt[i].is_ascii_digit() {
            width = width.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
            i += 1;
        }
        let mut precision: Option<usize> = None;
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            let mut p = 0usize;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                p = p.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
                i += 1;
            }
            precision = Some(p);
        }
        let mut is_long = false;
        while i < fmt.len() && matches!(fmt[i], b'l' | b'z' | b'h') {
            if fmt[i] == b'l' || fmt[i] == b'z' {
                is_long = true;
            }
            i += 1;
        }
        if i >= fmt.len() {
            break;
        }
        let spec = fmt[i];
        i += 1;
        let pad_ch = if zero_pad && !left_align { '0' } else { ' ' };
        let piece = match spec {
            b'd' | b'i' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let s = if is_long {
                    format!("{}", raw as i64)
                } else {
                    format!("{}", raw as i32)
                };
                if width > s.len() {
                    let mut p = String::new();
                    for _ in 0..(width - s.len()) {
                        p.push(pad_ch);
                    }
                    p.push_str(&s);
                    p
                } else {
                    s
                }
            }
            b'u' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let s = if is_long {
                    format!("{}", raw)
                } else {
                    format!("{}", raw as u32)
                };
                if width > s.len() {
                    let mut p = String::new();
                    for _ in 0..(width - s.len()) {
                        p.push(pad_ch);
                    }
                    p.push_str(&s);
                    p
                } else {
                    s
                }
            }
            b'x' | b'X' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let val = if is_long { raw } else { raw as u32 as u64 };
                let s = if spec == b'x' {
                    format!("{val:x}")
                } else {
                    format!("{val:X}")
                };
                if width > s.len() {
                    let mut p = String::new();
                    for _ in 0..(width - s.len()) {
                        p.push(pad_ch);
                    }
                    p.push_str(&s);
                    p
                } else {
                    s
                }
            }
            b'p' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                format!("0x{raw:x}")
            }
            b's' => {
                let p = sysv_int_arg(st, int_idx) as *const u8;
                int_idx += 1;
                let bs = unsafe { read_cstr_bytes(p) };
                let slice = match precision {
                    Some(max_n) => &bs[..bs.len().min(max_n)],
                    None => bs,
                };
                out.extend_from_slice(slice);
                continue;
            }
            b'c' => {
                let ch = (sysv_int_arg(st, int_idx) & 0xFF) as u8;
                int_idx += 1;
                out.push(ch);
                continue;
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let v = if fp_idx < 8 {
                    let x = xmm_f64(st, fp_idx);
                    fp_idx += 1;
                    x
                } else {
                    0.0
                };
                format_c_float(
                    v, spec, precision, width, zero_pad, left_align, plus_sign, space_sign,
                    alt_form,
                )
            }
            other => {
                out.push(b'%');
                out.push(other);
                continue;
            }
        };
        out.extend_from_slice(piece.as_bytes());
    }
    out
}

pub fn thunk_x64_puts(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let bs = unsafe { read_cstr_bytes(s) };
    write_stream_bytes(SYSV_FAKE_STDOUT, bs);
    write_stream_bytes(SYSV_FAKE_STDOUT, b"\n");
    set_ret(st, bs.len().saturating_add(1) as u64);
}

pub fn thunk_x64_putchar(st: &mut CpuState) {
    let ch = (arg_u64(st, REG_RDI) & 0xFF) as u8;
    write_stream_bytes(SYSV_FAKE_STDOUT, &[ch]);
    set_ret(st, ch as u64);
}

pub fn thunk_x64_fputc(st: &mut CpuState) {
    let ch = (arg_u64(st, REG_RDI) & 0xFF) as u8;
    let stream = arg_u64(st, REG_RSI);
    write_stream_bytes(stream, &[ch]);
    set_ret(st, ch as u64);
}

pub fn thunk_x64_fputs(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let stream = arg_u64(st, REG_RSI);
    let bs = unsafe { read_cstr_bytes(s) };
    write_stream_bytes(stream, bs);
    set_ret(st, bs.len() as u64);
}

pub fn thunk_x64_fwrite(st: &mut CpuState) {
    let ptr = arg_ptr(st, REG_RDI) as *const u8;
    let size = arg_u64(st, REG_RSI) as usize;
    let nmemb = arg_u64(st, REG_RDX) as usize;
    let stream = arg_u64(st, REG_RCX);
    let total = size.saturating_mul(nmemb);
    if !ptr.is_null() && total > 0 {
        let bs = unsafe { std::slice::from_raw_parts(ptr, total) };
        write_stream_bytes(stream, bs);
    }
    set_ret(st, nmemb as u64);
}

pub fn thunk_x64_fflush(st: &mut CpuState) {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    set_ret(st, 0);
}

pub fn thunk_x64_write(st: &mut CpuState) {
    let fd = arg_u64(st, REG_RDI) as i32;
    let buf = arg_ptr(st, REG_RSI) as *const u8;
    let count = arg_u64(st, REG_RDX) as usize;
    if !buf.is_null() && count > 0 {
        let bs = unsafe { std::slice::from_raw_parts(buf, count) };
        if fd == 2 {
            write_stream_bytes(SYSV_FAKE_STDERR, bs);
        } else {
            write_stream_bytes(SYSV_FAKE_STDOUT, bs);
        }
    }
    set_ret(st, count as u64);
}

pub fn thunk_x64_printf(st: &mut CpuState) {
    let fmt = arg_ptr(st, REG_RDI) as *const u8;
    let out = format_sysv_varargs(st, fmt, 1);
    write_stream_bytes(SYSV_FAKE_STDOUT, &out);
    set_ret(st, out.len() as u64);
}

pub fn thunk_x64_fprintf(st: &mut CpuState) {
    let stream = arg_u64(st, REG_RDI);
    let fmt = arg_ptr(st, REG_RSI) as *const u8;
    let out = format_sysv_varargs(st, fmt, 2);
    write_stream_bytes(stream, &out);
    set_ret(st, out.len() as u64);
}

pub fn thunk_x64_snprintf(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let size = arg_u64(st, REG_RSI) as usize;
    let fmt = arg_ptr(st, REG_RDX) as *const u8;
    let total = if !dst.is_null() && size > 0 {
        let out = unsafe { std::slice::from_raw_parts_mut(dst, size - 1) };
        let len = format_sysv_into_buf(st, fmt, 3, out);
        let nul_at = len.min(size - 1);
        unsafe { *dst.add(nul_at) = 0 };
        len
    } else {
        let mut sink = [0u8; 0];
        format_sysv_into_buf(st, fmt, 3, &mut sink)
    };
    set_ret(st, total as u64);
}

pub fn thunk_x64_sprintf(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let fmt = arg_ptr(st, REG_RSI) as *const u8;
    if !dst.is_null() {
        let mut stack = [0u8; 256];
        let total = format_sysv_into_buf(st, fmt, 2, &mut stack);
        if total <= stack.len() {
            unsafe {
                ptr::copy_nonoverlapping(stack.as_ptr(), dst, total);
                *dst.add(total) = 0;
            }
            set_ret(st, total as u64);
            return;
        }
    }
    let out = format_sysv_varargs(st, fmt, 2);
    if !dst.is_null() {
        unsafe {
            ptr::copy_nonoverlapping(out.as_ptr(), dst, out.len());
            *dst.add(out.len()) = 0;
        }
    }
    set_ret(st, out.len() as u64);
}

/// Zero-heap-allocation SysV `snprintf` formatter writing directly into `out`.
/// Returns total formatted byte count (excluding trailing NUL) per C99 semantics.
fn format_sysv_into_buf(st: &CpuState, fmt_ptr: *const u8, mut int_idx: usize, out: &mut [u8]) -> usize {
    if fmt_ptr.is_null() {
        return 0;
    }
    let fmt = unsafe { read_cstr_bytes(fmt_ptr) };
    let mut written = 0usize;
    let push_byte = |out: &mut [u8], written: &mut usize, b: u8| {
        if *written < out.len() {
            out[*written] = b;
        }
        *written += 1;
    };
    let push_slice = |out: &mut [u8], written: &mut usize, bs: &[u8]| {
        if *written < out.len() {
            let n = bs.len().min(out.len() - *written);
            out[*written..*written + n].copy_from_slice(&bs[..n]);
        }
        *written += bs.len();
    };
    let fmt_u64 = |mut v: u64, base: u64, upper: bool, num_buf: &mut [u8; 32]| -> usize {
        if v == 0 {
            num_buf[31] = b'0';
            return 1;
        }
        let mut pos = 32usize;
        while v != 0 {
            let d = (v % base) as u8;
            pos -= 1;
            num_buf[pos] = if d < 10 {
                b'0' + d
            } else if upper {
                b'A' + (d - 10)
            } else {
                b'a' + (d - 10)
            };
            v /= base;
        }
        32 - pos
    };

    let mut fp_idx = 0usize;
    let mut i = 0usize;
    let mut num_buf = [0u8; 32];
    while i < fmt.len() {
        if fmt[i] != b'%' {
            push_byte(out, &mut written, fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() {
            break;
        }
        if fmt[i] == b'%' {
            push_byte(out, &mut written, b'%');
            i += 1;
            continue;
        }
        let mut zero_pad = false;
        let mut left_align = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        while i < fmt.len() {
            match fmt[i] {
                b'0' => zero_pad = true,
                b'-' => left_align = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                _ => break,
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < fmt.len() && fmt[i].is_ascii_digit() {
            width = width.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
            i += 1;
        }
        let mut precision: Option<usize> = None;
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            let mut p = 0usize;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                p = p.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
                i += 1;
            }
            precision = Some(p);
        }
        let mut is_long = false;
        while i < fmt.len() && matches!(fmt[i], b'l' | b'z' | b'h') {
            if fmt[i] == b'l' || fmt[i] == b'z' {
                is_long = true;
            }
            i += 1;
        }
        if i >= fmt.len() {
            break;
        }
        let spec = fmt[i];
        i += 1;
        let pad_b = if zero_pad && !left_align { b'0' } else { b' ' };
        match spec {
            b'd' | b'i' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let signed = if is_long { raw as i64 } else { raw as i32 as i64 };
                let neg = signed < 0;
                let mag = if neg { (signed as u64).wrapping_neg() } else { signed as u64 };
                let dlen = fmt_u64(mag, 10, false, &mut num_buf);
                let total_len = dlen + neg as usize;
                if width > total_len {
                    let pad = width - total_len;
                    if zero_pad && !left_align && neg {
                        push_byte(out, &mut written, b'-');
                        for _ in 0..pad {
                            push_byte(out, &mut written, b'0');
                        }
                    } else {
                        for _ in 0..pad {
                            push_byte(out, &mut written, pad_b);
                        }
                        if neg {
                            push_byte(out, &mut written, b'-');
                        }
                    }
                } else if neg {
                    push_byte(out, &mut written, b'-');
                }
                push_slice(out, &mut written, &num_buf[32 - dlen..]);
            }
            b'u' | b'x' | b'X' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let val = if is_long { raw } else { raw as u32 as u64 };
                let base = if spec == b'u' { 10 } else { 16 };
                let dlen = fmt_u64(val, base, spec == b'X', &mut num_buf);
                if width > dlen {
                    for _ in 0..(width - dlen) {
                        push_byte(out, &mut written, pad_b);
                    }
                }
                push_slice(out, &mut written, &num_buf[32 - dlen..]);
            }
            b'p' => {
                let raw = sysv_int_arg(st, int_idx);
                int_idx += 1;
                let dlen = fmt_u64(raw, 16, false, &mut num_buf);
                push_slice(out, &mut written, b"0x");
                push_slice(out, &mut written, &num_buf[32 - dlen..]);
            }
            b's' => {
                let p = sysv_int_arg(st, int_idx) as *const u8;
                int_idx += 1;
                let bs = unsafe { read_cstr_bytes(p) };
                let slice = match precision {
                    Some(max_n) => &bs[..bs.len().min(max_n)],
                    None => bs,
                };
                push_slice(out, &mut written, slice);
            }
            b'c' => {
                let ch = (sysv_int_arg(st, int_idx) & 0xFF) as u8;
                int_idx += 1;
                push_byte(out, &mut written, ch);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let v = if fp_idx < 8 {
                    let x = xmm_f64(st, fp_idx);
                    fp_idx += 1;
                    x
                } else {
                    0.0
                };
                let s = format_c_float(
                    v, spec, precision, width, zero_pad, left_align, plus_sign, space_sign,
                    alt_form,
                );
                push_slice(out, &mut written, s.as_bytes());
            }
            other => {
                push_byte(out, &mut written, b'%');
                push_byte(out, &mut written, other);
            }
        }
    }
    written
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanLen {
    Default,
    Half,
    HalfHalf,
    Long,
    LongLong,
}

#[inline]
fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn scan_f64_token(slice: &[u8]) -> Option<(f64, usize)> {
    let mut i = 0usize;
    let start = i;
    if i < slice.len() && matches!(slice[i], b'+' | b'-') {
        i += 1;
    }
    let after_sign = i;
    let rem = &slice[after_sign..];
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"inf") {
        let len = if rem.len() >= 8 && rem[..8].eq_ignore_ascii_case(b"infinity") {
            after_sign + 8
        } else {
            after_sign + 3
        };
        let neg = slice[start] == b'-';
        return Some((if neg { f64::NEG_INFINITY } else { f64::INFINITY }, len));
    }
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"nan") {
        return Some((f64::NAN, after_sign + 3));
    }
    let mut digits = false;
    while i < slice.len() && slice[i].is_ascii_digit() {
        digits = true;
        i += 1;
    }
    if i < slice.len() && slice[i] == b'.' {
        i += 1;
        while i < slice.len() && slice[i].is_ascii_digit() {
            digits = true;
            i += 1;
        }
    }
    if !digits {
        return None;
    }
    if i < slice.len() && matches!(slice[i], b'e' | b'E') {
        let epos = i;
        i += 1;
        if i < slice.len() && matches!(slice[i], b'+' | b'-') {
            i += 1;
        }
        let mut edig = false;
        while i < slice.len() && slice[i].is_ascii_digit() {
            edig = true;
            i += 1;
        }
        if !edig {
            i = epos;
        }
    }
    let s = std::str::from_utf8(&slice[start..i]).ok()?;
    let val = s.parse::<f64>().ok()?;
    Some((val, i))
}

fn scan_int_token(slice: &[u8], base_in: u32) -> Option<(u64, usize)> {
    let mut i = 0usize;
    let mut neg = false;
    if i < slice.len() {
        match slice[i] {
            b'-' => {
                neg = true;
                i += 1;
            }
            b'+' => i += 1,
            _ => {}
        }
    }
    let mut base = base_in;
    if base == 0 {
        if i < slice.len() && slice[i] == b'0' {
            if i + 2 < slice.len()
                && matches!(slice[i + 1], b'x' | b'X')
                && slice[i + 2].is_ascii_hexdigit()
            {
                base = 16;
                i += 2;
            } else {
                base = 8;
            }
        } else {
            base = 10;
        }
    } else if base == 16
        && i + 2 < slice.len()
        && slice[i] == b'0'
        && matches!(slice[i + 1], b'x' | b'X')
        && slice[i + 2].is_ascii_hexdigit()
    {
        i += 2;
    }
    let mut val = 0u64;
    let mut any = false;
    while i < slice.len() {
        let ch = slice[i];
        let d = match ch {
            b'0'..=b'9' => (ch - b'0') as u32,
            b'a'..=b'z' => (ch - b'a' + 10) as u32,
            b'A'..=b'Z' => (ch - b'A' + 10) as u32,
            _ => break,
        };
        if d >= base {
            break;
        }
        any = true;
        val = val.wrapping_mul(base as u64).wrapping_add(d as u64);
        i += 1;
    }
    if !any {
        return None;
    }
    Some((if neg { val.wrapping_neg() } else { val }, i))
}

unsafe fn write_scanned_int(dst: u64, val: u64, len_mod: ScanLen) {
    if dst == 0 {
        return;
    }
    match len_mod {
        ScanLen::HalfHalf => ptr::write_unaligned(dst as *mut u8, val as u8),
        ScanLen::Half => ptr::write_unaligned(dst as *mut u16, val as u16),
        ScanLen::Default => ptr::write_unaligned(dst as *mut u32, val as u32),
        ScanLen::Long | ScanLen::LongLong => ptr::write_unaligned(dst as *mut u64, val),
    }
}

pub fn thunk_x64_sscanf(st: &mut CpuState) {
    let str_ptr = arg_ptr(st, REG_RDI) as *const u8;
    let fmt_ptr = arg_ptr(st, REG_RSI) as *const u8;
    if str_ptr.is_null() || fmt_ptr.is_null() {
        set_ret(st, (-1i32) as i64 as u64);
        return;
    }
    let input = unsafe { read_cstr_bytes(str_ptr) };
    let fmt = unsafe { read_cstr_bytes(fmt_ptr) };
    let mut in_pos = 0usize;
    let mut fmt_pos = 0usize;
    let mut int_idx = 2usize;
    let mut matched: i32 = 0;
    let mut input_failure = false;

    while fmt_pos < fmt.len() {
        if is_c_space(fmt[fmt_pos]) {
            while fmt_pos < fmt.len() && is_c_space(fmt[fmt_pos]) {
                fmt_pos += 1;
            }
            while in_pos < input.len() && is_c_space(input[in_pos]) {
                in_pos += 1;
            }
            continue;
        }
        if fmt[fmt_pos] != b'%' {
            if in_pos < input.len() && input[in_pos] == fmt[fmt_pos] {
                in_pos += 1;
                fmt_pos += 1;
                continue;
            }
            if in_pos >= input.len() {
                input_failure = true;
            }
            break;
        }
        fmt_pos += 1;
        if fmt_pos >= fmt.len() {
            break;
        }
        if fmt[fmt_pos] == b'%' {
            while in_pos < input.len() && is_c_space(input[in_pos]) {
                in_pos += 1;
            }
            if in_pos < input.len() && input[in_pos] == b'%' {
                in_pos += 1;
                fmt_pos += 1;
                continue;
            }
            if in_pos >= input.len() {
                input_failure = true;
            }
            break;
        }
        let suppress = if fmt[fmt_pos] == b'*' {
            fmt_pos += 1;
            true
        } else {
            false
        };
        let mut width_val = 0usize;
        let mut has_width = false;
        while fmt_pos < fmt.len() && fmt[fmt_pos].is_ascii_digit() {
            has_width = true;
            width_val = width_val
                .saturating_mul(10)
                .saturating_add((fmt[fmt_pos] - b'0') as usize);
            fmt_pos += 1;
        }
        let max_width = if has_width && width_val > 0 {
            Some(width_val)
        } else {
            None
        };
        let mut len_mod = ScanLen::Default;
        if fmt_pos < fmt.len() {
            match fmt[fmt_pos] {
                b'h' => {
                    fmt_pos += 1;
                    if fmt_pos < fmt.len() && fmt[fmt_pos] == b'h' {
                        fmt_pos += 1;
                        len_mod = ScanLen::HalfHalf;
                    } else {
                        len_mod = ScanLen::Half;
                    }
                }
                b'l' => {
                    fmt_pos += 1;
                    if fmt_pos < fmt.len() && fmt[fmt_pos] == b'l' {
                        fmt_pos += 1;
                        len_mod = ScanLen::LongLong;
                    } else {
                        len_mod = ScanLen::Long;
                    }
                }
                b'z' => {
                    fmt_pos += 1;
                    len_mod = ScanLen::Long;
                }
                _ => {}
            }
        }
        if fmt_pos >= fmt.len() {
            break;
        }
        let spec = fmt[fmt_pos];
        fmt_pos += 1;

        if spec == b'n' {
            if !suppress {
                let dst = sysv_int_arg(st, int_idx);
                int_idx += 1;
                unsafe { write_scanned_int(dst, in_pos as u64, len_mod) };
            }
            continue;
        }

        if spec != b'c' {
            while in_pos < input.len() && is_c_space(input[in_pos]) {
                in_pos += 1;
            }
        }
        if in_pos >= input.len() {
            input_failure = true;
            break;
        }
        let limit = match max_width {
            Some(w) => in_pos.saturating_add(w).min(input.len()),
            None => input.len(),
        };
        let slice = &input[in_pos..limit];

        match spec {
            b'g' | b'G' | b'f' | b'F' | b'e' | b'E' => {
                let Some((val, consumed)) = scan_f64_token(slice) else {
                    break;
                };
                in_pos += consumed;
                if !suppress {
                    let dst = sysv_int_arg(st, int_idx);
                    int_idx += 1;
                    if dst != 0 {
                        unsafe {
                            if matches!(len_mod, ScanLen::Long | ScanLen::LongLong) {
                                ptr::write_unaligned(dst as *mut f64, val);
                            } else {
                                ptr::write_unaligned(dst as *mut f32, val as f32);
                            }
                        }
                    }
                    matched += 1;
                }
            }
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => {
                let base = match spec {
                    b'd' | b'u' => 10,
                    b'x' | b'X' => 16,
                    b'o' => 8,
                    _ => 0,
                };
                let Some((val, consumed)) = scan_int_token(slice, base) else {
                    break;
                };
                in_pos += consumed;
                if !suppress {
                    let dst = sysv_int_arg(st, int_idx);
                    int_idx += 1;
                    unsafe { write_scanned_int(dst, val, len_mod) };
                    matched += 1;
                }
            }
            b's' => {
                let mut n = 0usize;
                while n < slice.len() && !is_c_space(slice[n]) {
                    n += 1;
                }
                if n == 0 {
                    break;
                }
                if !suppress {
                    let dst = sysv_int_arg(st, int_idx) as *mut u8;
                    int_idx += 1;
                    if !dst.is_null() {
                        unsafe {
                            ptr::copy_nonoverlapping(slice.as_ptr(), dst, n);
                            *dst.add(n) = 0;
                        }
                    }
                    matched += 1;
                }
                in_pos += n;
            }
            b'c' => {
                let want = max_width.unwrap_or(1);
                let take = want.min(input.len() - in_pos);
                if take == 0 {
                    input_failure = true;
                    break;
                }
                if !suppress {
                    let dst = sysv_int_arg(st, int_idx) as *mut u8;
                    int_idx += 1;
                    if !dst.is_null() {
                        unsafe {
                            ptr::copy_nonoverlapping(input.as_ptr().add(in_pos), dst, take);
                        }
                    }
                    matched += 1;
                }
                in_pos += take;
            }
            _ => break,
        }
    }

    let ret = if matched == 0 && input_failure {
        (-1i32) as i64 as u64
    } else {
        matched as i64 as u64
    };
    set_ret(st, ret);
}

pub fn thunk_x64_tolower(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    let out = if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    };
    set_ret(st, out as i64 as u64);
}

pub fn thunk_x64_toupper(st: &mut CpuState) {
    let c = arg_u64(st, REG_RDI) as i32;
    let out = if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    };
    set_ret(st, out as i64 as u64);
}

// --- Stdlib & Runtime Thunks (9) ---

pub fn thunk_x64_atoi(st: &mut CpuState) {
    let p = arg_ptr(st, REG_RDI) as *const u8;
    let s = std::str::from_utf8(unsafe { read_cstr_bytes(p) })
        .unwrap_or("")
        .trim_start();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let val = digits.parse::<i64>().unwrap_or(0);
    let signed = if neg { -val } else { val } as i32;
    set_ret(st, signed as i64 as u64);
}

pub fn thunk_x64_atol(st: &mut CpuState) {
    let p = arg_ptr(st, REG_RDI) as *const u8;
    let s = std::str::from_utf8(unsafe { read_cstr_bytes(p) })
        .unwrap_or("")
        .trim_start();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let val = digits.parse::<i64>().unwrap_or(0);
    set_ret(st, (if neg { -val } else { val }) as u64);
}

pub fn thunk_x64_abs(st: &mut CpuState) {
    let v = arg_u64(st, REG_RDI) as i32;
    set_ret(st, v.wrapping_abs() as i64 as u64);
}

pub fn thunk_x64_labs(st: &mut CpuState) {
    let v = arg_u64(st, REG_RDI) as i64;
    set_ret(st, v.wrapping_abs() as u64);
}

pub fn thunk_x64_exit(st: &mut CpuState) {
    let code = arg_u64(st, REG_RDI) & 0xFF;
    set_ret(st, code);
    st.exit_reason = EXIT_HALT;
    st.rip = SENTINEL_RETURN_VA;
    let rsp = st.regs[REG_RSP as usize];
    if rsp != 0 {
        unsafe { (rsp as *mut u64).write_unaligned(SENTINEL_RETURN_VA) };
    }
}

pub fn thunk_x64_abort(st: &mut CpuState) {
    set_ret(st, 134);
    st.exit_reason = EXIT_HALT;
    st.rip = SENTINEL_RETURN_VA;
    let rsp = st.regs[REG_RSP as usize];
    if rsp != 0 {
        unsafe { (rsp as *mut u64).write_unaligned(SENTINEL_RETURN_VA) };
    }
}

pub fn thunk_x64_stack_chk_fail(st: &mut CpuState) {
    thunk_x64_abort(st);
}

/// SysV `__libc_start_main(main=RDI, argc=RSI, argv=RDX, ...)`:
/// Redirects thunk return directly into `main(argc, argv)` with `SENTINEL_RETURN_VA` beneath it.
pub fn thunk_x64_libc_start_main(st: &mut CpuState) {
    let main_va = st.regs[REG_RDI as usize];
    let argc = st.regs[REG_RSI as usize];
    let argv = st.regs[REG_RDX as usize];
    st.regs[REG_RDI as usize] = argc;
    st.regs[REG_RSI as usize] = argv;
    let rsp = st.regs[REG_RSP as usize];
    if rsp != 0 {
        unsafe {
            (rsp as *mut u64).write_unaligned(SENTINEL_RETURN_VA);
            let new_rsp = rsp.wrapping_sub(8);
            (new_rsp as *mut u64).write_unaligned(main_va);
            st.regs[REG_RSP as usize] = new_rsp;
        }
    }
}

// --- Extended String, Number Parsing & POSIX Threading Thunks (16) ---

pub fn thunk_x64_strcat(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let src = arg_ptr(st, REG_RSI) as *const u8;
    if !dst.is_null() && !src.is_null() {
        let mut d = 0usize;
        unsafe {
            while *dst.add(d) != 0 {
                d += 1;
            }
            let mut s = 0usize;
            loop {
                let c = *src.add(s);
                *dst.add(d + s) = c;
                if c == 0 {
                    break;
                }
                s += 1;
            }
        }
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_strncat(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let src = arg_ptr(st, REG_RSI) as *const u8;
    let n = arg_u64(st, REG_RDX) as usize;
    if !dst.is_null() && !src.is_null() {
        let mut d = 0usize;
        unsafe {
            while *dst.add(d) != 0 {
                d += 1;
            }
            let mut s = 0usize;
            while s < n {
                let c = *src.add(s);
                if c == 0 {
                    break;
                }
                *dst.add(d + s) = c;
                s += 1;
            }
            *dst.add(d + s) = 0;
        }
    }
    set_ret(st, dst as u64);
}

pub fn thunk_x64_strdup(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    set_ret(st, fast_strdup(s as u64, 0, 0));
}

pub fn thunk_x64_strndup(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let n = arg_u64(st, REG_RSI);
    set_ret(st, fast_strndup(s as u64, n, 0));
}

unsafe fn parse_c_int(s_ptr: *const u8, endptr: *mut *const u8, mut base: i32, signed: bool) -> u64 {
    if s_ptr.is_null() {
        return 0;
    }
    let mut i = 0usize;
    while matches!(*s_ptr.add(i), b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    let mut neg = false;
    match *s_ptr.add(i) {
        b'-' => {
            neg = true;
            i += 1;
        }
        b'+' => i += 1,
        _ => {}
    }
    if base == 0 {
        if *s_ptr.add(i) == b'0' {
            if matches!(*s_ptr.add(i + 1), b'x' | b'X') {
                base = 16;
                i += 2;
            } else {
                base = 8;
            }
        } else {
            base = 10;
        }
    } else if base == 16 && *s_ptr.add(i) == b'0' && matches!(*s_ptr.add(i + 1), b'x' | b'X') {
        i += 2;
    }
    let b = base as u32;
    let mut val = 0u64;
    let mut any = false;
    loop {
        let ch = *s_ptr.add(i);
        let d = match ch {
            b'0'..=b'9' => (ch - b'0') as u32,
            b'a'..=b'z' => (ch - b'a' + 10) as u32,
            b'A'..=b'Z' => (ch - b'A' + 10) as u32,
            _ => break,
        };
        if d >= b {
            break;
        }
        any = true;
        val = val.wrapping_mul(b as u64).wrapping_add(d as u64);
        i += 1;
    }
    if !endptr.is_null() {
        *endptr = if any { s_ptr.add(i) } else { s_ptr };
    }
    let _ = signed;
    if neg {
        val.wrapping_neg()
    } else {
        val
    }
}

pub fn thunk_x64_strtol(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let endptr = arg_ptr(st, REG_RSI) as *mut *const u8;
    let base = arg_u64(st, REG_RDX) as i32;
    set_ret(st, unsafe { parse_c_int(s, endptr, base, true) });
}

pub fn thunk_x64_strtoul(st: &mut CpuState) {
    let s = arg_ptr(st, REG_RDI) as *const u8;
    let endptr = arg_ptr(st, REG_RSI) as *mut *const u8;
    let base = arg_u64(st, REG_RDX) as i32;
    set_ret(st, unsafe { parse_c_int(s, endptr, base, false) });
}

pub fn thunk_x64_strtod(st: &mut CpuState) {
    let s_ptr = arg_ptr(st, REG_RDI) as *const u8;
    let endptr = arg_ptr(st, REG_RSI) as *mut *const u8;
    if s_ptr.is_null() {
        set_xmm0_f64(st, 0.0);
        return;
    }
    let bs = unsafe { read_cstr_bytes(s_ptr) };
    let mut i = 0usize;
    while i < bs.len() && matches!(bs[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    let start = i;
    if i < bs.len() && matches!(bs[i], b'+' | b'-') {
        i += 1;
    }
    let mut digits = false;
    while i < bs.len() && bs[i].is_ascii_digit() {
        digits = true;
        i += 1;
    }
    if i < bs.len() && bs[i] == b'.' {
        i += 1;
        while i < bs.len() && bs[i].is_ascii_digit() {
            digits = true;
            i += 1;
        }
    }
    if digits && i < bs.len() && matches!(bs[i], b'e' | b'E') {
        let epos = i;
        i += 1;
        if i < bs.len() && matches!(bs[i], b'+' | b'-') {
            i += 1;
        }
        let mut edig = false;
        while i < bs.len() && bs[i].is_ascii_digit() {
            edig = true;
            i += 1;
        }
        if !edig {
            i = epos;
        }
    }
    let val = if digits {
        std::str::from_utf8(&bs[start..i])
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    if !endptr.is_null() {
        unsafe { *endptr = if digits { s_ptr.add(i) } else { s_ptr } };
    }
    set_xmm0_f64(st, val);
}

pub fn thunk_x64_pthread_self(st: &mut CpuState) {
    set_ret(st, 1);
}

pub fn thunk_x64_ret0(st: &mut CpuState) {
    set_ret(st, 0);
}

const SYSV_X86_64_THUNKS: &[(&str, NativeThunkFn)] = &[
    ("memcpy", thunk_x64_memcpy),
    ("memmove", thunk_x64_memmove),
    ("memset", thunk_x64_memset),
    ("bzero", thunk_x64_bzero),
    ("memcmp", thunk_x64_memcmp),
    ("bcmp", thunk_x64_memcmp),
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
    ("ldexp", thunk_x64_ldexp),
    ("ldexpf", thunk_x64_ldexpf),
    ("frexp", thunk_x64_frexp),
    ("acos", thunk_x64_acos),
    ("asin", thunk_x64_asin),
    ("log10", thunk_x64_log10),
    ("__errno_location", thunk_x64_errno_location),
    ("localeconv", thunk_x64_localeconv),
    ("strerror", thunk_x64_strerror),
    ("time", thunk_x64_time),
    ("clock", thunk_x64_clock),
    ("strpbrk", thunk_x64_strpbrk),
    ("strspn", thunk_x64_strspn),
    ("strcoll", thunk_x64_strcmp),
    ("isalnum", thunk_x64_isalnum),
    ("isalpha", thunk_x64_isalpha),
    ("iscntrl", thunk_x64_iscntrl),
    ("islower", thunk_x64_islower),
    ("ispunct", thunk_x64_ispunct),
    ("isgraph", thunk_x64_isgraph),
    ("isspace", thunk_x64_isspace),
    ("isupper", thunk_x64_isupper),
    ("isxdigit", thunk_x64_isxdigit),
    ("fopen", thunk_x64_ret0),
    ("freopen", thunk_x64_ret0),
    ("fclose", thunk_x64_ret_eof),
    ("getc", thunk_x64_ret_eof),
    ("fread", thunk_x64_ret0),
    ("feof", thunk_x64_ret1),
    ("ferror", thunk_x64_ret0),
    ("setjmp", thunk_x64_setjmp),
    ("_setjmp", thunk_x64_setjmp),
    ("longjmp", thunk_x64_longjmp),
    ("_longjmp", thunk_x64_longjmp),
    ("malloc", thunk_x64_malloc),
    ("calloc", thunk_x64_calloc),
    ("realloc", thunk_x64_realloc),
    ("free", thunk_x64_free),
    ("clock_gettime", thunk_x64_clock_gettime),
    ("gettimeofday", thunk_x64_gettimeofday),
    ("puts", thunk_x64_puts),
    ("putchar", thunk_x64_putchar),
    ("fputc", thunk_x64_fputc),
    ("fputs", thunk_x64_fputs),
    ("fwrite", thunk_x64_fwrite),
    ("fflush", thunk_x64_fflush),
    ("write", thunk_x64_write),
    ("printf", thunk_x64_printf),
    ("fprintf", thunk_x64_fprintf),
    ("snprintf", thunk_x64_snprintf),
    ("sprintf", thunk_x64_sprintf),
    ("sscanf", thunk_x64_sscanf),
    ("tolower", thunk_x64_tolower),
    ("toupper", thunk_x64_toupper),
    ("atoi", thunk_x64_atoi),
    ("atol", thunk_x64_atol),
    ("abs", thunk_x64_abs),
    ("labs", thunk_x64_labs),
    ("exit", thunk_x64_exit),
    ("_exit", thunk_x64_exit),
    ("abort", thunk_x64_abort),
    ("__stack_chk_fail", thunk_x64_stack_chk_fail),
    ("__libc_start_main", thunk_x64_libc_start_main),
    ("strcat", thunk_x64_strcat),
    ("strncat", thunk_x64_strncat),
    ("strdup", thunk_x64_strdup),
    ("strndup", thunk_x64_strndup),
    ("strtol", thunk_x64_strtol),
    ("strtoul", thunk_x64_strtoul),
    ("strtoll", thunk_x64_strtol),
    ("strtoull", thunk_x64_strtoul),
    ("strtod", thunk_x64_strtod),
    ("pthread_self", thunk_x64_pthread_self),
    ("pthread_mutex_init", thunk_x64_ret0),
    ("pthread_mutex_destroy", thunk_x64_ret0),
    ("pthread_mutex_lock", thunk_x64_ret0),
    ("pthread_mutex_trylock", thunk_x64_ret0),
    ("pthread_mutex_unlock", thunk_x64_ret0),
    ("sched_yield", thunk_x64_ret0),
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

// --- Direct-ABI Fast Thunk Wrappers (bypass CpuState spill/reload) ---

extern "C" fn fast_sin(x: f64) -> f64 { x.sin() }
extern "C" fn fast_cos(x: f64) -> f64 { x.cos() }
extern "C" fn fast_tan(x: f64) -> f64 { x.tan() }
extern "C" fn fast_exp(x: f64) -> f64 { x.exp() }
extern "C" fn fast_log(x: f64) -> f64 { x.ln() }
extern "C" fn fast_log2(x: f64) -> f64 { x.log2() }
extern "C" fn fast_atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
extern "C" fn fast_pow(x: f64, y: f64) -> f64 { x.powf(y) }
extern "C" fn fast_fmod(x: f64, y: f64) -> f64 { x % y }
extern "C" fn fast_sinf(x: f32) -> f32 { x.sin() }
extern "C" fn fast_cosf(x: f32) -> f32 { x.cos() }
extern "C" fn fast_expf(x: f32) -> f32 { x.exp() }
extern "C" fn fast_logf(x: f32) -> f32 { x.ln() }
extern "C" fn fast_powf(x: f32, y: f32) -> f32 { x.powf(y) }

extern "C" fn fast_memcpy(dst: u64, src: u64, len: u64) -> u64 {
    if dst != 0 && src != 0 && len > 0 {
        unsafe { ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
    }
    dst
}
extern "C" fn fast_memset(dst: u64, val: u64, len: u64) -> u64 {
    if dst != 0 && len > 0 {
        unsafe { ptr::write_bytes(dst as *mut u8, (val & 0xFF) as u8, len as usize) };
    }
    dst
}
extern "C" fn fast_bzero(dst: u64, len: u64, _a2: u64) -> u64 {
    if dst != 0 && len > 0 {
        unsafe { ptr::write_bytes(dst as *mut u8, 0, len as usize) };
    }
    0
}
extern "C" fn fast_memcmp(a: u64, b: u64, len: u64) -> u64 {
    if a == 0 || b == 0 || len == 0 {
        return 0;
    }
    let sa = unsafe { std::slice::from_raw_parts(a as *const u8, len as usize) };
    let sb = unsafe { std::slice::from_raw_parts(b as *const u8, len as usize) };
    let res = match sa.cmp(sb) {
        Ordering::Less => -1i64,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    };
    res as u64
}
extern "C" fn fast_memchr(p: u64, needle: u64, len: u64) -> u64 {
    if p == 0 || len == 0 {
        return 0;
    }
    let s = unsafe { std::slice::from_raw_parts(p as *const u8, len as usize) };
    match s.iter().position(|&b| b == (needle & 0xFF) as u8) {
        Some(idx) => unsafe { (p as *const u8).add(idx) as u64 },
        None => 0,
    }
}
extern "C" fn fast_strlen(s: u64, _a1: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    let mut n = 0usize;
    unsafe {
        while *p.add(n) != 0 {
            n += 1;
        }
    }
    n as u64
}
extern "C" fn fast_strnlen(s: u64, max_len: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    let mut n = 0usize;
    let m = max_len as usize;
    unsafe {
        while n < m && *p.add(n) != 0 {
            n += 1;
        }
    }
    n as u64
}
extern "C" fn fast_strcmp(a: u64, b: u64, _a2: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    let pa = a as *const u8;
    let pb = b as *const u8;
    let mut i = 0usize;
    unsafe {
        loop {
            let ca = *pa.add(i);
            let cb = *pb.add(i);
            if ca != cb || ca == 0 {
                return (ca as i32 - cb as i32) as i64 as u64;
            }
            i += 1;
        }
    }
}
extern "C" fn fast_strncmp(a: u64, b: u64, n: u64) -> u64 {
    if a == 0 || b == 0 || n == 0 {
        return 0;
    }
    let pa = a as *const u8;
    let pb = b as *const u8;
    let mut i = 0usize;
    let max_n = n as usize;
    unsafe {
        loop {
            if i == max_n {
                return 0;
            }
            let ca = *pa.add(i);
            let cb = *pb.add(i);
            if ca != cb || ca == 0 {
                return (ca as i32 - cb as i32) as i64 as u64;
            }
            i += 1;
        }
    }
}
extern "C" fn fast_strcpy(dst: u64, src: u64, _a2: u64) -> u64 {
    if dst != 0 && src != 0 {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let mut i = 0usize;
        unsafe {
            loop {
                let c = *s.add(i);
                *d.add(i) = c;
                if c == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    dst
}
extern "C" fn fast_strncpy(dst: u64, src: u64, n: u64) -> u64 {
    if dst != 0 && src != 0 && n > 0 {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let max_n = n as usize;
        let mut i = 0usize;
        unsafe {
            while i < max_n {
                let c = *s.add(i);
                *d.add(i) = c;
                i += 1;
                if c == 0 {
                    break;
                }
            }
            while i < max_n {
                *d.add(i) = 0;
                i += 1;
            }
        }
    }
    dst
}
extern "C" fn fast_strchr(s: u64, needle: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    let nd = (needle & 0xFF) as u8;
    let mut i = 0usize;
    unsafe {
        loop {
            let c = *p.add(i);
            if c == nd {
                return p.add(i) as u64;
            }
            if c == 0 {
                return 0;
            }
            i += 1;
        }
    }
}
extern "C" fn fast_strrchr(s: u64, needle: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    let nd = (needle & 0xFF) as u8;
    let mut found = 0u64;
    let mut i = 0usize;
    unsafe {
        loop {
            let c = *p.add(i);
            if c == nd {
                found = p.add(i) as u64;
            }
            if c == 0 {
                return found;
            }
            i += 1;
        }
    }
}
extern "C" fn fast_strstr(hay: u64, needle: u64, _a2: u64) -> u64 {
    if hay == 0 || needle == 0 {
        return 0;
    }
    let hp = hay as *const u8;
    let np = needle as *const u8;
    unsafe {
        if *np == 0 {
            return hay;
        }
        let mut nlen = 0usize;
        while *np.add(nlen) != 0 {
            nlen += 1;
        }
        let mut hlen = 0usize;
        while *hp.add(hlen) != 0 {
            hlen += 1;
        }
        let hs = std::slice::from_raw_parts(hp, hlen);
        let ns = std::slice::from_raw_parts(np, nlen);
        if nlen <= hlen {
            for i in 0..=(hlen - nlen) {
                if &hs[i..i + nlen] == ns {
                    return hp.add(i) as u64;
                }
            }
        }
    }
    0
}
extern "C" fn fast_malloc(sz: u64, _a1: u64, _a2: u64) -> u64 {
    unsafe { malloc(sz as usize) as u64 }
}
extern "C" fn fast_calloc(n: u64, sz: u64, _a2: u64) -> u64 {
    unsafe { calloc(n as usize, sz as usize) as u64 }
}
extern "C" fn fast_realloc(p: u64, sz: u64, _a2: u64) -> u64 {
    unsafe { realloc(p as *mut c_void, sz as usize) as u64 }
}
extern "C" fn fast_free(p: u64, _a1: u64, _a2: u64) -> u64 {
    if p != 0 {
        unsafe { free(p as *mut c_void) };
    }
    0
}
extern "C" fn fast_atoi(p: u64, _a1: u64, _a2: u64) -> u64 {
    let s = std::str::from_utf8(unsafe { read_cstr_bytes(p as *const u8) })
        .unwrap_or("")
        .trim_start();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let val = digits.parse::<i64>().unwrap_or(0);
    (if neg { -val } else { val } as i32) as i64 as u64
}
extern "C" fn fast_atol(p: u64, _a1: u64, _a2: u64) -> u64 {
    let s = std::str::from_utf8(unsafe { read_cstr_bytes(p as *const u8) })
        .unwrap_or("")
        .trim_start();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let val = digits.parse::<i64>().unwrap_or(0);
    (if neg { -val } else { val }) as u64
}
extern "C" fn fast_abs(v: u64, _a1: u64, _a2: u64) -> u64 {
    (v as i32).wrapping_abs() as i64 as u64
}
extern "C" fn fast_labs(v: u64, _a1: u64, _a2: u64) -> u64 {
    (v as i64).wrapping_abs() as u64
}
extern "C" fn fast_strcat(dst: u64, src: u64, _a2: u64) -> u64 {
    if dst != 0 && src != 0 {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let mut i = 0usize;
        unsafe {
            while *d.add(i) != 0 {
                i += 1;
            }
            let mut j = 0usize;
            loop {
                let c = *s.add(j);
                *d.add(i + j) = c;
                if c == 0 {
                    break;
                }
                j += 1;
            }
        }
    }
    dst
}
extern "C" fn fast_strncat(dst: u64, src: u64, n: u64) -> u64 {
    if dst != 0 && src != 0 {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let max_n = n as usize;
        let mut i = 0usize;
        unsafe {
            while *d.add(i) != 0 {
                i += 1;
            }
            let mut j = 0usize;
            while j < max_n {
                let c = *s.add(j);
                if c == 0 {
                    break;
                }
                *d.add(i + j) = c;
                j += 1;
            }
            *d.add(i + j) = 0;
        }
    }
    dst
}
extern "C" fn fast_strdup(s: u64, _a1: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    unsafe {
        let mut n = 0usize;
        while *p.add(n) != 0 {
            n += 1;
        }
        let dst = malloc(n + 1) as *mut u8;
        if !dst.is_null() {
            ptr::copy_nonoverlapping(p, dst, n + 1);
        }
        dst as u64
    }
}
extern "C" fn fast_strndup(s: u64, max_n: u64, _a2: u64) -> u64 {
    if s == 0 {
        return 0;
    }
    let p = s as *const u8;
    let m = max_n as usize;
    unsafe {
        let mut n = 0usize;
        while n < m && *p.add(n) != 0 {
            n += 1;
        }
        let dst = malloc(n + 1) as *mut u8;
        if !dst.is_null() {
            ptr::copy_nonoverlapping(p, dst, n);
            *dst.add(n) = 0;
        }
        dst as u64
    }
}
extern "C" fn fast_strtol(s: u64, endptr: u64, base: u64) -> u64 {
    unsafe { parse_c_int(s as *const u8, endptr as *mut *const u8, base as i32, true) }
}
extern "C" fn fast_strtoul(s: u64, endptr: u64, base: u64) -> u64 {
    unsafe { parse_c_int(s as *const u8, endptr as *mut *const u8, base as i32, false) }
}
extern "C" fn fast_tolower(c: u64, _a1: u64, _a2: u64) -> u64 {
    let ci = c as i32;
    let out = if (b'A' as i32..=b'Z' as i32).contains(&ci) {
        ci + 32
    } else {
        ci
    };
    out as i64 as u64
}
extern "C" fn fast_toupper(c: u64, _a1: u64, _a2: u64) -> u64 {
    let ci = c as i32;
    let out = if (b'a' as i32..=b'z' as i32).contains(&ci) {
        ci - 32
    } else {
        ci
    };
    out as i64 as u64
}
extern "C" fn fast_pthread_self(_a0: u64, _a1: u64, _a2: u64) -> u64 {
    1
}
extern "C" fn fast_ret0(_a0: u64, _a1: u64, _a2: u64) -> u64 {
    0
}

pub fn lookup_sysv_x86_64_fast_thunk(name: &str) -> Option<FastThunkKind> {
    Some(match normalize_sym(name) {
        "sqrt" => FastThunkKind::InlineSqrtF64,
        "sqrtf" => FastThunkKind::InlineSqrtF32,
        "floor" => FastThunkKind::InlineFloorF64,
        "ceil" => FastThunkKind::InlineCeilF64,
        "sin" => FastThunkKind::DirectFp1F64(fast_sin as *const () as usize),
        "cos" => FastThunkKind::DirectFp1F64(fast_cos as *const () as usize),
        "tan" => FastThunkKind::DirectFp1F64(fast_tan as *const () as usize),
        "exp" => FastThunkKind::DirectFp1F64(fast_exp as *const () as usize),
        "log" => FastThunkKind::DirectFp1F64(fast_log as *const () as usize),
        "log2" => FastThunkKind::DirectFp1F64(fast_log2 as *const () as usize),
        "atan2" => FastThunkKind::DirectFp2F64(fast_atan2 as *const () as usize),
        "pow" => FastThunkKind::DirectFp2F64(fast_pow as *const () as usize),
        "fmod" => FastThunkKind::DirectFp2F64(fast_fmod as *const () as usize),
        "sinf" => FastThunkKind::DirectFp1F32(fast_sinf as *const () as usize),
        "cosf" => FastThunkKind::DirectFp1F32(fast_cosf as *const () as usize),
        "expf" => FastThunkKind::DirectFp1F32(fast_expf as *const () as usize),
        "logf" => FastThunkKind::DirectFp1F32(fast_logf as *const () as usize),
        "powf" => FastThunkKind::DirectFp2F32(fast_powf as *const () as usize),
        "memcpy" | "memmove" => FastThunkKind::DirectSysVInt3(fast_memcpy as *const () as usize),
        "memset" => FastThunkKind::DirectSysVInt3(fast_memset as *const () as usize),
        "bzero" => FastThunkKind::DirectSysVInt3(fast_bzero as *const () as usize),
        "memcmp" | "bcmp" => FastThunkKind::DirectSysVInt3(fast_memcmp as *const () as usize),
        "memchr" => FastThunkKind::DirectSysVInt3(fast_memchr as *const () as usize),
        "strlen" => FastThunkKind::DirectSysVInt3(fast_strlen as *const () as usize),
        "strnlen" => FastThunkKind::DirectSysVInt3(fast_strnlen as *const () as usize),
        "strcmp" => FastThunkKind::DirectSysVInt3(fast_strcmp as *const () as usize),
        "strncmp" => FastThunkKind::DirectSysVInt3(fast_strncmp as *const () as usize),
        "strcpy" => FastThunkKind::DirectSysVInt3(fast_strcpy as *const () as usize),
        "strncpy" => FastThunkKind::DirectSysVInt3(fast_strncpy as *const () as usize),
        "strchr" => FastThunkKind::DirectSysVInt3(fast_strchr as *const () as usize),
        "strrchr" => FastThunkKind::DirectSysVInt3(fast_strrchr as *const () as usize),
        "strstr" => FastThunkKind::DirectSysVInt3(fast_strstr as *const () as usize),
        "malloc" => FastThunkKind::DirectSysVInt3(fast_malloc as *const () as usize),
        "calloc" => FastThunkKind::DirectSysVInt3(fast_calloc as *const () as usize),
        "realloc" => FastThunkKind::DirectSysVInt3(fast_realloc as *const () as usize),
        "free" => FastThunkKind::DirectSysVInt3(fast_free as *const () as usize),
        "atoi" => FastThunkKind::DirectSysVInt3(fast_atoi as *const () as usize),
        "atol" => FastThunkKind::DirectSysVInt3(fast_atol as *const () as usize),
        "abs" => FastThunkKind::DirectSysVInt3(fast_abs as *const () as usize),
        "labs" => FastThunkKind::DirectSysVInt3(fast_labs as *const () as usize),
        "tolower" => FastThunkKind::DirectSysVInt3(fast_tolower as *const () as usize),
        "toupper" => FastThunkKind::DirectSysVInt3(fast_toupper as *const () as usize),
        "strcat" => FastThunkKind::DirectSysVInt3(fast_strcat as *const () as usize),
        "strncat" => FastThunkKind::DirectSysVInt3(fast_strncat as *const () as usize),
        "strdup" => FastThunkKind::DirectSysVInt3(fast_strdup as *const () as usize),
        "strndup" => FastThunkKind::DirectSysVInt3(fast_strndup as *const () as usize),
        "strtol" | "strtoll" => FastThunkKind::DirectSysVInt3(fast_strtol as *const () as usize),
        "strtoul" | "strtoull" => FastThunkKind::DirectSysVInt3(fast_strtoul as *const () as usize),
        "pthread_self" => FastThunkKind::DirectSysVInt3(fast_pthread_self as *const () as usize),
        "pthread_mutex_init"
        | "pthread_mutex_destroy"
        | "pthread_mutex_lock"
        | "pthread_mutex_trylock"
        | "pthread_mutex_unlock"
        | "sched_yield" => FastThunkKind::DirectSysVInt3(fast_ret0 as *const () as usize),
        _ => return None,
    })
}

pub fn bind_sysv_x86_64_thunks(eng: &mut ExecutionEngine, symbols: &[(String, u64)]) -> usize {
    let mut bound = 0usize;
    for (name, va) in symbols {
        if let Some(thunk) = lookup_sysv_x86_64_thunk(name) {
            if let Some(fast) = lookup_sysv_x86_64_fast_thunk(name) {
                eng.register_fast_native_thunk(*va, thunk, fast);
            } else {
                eng.register_native_thunk(*va, thunk);
            }
            bound += 1;
        }
    }
    bound
}

#[cfg(test)]
mod tests {
    use super::*;
    use janus_core::state::REG_RCX;

    #[test]
    fn test_sysv_x64_mem_and_string_thunks() {
        assert_eq!(sysv_x86_64_thunk_count(), 113);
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

    #[test]
    fn test_sysv_x64_alloc_stdio_time_and_runtime_thunks() {
        let mut st = CpuState::default();

        // malloc / calloc / realloc / free
        st.regs[REG_RDI as usize] = 32;
        thunk_x64_malloc(&mut st);
        let p = st.regs[REG_RAX as usize];
        assert_ne!(p, 0);
        st.regs[REG_RDI as usize] = p;
        st.regs[REG_RSI as usize] = 64;
        thunk_x64_realloc(&mut st);
        let p2 = st.regs[REG_RAX as usize];
        assert_ne!(p2, 0);
        st.regs[REG_RDI as usize] = p2;
        thunk_x64_free(&mut st);

        st.regs[REG_RDI as usize] = 4;
        st.regs[REG_RSI as usize] = 8;
        thunk_x64_calloc(&mut st);
        let pc = st.regs[REG_RAX as usize];
        assert_ne!(pc, 0);
        assert_eq!(unsafe { *(pc as *const u64) }, 0);
        st.regs[REG_RDI as usize] = pc;
        thunk_x64_free(&mut st);

        // snprintf & sprintf with int/hex/str/float
        let mut buf = [0u8; 64];
        st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = buf.len() as u64;
        st.regs[REG_RDX as usize] = b"%s:%04d:%x:%.1f%%\0".as_ptr() as u64;
        st.regs[REG_RCX as usize] = b"ok\0".as_ptr() as u64;
        st.regs[REG_R8 as usize] = 7;
        st.regs[REG_R9 as usize] = 0x2a;
        st.xmm[0][0] = 3.5f64.to_bits();
        thunk_x64_snprintf(&mut st);
        let n = st.regs[REG_RAX as usize] as usize;
        assert_eq!(&buf[..n], b"ok:0007:2a:3.5%");

        st.regs[REG_RDI as usize] = buf.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = b"hi %d\0".as_ptr() as u64;
        st.regs[REG_RDX as usize] = (-9i32) as i64 as u64;
        thunk_x64_sprintf(&mut st);
        assert_eq!(&buf[..5], b"hi -9");

        // atoi / atol / abs / labs
        st.regs[REG_RDI as usize] = b"  -123xyz\0".as_ptr() as u64;
        thunk_x64_atoi(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i64, -123);
        st.regs[REG_RDI as usize] = b"9876543210\0".as_ptr() as u64;
        thunk_x64_atol(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i64, 9_876_543_210);
        st.regs[REG_RDI as usize] = (-42i32) as i64 as u64;
        thunk_x64_abs(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 42);
        st.regs[REG_RDI as usize] = (-99i64) as u64;
        thunk_x64_labs(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 99);

        // clock_gettime & gettimeofday
        let mut ts = [0u8; 16];
        st.regs[REG_RDI as usize] = 0;
        st.regs[REG_RSI as usize] = ts.as_mut_ptr() as u64;
        thunk_x64_clock_gettime(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 0);
        assert!(i64::from_le_bytes(ts[0..8].try_into().unwrap()) > 1_700_000_000);

        let mut tv = [0u8; 16];
        st.regs[REG_RDI as usize] = tv.as_mut_ptr() as u64;
        thunk_x64_gettimeofday(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 0);
        assert!(i64::from_le_bytes(tv[0..8].try_into().unwrap()) > 1_700_000_000);

        // __libc_start_main stack trampoline
        let stack = [0u64; 8];
        let rsp_init = unsafe { stack.as_ptr().add(6) } as u64;
        st.regs[REG_RSP as usize] = rsp_init;
        st.regs[REG_RDI as usize] = 0x401000;
        st.regs[REG_RSI as usize] = 3;
        st.regs[REG_RDX as usize] = 0x500000;
        thunk_x64_libc_start_main(&mut st);
        assert_eq!(st.regs[REG_RDI as usize], 3);
        assert_eq!(st.regs[REG_RSI as usize], 0x500000);
        let new_rsp = st.regs[REG_RSP as usize];
        assert_eq!(new_rsp, rsp_init - 8);
        assert_eq!(unsafe { *(new_rsp as *const u64) }, 0x401000);
        assert_eq!(unsafe { *(rsp_init as *const u64) }, SENTINEL_RETURN_VA);

        // exit halts cleanly
        st.regs[REG_RDI as usize] = 42;
        thunk_x64_exit(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 42);
        assert_eq!(st.exit_reason, EXIT_HALT);
        assert_eq!(st.rip, SENTINEL_RETURN_VA);
        assert_eq!(unsafe { *(new_rsp as *const u64) }, SENTINEL_RETURN_VA);
    }

    #[test]
    fn test_phase65_fast_thunk_lookup_and_zero_alloc_snprintf() {
        let fast_syms = [
            "sqrt", "sqrtf", "floor", "ceil",
            "sin", "cos", "tan", "exp", "log", "log2",
            "atan2", "pow", "fmod",
            "sinf", "cosf", "expf", "logf", "powf",
            "memcpy", "memmove", "memset", "bzero", "memcmp", "memchr",
            "strlen", "strnlen", "strcmp", "strncmp", "strcpy", "strncpy",
            "strchr", "strrchr", "strstr",
            "malloc", "calloc", "realloc", "free",
            "atoi", "atol", "abs", "labs",
        ];
        assert_eq!(fast_syms.len(), 41);
        for s in fast_syms {
            assert!(lookup_sysv_x86_64_fast_thunk(s).is_some(), "missing fast thunk for {s}");
        }
        assert!(lookup_sysv_x86_64_fast_thunk("printf").is_none());
        assert!(lookup_sysv_x86_64_fast_thunk("snprintf").is_none());
        assert!(lookup_sysv_x86_64_fast_thunk("exit").is_none());
        assert!(matches!(
            lookup_sysv_x86_64_fast_thunk("sqrt@@GLIBC_2.2.5"),
            Some(FastThunkKind::InlineSqrtF64)
        ));

        // Test C99 snprintf truncation return length (must return full formatted length).
        let mut st = CpuState::default();
        let mut tiny = [0xFFu8; 8];
        st.regs[REG_RDI as usize] = tiny.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = 6;
        st.regs[REG_RDX as usize] = b"val=%04d-neg=%04d\0".as_ptr() as u64;
        st.regs[REG_RCX as usize] = 42;
        st.regs[REG_R8 as usize] = (-7i32) as i64 as u64;
        thunk_x64_snprintf(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 17);
        assert_eq!(&tiny[..6], b"val=0\0");
    }

    #[test]
    fn test_phase66_extended_string_strto_and_pthread_thunks() {
        let mut st = CpuState::default();
        // strcat / strncat
        let mut cbuf = [0u8; 32];
        cbuf[..3].copy_from_slice(b"hi\0");
        st.regs[REG_RDI as usize] = cbuf.as_mut_ptr() as u64;
        st.regs[REG_RSI as usize] = b" jns\0".as_ptr() as u64;
        thunk_x64_strcat(&mut st);
        assert_eq!(&cbuf[..7], b"hi jns\0");
        st.regs[REG_RSI as usize] = b"!xyz\0".as_ptr() as u64;
        st.regs[REG_RDX as usize] = 2;
        thunk_x64_strncat(&mut st);
        assert_eq!(&cbuf[..9], b"hi jns!x\0");

        // strdup / strndup
        st.regs[REG_RDI as usize] = b"hello\0".as_ptr() as u64;
        thunk_x64_strdup(&mut st);
        let p1 = st.regs[REG_RAX as usize];
        assert_ne!(p1, 0);
        assert_eq!(unsafe { std::slice::from_raw_parts(p1 as *const u8, 6) }, b"hello\0");
        fast_free(p1, 0, 0);
        st.regs[REG_RDI as usize] = b"hello\0".as_ptr() as u64;
        st.regs[REG_RSI as usize] = 3;
        thunk_x64_strndup(&mut st);
        let p2 = st.regs[REG_RAX as usize];
        assert_ne!(p2, 0);
        assert_eq!(unsafe { std::slice::from_raw_parts(p2 as *const u8, 4) }, b"hel\0");
        fast_free(p2, 0, 0);

        // strtol / strtoul / strtod with endptr
        let s_hex = b"  -0x2a!\0";
        let mut end: *const u8 = ptr::null();
        st.regs[REG_RDI as usize] = s_hex.as_ptr() as u64;
        st.regs[REG_RSI as usize] = (&mut end as *mut *const u8) as u64;
        st.regs[REG_RDX as usize] = 0;
        thunk_x64_strtol(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i64, -42);
        assert_eq!(unsafe { *end }, b'!');

        let s_dbl = b" 3.25e2z\0";
        st.regs[REG_RDI as usize] = s_dbl.as_ptr() as u64;
        st.regs[REG_RSI as usize] = (&mut end as *mut *const u8) as u64;
        thunk_x64_strtod(&mut st);
        assert!((xmm_f64(&st, 0) - 325.0).abs() < 1e-12);
        assert_eq!(unsafe { *end }, b'z');

        // pthread stubs
        assert_eq!(fast_pthread_self(0, 0, 0), 1);
        assert_eq!(fast_ret0(0, 0, 0), 0);
        assert!(lookup_sysv_x86_64_fast_thunk("pthread_mutex_lock").is_some());
        assert!(lookup_sysv_x86_64_fast_thunk("strtol").is_some());
        assert!(lookup_sysv_x86_64_fast_thunk("strtod").is_none());
    }

    #[test]
    fn test_phase70_bcmp_tolower_toupper_sscanf_and_c99_printf_g() {
        // 1. bcmp (normal + fast thunk alias to memcmp)
        assert!(lookup_sysv_x86_64_thunk("bcmp").is_some());
        assert!(lookup_sysv_x86_64_fast_thunk("bcmp").is_some());
        let mut st = CpuState::default();
        let a = b"lz4_block";
        let b = b"lz4_block";
        let c = b"lz4_blocx";
        st.regs[REG_RDI as usize] = a.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b.as_ptr() as u64;
        st.regs[REG_RDX as usize] = a.len() as u64;
        (lookup_sysv_x86_64_thunk("bcmp").unwrap())(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 0);
        st.regs[REG_RSI as usize] = c.as_ptr() as u64;
        (lookup_sysv_x86_64_thunk("bcmp").unwrap())(&mut st);
        assert_ne!(st.regs[REG_RAX as usize], 0);

        // 2. tolower / toupper (normal + fast, ASCII + EOF)
        assert!(lookup_sysv_x86_64_fast_thunk("tolower").is_some());
        assert!(lookup_sysv_x86_64_fast_thunk("toupper").is_some());
        for (inp, exp_lo, exp_hi) in [
            (b'A' as i32, b'a' as i32, b'A' as i32),
            (b'Z' as i32, b'z' as i32, b'Z' as i32),
            (b'a' as i32, b'a' as i32, b'A' as i32),
            (b'z' as i32, b'z' as i32, b'Z' as i32),
            (b'5' as i32, b'5' as i32, b'5' as i32),
            (-1i32, -1i32, -1i32),
        ] {
            st.regs[REG_RDI as usize] = inp as i64 as u64;
            thunk_x64_tolower(&mut st);
            assert_eq!(st.regs[REG_RAX as usize] as i32, exp_lo);
            assert_eq!(fast_tolower(inp as i64 as u64, 0, 0) as i32, exp_lo);
            st.regs[REG_RDI as usize] = inp as i64 as u64;
            thunk_x64_toupper(&mut st);
            assert_eq!(st.regs[REG_RAX as usize] as i32, exp_hi);
            assert_eq!(fast_toupper(inp as i64 as u64, 0, 0) as i32, exp_hi);
        }

        // 3. sscanf: cJSON.c:583 `sscanf(number_buffer, "%lg", &test)` + ints/hex/str/char/literals
        let mut parsed_d: f64 = 0.0;
        for (s, exp) in [
            (b"0\0".as_slice(), 0.0f64),
            (b"123.456\0".as_slice(), 123.456),
            (b"1e-05\0".as_slice(), 1e-5),
            (b"1e+20\0".as_slice(), 1e20),
            (b"-3.141592653589793\0".as_slice(), -3.141592653589793),
        ] {
            parsed_d = -999.0;
            st.regs[REG_RDI as usize] = s.as_ptr() as u64;
            st.regs[REG_RSI as usize] = b"%lg\0".as_ptr() as u64;
            st.regs[REG_RDX as usize] = (&mut parsed_d as *mut f64) as u64;
            thunk_x64_sscanf(&mut st);
            assert_eq!(st.regs[REG_RAX as usize] as i32, 1);
            assert_eq!(parsed_d.to_bits(), exp.to_bits());
        }

        // Multi-item sscanf: %d, %x, %s, %c, %lf, literal match
        let mut v_i32: i32 = 0;
        let mut v_u32: u32 = 0;
        let mut v_str = [0u8; 16];
        let mut v_ch: u8 = 0;
        st.regs[REG_RDI as usize] = b"k=-42 0x1aB hello!Z\0".as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"k=%d %x %5s!%c\0".as_ptr() as u64;
        st.regs[REG_RDX as usize] = (&mut v_i32 as *mut i32) as u64;
        st.regs[REG_RCX as usize] = (&mut v_u32 as *mut u32) as u64;
        st.regs[REG_R8 as usize] = v_str.as_mut_ptr() as u64;
        st.regs[REG_R9 as usize] = (&mut v_ch as *mut u8) as u64;
        thunk_x64_sscanf(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i32, 4);
        assert_eq!(v_i32, -42);
        assert_eq!(v_u32, 0x1ab);
        assert_eq!(&v_str[..6], b"hello\0");
        assert_eq!(v_ch, b'Z');

        // sscanf EOF on empty string
        st.regs[REG_RDI as usize] = b"   \0".as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"%lg\0".as_ptr() as u64;
        st.regs[REG_RDX as usize] = (&mut parsed_d as *mut f64) as u64;
        thunk_x64_sscanf(&mut st);
        assert_eq!(st.regs[REG_RAX as usize] as i32, -1);

        // 4. C99 %1.15g / %1.17g / %g / %G / %#g / %e / %E formatting + cJSON 26-byte buffer bound
        let test_vals: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            123.456,
            0.0001,
            1e-5,
            1e-100,
            1e14,
            1e15,
            1e20,
            -3.141592653589793,
            9.9999999,
            1.7976931348623157e308,
        ];
        let test_fmts: &[&[u8]] = &[
            b"%1.15g\0",
            b"%1.17g\0",
            b"%g\0",
            b"%G\0",
            b"%#g\0",
            b"%.0g\0",
            b"%.4e\0",
            b"%.4E\0",
        ];

        #[cfg(unix)]
        extern "C" {
            fn snprintf(
                s: *mut std::ffi::c_char,
                n: usize,
                format: *const std::ffi::c_char,
                ...
            ) -> std::ffi::c_int;
        }

        for &fmt in test_fmts {
            for &val in test_vals {
                let mut out_buf = [0u8; 64];
                st.regs[REG_RDI as usize] = out_buf.as_mut_ptr() as u64;
                st.regs[REG_RSI as usize] = fmt.as_ptr() as u64;
                st.xmm[0][0] = val.to_bits();
                thunk_x64_sprintf(&mut st);
                let len = st.regs[REG_RAX as usize] as usize;
                let got = std::str::from_utf8(&out_buf[..len]).expect("utf8");
                if fmt == b"%1.15g\0" || fmt == b"%1.17g\0" {
                    assert!(
                        len <= 25,
                        "cJSON number_buffer[26] overflow for fmt={} val={val}: '{got}' (len={len})",
                        std::str::from_utf8(&fmt[..fmt.len() - 1]).unwrap()
                    );
                }

                // Also verify format_sysv_varargs matches format_sysv_into_buf identically.
                let varargs_out = format_sysv_varargs(&st, fmt.as_ptr(), 2);
                assert_eq!(varargs_out, &out_buf[..len]);

                #[cfg(unix)]
                {
                    let mut c_buf = [0u8; 64];
                    let c_len = unsafe {
                        snprintf(
                            c_buf.as_mut_ptr() as *mut std::ffi::c_char,
                            c_buf.len(),
                            fmt.as_ptr() as *const std::ffi::c_char,
                            val,
                        )
                    } as usize;
                    let expected = std::str::from_utf8(&c_buf[..c_len]).expect("c utf8");
                    assert_eq!(
                        got,
                        expected,
                        "C99 snprintf mismatch for fmt={} val={val:?}",
                        std::str::from_utf8(&fmt[..fmt.len() - 1]).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn test_phase72_ldexp_and_ldexpf() {
        let mut st = CpuState::default();
        assert!(lookup_sysv_x86_64_thunk("ldexp").is_some());
        assert!(lookup_sysv_x86_64_thunk("ldexpf").is_some());
        assert!(lookup_sysv_x86_64_thunk("ldexp@GLIBC_2.2.5").is_some());

        // Normal, negative, zero, subnormal, overflow, underflow, NaN, inf
        let cases_f64: &[(f64, i32, f64)] = &[
            (1.5, 3, 12.0),
            (-2.25, -2, -0.5625),
            (0.0, 100, 0.0),
            (-0.0, -50, -0.0),
            (1.0, -1023, f64::from_bits(1u64 << 51)), // subnormal 2^-1023
            (1.0, -1074, f64::from_bits(1)),           // min positive subnormal 2^-1074
            (1.0, -1075, 0.0),                         // underflow to +0.0
            (1.0, 1024, f64::INFINITY),                // overflow to +inf
            (-1.0, 5000, f64::NEG_INFINITY),           // huge overflow to -inf
            (1.0, -5000, 0.0),                         // huge underflow to +0.0
            (f64::INFINITY, -10, f64::INFINITY),
            (f64::NEG_INFINITY, 10, f64::NEG_INFINITY),
        ];
        for &(x, exp, expected) in cases_f64 {
            st.xmm[0][0] = x.to_bits();
            st.regs[REG_RDI as usize] = exp as i64 as u64;
            thunk_x64_ldexp(&mut st);
            assert_eq!(
                xmm_f64(&st, 0).to_bits(),
                expected.to_bits(),
                "ldexp({x}, {exp}) mismatch"
            );
        }
        st.xmm[0][0] = f64::NAN.to_bits();
        st.regs[REG_RDI as usize] = 4;
        thunk_x64_ldexp(&mut st);
        assert!(xmm_f64(&st, 0).is_nan());

        // ldexpf
        st.xmm[0][0] = 3.0f32.to_bits() as u64;
        st.regs[REG_RDI as usize] = 4;
        thunk_x64_ldexpf(&mut st);
        assert_eq!(xmm_f32(&st, 0).to_bits(), 48.0f32.to_bits());

        st.xmm[0][0] = 1.0f32.to_bits() as u64;
        st.regs[REG_RDI as usize] = (-149i32) as i64 as u64;
        thunk_x64_ldexpf(&mut st);
        assert_eq!(xmm_f32(&st, 0).to_bits(), f32::from_bits(1).to_bits());

        st.xmm[0][0] = 1.0f32.to_bits() as u64;
        st.regs[REG_RDI as usize] = 128;
        thunk_x64_ldexpf(&mut st);
        assert_eq!(xmm_f32(&st, 0), f32::INFINITY);
    }

    #[test]
    fn test_phase73_lua_sysv_thunks_and_setjmp_longjmp() {
        let mut st = CpuState::default();

        // __errno_location & localeconv & strerror
        thunk_x64_errno_location(&mut st);
        let ep = st.regs[REG_RAX as usize] as *mut i32;
        assert!(!ep.is_null());
        unsafe { *ep = 22 };
        thunk_x64_errno_location(&mut st);
        assert_eq!(unsafe { *(st.regs[REG_RAX as usize] as *const i32) }, 22);

        thunk_x64_localeconv(&mut st);
        let lc = st.regs[REG_RAX as usize] as *const LinuxLconv;
        assert!(!lc.is_null());
        assert_eq!(unsafe { read_cstr_bytes((*lc).decimal_point) }, b".");
        assert_eq!(unsafe { read_cstr_bytes((*lc).thousands_sep) }, b"");

        st.regs[REG_RDI as usize] = 22;
        thunk_x64_strerror(&mut st);
        assert_eq!(
            unsafe { read_cstr_bytes(st.regs[REG_RAX as usize] as *const u8) },
            b"Invalid argument"
        );

        // time & clock
        let mut tloc: i64 = 0;
        st.regs[REG_RDI as usize] = (&mut tloc as *mut i64) as u64;
        thunk_x64_time(&mut st);
        assert!(tloc > 1_700_000_000);
        assert_eq!(st.regs[REG_RAX as usize] as i64, tloc);

        thunk_x64_clock(&mut st);
        let c1 = st.regs[REG_RAX as usize];
        thunk_x64_clock(&mut st);
        assert!(st.regs[REG_RAX as usize] >= c1);

        // strpbrk / strspn / strcoll
        let hay = b"abc123def\0";
        st.regs[REG_RDI as usize] = hay.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"92\0".as_ptr() as u64;
        thunk_x64_strpbrk(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], unsafe { hay.as_ptr().add(4) } as u64);

        st.regs[REG_RDI as usize] = hay.as_ptr() as u64;
        st.regs[REG_RSI as usize] = b"cba\0".as_ptr() as u64;
        thunk_x64_strspn(&mut st);
        assert_eq!(st.regs[REG_RAX as usize], 3);

        assert_eq!(
            lookup_sysv_x86_64_thunk("strcoll").unwrap() as usize,
            thunk_x64_strcmp as *const () as usize
        );

        // ctype predicates
        let check_ct = |f: NativeThunkFn, ch: u8, exp: bool| {
            let mut s = CpuState::default();
            s.regs[REG_RDI as usize] = ch as u64;
            f(&mut s);
            assert_eq!(s.regs[REG_RAX as usize], exp as u64);
        };
        check_ct(thunk_x64_isalnum, b'Z', true);
        check_ct(thunk_x64_isalnum, b'_', false);
        check_ct(thunk_x64_isalpha, b'a', true);
        check_ct(thunk_x64_isalpha, b'5', false);
        check_ct(thunk_x64_iscntrl, b'\n', true);
        check_ct(thunk_x64_iscntrl, b' ', false);
        check_ct(thunk_x64_islower, b'm', true);
        check_ct(thunk_x64_islower, b'M', false);
        check_ct(thunk_x64_ispunct, b'!', true);
        check_ct(thunk_x64_ispunct, b'A', false);
        check_ct(thunk_x64_isgraph, b'~', true);
        check_ct(thunk_x64_isgraph, b' ', false);
        check_ct(thunk_x64_isspace, b'\t', true);
        check_ct(thunk_x64_isspace, b'x', false);
        check_ct(thunk_x64_isupper, b'Q', true);
        check_ct(thunk_x64_isupper, b'q', false);
        check_ct(thunk_x64_isxdigit, b'f', true);
        check_ct(thunk_x64_isxdigit, b'g', false);

        // frexp / acos / asin / log10
        let mut exp: i32 = 0;
        st.xmm[0][0] = 6.0f64.to_bits();
        st.regs[REG_RDI as usize] = (&mut exp as *mut i32) as u64;
        thunk_x64_frexp(&mut st);
        assert_eq!(xmm_f64(&st, 0).to_bits(), 0.75f64.to_bits());
        assert_eq!(exp, 3);

        st.xmm[0][0] = 0.0f64.to_bits();
        thunk_x64_frexp(&mut st);
        assert_eq!(xmm_f64(&st, 0), 0.0);
        assert_eq!(exp, 0);

        st.xmm[0][0] = 1.0f64.to_bits();
        thunk_x64_acos(&mut st);
        assert!((xmm_f64(&st, 0) - 0.0).abs() < 1e-12);
        st.xmm[0][0] = 1.0f64.to_bits();
        thunk_x64_asin(&mut st);
        assert!((xmm_f64(&st, 0) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        st.xmm[0][0] = 1000.0f64.to_bits();
        thunk_x64_log10(&mut st);
        assert!((xmm_f64(&st, 0) - 3.0).abs() < 1e-12);

        // setjmp / longjmp save & restore (including val == 0 -> 1)
        let mut stack = [0u64; 16];
        let ret_va = 0x0040_1234u64;
        stack[10] = ret_va;
        let sp_at_setjmp = unsafe { stack.as_ptr().add(10) } as u64;
        let mut env = [0u64; 8];
        let mut sj = CpuState::default();
        sj.regs[janus_core::state::REG_RBX as usize] = 0x1111;
        sj.regs[janus_core::state::REG_RBP as usize] = 0x2222;
        sj.regs[janus_core::state::REG_R12 as usize] = 0x3333;
        sj.regs[janus_core::state::REG_R13 as usize] = 0x4444;
        sj.regs[janus_core::state::REG_R14 as usize] = 0x5555;
        sj.regs[janus_core::state::REG_R15 as usize] = 0x6666;
        sj.regs[REG_RSP as usize] = sp_at_setjmp;
        sj.regs[REG_RDI as usize] = env.as_mut_ptr() as u64;
        thunk_x64_setjmp(&mut sj);
        assert_eq!(sj.regs[REG_RAX as usize], 0);

        // Clobber regs and SP, then longjmp(env, 0) -> must return 1 & restore everything.
        sj.regs[janus_core::state::REG_RBX as usize] = 0xDEAD;
        sj.regs[janus_core::state::REG_R15 as usize] = 0xBEEF;
        sj.regs[REG_RSP as usize] = unsafe { stack.as_ptr().add(2) } as u64;
        sj.regs[REG_RDI as usize] = env.as_ptr() as u64;
        sj.regs[REG_RSI as usize] = 0;
        thunk_x64_longjmp(&mut sj);
        assert_eq!(sj.regs[REG_RAX as usize], 1);
        assert_eq!(sj.regs[janus_core::state::REG_RBX as usize], 0x1111);
        assert_eq!(sj.regs[janus_core::state::REG_RBP as usize], 0x2222);
        assert_eq!(sj.regs[janus_core::state::REG_R12 as usize], 0x3333);
        assert_eq!(sj.regs[janus_core::state::REG_R13 as usize], 0x4444);
        assert_eq!(sj.regs[janus_core::state::REG_R14 as usize], 0x5555);
        assert_eq!(sj.regs[janus_core::state::REG_R15 as usize], 0x6666);
        assert_eq!(sj.regs[REG_RSP as usize], sp_at_setjmp);
        assert_eq!(unsafe { *(sp_at_setjmp as *const u64) }, ret_va);
        assert_eq!(sj.rip, ret_va);

        // Lookup checks for all stdio stubs and aliases
        for sym in [
            "fopen", "freopen", "fclose", "getc", "fread", "feof", "ferror",
            "_setjmp", "_longjmp", "setjmp", "longjmp",
        ] {
            assert!(lookup_sysv_x86_64_thunk(sym).is_some(), "missing {sym}");
        }
    }
}
