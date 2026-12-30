//! Portable SysV x86_64 native host thunk suite (`libc` memory/string/stdio/alloc/time/runtime + `libm`).
//!
//! Operates directly on `a2x_core::state::CpuState` using the System V AMD64 ABI:
//! - Integer/pointer args: `RDI`, `RSI`, `RDX`, `RCX`, `R8`, `R9`, then `[RSP+8..]`; return in `RAX`.
//! - Scalar floating-point args: low lane of `XMM0..XMM7`; return in low lane of `XMM0`.
//!
//! Portable across macOS, Linux/musl, and Windows x64 hosts without linking target `libc`/`libm`.

use a2x_core::runtime::{ExecutionEngine, NativeThunkFn};
use a2x_core::state::{
    CpuState, EXIT_HALT, REG_R8, REG_R9, REG_RAX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP,
    SENTINEL_RETURN_VA,
};
use std::cmp::Ordering;
use std::ffi::c_void;
use std::io::Write;
use std::ptr;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
        if fmt[i] == b'0' {
            zero_pad = true;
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
        let pad_ch = if zero_pad { '0' } else { ' ' };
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
            b'f' | b'F' | b'e' | b'g' => {
                let v = if fp_idx < 8 {
                    let x = xmm_f64(st, fp_idx);
                    fp_idx += 1;
                    x
                } else {
                    0.0
                };
                let prec = precision.unwrap_or(6);
                format!("{v:.prec$}")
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
    let out = format_sysv_varargs(st, fmt, 3);
    if !dst.is_null() && size > 0 {
        let copy_n = out.len().min(size - 1);
        unsafe {
            ptr::copy_nonoverlapping(out.as_ptr(), dst, copy_n);
            *dst.add(copy_n) = 0;
        }
    }
    set_ret(st, out.len() as u64);
}

pub fn thunk_x64_sprintf(st: &mut CpuState) {
    let dst = arg_ptr(st, REG_RDI);
    let fmt = arg_ptr(st, REG_RSI) as *const u8;
    let out = format_sysv_varargs(st, fmt, 2);
    if !dst.is_null() {
        unsafe {
            ptr::copy_nonoverlapping(out.as_ptr(), dst, out.len());
            *dst.add(out.len()) = 0;
        }
    }
    set_ret(st, out.len() as u64);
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
    ("atoi", thunk_x64_atoi),
    ("atol", thunk_x64_atol),
    ("abs", thunk_x64_abs),
    ("labs", thunk_x64_labs),
    ("exit", thunk_x64_exit),
    ("_exit", thunk_x64_exit),
    ("abort", thunk_x64_abort),
    ("__stack_chk_fail", thunk_x64_stack_chk_fail),
    ("__libc_start_main", thunk_x64_libc_start_main),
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
        assert_eq!(sysv_x86_64_thunk_count(), 59);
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
}
