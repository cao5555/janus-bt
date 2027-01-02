//! Portable Darwin `libSystem.B.dylib` ARM64 (AAPCS64) native host thunk suite.
//!
//! Works identically across macOS, Linux/musl, and Windows x64 (`reimsgo`) hosts using
//! pure Rust pointer/time/stdio ops and standard C89 allocator entry points.

use janus_core::runtime::{NativeThunkFn, X86_64Runtime};
use janus_core::state::{CpuState, EXIT_HALT, SENTINEL_RETURN_VA};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering as AtomicOrdering};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const DARWIN_FAKE_STDOUT: u64 = 0x7FFF_A200_0000_0001;
pub const DARWIN_FAKE_STDERR: u64 = 0x7FFF_A200_0000_0002;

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

// --- Memory & String Thunks (AAPCS64: X0..X7 args, X0 return) ---

pub fn thunk_arm64_bzero(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let len = st.arm64_reg(1) as usize;
    if !dst.is_null() && len > 0 {
        unsafe { ptr::write_bytes(dst, 0, len) };
    }
}

pub fn thunk_arm64_memset(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let val = (st.arm64_reg(1) & 0xFF) as u8;
    let len = st.arm64_reg(2) as usize;
    if !dst.is_null() && len > 0 {
        unsafe { ptr::write_bytes(dst, val, len) };
    }
    st.set_arm64_reg(0, dst as u64);
}

pub fn thunk_arm64_memcpy(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    let len = st.arm64_reg(2) as usize;
    if !dst.is_null() && !src.is_null() && len > 0 {
        // Use ptr::copy so overlapping memmove is also sound.
        unsafe { ptr::copy(src, dst, len) };
    }
    st.set_arm64_reg(0, dst as u64);
}

pub fn thunk_arm64_memcmp(st: &mut CpuState) {
    let a = st.arm64_reg(0) as *const u8;
    let b = st.arm64_reg(1) as *const u8;
    let len = st.arm64_reg(2) as usize;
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
    st.set_arm64_reg(0, res as u64);
}

pub fn thunk_arm64_memchr(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *const u8;
    let needle = (st.arm64_reg(1) & 0xFF) as u8;
    let len = st.arm64_reg(2) as usize;
    let mut found = 0u64;
    if !p.is_null() && len > 0 {
        let s = unsafe { std::slice::from_raw_parts(p, len) };
        if let Some(idx) = s.iter().position(|&b| b == needle) {
            found = unsafe { p.add(idx) } as u64;
        }
    }
    st.set_arm64_reg(0, found);
}

pub fn thunk_arm64_strlen(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let mut n = 0usize;
    if !s.is_null() {
        unsafe {
            while *s.add(n) != 0 {
                n += 1;
            }
        }
    }
    st.set_arm64_reg(0, n as u64);
}

pub fn thunk_arm64_strnlen(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let maxlen = st.arm64_reg(1) as usize;
    let mut n = 0usize;
    if !s.is_null() {
        unsafe {
            while n < maxlen && *s.add(n) != 0 {
                n += 1;
            }
        }
    }
    st.set_arm64_reg(0, n as u64);
}

pub fn thunk_arm64_strcmp(st: &mut CpuState) {
    let a = st.arm64_reg(0) as *const u8;
    let b = st.arm64_reg(1) as *const u8;
    let mut i = 0usize;
    let mut diff = 0i64;
    if !a.is_null() && !b.is_null() {
        unsafe {
            loop {
                let ca = *a.add(i);
                let cb = *b.add(i);
                if ca != cb || ca == 0 {
                    diff = (ca as i64) - (cb as i64);
                    break;
                }
                i += 1;
            }
        }
    }
    st.set_arm64_reg(0, diff as u64);
}

pub fn thunk_arm64_strncmp(st: &mut CpuState) {
    let a = st.arm64_reg(0) as *const u8;
    let b = st.arm64_reg(1) as *const u8;
    let n = st.arm64_reg(2) as usize;
    let mut diff = 0i64;
    if !a.is_null() && !b.is_null() {
        unsafe {
            for i in 0..n {
                let ca = *a.add(i);
                let cb = *b.add(i);
                if ca != cb || ca == 0 {
                    diff = (ca as i64) - (cb as i64);
                    break;
                }
            }
        }
    }
    st.set_arm64_reg(0, diff as u64);
}

pub fn thunk_arm64_strcpy(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    if !dst.is_null() && !src.is_null() {
        unsafe {
            let mut i = 0usize;
            loop {
                let b = *src.add(i);
                *dst.add(i) = b;
                if b == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    st.set_arm64_reg(0, dst as u64);
}

pub fn thunk_arm64_strncpy(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    let n = st.arm64_reg(2) as usize;
    if !dst.is_null() && !src.is_null() && n > 0 {
        unsafe {
            let mut i = 0usize;
            while i < n {
                let b = *src.add(i);
                *dst.add(i) = b;
                i += 1;
                if b == 0 {
                    break;
                }
            }
            if i < n {
                ptr::write_bytes(dst.add(i), 0, n - i);
            }
        }
    }
    st.set_arm64_reg(0, dst as u64);
}

// --- Allocator Thunks ---

pub fn thunk_arm64_malloc(st: &mut CpuState) {
    let sz = st.arm64_reg(0) as usize;
    let p = unsafe { malloc(sz) };
    st.set_arm64_reg(0, p as u64);
}

pub fn thunk_arm64_calloc(st: &mut CpuState) {
    let n = st.arm64_reg(0) as usize;
    let sz = st.arm64_reg(1) as usize;
    let p = unsafe { calloc(n, sz) };
    st.set_arm64_reg(0, p as u64);
}

pub fn thunk_arm64_realloc(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *mut c_void;
    let sz = st.arm64_reg(1) as usize;
    let out = unsafe { realloc(p, sz) };
    st.set_arm64_reg(0, out as u64);
}

pub fn thunk_arm64_free(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *mut c_void;
    if !p.is_null() {
        unsafe { free(p) };
    }
}

// --- Portable Time Thunks ---

pub fn thunk_arm64_clock_gettime(st: &mut CpuState) {
    let clk_id = st.arm64_reg(0) as u32;
    let ts_ptr = st.arm64_reg(1) as *mut u8;
    if ts_ptr.is_null() {
        st.set_arm64_reg(0, u64::MAX);
        return;
    }
    let (sec, nsec): (i64, i64) = if clk_id == 0 {
        // CLOCK_REALTIME
        let d = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        (d.as_secs() as i64, d.subsec_nanos() as i64)
    } else {
        let ns = monotonic_nanos();
        ((ns / 1_000_000_000) as i64, (ns % 1_000_000_000) as i64)
    };
    unsafe {
        (ts_ptr as *mut i64).write_unaligned(sec);
        (ts_ptr.add(8) as *mut i64).write_unaligned(nsec);
    }
    st.set_arm64_reg(0, 0);
}

pub fn thunk_arm64_mach_absolute_time(st: &mut CpuState) {
    st.set_arm64_reg(0, monotonic_nanos());
}

pub fn thunk_arm64_gettimeofday(st: &mut CpuState) {
    let tv_ptr = st.arm64_reg(0) as *mut u8;
    if !tv_ptr.is_null() {
        let d = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let sec = d.as_secs() as i64;
        let usec = d.subsec_micros() as i32;
        unsafe {
            (tv_ptr as *mut i64).write_unaligned(sec);
            (tv_ptr.add(8) as *mut i32).write_unaligned(usec);
        }
    }
    st.set_arm64_reg(0, 0);
}

// --- Basic stdio & Runtime Guard Thunks ---

pub fn thunk_arm64_fwrite(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *const u8;
    let size = st.arm64_reg(1) as usize;
    let nmemb = st.arm64_reg(2) as usize;
    let stream = st.arm64_reg(3);
    let total = size.saturating_mul(nmemb);
    if !p.is_null() && total > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(p, total) };
        if stream == DARWIN_FAKE_STDERR {
            let _ = std::io::stderr().write_all(bytes);
        } else {
            let _ = std::io::stdout().write_all(bytes);
        }
    }
    st.set_arm64_reg(0, nmemb as u64);
}

pub fn thunk_arm64_puts(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    if !s.is_null() {
        let mut n = 0usize;
        unsafe {
            while *s.add(n) != 0 {
                n += 1;
            }
            let bytes = std::slice::from_raw_parts(s, n);
            let mut out = std::io::stdout();
            let _ = out.write_all(bytes);
            let _ = out.write_all(b"\n");
        }
    }
    st.set_arm64_reg(0, 0);
}

pub fn thunk_arm64_putchar(st: &mut CpuState) {
    let ch = (st.arm64_reg(0) & 0xFF) as u8;
    let _ = std::io::stdout().write_all(&[ch]);
    st.set_arm64_reg(0, ch as u64);
}

pub fn thunk_arm64_strchr(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let needle = (st.arm64_reg(1) & 0xFF) as u8;
    let mut found = 0u64;
    if !s.is_null() {
        let mut i = 0usize;
        unsafe {
            loop {
                let b = *s.add(i);
                if b == needle {
                    found = s.add(i) as u64;
                    break;
                }
                if b == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    st.set_arm64_reg(0, found);
}

pub fn thunk_arm64_strrchr(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let needle = (st.arm64_reg(1) & 0xFF) as u8;
    let mut found = 0u64;
    if !s.is_null() {
        let mut i = 0usize;
        unsafe {
            loop {
                let b = *s.add(i);
                if b == needle {
                    found = s.add(i) as u64;
                }
                if b == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    st.set_arm64_reg(0, found);
}

pub fn thunk_arm64_strstr(st: &mut CpuState) {
    let hay = st.arm64_reg(0) as *const u8;
    let needle = st.arm64_reg(1) as *const u8;
    let mut found = 0u64;
    if !hay.is_null() && !needle.is_null() {
        unsafe {
            let mut nlen = 0usize;
            while *needle.add(nlen) != 0 {
                nlen += 1;
            }
            if nlen == 0 {
                found = hay as u64;
            } else {
                let mut hlen = 0usize;
                while *hay.add(hlen) != 0 {
                    hlen += 1;
                }
                if nlen <= hlen {
                    let hs = std::slice::from_raw_parts(hay, hlen);
                    let ns = std::slice::from_raw_parts(needle, nlen);
                    if let Some(pos) = hs.windows(nlen).position(|w| w == ns) {
                        found = hay.add(pos) as u64;
                    }
                }
            }
        }
    }
    st.set_arm64_reg(0, found);
}

pub fn thunk_arm64_strcat(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    if !dst.is_null() && !src.is_null() {
        unsafe {
            let mut dlen = 0usize;
            while *dst.add(dlen) != 0 {
                dlen += 1;
            }
            let mut i = 0usize;
            loop {
                let b = *src.add(i);
                *dst.add(dlen + i) = b;
                if b == 0 {
                    break;
                }
                i += 1;
            }
        }
    }
    st.set_arm64_reg(0, dst as u64);
}

pub fn thunk_arm64_strncat(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    let n = st.arm64_reg(2) as usize;
    if !dst.is_null() && !src.is_null() && n > 0 {
        unsafe {
            let mut dlen = 0usize;
            while *dst.add(dlen) != 0 {
                dlen += 1;
            }
            let mut i = 0usize;
            while i < n {
                let b = *src.add(i);
                if b == 0 {
                    break;
                }
                *dst.add(dlen + i) = b;
                i += 1;
            }
            *dst.add(dlen + i) = 0;
        }
    }
    st.set_arm64_reg(0, dst as u64);
}

pub fn thunk_arm64_strdup(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    if s.is_null() {
        st.set_arm64_reg(0, 0);
        return;
    }
    unsafe {
        let mut n = 0usize;
        while *s.add(n) != 0 {
            n += 1;
        }
        let dst = malloc(n + 1) as *mut u8;
        if !dst.is_null() {
            ptr::copy_nonoverlapping(s, dst, n + 1);
        }
        st.set_arm64_reg(0, dst as u64);
    }
}

pub fn thunk_arm64_strndup(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let maxlen = st.arm64_reg(1) as usize;
    if s.is_null() {
        st.set_arm64_reg(0, 0);
        return;
    }
    unsafe {
        let mut n = 0usize;
        while n < maxlen && *s.add(n) != 0 {
            n += 1;
        }
        let dst = malloc(n + 1) as *mut u8;
        if !dst.is_null() {
            if n > 0 {
                ptr::copy_nonoverlapping(s, dst, n);
            }
            *dst.add(n) = 0;
        }
        st.set_arm64_reg(0, dst as u64);
    }
}

pub fn thunk_arm64_write(st: &mut CpuState) {
    let fd = st.arm64_reg(0) as i32;
    let p = st.arm64_reg(1) as *const u8;
    let len = st.arm64_reg(2) as usize;
    if p.is_null() || len == 0 {
        st.set_arm64_reg(0, 0);
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    let res = match fd {
        1 => std::io::stdout().write(bytes).map(|n| n as i64).unwrap_or(-1),
        2 => std::io::stderr().write(bytes).map(|n| n as i64).unwrap_or(-1),
        _ => -1,
    };
    st.set_arm64_reg(0, res as u64);
}

pub fn thunk_arm64_fputc(st: &mut CpuState) {
    let ch = (st.arm64_reg(0) & 0xFF) as u8;
    let stream = st.arm64_reg(1);
    if stream == DARWIN_FAKE_STDERR {
        let _ = std::io::stderr().write_all(&[ch]);
    } else {
        let _ = std::io::stdout().write_all(&[ch]);
    }
    st.set_arm64_reg(0, ch as u64);
}

pub fn thunk_arm64_fputs(st: &mut CpuState) {
    let s = st.arm64_reg(0) as *const u8;
    let stream = st.arm64_reg(1);
    if !s.is_null() {
        let mut n = 0usize;
        unsafe {
            while *s.add(n) != 0 {
                n += 1;
            }
            let bytes = std::slice::from_raw_parts(s, n);
            if stream == DARWIN_FAKE_STDERR {
                let _ = std::io::stderr().write_all(bytes);
            } else {
                let _ = std::io::stdout().write_all(bytes);
            }
        }
    }
    st.set_arm64_reg(0, 0);
}

pub fn thunk_arm64_fflush(st: &mut CpuState) {
    let stream = st.arm64_reg(0);
    if stream == DARWIN_FAKE_STDERR {
        let _ = std::io::stderr().flush();
    } else if stream == DARWIN_FAKE_STDOUT {
        let _ = std::io::stdout().flush();
    } else {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    st.set_arm64_reg(0, 0);
}

pub fn thunk_arm64_exit(st: &mut CpuState) {
    // Keep guest exit code in X0 and terminate cleanly.
    st.exit_reason = EXIT_HALT;
    st.rip = SENTINEL_RETURN_VA;
}

pub fn thunk_arm64_abort(st: &mut CpuState) {
    st.exit_reason = EXIT_HALT;
    st.rip = SENTINEL_RETURN_VA;
}

// --- BSD String, Mem, Ctype, Sscanf & Darwin Sync/Once Thunks (`reimsgo` readiness) ---

pub fn thunk_arm64_strlcpy(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    let dstsize = st.arm64_reg(2) as usize;
    if src.is_null() {
        st.set_arm64_reg(0, 0);
        return;
    }
    let mut slen = 0usize;
    unsafe {
        while *src.add(slen) != 0 {
            slen += 1;
        }
        if !dst.is_null() && dstsize > 0 {
            let copy_len = slen.min(dstsize - 1);
            if copy_len > 0 {
                ptr::copy_nonoverlapping(src, dst, copy_len);
            }
            *dst.add(copy_len) = 0;
        }
    }
    st.set_arm64_reg(0, slen as u64);
}

pub fn thunk_arm64_strlcat(st: &mut CpuState) {
    let dst = st.arm64_reg(0) as *mut u8;
    let src = st.arm64_reg(1) as *const u8;
    let dstsize = st.arm64_reg(2) as usize;
    if src.is_null() {
        st.set_arm64_reg(0, 0);
        return;
    }
    unsafe {
        let mut slen = 0usize;
        while *src.add(slen) != 0 {
            slen += 1;
        }
        if dst.is_null() || dstsize == 0 {
            st.set_arm64_reg(0, slen as u64);
            return;
        }
        let mut dlen = 0usize;
        while dlen < dstsize && *dst.add(dlen) != 0 {
            dlen += 1;
        }
        if dlen == dstsize {
            st.set_arm64_reg(0, (dstsize + slen) as u64);
            return;
        }
        let copy_len = slen.min(dstsize - dlen - 1);
        if copy_len > 0 {
            ptr::copy_nonoverlapping(src, dst.add(dlen), copy_len);
        }
        *dst.add(dlen + copy_len) = 0;
        st.set_arm64_reg(0, (dlen + slen) as u64);
    }
}

pub fn thunk_arm64_memmem(st: &mut CpuState) {
    let big = st.arm64_reg(0) as *const u8;
    let big_len = st.arm64_reg(1) as usize;
    let little = st.arm64_reg(2) as *const u8;
    let little_len = st.arm64_reg(3) as usize;
    let mut found = 0u64;
    if little_len == 0 {
        found = big as u64;
    } else if !big.is_null() && !little.is_null() && little_len <= big_len {
        unsafe {
            let hs = std::slice::from_raw_parts(big, big_len);
            let ns = std::slice::from_raw_parts(little, little_len);
            if let Some(pos) = hs.windows(little_len).position(|w| w == ns) {
                found = big.add(pos) as u64;
            }
        }
    }
    st.set_arm64_reg(0, found);
}

pub fn thunk_arm64_tolower(st: &mut CpuState) {
    let c = st.arm64_reg(0) as i32;
    let out = if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    };
    st.set_arm64_reg(0, out as i64 as u64);
}

pub fn thunk_arm64_toupper(st: &mut CpuState) {
    let c = st.arm64_reg(0) as i32;
    let out = if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    };
    st.set_arm64_reg(0, out as i64 as u64);
}

#[inline]
fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[derive(Clone, Copy)]
enum Arm64ScanLen {
    Default,
    Half,
    HalfHalf,
    Long,
    LongLong,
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
    let val = std::str::from_utf8(&slice[start..i]).ok()?.parse::<f64>().ok()?;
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

unsafe fn arm64_cstr_bytes<'a>(p: *const u8) -> &'a [u8] {
    if p.is_null() {
        return &[];
    }
    let mut n = 0usize;
    while *p.add(n) != 0 {
        n += 1;
    }
    std::slice::from_raw_parts(p, n)
}

unsafe fn arm64_write_scanned_int(dst: u64, val: u64, len_mod: Arm64ScanLen) {
    if dst == 0 {
        return;
    }
    match len_mod {
        Arm64ScanLen::HalfHalf => ptr::write_unaligned(dst as *mut u8, val as u8),
        Arm64ScanLen::Half => ptr::write_unaligned(dst as *mut u16, val as u16),
        Arm64ScanLen::Default => ptr::write_unaligned(dst as *mut u32, val as u32),
        Arm64ScanLen::Long | Arm64ScanLen::LongLong => ptr::write_unaligned(dst as *mut u64, val),
    }
}

/// Darwin ARM64 `sscanf(str=X0, fmt=X1, ...)` thunk.
/// Note: Darwin ARM64 passes variadic args on the guest stack (`[SP + 8*k]`).
pub fn thunk_arm64_sscanf(st: &mut CpuState) {
    let str_ptr = st.arm64_reg(0) as *const u8;
    let fmt_ptr = st.arm64_reg(1) as *const u8;
    if str_ptr.is_null() || fmt_ptr.is_null() {
        st.set_arm64_reg(0, (-1i32) as i64 as u64);
        return;
    }
    let input = unsafe { arm64_cstr_bytes(str_ptr) };
    let fmt = unsafe { arm64_cstr_bytes(fmt_ptr) };
    let sp = st.arm64_reg(31);
    let mut va_idx = 0usize;
    let next_va = |va_idx: &mut usize| -> u64 {
        let idx = *va_idx;
        *va_idx += 1;
        if sp == 0 {
            return 0;
        }
        unsafe { ((sp + (idx as u64) * 8) as *const u64).read_unaligned() }
    };

    let mut in_pos = 0usize;
    let mut fmt_pos = 0usize;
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
        let mut len_mod = Arm64ScanLen::Default;
        if fmt_pos < fmt.len() {
            match fmt[fmt_pos] {
                b'h' => {
                    fmt_pos += 1;
                    if fmt_pos < fmt.len() && fmt[fmt_pos] == b'h' {
                        fmt_pos += 1;
                        len_mod = Arm64ScanLen::HalfHalf;
                    } else {
                        len_mod = Arm64ScanLen::Half;
                    }
                }
                b'l' => {
                    fmt_pos += 1;
                    if fmt_pos < fmt.len() && fmt[fmt_pos] == b'l' {
                        fmt_pos += 1;
                        len_mod = Arm64ScanLen::LongLong;
                    } else {
                        len_mod = Arm64ScanLen::Long;
                    }
                }
                b'z' => {
                    fmt_pos += 1;
                    len_mod = Arm64ScanLen::Long;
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
                let dst = next_va(&mut va_idx);
                unsafe { arm64_write_scanned_int(dst, in_pos as u64, len_mod) };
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
                    let dst = next_va(&mut va_idx);
                    if dst != 0 {
                        unsafe {
                            if matches!(len_mod, Arm64ScanLen::Long | Arm64ScanLen::LongLong) {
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
                    let dst = next_va(&mut va_idx);
                    unsafe { arm64_write_scanned_int(dst, val, len_mod) };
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
                    let dst = next_va(&mut va_idx) as *mut u8;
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
                    let dst = next_va(&mut va_idx) as *mut u8;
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
    st.set_arm64_reg(0, ret);
}

pub fn thunk_arm64_ret0(st: &mut CpuState) {
    st.set_arm64_reg(0, 0);
}

pub fn thunk_arm64_pthread_self(st: &mut CpuState) {
    st.set_arm64_reg(0, 1);
}

/// Darwin `os_unfair_lock_trylock(lock=X0) -> bool`:
/// Atomically transitions `0 -> 1` (locked); returns `1` on acquisition, `0` if already locked.
pub fn thunk_arm64_os_unfair_lock_trylock(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *const std::sync::atomic::AtomicU32;
    if p.is_null() {
        st.set_arm64_reg(0, 0);
        return;
    }
    let acquired = unsafe {
        (*p).compare_exchange(0, 1, AtomicOrdering::Acquire, AtomicOrdering::Relaxed)
            .is_ok()
    };
    st.set_arm64_reg(0, acquired as u64);
}

/// Darwin `os_unfair_lock_lock(lock=X0)`: single-process cooperative spin-acquire.
pub fn thunk_arm64_os_unfair_lock_lock(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *const std::sync::atomic::AtomicU32;
    if p.is_null() {
        return;
    }
    unsafe {
        while (*p)
            .compare_exchange_weak(0, 1, AtomicOrdering::Acquire, AtomicOrdering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }
}

/// Darwin `os_unfair_lock_unlock(lock=X0)`.
pub fn thunk_arm64_os_unfair_lock_unlock(st: &mut CpuState) {
    let p = st.arm64_reg(0) as *const std::sync::atomic::AtomicU32;
    if !p.is_null() {
        unsafe { (*p).store(0, AtomicOrdering::Release) };
    }
}

/// Darwin `dispatch_once_f(predicate=X0, context=X1, function=X2)`:
/// Atomic once-predicate fast path: if `*predicate == -1` (already initialized), returns
/// immediately; otherwise atomically transitions `0 -> -1` for single-threaded bootstrap.
/// (Full callback execution requires engine re-entry beyond stateless `NativeThunkFn`.)
pub fn thunk_arm64_dispatch_once_f(st: &mut CpuState) {
    let pred = st.arm64_reg(0) as *const AtomicI64;
    if pred.is_null() {
        return;
    }
    let cur = unsafe { (*pred).load(AtomicOrdering::Acquire) };
    if cur == -1 {
        return;
    }
    let _ = unsafe { (*pred).compare_exchange(0, -1, AtomicOrdering::AcqRel, AtomicOrdering::Acquire) };
}

/// Safe fast-path check for Darwin `dispatch_once(predicate=X0, block=X1)`:
/// When `*predicate == -1` (already initialized), returns immediately.
pub fn thunk_arm64_dispatch_once(st: &mut CpuState) {
    thunk_arm64_dispatch_once_f(st);
}

// --- Lookup & Auto-Binding Registry ---

const DARWIN_ARM64_THUNKS: &[(&str, NativeThunkFn)] = &[
    ("bzero", thunk_arm64_bzero),
    ("__bzero", thunk_arm64_bzero),
    ("memset", thunk_arm64_memset),
    ("__memset_chk", thunk_arm64_memset),
    ("memcpy", thunk_arm64_memcpy),
    ("__memcpy_chk", thunk_arm64_memcpy),
    ("memmove", thunk_arm64_memcpy),
    ("__memmove_chk", thunk_arm64_memcpy),
    ("memcmp", thunk_arm64_memcmp),
    ("bcmp", thunk_arm64_memcmp),
    ("memchr", thunk_arm64_memchr),
    ("strlen", thunk_arm64_strlen),
    ("strnlen", thunk_arm64_strnlen),
    ("strcmp", thunk_arm64_strcmp),
    ("strncmp", thunk_arm64_strncmp),
    ("strcpy", thunk_arm64_strcpy),
    ("strncpy", thunk_arm64_strncpy),
    ("strchr", thunk_arm64_strchr),
    ("strrchr", thunk_arm64_strrchr),
    ("strstr", thunk_arm64_strstr),
    ("strcat", thunk_arm64_strcat),
    ("__strcat_chk", thunk_arm64_strcat),
    ("strncat", thunk_arm64_strncat),
    ("__strncat_chk", thunk_arm64_strncat),
    ("strdup", thunk_arm64_strdup),
    ("strndup", thunk_arm64_strndup),
    ("strlcpy", thunk_arm64_strlcpy),
    ("strlcat", thunk_arm64_strlcat),
    ("memmem", thunk_arm64_memmem),
    ("tolower", thunk_arm64_tolower),
    ("toupper", thunk_arm64_toupper),
    ("sscanf", thunk_arm64_sscanf),
    ("malloc", thunk_arm64_malloc),
    ("calloc", thunk_arm64_calloc),
    ("realloc", thunk_arm64_realloc),
    ("free", thunk_arm64_free),
    ("clock_gettime", thunk_arm64_clock_gettime),
    ("mach_absolute_time", thunk_arm64_mach_absolute_time),
    ("gettimeofday", thunk_arm64_gettimeofday),
    ("write", thunk_arm64_write),
    ("fwrite", thunk_arm64_fwrite),
    ("fputc", thunk_arm64_fputc),
    ("putc", thunk_arm64_fputc),
    ("fputs", thunk_arm64_fputs),
    ("fflush", thunk_arm64_fflush),
    ("puts", thunk_arm64_puts),
    ("putchar", thunk_arm64_putchar),
    ("exit", thunk_arm64_exit),
    ("_exit", thunk_arm64_exit),
    ("abort", thunk_arm64_abort),
    ("__stack_chk_fail", thunk_arm64_abort),
    ("pthread_self", thunk_arm64_pthread_self),
    ("pthread_mutex_init", thunk_arm64_ret0),
    ("pthread_mutex_destroy", thunk_arm64_ret0),
    ("pthread_mutex_lock", thunk_arm64_ret0),
    ("pthread_mutex_trylock", thunk_arm64_ret0),
    ("pthread_mutex_unlock", thunk_arm64_ret0),
    ("sched_yield", thunk_arm64_ret0),
    ("os_unfair_lock_lock", thunk_arm64_os_unfair_lock_lock),
    ("os_unfair_lock_trylock", thunk_arm64_os_unfair_lock_trylock),
    ("os_unfair_lock_unlock", thunk_arm64_os_unfair_lock_unlock),
    ("dispatch_once", thunk_arm64_dispatch_once),
    ("dispatch_once_f", thunk_arm64_dispatch_once_f),
];

/// Look up a built-in Darwin ARM64 thunk by symbol name (accepts both `_foo` and `foo`).
pub fn lookup_darwin_arm64_thunk(symbol: &str) -> Option<NativeThunkFn> {
    let key = symbol.strip_prefix('_').unwrap_or(symbol);
    DARWIN_ARM64_THUNKS
        .iter()
        .find(|&&(name, _)| name == key)
        .map(|&(_, f)| f)
}

pub fn darwin_arm64_thunk_count() -> usize {
    DARWIN_ARM64_THUNKS.len()
}

pub fn collect_darwin_stub_thunks(
    mapped_stubs: &HashMap<String, u64>,
) -> HashMap<u64, NativeThunkFn> {
    let mut out = HashMap::new();
    for (name, &va) in mapped_stubs {
        if let Some(f) = lookup_darwin_arm64_thunk(name) {
            out.insert(va, f);
        }
    }
    out
}

pub fn bind_darwin_stubs_to_x64_runtime(
    mapped_stubs: &HashMap<String, u64>,
    rt: &mut X86_64Runtime,
) -> Vec<(String, u64)> {
    let mut bound = Vec::new();
    for (name, &va) in mapped_stubs {
        if let Some(f) = lookup_darwin_arm64_thunk(name) {
            rt.register_native_thunk(va, f);
            bound.push((name.clone(), va));
        }
    }
    bound.sort_by_key(|&(_, va)| va);
    bound
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_darwin_memory_and_string_thunks() {
        let mut buf = [0xAAu8; 32];
        let mut st = CpuState::default();

        // bzero
        st.set_arm64_reg(0, buf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, 16);
        thunk_arm64_bzero(&mut st);
        assert!(buf[..16].iter().all(|&b| b == 0));
        assert!(buf[16..].iter().all(|&b| b == 0xAA));

        // memset
        st.set_arm64_reg(0, buf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, 0x55);
        st.set_arm64_reg(2, 8);
        thunk_arm64_memset(&mut st);
        assert_eq!(st.arm64_reg(0), buf.as_mut_ptr() as u64);
        assert!(buf[..8].iter().all(|&b| b == 0x55));

        // memcpy / overlapping memmove
        let src = b"hello world\0";
        st.set_arm64_reg(0, buf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, src.as_ptr() as u64);
        st.set_arm64_reg(2, src.len() as u64);
        thunk_arm64_memcpy(&mut st);
        assert_eq!(&buf[..src.len()], src);

        let p = buf.as_mut_ptr();
        st.set_arm64_reg(0, unsafe { p.add(2) } as u64);
        st.set_arm64_reg(1, p as u64);
        st.set_arm64_reg(2, 6);
        thunk_arm64_memcpy(&mut st);
        assert_eq!(&buf[..8], b"hehello ");

        // memcmp
        st.set_arm64_reg(0, b"abc".as_ptr() as u64);
        st.set_arm64_reg(1, b"abd".as_ptr() as u64);
        st.set_arm64_reg(2, 3);
        thunk_arm64_memcmp(&mut st);
        assert_eq!(st.arm64_reg(0) as i64, -1);

        // memchr
        let hay = b"abcdef";
        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, b'd' as u64);
        st.set_arm64_reg(2, hay.len() as u64);
        thunk_arm64_memchr(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { hay.as_ptr().add(3) } as u64);

        // strlen / strnlen
        let cstr = b"macOS27\0";
        st.set_arm64_reg(0, cstr.as_ptr() as u64);
        thunk_arm64_strlen(&mut st);
        assert_eq!(st.arm64_reg(0), 7);
        st.set_arm64_reg(0, cstr.as_ptr() as u64);
        st.set_arm64_reg(1, 4);
        thunk_arm64_strnlen(&mut st);
        assert_eq!(st.arm64_reg(0), 4);

        // strcmp / strncmp
        st.set_arm64_reg(0, b"alpha\0".as_ptr() as u64);
        st.set_arm64_reg(1, b"alpz\0".as_ptr() as u64);
        thunk_arm64_strcmp(&mut st);
        assert!((st.arm64_reg(0) as i64) < 0);
        st.set_arm64_reg(0, b"alpha\0".as_ptr() as u64);
        st.set_arm64_reg(2, 3);
        thunk_arm64_strncmp(&mut st);
        assert_eq!(st.arm64_reg(0), 0);

        // strcpy / strncpy
        let mut sbuf = [0xEEu8; 16];
        st.set_arm64_reg(0, sbuf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b"hi\0".as_ptr() as u64);
        thunk_arm64_strcpy(&mut st);
        assert_eq!(&sbuf[..3], b"hi\0");
        st.set_arm64_reg(2, 8);
        thunk_arm64_strncpy(&mut st);
        assert_eq!(&sbuf[..8], b"hi\0\0\0\0\0\0");
    }

    #[test]
    fn test_darwin_alloc_time_and_lookup_thunks() {
        let mut st = CpuState::default();

        // malloc / calloc / realloc / free
        st.set_arm64_reg(0, 16);
        thunk_arm64_malloc(&mut st);
        let p = st.arm64_reg(0);
        assert_ne!(p, 0);
        st.set_arm64_reg(0, p);
        st.set_arm64_reg(1, 64);
        thunk_arm64_realloc(&mut st);
        let p2 = st.arm64_reg(0);
        assert_ne!(p2, 0);
        st.set_arm64_reg(0, p2);
        thunk_arm64_free(&mut st);

        st.set_arm64_reg(0, 4);
        st.set_arm64_reg(1, 8);
        thunk_arm64_calloc(&mut st);
        let pc = st.arm64_reg(0);
        assert_ne!(pc, 0);
        assert_eq!(unsafe { *(pc as *const u64) }, 0);
        st.set_arm64_reg(0, pc);
        thunk_arm64_free(&mut st);

        // clock_gettime / mach_absolute_time / gettimeofday
        let mut ts = [0u8; 16];
        st.set_arm64_reg(0, 0);
        st.set_arm64_reg(1, ts.as_mut_ptr() as u64);
        thunk_arm64_clock_gettime(&mut st);
        assert_eq!(st.arm64_reg(0), 0);
        assert!(i64::from_le_bytes(ts[0..8].try_into().unwrap()) > 1_700_000_000);

        thunk_arm64_mach_absolute_time(&mut st);
        let t1 = st.arm64_reg(0);
        thunk_arm64_mach_absolute_time(&mut st);
        assert!(st.arm64_reg(0) >= t1);

        let mut tv = [0u8; 16];
        st.set_arm64_reg(0, tv.as_mut_ptr() as u64);
        st.set_arm64_reg(1, 0);
        thunk_arm64_gettimeofday(&mut st);
        assert_eq!(st.arm64_reg(0), 0);
        assert!(i64::from_le_bytes(tv[0..8].try_into().unwrap()) > 1_700_000_000);

        // Lookup handles both Darwin leading underscore and plain names
        assert!(lookup_darwin_arm64_thunk("_bzero").is_some());
        assert!(lookup_darwin_arm64_thunk("bzero").is_some());
        assert!(lookup_darwin_arm64_thunk("___stack_chk_fail").is_some());
        assert!(lookup_darwin_arm64_thunk("_fwrite").is_some());
        assert!(lookup_darwin_arm64_thunk("_strchr").is_some());
        assert!(lookup_darwin_arm64_thunk("_strdup").is_some());
        assert!(lookup_darwin_arm64_thunk("_fflush").is_some());
        assert!(lookup_darwin_arm64_thunk("_exit").is_some());
        assert!(lookup_darwin_arm64_thunk("_definitely_missing").is_none());
        assert!(darwin_arm64_thunk_count() >= 44);
    }

    #[test]
    fn test_darwin_extended_string_and_stdio_thunks() {
        let mut st = CpuState::default();
        let hay = b"abracadabra\0";

        // strchr / strrchr
        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, b'r' as u64);
        thunk_arm64_strchr(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { hay.as_ptr().add(2) } as u64);

        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, b'r' as u64);
        thunk_arm64_strrchr(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { hay.as_ptr().add(9) } as u64);

        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, 0);
        thunk_arm64_strrchr(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { hay.as_ptr().add(11) } as u64);

        // strstr
        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, b"cada\0".as_ptr() as u64);
        thunk_arm64_strstr(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { hay.as_ptr().add(4) } as u64);

        st.set_arm64_reg(0, hay.as_ptr() as u64);
        st.set_arm64_reg(1, b"xyz\0".as_ptr() as u64);
        thunk_arm64_strstr(&mut st);
        assert_eq!(st.arm64_reg(0), 0);

        // strcat / strncat
        let mut cbuf = [0u8; 32];
        cbuf[..3].copy_from_slice(b"hi\0");
        st.set_arm64_reg(0, cbuf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b" there\0".as_ptr() as u64);
        thunk_arm64_strcat(&mut st);
        assert_eq!(&cbuf[..9], b"hi there\0");

        st.set_arm64_reg(0, cbuf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b"!abcdef\0".as_ptr() as u64);
        st.set_arm64_reg(2, 2);
        thunk_arm64_strncat(&mut st);
        assert_eq!(&cbuf[..11], b"hi there!a\0");

        // strdup / strndup
        st.set_arm64_reg(0, b"jns-rocks\0".as_ptr() as u64);
        thunk_arm64_strdup(&mut st);
        let p1 = st.arm64_reg(0) as *const u8;
        assert!(!p1.is_null());
        assert_eq!(unsafe { std::slice::from_raw_parts(p1, 10) }, b"jns-rocks\0");
        st.set_arm64_reg(0, p1 as u64);
        thunk_arm64_free(&mut st);

        st.set_arm64_reg(0, b"jns-rocks\0".as_ptr() as u64);
        st.set_arm64_reg(1, 3);
        thunk_arm64_strndup(&mut st);
        let p2 = st.arm64_reg(0) as *const u8;
        assert!(!p2.is_null());
        assert_eq!(unsafe { std::slice::from_raw_parts(p2, 4) }, b"jns\0");
        st.set_arm64_reg(0, p2 as u64);
        thunk_arm64_free(&mut st);

        // fflush & exit
        st.set_arm64_reg(0, DARWIN_FAKE_STDOUT);
        thunk_arm64_fflush(&mut st);
        assert_eq!(st.arm64_reg(0), 0);

        st.set_arm64_reg(0, 7);
        thunk_arm64_exit(&mut st);
        assert_eq!(st.arm64_reg(0), 7);
        assert_eq!(st.exit_reason, EXIT_HALT);
        assert_eq!(st.rip, SENTINEL_RETURN_VA);
    }

    #[test]
    fn test_phase71_darwin_bsd_ctype_sscanf_and_sync_thunks() {
        let mut st = CpuState::default();

        // strlcpy (normal + truncation)
        let mut dst = [0xCCu8; 8];
        st.set_arm64_reg(0, dst.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b"hello\0".as_ptr() as u64);
        st.set_arm64_reg(2, dst.len() as u64);
        thunk_arm64_strlcpy(&mut st);
        assert_eq!(st.arm64_reg(0), 5);
        assert_eq!(&dst[..6], b"hello\0");

        st.set_arm64_reg(0, dst.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b"0123456789\0".as_ptr() as u64);
        st.set_arm64_reg(2, 5);
        thunk_arm64_strlcpy(&mut st);
        assert_eq!(st.arm64_reg(0), 10);
        assert_eq!(&dst[..5], b"0123\0");

        // strlcat (normal + truncation + dstsize == dlen)
        let mut cbuf = [0u8; 10];
        cbuf[..3].copy_from_slice(b"hi\0");
        st.set_arm64_reg(0, cbuf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b" there!\0".as_ptr() as u64);
        st.set_arm64_reg(2, cbuf.len() as u64);
        thunk_arm64_strlcat(&mut st);
        assert_eq!(st.arm64_reg(0), 9);
        assert_eq!(&cbuf[..10], b"hi there!\0");

        st.set_arm64_reg(0, cbuf.as_mut_ptr() as u64);
        st.set_arm64_reg(1, b" there!\0".as_ptr() as u64);
        st.set_arm64_reg(2, 6);
        thunk_arm64_strlcat(&mut st);
        assert_eq!(st.arm64_reg(0), 13); // dstsize (6) + slen (7)

        // memmem (found, missing, empty needle)
        let big = b"\x00ab\x00cd\x01ef";
        let needle = b"\x00cd\x01";
        st.set_arm64_reg(0, big.as_ptr() as u64);
        st.set_arm64_reg(1, big.len() as u64);
        st.set_arm64_reg(2, needle.as_ptr() as u64);
        st.set_arm64_reg(3, needle.len() as u64);
        thunk_arm64_memmem(&mut st);
        assert_eq!(st.arm64_reg(0), unsafe { big.as_ptr().add(3) } as u64);

        st.set_arm64_reg(0, big.as_ptr() as u64);
        st.set_arm64_reg(1, big.len() as u64);
        st.set_arm64_reg(2, b"zzz".as_ptr() as u64);
        st.set_arm64_reg(3, 3);
        thunk_arm64_memmem(&mut st);
        assert_eq!(st.arm64_reg(0), 0);

        st.set_arm64_reg(0, big.as_ptr() as u64);
        st.set_arm64_reg(1, big.len() as u64);
        st.set_arm64_reg(3, 0);
        thunk_arm64_memmem(&mut st);
        assert_eq!(st.arm64_reg(0), big.as_ptr() as u64);

        // tolower / toupper
        for (inp, lo, hi) in [
            (b'A' as i32, b'a' as i32, b'A' as i32),
            (b'z' as i32, b'z' as i32, b'Z' as i32),
            (b'7' as i32, b'7' as i32, b'7' as i32),
            (-1i32, -1i32, -1i32),
        ] {
            st.set_arm64_reg(0, inp as i64 as u64);
            thunk_arm64_tolower(&mut st);
            assert_eq!(st.arm64_reg(0) as i32, lo);
            st.set_arm64_reg(0, inp as i64 as u64);
            thunk_arm64_toupper(&mut st);
            assert_eq!(st.arm64_reg(0) as i32, hi);
        }

        // sscanf (Darwin ARM64 variadic args on guest stack [SP + 8*k])
        let mut parsed_d = 0.0f64;
        let mut parsed_i = 0i32;
        let mut parsed_u = 0u32;
        let mut parsed_s = [0u8; 16];
        let vargs: [u64; 4] = [
            (&mut parsed_d as *mut f64) as u64,
            (&mut parsed_i as *mut i32) as u64,
            (&mut parsed_u as *mut u32) as u64,
            parsed_s.as_mut_ptr() as u64,
        ];
        st.set_arm64_reg(0, b"  -3.141592653589793 -42 0x2a ok!\0".as_ptr() as u64);
        st.set_arm64_reg(1, b"%lg %d %x %2s\0".as_ptr() as u64);
        st.set_arm64_reg(31, vargs.as_ptr() as u64);
        thunk_arm64_sscanf(&mut st);
        assert_eq!(st.arm64_reg(0) as i32, 4);
        assert_eq!(parsed_d.to_bits(), (-3.141592653589793f64).to_bits());
        assert_eq!(parsed_i, -42);
        assert_eq!(parsed_u, 0x2a);
        assert_eq!(&parsed_s[..3], b"ok\0");

        // os_unfair_lock trylock/lock/unlock
        let lock = std::sync::atomic::AtomicU32::new(0);
        st.set_arm64_reg(0, (&lock as *const std::sync::atomic::AtomicU32) as u64);
        thunk_arm64_os_unfair_lock_trylock(&mut st);
        assert_eq!(st.arm64_reg(0), 1);
        st.set_arm64_reg(0, (&lock as *const std::sync::atomic::AtomicU32) as u64);
        thunk_arm64_os_unfair_lock_trylock(&mut st);
        assert_eq!(st.arm64_reg(0), 0);
        st.set_arm64_reg(0, (&lock as *const std::sync::atomic::AtomicU32) as u64);
        thunk_arm64_os_unfair_lock_unlock(&mut st);
        assert_eq!(lock.load(AtomicOrdering::Relaxed), 0);
        st.set_arm64_reg(0, (&lock as *const std::sync::atomic::AtomicU32) as u64);
        thunk_arm64_os_unfair_lock_lock(&mut st);
        assert_eq!(lock.load(AtomicOrdering::Relaxed), 1);
        st.set_arm64_reg(0, (&lock as *const std::sync::atomic::AtomicU32) as u64);
        thunk_arm64_os_unfair_lock_unlock(&mut st);

        // dispatch_once / dispatch_once_f
        let pred = AtomicI64::new(0);
        st.set_arm64_reg(0, (&pred as *const AtomicI64) as u64);
        st.set_arm64_reg(1, 0);
        thunk_arm64_dispatch_once(&mut st);
        assert_eq!(pred.load(AtomicOrdering::Relaxed), -1);
        thunk_arm64_dispatch_once_f(&mut st);
        assert_eq!(pred.load(AtomicOrdering::Relaxed), -1);

        // Lookup checks
        for sym in [
            "_strlcpy",
            "_strlcat",
            "_memmem",
            "_tolower",
            "_toupper",
            "_sscanf",
            "_bcmp",
            "_bzero",
            "_strndup",
            "_mach_absolute_time",
            "_os_unfair_lock_lock",
            "_os_unfair_lock_trylock",
            "_os_unfair_lock_unlock",
            "_pthread_mutex_init",
            "_pthread_mutex_lock",
            "_pthread_mutex_trylock",
            "_pthread_mutex_unlock",
            "_pthread_mutex_destroy",
            "_dispatch_once",
            "_dispatch_once_f",
        ] {
            assert!(lookup_darwin_arm64_thunk(sym).is_some(), "missing {sym}");
        }
        assert!(darwin_arm64_thunk_count() >= 60);
    }
}
