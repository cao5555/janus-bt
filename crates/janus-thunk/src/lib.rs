//! Pluggable native host library thunk registry (`janus-thunk`).
//!
//! Hot guest library functions (`memcpy`, `memset`, `memcmp`, and later `libm`,
//! crypto, and GPU APIs) bypass translation and run directly as native host code.

pub mod darwin_arm64;
pub mod sysv_x86_64;

use std::collections::HashMap;
use std::ptr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinThunk {
    Memcpy,
    Memset,
    Memcmp,
}

pub struct ThunkRegistry {
    by_name: HashMap<String, BuiltinThunk>,
    by_addr: HashMap<u64, BuiltinThunk>,
    pub calls_memcpy: u64,
    pub calls_memset: u64,
    pub calls_memcmp: u64,
}

impl Default for ThunkRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ThunkRegistry {
    pub fn new() -> Self {
        let mut by_name = HashMap::new();
        by_name.insert("memcpy".to_string(), BuiltinThunk::Memcpy);
        by_name.insert("memset".to_string(), BuiltinThunk::Memset);
        by_name.insert("memcmp".to_string(), BuiltinThunk::Memcmp);
        Self {
            by_name,
            by_addr: HashMap::new(),
            calls_memcpy: 0,
            calls_memset: 0,
            calls_memcmp: 0,
        }
    }

    pub fn bind_symbol(&mut self, name: &str, guest_addr: u64) -> bool {
        if let Some(&kind) = self.by_name.get(name) {
            self.by_addr.insert(guest_addr, kind);
            true
        } else {
            false
        }
    }

    pub fn lookup_addr(&self, guest_addr: u64) -> Option<BuiltinThunk> {
        self.by_addr.get(&guest_addr).copied()
    }

    /// Execute a native ARM64 thunk directly against guest memory pointers.
    ///
    /// # Safety
    /// Caller must ensure `dst`, `src`, and `len` refer to valid mapped guest memory.
    pub unsafe fn invoke(&mut self, thunk: BuiltinThunk, a0: usize, a1: usize, a2: usize) -> i64 {
        match thunk {
            BuiltinThunk::Memcpy => {
                self.calls_memcpy += 1;
                ptr::copy_nonoverlapping(a1 as *const u8, a0 as *mut u8, a2);
                a0 as i64
            }
            BuiltinThunk::Memset => {
                self.calls_memset += 1;
                ptr::write_bytes(a0 as *mut u8, a1 as u8, a2);
                a0 as i64
            }
            BuiltinThunk::Memcmp => {
                self.calls_memcmp += 1;
                let s1 = std::slice::from_raw_parts(a0 as *const u8, a2);
                let s2 = std::slice::from_raw_parts(a1 as *const u8, a2);
                match s1.cmp(s2) {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }
            }
        }
    }
}
