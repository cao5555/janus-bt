//! Executable JIT/AOT memory manager using Apple Silicon `MAP_JIT` and icache flush.

use std::ptr;

#[cfg(target_os = "macos")]
const MAP_JIT: i32 = 0x0800;
const MAP_PRIVATE: i32 = 0x0002;
const MAP_ANON: i32 = if cfg!(target_os = "macos") { 0x1000 } else { 0x0020 };
const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const PROT_EXEC: i32 = 0x4;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn pthread_jit_write_protect_np(enabled: i32);
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
}

pub struct JitMemory {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for JitMemory {}
unsafe impl Sync for JitMemory {}

impl JitMemory {
    pub fn from_code(code: &[u8]) -> Result<Self, String> {
        if code.is_empty() {
            return Err("cannot allocate empty JIT buffer".to_string());
        }
        let page = 16384usize;
        let len = (code.len() + page - 1) & !(page - 1);
        #[cfg(target_os = "macos")]
        let flags = MAP_PRIVATE | MAP_ANON | MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = MAP_PRIVATE | MAP_ANON;

        let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0) };
        if ptr.is_null() || (ptr as isize) == -1 {
            return Err("mmap(MAP_JIT) failed".to_string());
        }
        unsafe {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(0);
            ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(1);
            #[cfg(target_os = "macos")]
            sys_icache_invalidate(ptr.cast(), len);
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            flush_icache_aarch64_linux(ptr, len);
        }
        Ok(Self { ptr, len })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_fn(&self) -> extern "C" fn(*mut crate::state::CpuState) {
        unsafe { std::mem::transmute(self.ptr) }
    }
}

impl Drop for JitMemory {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe fn flush_icache_aarch64_linux(start: *mut u8, len: usize) {
    let mut addr = start as usize & !63usize;
    let end = start as usize + len;
    while addr < end {
        core::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
        addr += 64;
    }
    core::arch::asm!("dsb ish", options(nostack, preserves_flags));
    addr = start as usize & !63usize;
    while addr < end {
        core::arch::asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags));
        addr += 64;
    }
    core::arch::asm!("dsb ish; isb", options(nostack, preserves_flags));
}
