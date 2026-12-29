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

/// Contiguous 16 MiB executable slab so all JIT regions stay within ARM64 `B #imm26` range (±128 MiB)
/// for single-instruction in-place direct-branch patching.
pub struct JitArena {
    base: *mut u8,
    len: usize,
    cursor: usize,
}

unsafe impl Send for JitArena {}
unsafe impl Sync for JitArena {}

impl JitArena {
    pub const DEFAULT_CAPACITY: usize = 16 * 1024 * 1024;

    pub fn new(capacity: usize) -> Result<Self, String> {
        let page = 16384usize;
        let len = (capacity.max(page) + page - 1) & !(page - 1);
        #[cfg(target_os = "macos")]
        let flags = MAP_PRIVATE | MAP_ANON | MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = MAP_PRIVATE | MAP_ANON;

        let base = unsafe { mmap(ptr::null_mut(), len, PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0) };
        if base.is_null() || (base as isize) == -1 {
            return Err("mmap(MAP_JIT arena) failed".to_string());
        }
        Ok(Self {
            base,
            len,
            cursor: 0,
        })
    }

    pub fn alloc_code(&mut self, code: &[u8]) -> Result<*const u8, String> {
        if code.is_empty() {
            return Err("cannot allocate empty code slice in JitArena".to_string());
        }
        let aligned = (self.cursor + 15) & !15usize;
        let end = aligned
            .checked_add(code.len())
            .ok_or_else(|| "JitArena overflow".to_string())?;
        if end > self.len {
            return Err("JitArena out of executable space".to_string());
        }
        let dst = unsafe { self.base.add(aligned) };
        unsafe {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(0);
            ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(1);
            #[cfg(target_os = "macos")]
            sys_icache_invalidate(dst.cast(), code.len());
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            flush_icache_aarch64_linux(dst, code.len());
        }
        self.cursor = end;
        Ok(dst as *const u8)
    }

    /// In-place 4-byte instruction patch inside the executable arena + icache invalidation.
    pub fn patch_u32(&self, addr: *const u8, word: u32) {
        let base_addr = self.base as usize;
        let target = addr as usize;
        debug_assert!(target >= base_addr && target + 4 <= base_addr + self.len);
        debug_assert_eq!(target & 3, 0);
        unsafe {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(0);
            ptr::write(addr as *mut u32, word);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(1);
            #[cfg(target_os = "macos")]
            sys_icache_invalidate(addr as *mut std::ffi::c_void, 4);
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            flush_icache_aarch64_linux(addr as *mut u8, 4);
        }
    }

    pub fn contains(&self, addr: *const u8) -> bool {
        let base_addr = self.base as usize;
        let target = addr as usize;
        target >= base_addr && target < base_addr + self.len
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used(&self) -> usize {
        self.cursor
    }
}

impl Drop for JitArena {
    fn drop(&mut self) {
        if !self.base.is_null() && self.len > 0 {
            unsafe {
                munmap(self.base, self.len);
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
