//! Cross-platform executable JIT/AOT memory manager:
//! - macOS ARM64: `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate`
//! - Linux ARM64/x86_64: `mmap` + `dc cvau`/`ic ivau` (ARM64)
//! - Windows x64: `VirtualAlloc` (`PAGE_EXECUTE_READWRITE`) + `FlushInstructionCache`

use std::ptr;

#[cfg(all(unix, target_os = "macos"))]
const MAP_JIT: i32 = 0x0800;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(unix)]
const MAP_ANON: i32 = if cfg!(target_os = "macos") { 0x1000 } else { 0x0020 };
#[cfg(unix)]
const PROT_READ: i32 = 0x1;
#[cfg(unix)]
const PROT_WRITE: i32 = 0x2;
#[cfg(unix)]
const PROT_EXEC: i32 = 0x4;

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn pthread_jit_write_protect_np(enabled: i32);
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
}

#[cfg(windows)]
const MEM_COMMIT_RESERVE: u32 = 0x3000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[cfg(windows)]
extern "system" {
    fn VirtualAlloc(
        lp_address: *mut u8,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut u8;
    fn VirtualFree(lp_address: *mut u8, dw_size: usize, dw_free_type: u32) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn FlushInstructionCache(
        h_process: *mut std::ffi::c_void,
        lp_base_address: *const std::ffi::c_void,
        dw_size: usize,
    ) -> i32;
}

unsafe fn alloc_rwx(len: usize) -> Result<*mut u8, String> {
    #[cfg(unix)]
    {
        #[cfg(target_os = "macos")]
        let flags = MAP_PRIVATE | MAP_ANON | MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = MAP_PRIVATE | MAP_ANON;

        let ptr = mmap(
            ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE | PROT_EXEC,
            flags,
            -1,
            0,
        );
        if ptr.is_null() || (ptr as isize) == -1 {
            return Err("mmap(RWX) failed".to_string());
        }
        Ok(ptr)
    }
    #[cfg(windows)]
    {
        let ptr = VirtualAlloc(
            ptr::null_mut(),
            len,
            MEM_COMMIT_RESERVE,
            PAGE_EXECUTE_READWRITE,
        );
        if ptr.is_null() {
            return Err("VirtualAlloc(RWX) failed".to_string());
        }
        Ok(ptr)
    }
}

unsafe fn free_rwx(ptr: *mut u8, len: usize) {
    #[cfg(unix)]
    {
        munmap(ptr, len);
    }
    #[cfg(windows)]
    {
        let _ = len;
        VirtualFree(ptr, 0, MEM_RELEASE);
    }
}

#[inline]
unsafe fn jit_write_begin() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pthread_jit_write_protect_np(0);
}

#[inline]
unsafe fn jit_write_end() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pthread_jit_write_protect_np(1);
}

#[inline]
unsafe fn jit_flush_icache(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "macos")]
    sys_icache_invalidate(ptr.cast(), len);
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    flush_icache_aarch64_linux(ptr, len);
    #[cfg(windows)]
    {
        FlushInstructionCache(GetCurrentProcess(), ptr.cast(), len);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let _ = (ptr, len);
    }
}

fn host_page_size() -> usize {
    #[cfg(target_os = "macos")]
    {
        16384
    }
    #[cfg(not(target_os = "macos"))]
    {
        4096
    }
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
        let page = host_page_size();
        let len = (code.len() + page - 1) & !(page - 1);
        let ptr = unsafe { alloc_rwx(len)? };
        unsafe {
            jit_write_begin();
            ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            jit_write_end();
            jit_flush_icache(ptr, len);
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
                free_rwx(self.ptr, self.len);
            }
        }
    }
}

/// Contiguous 16 MiB executable slab so all JIT regions stay within ARM64 `B #imm26`
/// (±128 MiB) and x86_64 `JMP/CALL rel32` (±2 GiB) range for in-place patching.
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
        let page = host_page_size();
        let len = (capacity.max(page) + page - 1) & !(page - 1);
        let base = unsafe { alloc_rwx(len)? };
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
            jit_write_begin();
            ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            jit_write_end();
            jit_flush_icache(dst, code.len());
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
            jit_write_begin();
            ptr::write(addr as *mut u32, word);
            jit_write_end();
            jit_flush_icache(addr as *mut u8, 4);
        }
    }

    /// In-place unaligned `rel32` displacement patch (for x86_64 `JMP/CALL rel32`).
    pub fn patch_i32(&self, addr: *const u8, val: i32) {
        let base_addr = self.base as usize;
        let target = addr as usize;
        debug_assert!(target >= base_addr && target + 4 <= base_addr + self.len);
        unsafe {
            jit_write_begin();
            ptr::write_unaligned(addr as *mut i32, val);
            jit_write_end();
            jit_flush_icache(addr as *mut u8, 4);
        }
    }

    /// In-place arbitrary byte patch inside the executable arena + icache invalidation
    /// (for atomic 5-byte x86_64 `E8/E9 rel32` patching).
    pub fn patch_bytes(&self, addr: *const u8, bytes: &[u8]) {
        let base_addr = self.base as usize;
        let target = addr as usize;
        debug_assert!(target >= base_addr && target + bytes.len() <= base_addr + self.len);
        unsafe {
            jit_write_begin();
            ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len());
            jit_write_end();
            jit_flush_icache(addr as *mut u8, bytes.len());
        }
    }

    pub fn base_ptr(&self) -> *const u8 {
        self.base as *const u8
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
                free_rwx(self.base, self.len);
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
