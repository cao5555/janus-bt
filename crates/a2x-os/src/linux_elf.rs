//! Static ELF64 (`EM_X86_64`) and ELF32 (`EM_386`) loader + mapped guest memory + Linux syscall handler.

use a2x_core::ir::GuestArch;
use a2x_core::runtime::SyscallHandler;
use a2x_core::state::{
    CpuState, REG_R10, REG_R8, REG_R9, REG_RAX, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI,
    SENTINEL_RETURN_VA, SENTINEL_RETURN_VA_32,
};

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const EM_386: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;

#[derive(Debug, Clone)]
pub struct ElfSegment {
    pub vaddr: u64,
    pub memsz: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct ElfSymbol {
    pub name: String,
    pub vaddr: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct LoadedElf {
    pub arch: GuestArch,
    pub entry_va: u64,
    pub base_va: u64,
    pub flat_code: Vec<u8>,
    pub segments: Vec<ElfSegment>,
    pub symbols: Vec<ElfSymbol>,
}

/// Contiguous guest memory image buffer preferring a deterministic base VA (`0x3_0000_0000`)
/// via `mmap` (without `MAP_FIXED`) so `.a2xcache` / `.a2xbin` bundles hit across restarts.
pub struct MappedGuestBuf {
    ptr: *mut u8,
    len: usize,
    mmap_len: usize,
}

unsafe impl Send for MappedGuestBuf {}
unsafe impl Sync for MappedGuestBuf {}

impl MappedGuestBuf {
    fn new_zeroed(len: usize) -> Self {
        let len = len.max(4096);
        #[cfg(unix)]
        {
            extern "C" {
                fn mmap(
                    addr: *mut u8,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut u8;
            }
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            const MAP_PRIVATE: i32 = 2;
            #[cfg(target_os = "macos")]
            const MAP_ANON: i32 = 0x1000;
            #[cfg(not(target_os = "macos"))]
            const MAP_ANON: i32 = 0x20;
            const MAP_FAILED: *mut u8 = !0usize as *mut u8;
            const PREFERRED_BASE: usize = 0x3_0000_0000;
            let page = 16384usize;
            let mmap_len = (len + page - 1) & !(page - 1);
            let p = unsafe {
                mmap(
                    PREFERRED_BASE as *mut u8,
                    mmap_len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            if p != MAP_FAILED && !p.is_null() {
                return Self {
                    ptr: p,
                    len,
                    mmap_len,
                };
            }
        }
        let mut v = vec![0u8; len];
        let ptr = v.as_mut_ptr();
        std::mem::forget(v);
        Self {
            ptr,
            len,
            mmap_len: 0,
        }
    }
}

impl std::ops::Deref for MappedGuestBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for MappedGuestBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for MappedGuestBuf {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(unix)]
        if self.mmap_len > 0 {
            extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr, self.mmap_len);
            }
            return;
        }
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.len));
        }
    }
}

/// Real contiguous guest memory image with an allocated 1 MiB guest stack.
pub struct MappedElf {
    pub elf: LoadedElf,
    pub guest_base: u64,
    pub image: MappedGuestBuf,
    pub stack: Vec<u8>,
    pub initial_rsp: u64,
    pub initial_rip: u64,
}

impl MappedElf {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let elf = parse_static_elf(data)?;
        let min_va = elf.segments.iter().map(|s| s.vaddr).min().unwrap();
        let max_va = elf
            .segments
            .iter()
            .map(|s| s.vaddr + s.memsz)
            .max()
            .unwrap();
        let total = (max_va - min_va) as usize;
        let mut image = MappedGuestBuf::new_zeroed(total);
        for seg in &elf.segments {
            let off = (seg.vaddr - min_va) as usize;
            let len = seg.data.len();
            image[off..off + len].copy_from_slice(&seg.data);
        }
        let guest_base = image.as_ptr() as u64;
        let stack_len = 1024 * 1024;
        let mut stack = vec![0u8; stack_len];
        let is_32 = elf.arch == GuestArch::I386;
        let sentinel = if is_32 {
            SENTINEL_RETURN_VA_32
        } else {
            SENTINEL_RETURN_VA
        };
        let sp_off = stack_len - 16;
        if is_32 {
            stack[sp_off..sp_off + 4].copy_from_slice(&(sentinel as u32).to_le_bytes());
        } else {
            stack[sp_off..sp_off + 8].copy_from_slice(&sentinel.to_le_bytes());
        }
        let initial_rsp = stack.as_ptr() as u64 + sp_off as u64;
        let initial_rip = guest_base + (elf.entry_va - min_va);
        Ok(Self {
            elf,
            guest_base,
            image,
            stack,
            initial_rsp,
            initial_rip,
        })
    }

    /// Return all parsed `STT_FUNC` symbols mapped into the contiguous guest image VA range.
    pub fn function_symbols(&self) -> Vec<(String, u64)> {
        let Some(min_va) = self.elf.segments.iter().map(|s| s.vaddr).min() else {
            return Vec::new();
        };
        let Some(max_va) = self.elf.segments.iter().map(|s| s.vaddr + s.memsz).max() else {
            return Vec::new();
        };
        self.elf
            .symbols
            .iter()
            .filter(|s| s.vaddr >= min_va && s.vaddr < max_va)
            .map(|s| (s.name.clone(), self.guest_base + (s.vaddr - min_va)))
            .collect()
    }
}

pub fn parse_static_elf(data: &[u8]) -> Result<LoadedElf, String> {
    if data.len() < 52 || &data[0..4] != ELF_MAGIC {
        return Err("not an ELF binary".to_string());
    }
    let class = data[4];
    let machine = u16::from_le_bytes(data[18..20].try_into().map_err(|_| "bad e_machine")?);
    match (class, machine) {
        (ELFCLASS64, EM_X86_64) => parse_elf64(data),
        (ELFCLASS32, EM_386) => parse_elf32(data),
        _ => Err(format!("unsupported ELF class={class} machine={machine}")),
    }
}

fn parse_elf64(data: &[u8]) -> Result<LoadedElf, String> {
    if data.len() < 64 {
        return Err("truncated ELF64 header".to_string());
    }
    let entry_va = u64::from_le_bytes(data[24..32].try_into().unwrap());
    let phoff = u64::from_le_bytes(data[32..40].try_into().unwrap()) as usize;
    let phentsize = u16::from_le_bytes(data[54..56].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(data[56..58].try_into().unwrap()) as usize;

    let mut segments = Vec::new();
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        if off + 56 > data.len() {
            break;
        }
        let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize;
        let p_vaddr = u64::from_le_bytes(data[off + 16..off + 24].try_into().unwrap());
        let p_filesz = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap()) as usize;
        let p_memsz = u64::from_le_bytes(data[off + 40..off + 48].try_into().unwrap());
        if p_offset + p_filesz > data.len() {
            return Err("ELF64 PT_LOAD out of bounds".to_string());
        }
        let mut seg_data = data[p_offset..p_offset + p_filesz].to_vec();
        if (p_memsz as usize) > seg_data.len() {
            seg_data.resize(p_memsz as usize, 0);
        }
        segments.push(ElfSegment {
            vaddr: p_vaddr,
            memsz: p_memsz,
            data: seg_data,
        });
    }
    let symbols = parse_elf64_symbols(data);
    build_loaded(GuestArch::X86_64, entry_va, segments, symbols)
}

fn read_cstr(buf: &[u8], off: usize) -> String {
    if off >= buf.len() {
        return String::new();
    }
    let slice = &buf[off..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn parse_elf64_symbols(data: &[u8]) -> Vec<ElfSymbol> {
    if data.len() < 64 {
        return Vec::new();
    }
    let shoff = u64::from_le_bytes(data[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(data[58..60].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes(data[60..62].try_into().unwrap()) as usize;
    if shoff == 0 || shnum == 0 || shentsize < 64 {
        return Vec::new();
    }
    let mut secs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let Some(off) = shoff.checked_add(i.saturating_mul(shentsize)) else {
            return Vec::new();
        };
        if off + 64 > data.len() {
            break;
        }
        let sh_type = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
        let sh_offset = u64::from_le_bytes(data[off + 24..off + 32].try_into().unwrap()) as usize;
        let sh_size = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap()) as usize;
        let sh_link = u32::from_le_bytes(data[off + 40..off + 44].try_into().unwrap()) as usize;
        let sh_entsize = u64::from_le_bytes(data[off + 56..off + 64].try_into().unwrap()) as usize;
        secs.push((sh_type, sh_offset, sh_size, sh_link, sh_entsize));
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &(sh_type, sh_offset, sh_size, sh_link, sh_entsize) in &secs {
        if sh_type != 2 && sh_type != 11 {
            continue;
        }
        if sh_entsize < 24 || sh_link >= secs.len() {
            continue;
        }
        let Some(sym_end) = sh_offset.checked_add(sh_size) else {
            continue;
        };
        if sym_end > data.len() {
            continue;
        }
        let (_, str_off, str_size, _, _) = secs[sh_link];
        let Some(str_end) = str_off.checked_add(str_size) else {
            continue;
        };
        if str_end > data.len() {
            continue;
        }
        let strtab = &data[str_off..str_end];
        let mut pos = sh_offset;
        while pos + 24 <= sym_end {
            let st_name = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let st_info = data[pos + 4];
            let st_value = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap());
            let st_size = u64::from_le_bytes(data[pos + 16..pos + 24].try_into().unwrap());
            if (st_info & 0x0f) == 2 && st_value != 0 {
                let name = read_cstr(strtab, st_name);
                if !name.is_empty() && seen.insert((name.clone(), st_value)) {
                    out.push(ElfSymbol {
                        name,
                        vaddr: st_value,
                        size: st_size,
                    });
                }
            }
            pos += sh_entsize;
        }
    }
    out
}

fn parse_elf32_symbols(data: &[u8]) -> Vec<ElfSymbol> {
    if data.len() < 52 {
        return Vec::new();
    }
    let shoff = u32::from_le_bytes(data[32..36].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(data[46..48].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes(data[48..50].try_into().unwrap()) as usize;
    if shoff == 0 || shnum == 0 || shentsize < 40 {
        return Vec::new();
    }
    let mut secs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let Some(off) = shoff.checked_add(i.saturating_mul(shentsize)) else {
            return Vec::new();
        };
        if off + 40 > data.len() {
            break;
        }
        let sh_type = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
        let sh_offset = u32::from_le_bytes(data[off + 16..off + 20].try_into().unwrap()) as usize;
        let sh_size = u32::from_le_bytes(data[off + 20..off + 24].try_into().unwrap()) as usize;
        let sh_link = u32::from_le_bytes(data[off + 24..off + 28].try_into().unwrap()) as usize;
        let sh_entsize = u32::from_le_bytes(data[off + 36..off + 40].try_into().unwrap()) as usize;
        secs.push((sh_type, sh_offset, sh_size, sh_link, sh_entsize));
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &(sh_type, sh_offset, sh_size, sh_link, sh_entsize) in &secs {
        if sh_type != 2 && sh_type != 11 {
            continue;
        }
        if sh_entsize < 16 || sh_link >= secs.len() {
            continue;
        }
        let Some(sym_end) = sh_offset.checked_add(sh_size) else {
            continue;
        };
        if sym_end > data.len() {
            continue;
        }
        let (_, str_off, str_size, _, _) = secs[sh_link];
        let Some(str_end) = str_off.checked_add(str_size) else {
            continue;
        };
        if str_end > data.len() {
            continue;
        }
        let strtab = &data[str_off..str_end];
        let mut pos = sh_offset;
        while pos + 16 <= sym_end {
            let st_name = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let st_value = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as u64;
            let st_size = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap()) as u64;
            let st_info = data[pos + 12];
            if (st_info & 0x0f) == 2 && st_value != 0 {
                let name = read_cstr(strtab, st_name);
                if !name.is_empty() && seen.insert((name.clone(), st_value)) {
                    out.push(ElfSymbol {
                        name,
                        vaddr: st_value,
                        size: st_size,
                    });
                }
            }
            pos += sh_entsize;
        }
    }
    out
}

fn parse_elf32(data: &[u8]) -> Result<LoadedElf, String> {
    let entry_va = u32::from_le_bytes(data[24..28].try_into().unwrap()) as u64;
    let phoff = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
    let phentsize = u16::from_le_bytes(data[42..44].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(data[44..46].try_into().unwrap()) as usize;

    let mut segments = Vec::new();
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        if off + 32 > data.len() {
            break;
        }
        let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let p_vaddr = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()) as u64;
        let p_filesz = u32::from_le_bytes(data[off + 16..off + 20].try_into().unwrap()) as usize;
        let p_memsz = u32::from_le_bytes(data[off + 20..off + 24].try_into().unwrap()) as u64;
        if p_offset + p_filesz > data.len() {
            return Err("ELF32 PT_LOAD out of bounds".to_string());
        }
        let mut seg_data = data[p_offset..p_offset + p_filesz].to_vec();
        if (p_memsz as usize) > seg_data.len() {
            seg_data.resize(p_memsz as usize, 0);
        }
        segments.push(ElfSegment {
            vaddr: p_vaddr,
            memsz: p_memsz,
            data: seg_data,
        });
    }
    let symbols = parse_elf32_symbols(data);
    build_loaded(GuestArch::I386, entry_va, segments, symbols)
}

fn build_loaded(
    arch: GuestArch,
    entry_va: u64,
    segments: Vec<ElfSegment>,
    symbols: Vec<ElfSymbol>,
) -> Result<LoadedElf, String> {
    if segments.is_empty() {
        return Err("ELF has no PT_LOAD segments".to_string());
    }
    let entry_seg = segments
        .iter()
        .find(|s| entry_va >= s.vaddr && entry_va < s.vaddr + s.memsz)
        .ok_or_else(|| format!("entry_va 0x{entry_va:x} not covered by any PT_LOAD segment"))?;
    Ok(LoadedElf {
        arch,
        entry_va,
        base_va: entry_seg.vaddr,
        flat_code: entry_seg.data.clone(),
        segments,
        symbols,
    })
}

pub struct LinuxSyscallHandler {
    pub exit_code: Option<i32>,
    pub stdout_capture: Vec<u8>,
    pub brk_cur: u64,
}

impl Default for LinuxSyscallHandler {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxSyscallHandler {
    pub fn new() -> Self {
        Self {
            exit_code: None,
            stdout_capture: Vec::new(),
            brk_cur: 0,
        }
    }
}

impl SyscallHandler for LinuxSyscallHandler {
    fn handle_syscall(&mut self, state: &mut CpuState) -> Result<bool, String> {
        let nr = state.regs[REG_RAX as usize];
        match nr {
            0 => {
                // read(fd, buf, count)
                let fd = state.regs[REG_RDI as usize] as i32;
                let buf = state.regs[REG_RSI as usize] as *mut u8;
                let len = state.regs[REG_RDX as usize] as usize;
                if fd == 0 {
                    use std::io::Read;
                    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len) };
                    let n = std::io::stdin().read(slice).unwrap_or(0);
                    state.regs[REG_RAX as usize] = n as u64;
                } else {
                    state.regs[REG_RAX as usize] = 0;
                }
                Ok(true)
            }
            1 => {
                // write(fd, buf, count)
                let fd = state.regs[REG_RDI as usize] as i32;
                let buf = state.regs[REG_RSI as usize] as *const u8;
                let len = state.regs[REG_RDX as usize] as usize;
                let bytes = unsafe { std::slice::from_raw_parts(buf, len) };
                if fd == 1 || fd == 2 {
                    self.stdout_capture.extend_from_slice(bytes);
                    use std::io::Write;
                    if fd == 1 {
                        let _ = std::io::stdout().write_all(bytes);
                    } else {
                        let _ = std::io::stderr().write_all(bytes);
                    }
                }
                state.regs[REG_RAX as usize] = len as u64;
                Ok(true)
            }
            3 => {
                // close(fd)
                #[cfg(unix)]
                {
                    extern "C" {
                        fn close(fd: i32) -> i32;
                    }
                    let fd = state.regs[REG_RDI as usize] as i32;
                    let r = if fd > 2 { unsafe { close(fd) } } else { 0 };
                    state.regs[REG_RAX as usize] = r as i64 as u64;
                }
                #[cfg(not(unix))]
                {
                    state.regs[REG_RAX as usize] = 0;
                }
                Ok(true)
            }
            8 => {
                // lseek(fd, offset, whence)
                #[cfg(unix)]
                {
                    extern "C" {
                        fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
                    }
                    let r = unsafe {
                        lseek(
                            state.regs[REG_RDI as usize] as i32,
                            state.regs[REG_RSI as usize] as i64,
                            state.regs[REG_RDX as usize] as i32,
                        )
                    };
                    state.regs[REG_RAX as usize] = r as u64;
                }
                #[cfg(not(unix))]
                {
                    state.regs[REG_RAX as usize] = (-38i64) as u64;
                }
                Ok(true)
            }
            9 => {
                // mmap(addr, len, prot, flags, fd, off)
                extern "C" {
                    fn mmap(
                        addr: *mut u8,
                        len: usize,
                        prot: i32,
                        flags: i32,
                        fd: i32,
                        off: i64,
                    ) -> *mut u8;
                }
                let addr = state.regs[REG_RDI as usize] as *mut u8;
                let len = state.regs[REG_RSI as usize] as usize;
                let prot = state.regs[REG_RDX as usize] as i32;
                let flags = state.regs[REG_R10 as usize] as i32;
                let fd = state.regs[REG_R8 as usize] as i32;
                let off = state.regs[REG_R9 as usize] as i64;
                let host_flags = if cfg!(target_os = "macos") {
                    let mut f = flags & 0x0013; // MAP_SHARED | MAP_PRIVATE | MAP_FIXED
                    if (flags & 0x20) != 0 {
                        f |= 0x1000; // macOS MAP_ANON
                    }
                    f
                } else {
                    flags
                };
                let p = unsafe { mmap(addr, len, prot, host_flags, fd, off) };
                if (p as isize) == -1 {
                    state.regs[REG_RAX as usize] = (-12i64) as u64; // -ENOMEM
                } else {
                    state.regs[REG_RAX as usize] = p as u64;
                }
                Ok(true)
            }
            10 => {
                // mprotect(addr, len, prot)
                extern "C" {
                    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
                }
                let r = unsafe {
                    mprotect(
                        state.regs[REG_RDI as usize] as *mut u8,
                        state.regs[REG_RSI as usize] as usize,
                        state.regs[REG_RDX as usize] as i32,
                    )
                };
                state.regs[REG_RAX as usize] = r as i64 as u64;
                Ok(true)
            }
            11 => {
                // munmap(addr, len)
                extern "C" {
                    fn munmap(addr: *mut u8, len: usize) -> i32;
                }
                let r = unsafe {
                    munmap(
                        state.regs[REG_RDI as usize] as *mut u8,
                        state.regs[REG_RSI as usize] as usize,
                    )
                };
                state.regs[REG_RAX as usize] = r as i64 as u64;
                Ok(true)
            }
            12 => {
                // brk(addr)
                let req = state.regs[REG_RDI as usize];
                if req != 0 {
                    self.brk_cur = req;
                }
                state.regs[REG_RAX as usize] = self.brk_cur;
                Ok(true)
            }
            13 | 14 => {
                // rt_sigaction / rt_sigprocmask (minimal stub for runtime bootstrap)
                state.regs[REG_RAX as usize] = 0;
                Ok(true)
            }
            20 => {
                // writev(fd, iov, iovcnt)
                let fd = state.regs[REG_RDI as usize] as i32;
                let iov_ptr = state.regs[REG_RSI as usize] as *const [u64; 2];
                let iov_cnt = state.regs[REG_RDX as usize] as usize;
                let mut total = 0u64;
                use std::io::Write;
                for i in 0..iov_cnt {
                    let entry = unsafe { *iov_ptr.add(i) };
                    let bytes = unsafe { std::slice::from_raw_parts(entry[0] as *const u8, entry[1] as usize) };
                    if fd == 1 || fd == 2 {
                        self.stdout_capture.extend_from_slice(bytes);
                        if fd == 1 {
                            let _ = std::io::stdout().write_all(bytes);
                        } else {
                            let _ = std::io::stderr().write_all(bytes);
                        }
                    }
                    total += entry[1];
                }
                state.regs[REG_RAX as usize] = total;
                Ok(true)
            }
            39 => {
                // getpid
                state.regs[REG_RAX as usize] = std::process::id() as u64;
                Ok(true)
            }
            60 | 231 => {
                // exit / exit_group
                self.exit_code = Some(state.regs[REG_RDI as usize] as i32);
                Ok(false)
            }
            63 => {
                // uname(buf) - 5 fields * 65 bytes
                let buf = state.regs[REG_RDI as usize] as *mut u8;
                if !buf.is_null() {
                    unsafe {
                        std::ptr::write_bytes(buf, 0, 65 * 5);
                        for (idx, val) in [
                            (0usize, b"Linux".as_slice()),
                            (65, b"a2x".as_slice()),
                            (130, b"6.1.0-a2x".as_slice()),
                            (195, b"#1 SMP a2x".as_slice()),
                            (260, b"x86_64".as_slice()),
                        ] {
                            std::ptr::copy_nonoverlapping(val.as_ptr(), buf.add(idx), val.len());
                        }
                    }
                }
                state.regs[REG_RAX as usize] = 0;
                Ok(true)
            }
            158 => {
                // arch_prctl(code, addr)
                let code = state.regs[REG_RDI as usize];
                let addr = state.regs[REG_RSI as usize];
                match code {
                    0x1002 => {
                        state.fs_base = addr;
                        state.regs[REG_RAX as usize] = 0;
                    }
                    0x1001 => {
                        state.gs_base = addr;
                        state.regs[REG_RAX as usize] = 0;
                    }
                    0x1003 => {
                        if addr != 0 {
                            unsafe { (addr as *mut u64).write(state.fs_base) };
                        }
                        state.regs[REG_RAX as usize] = 0;
                    }
                    0x1004 => {
                        if addr != 0 {
                            unsafe { (addr as *mut u64).write(state.gs_base) };
                        }
                        state.regs[REG_RAX as usize] = 0;
                    }
                    _ => {
                        state.regs[REG_RAX as usize] = (-22i64) as u64; // -EINVAL
                    }
                }
                Ok(true)
            }
            186 | 218 => {
                // gettid / set_tid_address
                state.regs[REG_RAX as usize] = std::process::id() as u64;
                Ok(true)
            }
            228 => {
                // clock_gettime(clk_id, tp)
                let tp = state.regs[REG_RSI as usize] as *mut u64;
                if !tp.is_null() {
                    let dur = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default();
                    unsafe {
                        tp.write(dur.as_secs());
                        tp.add(1).write(dur.subsec_nanos() as u64);
                    }
                }
                state.regs[REG_RAX as usize] = 0;
                Ok(true)
            }
            257 => {
                // openat(dirfd, pathname, flags, mode)
                #[cfg(unix)]
                {
                    extern "C" {
                        fn open(path: *const std::ffi::c_char, oflag: i32, ...) -> i32;
                    }
                    let path_ptr = state.regs[REG_RSI as usize] as *const std::ffi::c_char;
                    let flags = state.regs[REG_RDX as usize] as i32;
                    let mode = state.regs[REG_R10 as usize] as u32;
                    let fd = unsafe { open(path_ptr, flags, mode) };
                    state.regs[REG_RAX as usize] = fd as i64 as u64;
                }
                #[cfg(not(unix))]
                {
                    state.regs[REG_RAX as usize] = (-2i64) as u64;
                }
                Ok(true)
            }
            273 => {
                // set_robust_list
                state.regs[REG_RAX as usize] = 0;
                Ok(true)
            }
            318 => {
                // getrandom(buf, buflen, flags)
                let buf = state.regs[REG_RDI as usize] as *mut u8;
                let len = state.regs[REG_RSI as usize] as usize;
                let mut filled = 0usize;
                if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                    use std::io::Read;
                    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len) };
                    filled = f.read(slice).unwrap_or(0);
                }
                state.regs[REG_RAX as usize] = filled as u64;
                Ok(true)
            }
            other => Err(format!("unimplemented Linux x86_64 syscall {other}")),
        }
    }

    fn handle_int(&mut self, vec: u8, state: &mut CpuState) -> Result<bool, String> {
        if vec != 0x80 {
            return Err(format!("unhandled INT 0x{vec:02x}"));
        }
        let nr = state.regs[REG_RAX as usize] as u32;
        match nr {
            1 => {
                // i386 exit(status)
                self.exit_code = Some(state.regs[REG_RBX as usize] as i32);
                Ok(false)
            }
            4 => {
                // i386 write(fd, buf, count)
                let fd = state.regs[REG_RBX as usize] as i32;
                let buf = state.regs[REG_RCX as usize] as *const u8;
                let len = state.regs[REG_RDX as usize] as usize;
                let bytes = unsafe { std::slice::from_raw_parts(buf, len) };
                if fd == 1 || fd == 2 {
                    self.stdout_capture.extend_from_slice(bytes);
                }
                state.regs[REG_RAX as usize] = len as u64;
                Ok(true)
            }
            20 => {
                // i386 getpid
                state.regs[REG_RAX as usize] = std::process::id() as u64;
                Ok(true)
            }
            other => Err(format!("unimplemented Linux i386 int 0x80 syscall {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use a2x_core::runtime::{EngineConfig, ExecutionEngine};

    #[test]
    fn parses_minimal_elf64_x86_64() {
        let mut buf = vec![0u8; 64 + 56 + 16];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[24..32].copy_from_slice(&0x400000u64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        let ph = 64;
        buf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[ph + 8..ph + 16].copy_from_slice(&120u64.to_le_bytes());
        buf[ph + 16..ph + 24].copy_from_slice(&0x400000u64.to_le_bytes());
        buf[ph + 32..ph + 40].copy_from_slice(&16u64.to_le_bytes());
        buf[ph + 40..ph + 48].copy_from_slice(&16u64.to_le_bytes());
        buf[120] = 0xC3;
        let elf = parse_static_elf(&buf).expect("valid elf64");
        assert_eq!(elf.arch, GuestArch::X86_64);
        assert_eq!(elf.entry_va, 0x400000);
        assert_eq!(elf.flat_code[0], 0xC3);
    }

    #[test]
    fn runs_end_to_end_elf64_write_and_exit() {
        // Code @ 0x0:
        //   mov eax, 1            (B8 01 00 00 00)
        //   mov edi, 1            (BF 01 00 00 00)
        //   lea rsi, [rip + 14]   (48 8D 35 0E 00 00 00) -> points to +30
        //   mov edx, 20           (BA 14 00 00 00)
        //   syscall               (0F 05)
        //   mov eax, 60           (B8 3C 00 00 00)
        //   xor edi, edi          (31 FF)
        //   syscall               (0F 05)
        //   "Hello from a2x ELF!\n" @ +32 (offset: next_ip after lea is 17; disp=15 -> 32)
        let msg = b"Hello from a2x ELF!\n";
        let mut payload = vec![
            0xB8, 0x01, 0x00, 0x00, 0x00,
            0xBF, 0x01, 0x00, 0x00, 0x00,
            0x48, 0x8D, 0x35, 0x0F, 0x00, 0x00, 0x00,
            0xBA, 0x14, 0x00, 0x00, 0x00,
            0x0F, 0x05,
            0xB8, 0x3C, 0x00, 0x00, 0x00,
            0x31, 0xFF,
            0x0F, 0x05,
        ];
        // Adjust lea disp: next_ip after lea is 17, message starts at payload.len() = 33 -> disp = 16
        payload[13] = (payload.len() - 17) as u8;
        payload.extend_from_slice(msg);

        let mut buf = vec![0u8; 64 + 56 + payload.len()];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[24..32].copy_from_slice(&0x400000u64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        let ph = 64;
        buf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[ph + 8..ph + 16].copy_from_slice(&120u64.to_le_bytes());
        buf[ph + 16..ph + 24].copy_from_slice(&0x400000u64.to_le_bytes());
        let sz = payload.len() as u64;
        buf[ph + 32..ph + 40].copy_from_slice(&sz.to_le_bytes());
        buf[ph + 40..ph + 48].copy_from_slice(&sz.to_le_bytes());
        buf[120..120 + payload.len()].copy_from_slice(&payload);

        let mapped = MappedElf::from_bytes(&buf).expect("map elf64");
        let mut eng = ExecutionEngine::new(EngineConfig::default());
        let mut st = CpuState::new(mapped.initial_rip, false);
        st.regs[a2x_core::state::REG_RSP as usize] = mapped.initial_rsp;
        let mut handler = LinuxSyscallHandler::new();
        eng.run_with_syscalls(
            &mapped.image,
            mapped.guest_base,
            mapped.elf.arch,
            &mut st,
            &mut handler,
        )
        .expect("run elf64");
        assert_eq!(handler.exit_code, Some(0));
        assert_eq!(handler.stdout_capture, msg);
    }

    #[test]
    fn parses_elf64_symtab_func_symbols_and_stripped_fallback() {
        // Minimal stripped ELF64 (e_shoff = 0)
        let payload = [0xC3u8; 8];
        let mut stripped = vec![0u8; 64 + 56 + payload.len()];
        stripped[0..4].copy_from_slice(ELF_MAGIC);
        stripped[4] = ELFCLASS64;
        stripped[5] = 1;
        stripped[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        stripped[24..32].copy_from_slice(&0x400000u64.to_le_bytes());
        stripped[32..40].copy_from_slice(&64u64.to_le_bytes());
        stripped[54..56].copy_from_slice(&56u16.to_le_bytes());
        stripped[56..58].copy_from_slice(&1u16.to_le_bytes());
        stripped[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
        stripped[72..80].copy_from_slice(&120u64.to_le_bytes());
        stripped[80..88].copy_from_slice(&0x400000u64.to_le_bytes());
        stripped[96..104].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        stripped[104..112].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        stripped[120..120 + payload.len()].copy_from_slice(&payload);
        let mapped_stripped = MappedElf::from_bytes(&stripped).expect("map stripped");
        assert!(mapped_stripped.function_symbols().is_empty());

        // ELF64 with .symtab (section 1) -> .strtab (section 2) containing 1 STT_FUNC + 1 STT_OBJECT
        let strtab = b"\0helper\0global_var\0";
        let mut symtab = vec![0u8; 24 * 3]; // null + helper + global_var
        // entry 1: helper (STT_FUNC = 0x12) @ 0x400004, size 4
        symtab[24..28].copy_from_slice(&1u32.to_le_bytes());
        symtab[28] = 0x12;
        symtab[32..40].copy_from_slice(&0x400004u64.to_le_bytes());
        symtab[40..48].copy_from_slice(&4u64.to_le_bytes());
        // entry 2: global_var (STT_OBJECT = 0x11) @ 0x400000, size 4
        symtab[48..52].copy_from_slice(&8u32.to_le_bytes());
        symtab[52] = 0x11;
        symtab[56..64].copy_from_slice(&0x400000u64.to_le_bytes());
        symtab[64..72].copy_from_slice(&4u64.to_le_bytes());

        let mut buf = stripped;
        let sym_off = buf.len();
        buf.extend_from_slice(&symtab);
        let str_off = buf.len();
        buf.extend_from_slice(strtab);
        let sh_off = buf.len();
        buf.resize(sh_off + 64 * 3, 0);
        // Header fields
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&3u16.to_le_bytes());
        // Section 1: SHT_SYMTAB (2), link = 2, entsize = 24
        let s1 = sh_off + 64;
        buf[s1 + 4..s1 + 8].copy_from_slice(&2u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&(sym_off as u64).to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(symtab.len() as u64).to_le_bytes());
        buf[s1 + 40..s1 + 44].copy_from_slice(&2u32.to_le_bytes());
        buf[s1 + 56..s1 + 64].copy_from_slice(&24u64.to_le_bytes());
        // Section 2: SHT_STRTAB (3)
        let s2 = sh_off + 128;
        buf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[s2 + 24..s2 + 32].copy_from_slice(&(str_off as u64).to_le_bytes());
        buf[s2 + 32..s2 + 40].copy_from_slice(&(strtab.len() as u64).to_le_bytes());

        let mapped = MappedElf::from_bytes(&buf).expect("map with symtab");
        let syms = mapped.function_symbols();
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].0, "helper");
        assert_eq!(syms[0].1, mapped.guest_base + 4);
    }
}
