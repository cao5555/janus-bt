//! Static ELF64 (`EM_X86_64`) and ELF32 (`EM_386`) loader + mapped guest memory + Linux syscall handler.

use janus_core::ir::GuestArch;
use janus_core::runtime::SyscallHandler;
#[cfg(unix)]
use janus_core::state::{REG_R8, REG_R9, REG_R10};
use janus_core::state::{
    CpuState, REG_RAX, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, SENTINEL_RETURN_VA,
    SENTINEL_RETURN_VA_32,
};

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const EM_386: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PT_TLS: u32 = 7;

#[derive(Debug, Clone)]
pub struct ElfTls {
    pub memsz: u64,
    pub align: u64,
    pub data: Vec<u8>,
}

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

const R_X86_64_64: u32 = 1;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_JUMP_SLOT: u32 = 7;
const R_X86_64_RELATIVE: u32 = 8;

#[derive(Debug, Clone)]
pub struct ElfReloc {
    pub offset: u64,
    pub r_type: u32,
    pub addend: i64,
    pub sym_name: String,
    pub sym_vaddr: u64,
}

#[derive(Debug, Clone)]
pub struct LoadedElf {
    pub arch: GuestArch,
    pub entry_va: u64,
    pub base_va: u64,
    pub flat_code: Vec<u8>,
    pub segments: Vec<ElfSegment>,
    pub symbols: Vec<ElfSymbol>,
    pub relocs: Vec<ElfReloc>,
    pub plt_ranges: Vec<(u64, u64)>,
    pub tls: Option<ElfTls>,
}

/// Contiguous guest memory image buffer preferring a deterministic base VA (`0x3_0000_0000`)
/// via `mmap` (without `MAP_FIXED`) so `.januscache` / `.janusbin` bundles hit across restarts.
pub struct MappedGuestBuf {
    ptr: *mut u8,
    len: usize,
    #[cfg(unix)]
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
            #[cfg(unix)]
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
    pub tls_block: Vec<u8>,
    pub initial_rsp: u64,
    pub initial_rip: u64,
    pub initial_fs_base: u64,
    pub import_stubs: Vec<(String, u64)>,
    pub relocs_applied: usize,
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
        let mut import_stubs: Vec<(String, u64)> = Vec::new();
        let mut stub_map: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        let mut got_to_sym: std::collections::HashMap<u64, String> =
            std::collections::HashMap::new();
        let mut relocs_applied = 0usize;
        for r in &elf.relocs {
            if r.offset < min_va || r.offset.checked_add(8).is_none_or(|e| e > max_va) {
                continue;
            }
            let slot = (r.offset - min_va) as usize;
            match r.r_type {
                R_X86_64_RELATIVE => {
                    let val = guest_base.wrapping_add((r.addend as u64).wrapping_sub(min_va));
                    image[slot..slot + 8].copy_from_slice(&val.to_le_bytes());
                    relocs_applied += 1;
                }
                R_X86_64_64 => {
                    let val = if r.sym_vaddr != 0 {
                        guest_base
                            .wrapping_add(r.sym_vaddr.wrapping_sub(min_va))
                            .wrapping_add(r.addend as u64)
                    } else if matches!(r.sym_name.as_str(), "stdin" | "_IO_2_1_stdin_") {
                        0x7FFF_B200_0000_0000u64.wrapping_add(r.addend as u64)
                    } else if matches!(r.sym_name.as_str(), "stdout" | "_IO_2_1_stdout_") {
                        0x7FFF_B200_0000_0001u64.wrapping_add(r.addend as u64)
                    } else if matches!(r.sym_name.as_str(), "stderr" | "_IO_2_1_stderr_") {
                        0x7FFF_B200_0000_0002u64.wrapping_add(r.addend as u64)
                    } else if r.sym_name == "__stack_chk_guard" {
                        0x595A_A200_DEAD_BEEFu64.wrapping_add(r.addend as u64)
                    } else if !r.sym_name.is_empty() {
                        let sv = if let Some(&sv) = stub_map.get(&r.sym_name) {
                            sv
                        } else {
                            let sv = 0x7FFF_B300_0000_0000u64 + ((import_stubs.len() as u64) * 16);
                            stub_map.insert(r.sym_name.clone(), sv);
                            import_stubs.push((r.sym_name.clone(), sv));
                            sv
                        };
                        sv.wrapping_add(r.addend as u64)
                    } else {
                        continue;
                    };
                    image[slot..slot + 8].copy_from_slice(&val.to_le_bytes());
                    relocs_applied += 1;
                }
                R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT => {
                    let val = if r.sym_vaddr != 0 {
                        guest_base.wrapping_add(r.sym_vaddr.wrapping_sub(min_va))
                    } else if matches!(r.sym_name.as_str(), "stdin" | "_IO_2_1_stdin_") {
                        0x7FFF_B200_0000_0000u64
                    } else if matches!(r.sym_name.as_str(), "stdout" | "_IO_2_1_stdout_") {
                        0x7FFF_B200_0000_0001u64
                    } else if matches!(r.sym_name.as_str(), "stderr" | "_IO_2_1_stderr_") {
                        0x7FFF_B200_0000_0002u64
                    } else if r.sym_name == "__stack_chk_guard" {
                        0x595A_A200_DEAD_BEEFu64
                    } else if !r.sym_name.is_empty() {
                        got_to_sym.insert(r.offset, r.sym_name.clone());
                        if let Some(&sv) = stub_map.get(&r.sym_name) {
                            sv
                        } else {
                            let sv = 0x7FFF_B300_0000_0000u64 + ((import_stubs.len() as u64) * 16);
                            stub_map.insert(r.sym_name.clone(), sv);
                            import_stubs.push((r.sym_name.clone(), sv));
                            sv
                        }
                    } else {
                        continue;
                    };
                    image[slot..slot + 8].copy_from_slice(&val.to_le_bytes());
                    relocs_applied += 1;
                }
                _ => {}
            }
        }
        // Direct `.plt` / `.plt.sec` thunk elision: bind PLT stub VAs straight to the
        // imported symbol so `call sym@plt` intercepts as a native thunk with zero JIT overhead.
        for &(plt_start, plt_end) in &elf.plt_ranges {
            let start = plt_start.max(min_va);
            let end = plt_end.min(max_va);
            if start >= end {
                continue;
            }
            let off_s = (start - min_va) as usize;
            let off_e = (end - min_va) as usize;
            let buf = &image[off_s..off_e];
            let mut i = 0usize;
            while i + 6 <= buf.len() {
                if i + 10 <= buf.len()
                    && buf[i] == 0xF3
                    && buf[i + 1] == 0x0F
                    && buf[i + 2] == 0x1E
                    && buf[i + 3] == 0xFA
                    && buf[i + 4] == 0xFF
                    && buf[i + 5] == 0x25
                {
                    let rel32 = i32::from_le_bytes(buf[i + 6..i + 10].try_into().unwrap());
                    let stub_va = start + i as u64;
                    let target_got = stub_va.wrapping_add(10).wrapping_add(rel32 as i64 as u64);
                    if let Some(sym_name) = got_to_sym.get(&target_got) {
                        import_stubs.push((sym_name.clone(), guest_base + (stub_va - min_va)));
                    }
                    i += 10;
                    continue;
                }
                if buf[i] == 0xFF && buf[i + 1] == 0x25 {
                    let rel32 = i32::from_le_bytes(buf[i + 2..i + 6].try_into().unwrap());
                    let stub_va = start + i as u64;
                    let target_got = stub_va.wrapping_add(6).wrapping_add(rel32 as i64 as u64);
                    if let Some(sym_name) = got_to_sym.get(&target_got) {
                        import_stubs.push((sym_name.clone(), guest_base + (stub_va - min_va)));
                    }
                    i += 6;
                    continue;
                }
                i += 1;
            }
        }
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
        let (tls_block, initial_fs_base) = if let Some(tls) = &elf.tls {
            if elf.arch == GuestArch::X86_64 && tls.memsz > 0 {
                // x86_64 Variant-II TLS: .tdata/.tbss live at [tcb - tls_size, tcb),
                // and *(u64*)tcb == tcb (self-pointer for %fs:0).
                let align = (tls.align as usize).max(16).next_power_of_two();
                let memsz = tls.memsz as usize;
                let tls_size = (memsz + align - 1) & !(align - 1);
                let mut buf = vec![0u8; tls_size + 64 + align];
                let base = buf.as_ptr() as usize;
                let min_tcb = base + tls_size;
                let tcb_addr = (min_tcb + align - 1) & !(align - 1);
                let tcb_off = tcb_addr - base;
                let copy_len = tls.data.len().min(memsz);
                if copy_len > 0 {
                    let start = tcb_off - tls_size;
                    buf[start..start + copy_len].copy_from_slice(&tls.data[..copy_len]);
                }
                buf[tcb_off..tcb_off + 8].copy_from_slice(&(tcb_addr as u64).to_le_bytes());
                (buf, tcb_addr as u64)
            } else {
                (Vec::new(), 0)
            }
        } else {
            (Vec::new(), 0)
        };
        Ok(Self {
            elf,
            guest_base,
            image,
            stack,
            tls_block,
            initial_rsp,
            initial_rip,
            initial_fs_base,
            import_stubs,
            relocs_applied,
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

    /// Return all thunk-bindable symbols (in-image `STT_FUNC` symbols + dynamic `.rela.plt`/`.rela.dyn` stubs).
    pub fn all_thunk_symbols(&self) -> Vec<(String, u64)> {
        let mut out = self.function_symbols();
        out.extend(self.import_stubs.iter().cloned());
        out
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
    let mut tls: Option<ElfTls> = None;
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        if off + 56 > data.len() {
            break;
        }
        let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if p_type == PT_TLS {
            let p_offset = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize;
            let p_filesz = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap()) as usize;
            let p_memsz = u64::from_le_bytes(data[off + 40..off + 48].try_into().unwrap());
            let p_align = u64::from_le_bytes(data[off + 48..off + 56].try_into().unwrap()).max(1);
            if p_filesz > 0 && p_offset.checked_add(p_filesz).is_none_or(|e| e > data.len()) {
                return Err("ELF64 PT_TLS out of bounds".to_string());
            }
            let tls_data = if p_filesz > 0 {
                data[p_offset..p_offset + p_filesz].to_vec()
            } else {
                Vec::new()
            };
            tls = Some(ElfTls {
                memsz: p_memsz,
                align: p_align,
                data: tls_data,
            });
            continue;
        }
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
    let relocs = parse_elf64_relocs(data);
    let plt_ranges = parse_elf64_plt_ranges(data);
    build_loaded(GuestArch::X86_64, entry_va, segments, symbols, relocs, plt_ranges, tls)
}

fn parse_elf64_plt_ranges(data: &[u8]) -> Vec<(u64, u64)> {
    if data.len() < 64 {
        return Vec::new();
    }
    let shoff = u64::from_le_bytes(data[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(data[58..60].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes(data[60..62].try_into().unwrap()) as usize;
    let shstrndx = u16::from_le_bytes(data[62..64].try_into().unwrap()) as usize;
    if shoff == 0 || shnum == 0 || shentsize < 64 || shstrndx >= shnum {
        return Vec::new();
    }
    let Some(str_sh) = shoff.checked_add(shstrndx.saturating_mul(shentsize)) else {
        return Vec::new();
    };
    if str_sh + 64 > data.len() {
        return Vec::new();
    }
    let shstr_off = u64::from_le_bytes(data[str_sh + 24..str_sh + 32].try_into().unwrap()) as usize;
    let shstr_size = u64::from_le_bytes(data[str_sh + 32..str_sh + 40].try_into().unwrap()) as usize;
    let Some(shstr_end) = shstr_off.checked_add(shstr_size) else {
        return Vec::new();
    };
    if shstr_end > data.len() {
        return Vec::new();
    }
    let shstr = &data[shstr_off..shstr_end];
    let mut out = Vec::new();
    for i in 0..shnum {
        let Some(off) = shoff.checked_add(i.saturating_mul(shentsize)) else {
            break;
        };
        if off + 64 > data.len() {
            break;
        }
        let sh_name = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let sh_flags = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap());
        let sh_addr = u64::from_le_bytes(data[off + 16..off + 24].try_into().unwrap());
        let sh_size = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap());
        if (sh_flags & 0x4) == 0 || sh_size == 0 {
            continue;
        }
        let name = read_cstr(shstr, sh_name);
        if matches!(name.as_str(), ".plt" | ".plt.sec" | ".plt.got") {
            out.push((sh_addr, sh_addr.saturating_add(sh_size)));
        }
    }
    out
}

fn parse_elf64_relocs(data: &[u8]) -> Vec<ElfReloc> {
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
    let mut out = Vec::new();
    for &(sh_type, sh_offset, sh_size, sh_link, sh_entsize) in &secs {
        if sh_type != 4 {
            // SHT_RELA
            continue;
        }
        if sh_entsize < 24 {
            continue;
        }
        let Some(rel_end) = sh_offset.checked_add(sh_size) else {
            continue;
        };
        if rel_end > data.len() {
            continue;
        }
        let (sym_off, sym_size, str_idx, sym_entsz) = if sh_link < secs.len() {
            let s = secs[sh_link];
            (s.1, s.2, s.3, s.4.max(24))
        } else {
            (0, 0, usize::MAX, 24)
        };
        let strtab: &[u8] = if str_idx < secs.len() {
            let (_, soff, ssz, _, _) = secs[str_idx];
            match soff.checked_add(ssz) {
                Some(send) if send <= data.len() => &data[soff..send],
                _ => &[],
            }
        } else {
            &[]
        };
        let mut pos = sh_offset;
        while pos + 24 <= rel_end {
            let r_offset = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
            let r_info = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap());
            let r_addend = i64::from_le_bytes(data[pos + 16..pos + 24].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let mut sym_name = String::new();
            let mut sym_vaddr = 0u64;
            if r_sym != 0 && sym_size >= 24 {
                if let Some(spos) = sym_off.checked_add(r_sym.saturating_mul(sym_entsz)) {
                    if spos + 24 <= sym_off.saturating_add(sym_size) && spos + 24 <= data.len() {
                        let st_name =
                            u32::from_le_bytes(data[spos..spos + 4].try_into().unwrap()) as usize;
                        sym_vaddr =
                            u64::from_le_bytes(data[spos + 8..spos + 16].try_into().unwrap());
                        sym_name = read_cstr(strtab, st_name);
                    }
                }
            }
            out.push(ElfReloc {
                offset: r_offset,
                r_type,
                addend: r_addend,
                sym_name,
                sym_vaddr,
            });
            pos += sh_entsize;
        }
    }
    out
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
    build_loaded(GuestArch::I386, entry_va, segments, symbols, Vec::new(), Vec::new(), None)
}

fn build_loaded(
    arch: GuestArch,
    entry_va: u64,
    segments: Vec<ElfSegment>,
    symbols: Vec<ElfSymbol>,
    relocs: Vec<ElfReloc>,
    plt_ranges: Vec<(u64, u64)>,
    tls: Option<ElfTls>,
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
        relocs,
        plt_ranges,
        tls,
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
                #[cfg(unix)]
                {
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
                }
                #[cfg(windows)]
                {
                    extern "system" {
                        fn VirtualAlloc(
                            lp_address: *mut u8,
                            dw_size: usize,
                            fl_allocation_type: u32,
                            fl_protect: u32,
                        ) -> *mut u8;
                    }
                    const MEM_COMMIT_RESERVE: u32 = 0x3000;
                    const PAGE_READWRITE: u32 = 0x04;
                    let len = state.regs[REG_RSI as usize] as usize;
                    let p = unsafe {
                        VirtualAlloc(std::ptr::null_mut(), len.max(4096), MEM_COMMIT_RESERVE, PAGE_READWRITE)
                    };
                    state.regs[REG_RAX as usize] = if p.is_null() {
                        (-12i64) as u64 // -ENOMEM
                    } else {
                        p as u64
                    };
                }
                #[cfg(not(any(unix, windows)))]
                {
                    state.regs[REG_RAX as usize] = (-38i64) as u64; // -ENOSYS
                }
                Ok(true)
            }
            10 => {
                // mprotect(addr, len, prot)
                #[cfg(unix)]
                {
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
                }
                #[cfg(windows)]
                {
                    state.regs[REG_RAX as usize] = 0;
                }
                #[cfg(not(any(unix, windows)))]
                {
                    state.regs[REG_RAX as usize] = (-38i64) as u64; // -ENOSYS
                }
                Ok(true)
            }
            11 => {
                // munmap(addr, len)
                #[cfg(unix)]
                {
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
                }
                #[cfg(windows)]
                {
                    extern "system" {
                        fn VirtualFree(
                            lp_address: *mut u8,
                            dw_size: usize,
                            dw_free_type: u32,
                        ) -> i32;
                    }
                    const MEM_RELEASE: u32 = 0x8000;
                    let ok = unsafe {
                        VirtualFree(state.regs[REG_RDI as usize] as *mut u8, 0, MEM_RELEASE)
                    };
                    state.regs[REG_RAX as usize] = if ok != 0 { 0 } else { (-22i64) as u64 };
                }
                #[cfg(not(any(unix, windows)))]
                {
                    state.regs[REG_RAX as usize] = (-38i64) as u64; // -ENOSYS
                }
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
                            (65, b"janus".as_slice()),
                            (130, b"6.1.0-janus".as_slice()),
                            (195, b"#1 SMP janus".as_slice()),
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
                if !buf.is_null() && len > 0 {
                    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len) };
                    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                        use std::io::Read;
                        filled = f.read(slice).unwrap_or(0);
                    }
                    if filled < len {
                        // Portable SplitMix64 fallback (e.g. Windows host without /dev/urandom).
                        let mut z = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_nanos() as u64
                            ^ (buf as usize as u64);
                        for chunk in slice[filled..].chunks_mut(8) {
                            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                            let mut x = z;
                            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                            x ^= x >> 31;
                            let bytes = x.to_le_bytes();
                            chunk.copy_from_slice(&bytes[..chunk.len()]);
                        }
                        filled = len;
                    }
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
    #[cfg(target_arch = "aarch64")]
    use janus_core::runtime::{EngineConfig, ExecutionEngine};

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
    #[cfg(target_arch = "aarch64")]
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
        //   "Hey from Janus ELF!\n" @ +32 (offset: next_ip after lea is 17; disp=15 -> 32)
        let msg = b"Hey from Janus ELF!\n";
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
        st.regs[janus_core::state::REG_RSP as usize] = mapped.initial_rsp;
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

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn runs_dynamic_pie_elf64_with_rela_plt_and_sysv_thunks() {
        // Code layout @ 0x0 (mapped at guest_base):
        //   0x00: mov edi, 16                  (BF 10 00 00 00) -> 5B
        //   0x05: call qword ptr [rip + 0x55]  (FF 15 55 00 00 00) -> GOT[0] malloc @ 0x60
        //   0x0B: mov r12, rax                 (49 89 C4) -> 3B
        //   0x0E: mov rdi, r12                 (4C 89 E7) -> 3B
        //   0x11: lea rsi, [rip + 0x68]        (48 8D 35 68 00 00 00) -> data @ 0x80
        //   0x18: mov edx, 4                   (BA 04 00 00 00) -> 5B
        //   0x1D: call qword ptr [rip + 0x45]  (FF 15 45 00 00 00) -> GOT[1] memcpy @ 0x68
        //   0x23: mov rbx, [r12]               (4D 8B 2C 24 -> r13) -> use 41 8B 1C 24 (mov ebx, [r12]) -> 4B
        //   0x27: mov rdi, r12                 (4C 89 E7) -> 3B
        //   0x2A: call qword ptr [rip + 0x40]  (FF 15 40 00 00 00) -> GOT[2] free @ 0x70
        //   0x30: mov eax, 60                  (B8 3C 00 00 00) -> 5B
        //   0x35: mov edi, ebx                 (89 DF) -> 2B
        //   0x37: syscall                      (0F 05) -> 2B
        // GOT @ 0x60: [malloc, memcpy, free, rel_ptr] (32B)
        // Data @ 0x80: 42u32
        let mut payload = vec![0u8; 0x90];
        let code: Vec<u8> = vec![
            0xBF, 0x10, 0x00, 0x00, 0x00,
            0xFF, 0x15, 0x55, 0x00, 0x00, 0x00,
            0x49, 0x89, 0xC4,
            0x4C, 0x89, 0xE7,
            0x48, 0x8D, 0x35, 0x68, 0x00, 0x00, 0x00,
            0xBA, 0x04, 0x00, 0x00, 0x00,
            0xFF, 0x15, 0x45, 0x00, 0x00, 0x00,
            0x41, 0x8B, 0x1C, 0x24,
            0x4C, 0x89, 0xE7,
            0xFF, 0x15, 0x40, 0x00, 0x00, 0x00,
            0xB8, 0x3C, 0x00, 0x00, 0x00,
            0x89, 0xDF,
            0x0F, 0x05,
        ];
        payload[..code.len()].copy_from_slice(&code);
        payload[0x80..0x84].copy_from_slice(&42u32.to_le_bytes());

        // Verify exact RIP-rel displacements:
        //  0x0B + 0x55 = 0x60; 0x18 + 0x68 = 0x80; 0x23 + 0x45 = 0x68; 0x30 + 0x40 = 0x70
        let dynstr = b"\0malloc\0memcpy\0free\0";
        let mut dynsym = vec![0u8; 24 * 4]; // null, malloc, memcpy, free
        for (idx, name_off) in [(1usize, 1u32), (2, 8), (3, 15)] {
            let o = idx * 24;
            dynsym[o..o + 4].copy_from_slice(&name_off.to_le_bytes());
            dynsym[o + 4] = 0x12; // STB_GLOBAL | STT_FUNC (SHN_UNDEF)
        }
        let mut rela = vec![0u8; 24 * 4];
        // GOT[0] -> malloc, GOT[1] -> memcpy, GOT[2] -> free
        for (idx, sym_idx) in [(0usize, 1u64), (1, 2), (2, 3)] {
            let o = idx * 24;
            rela[o..o + 8].copy_from_slice(&((0x60 + idx * 8) as u64).to_le_bytes());
            let r_info = (sym_idx << 32) | (R_X86_64_JUMP_SLOT as u64);
            rela[o + 8..o + 16].copy_from_slice(&r_info.to_le_bytes());
        }
        // GOT[3] -> R_X86_64_RELATIVE -> 0x80
        let r3 = 3 * 24;
        rela[r3..r3 + 8].copy_from_slice(&0x78u64.to_le_bytes());
        rela[r3 + 8..r3 + 16].copy_from_slice(&(R_X86_64_RELATIVE as u64).to_le_bytes());
        rela[r3 + 16..r3 + 24].copy_from_slice(&0x80i64.to_le_bytes());

        let mut buf = vec![0u8; 64 + 56 + payload.len()];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[24..32].copy_from_slice(&0u64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[72..80].copy_from_slice(&120u64.to_le_bytes());
        buf[80..88].copy_from_slice(&0u64.to_le_bytes());
        buf[96..104].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[104..112].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[120..120 + payload.len()].copy_from_slice(&payload);

        let dynsym_off = buf.len();
        buf.extend_from_slice(&dynsym);
        let dynstr_off = buf.len();
        buf.extend_from_slice(dynstr);
        let rela_off = buf.len();
        buf.extend_from_slice(&rela);
        let sh_off = buf.len();
        buf.resize(sh_off + 64 * 4, 0);
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&4u16.to_le_bytes());
        // Sec 1: SHT_DYNSYM (11), link = 2, entsize = 24
        let s1 = sh_off + 64;
        buf[s1 + 4..s1 + 8].copy_from_slice(&11u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&(dynsym_off as u64).to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(dynsym.len() as u64).to_le_bytes());
        buf[s1 + 40..s1 + 44].copy_from_slice(&2u32.to_le_bytes());
        buf[s1 + 56..s1 + 64].copy_from_slice(&24u64.to_le_bytes());
        // Sec 2: SHT_STRTAB (3)
        let s2 = sh_off + 128;
        buf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[s2 + 24..s2 + 32].copy_from_slice(&(dynstr_off as u64).to_le_bytes());
        buf[s2 + 32..s2 + 40].copy_from_slice(&(dynstr.len() as u64).to_le_bytes());
        // Sec 3: SHT_RELA (4), link = 1, entsize = 24
        let s3 = sh_off + 192;
        buf[s3 + 4..s3 + 8].copy_from_slice(&4u32.to_le_bytes());
        buf[s3 + 24..s3 + 32].copy_from_slice(&(rela_off as u64).to_le_bytes());
        buf[s3 + 32..s3 + 40].copy_from_slice(&(rela.len() as u64).to_le_bytes());
        buf[s3 + 40..s3 + 44].copy_from_slice(&1u32.to_le_bytes());
        buf[s3 + 56..s3 + 64].copy_from_slice(&24u64.to_le_bytes());

        let mapped = MappedElf::from_bytes(&buf).expect("map dynamic pie elf64");
        assert_eq!(mapped.relocs_applied, 4);
        assert_eq!(mapped.import_stubs.len(), 3);
        let rel_ptr = u64::from_le_bytes(mapped.image[0x78..0x80].try_into().unwrap());
        assert_eq!(rel_ptr, mapped.guest_base + 0x80);

        let mut eng = ExecutionEngine::new(EngineConfig::default());
        let bound = janus_thunk::sysv_x86_64::bind_sysv_x86_64_thunks(
            &mut eng,
            &mapped.all_thunk_symbols(),
        );
        assert_eq!(bound, 3);

        let mut st = CpuState::new(mapped.initial_rip, false);
        st.regs[janus_core::state::REG_RSP as usize] = mapped.initial_rsp;
        let mut handler = LinuxSyscallHandler::new();
        eng.run_with_syscalls(
            &mapped.image,
            mapped.guest_base,
            mapped.elf.arch,
            &mut st,
            &mut handler,
        )
        .expect("run dynamic pie elf64");
        assert_eq!(handler.exit_code, Some(42));
        assert_eq!(eng.native_thunk_hits, 3);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn direct_plt_elision_binds_endbr64_and_classic_plt_stubs() {
        // Image layout @ 0x0:
        //   0x00: call 0x20 (strlen@plt classic)   (E8 1B 00 00 00) -> 5B
        //   0x05: mov edi, eax                     (89 C7) -> 2B
        //   0x07: call 0x30 (abs@plt.sec endbr64)  (E8 24 00 00 00) -> 5B
        //   0x0C: mov edi, eax                     (89 C7) -> 2B
        //   0x0E: mov eax, 60                      (B8 3C 00 00 00) -> 5B
        //   0x13: syscall                          (0F 05) -> 2B
        //   0x20 (.plt):     ff 25 3a 00 00 00     -> GOT @ 0x60 (strlen)
        //   0x30 (.plt.sec): f3 0f 1e fa ff 25 2e 00 00 00 -> GOT @ 0x68 (abs)
        //   0x70: "hello\0"
        let mut payload = vec![0u8; 0x80];
        let entry: Vec<u8> = vec![
            0x48, 0x8D, 0x3D, 0x69, 0x00, 0x00, 0x00, // 0x00: lea rdi, [rip+0x69] -> 0x70
            0xE8, 0x14, 0x00, 0x00, 0x00,             // 0x07: call 0x20 (strlen@plt)
            0x89, 0xC7,                               // 0x0C: mov edi, eax (5)
            0xF7, 0xDF,                               // 0x0E: neg edi (-5)
            0xE8, 0x1B, 0x00, 0x00, 0x00,             // 0x10: call 0x30 (abs@plt.sec)
            0x89, 0xC7,                               // 0x15: mov edi, eax (5)
            0xB8, 0x3C, 0x00, 0x00, 0x00,             // 0x17: mov eax, 60
            0x0F, 0x05,                               // 0x1C: syscall
        ];
        payload[..entry.len()].copy_from_slice(&entry);
        // .plt stub @ 0x20: jmp [rip + 0x3A] -> 0x60
        payload[0x20..0x26].copy_from_slice(&[0xFF, 0x25, 0x3A, 0x00, 0x00, 0x00]);
        // .plt.sec stub @ 0x30: endbr64; jmp [rip + 0x2E] -> 0x68
        payload[0x30..0x3A].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x25, 0x2E, 0x00, 0x00, 0x00]);
        payload[0x70..0x76].copy_from_slice(b"hello\0");

        let dynstr = b"\0strlen\0abs\0";
        let mut dynsym = vec![0u8; 24 * 3];
        dynsym[24..28].copy_from_slice(&1u32.to_le_bytes());
        dynsym[28] = 0x12;
        dynsym[48..52].copy_from_slice(&8u32.to_le_bytes());
        dynsym[52] = 0x12;

        let mut rela = vec![0u8; 24 * 2];
        rela[0..8].copy_from_slice(&0x60u64.to_le_bytes());
        rela[8..16].copy_from_slice(&((1u64 << 32) | (R_X86_64_JUMP_SLOT as u64)).to_le_bytes());
        rela[24..32].copy_from_slice(&0x68u64.to_le_bytes());
        rela[32..40].copy_from_slice(&((2u64 << 32) | (R_X86_64_JUMP_SLOT as u64)).to_le_bytes());

        let shstr = b"\0.dynsym\0.dynstr\0.rela.plt\0.plt\0.plt.sec\0.shstrtab\0";
        let mut buf = vec![0u8; 64 + 56 + payload.len()];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[16..18].copy_from_slice(&3u16.to_le_bytes());
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[72..80].copy_from_slice(&120u64.to_le_bytes());
        buf[96..104].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[104..112].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[120..120 + payload.len()].copy_from_slice(&payload);

        let dynsym_off = buf.len();
        buf.extend_from_slice(&dynsym);
        let dynstr_off = buf.len();
        buf.extend_from_slice(dynstr);
        let rela_off = buf.len();
        buf.extend_from_slice(&rela);
        let shstr_off = buf.len();
        buf.extend_from_slice(shstr);
        let sh_off = buf.len();
        buf.resize(sh_off + 64 * 7, 0);
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&7u16.to_le_bytes());
        buf[62..64].copy_from_slice(&6u16.to_le_bytes()); // shstrndx = 6

        // Sec 1: .dynsym
        let s1 = sh_off + 64;
        buf[s1 + 4..s1 + 8].copy_from_slice(&11u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&(dynsym_off as u64).to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(dynsym.len() as u64).to_le_bytes());
        buf[s1 + 40..s1 + 44].copy_from_slice(&2u32.to_le_bytes());
        buf[s1 + 56..s1 + 64].copy_from_slice(&24u64.to_le_bytes());
        // Sec 2: .dynstr
        let s2 = sh_off + 128;
        buf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[s2 + 24..s2 + 32].copy_from_slice(&(dynstr_off as u64).to_le_bytes());
        buf[s2 + 32..s2 + 40].copy_from_slice(&(dynstr.len() as u64).to_le_bytes());
        // Sec 3: .rela.plt
        let s3 = sh_off + 192;
        buf[s3 + 4..s3 + 8].copy_from_slice(&4u32.to_le_bytes());
        buf[s3 + 24..s3 + 32].copy_from_slice(&(rela_off as u64).to_le_bytes());
        buf[s3 + 32..s3 + 40].copy_from_slice(&(rela.len() as u64).to_le_bytes());
        buf[s3 + 40..s3 + 44].copy_from_slice(&1u32.to_le_bytes());
        buf[s3 + 56..s3 + 64].copy_from_slice(&24u64.to_le_bytes());
        // Sec 4: .plt (name off 27, flags = 0x6 SHF_ALLOC|SHF_EXECINSTR, addr 0x20, size 0x10)
        let s4 = sh_off + 256;
        buf[s4..s4 + 4].copy_from_slice(&27u32.to_le_bytes());
        buf[s4 + 4..s4 + 8].copy_from_slice(&1u32.to_le_bytes());
        buf[s4 + 8..s4 + 16].copy_from_slice(&6u64.to_le_bytes());
        buf[s4 + 16..s4 + 24].copy_from_slice(&0x20u64.to_le_bytes());
        buf[s4 + 32..s4 + 40].copy_from_slice(&0x10u64.to_le_bytes());
        // Sec 5: .plt.sec (name off 32, flags = 0x6, addr 0x30, size 0x10)
        let s5 = sh_off + 320;
        buf[s5..s5 + 4].copy_from_slice(&32u32.to_le_bytes());
        buf[s5 + 4..s5 + 8].copy_from_slice(&1u32.to_le_bytes());
        buf[s5 + 8..s5 + 16].copy_from_slice(&6u64.to_le_bytes());
        buf[s5 + 16..s5 + 24].copy_from_slice(&0x30u64.to_le_bytes());
        buf[s5 + 32..s5 + 40].copy_from_slice(&0x10u64.to_le_bytes());
        // Sec 6: .shstrtab
        let s6 = sh_off + 384;
        buf[s6 + 4..s6 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[s6 + 24..s6 + 32].copy_from_slice(&(shstr_off as u64).to_le_bytes());
        buf[s6 + 32..s6 + 40].copy_from_slice(&(shstr.len() as u64).to_le_bytes());

        let mapped = MappedElf::from_bytes(&buf).expect("map plt elf64");
        assert_eq!(mapped.elf.plt_ranges.len(), 2);
        let syms = mapped.all_thunk_symbols();
        assert!(syms.iter().any(|(n, va)| n == "strlen" && *va == mapped.guest_base + 0x20));
        assert!(syms.iter().any(|(n, va)| n == "abs" && *va == mapped.guest_base + 0x30));

        let mut eng = ExecutionEngine::new(EngineConfig::default());
        let bound = janus_thunk::sysv_x86_64::bind_sysv_x86_64_thunks(&mut eng, &syms);
        assert_eq!(bound, 4); // 2 GOT stubs + 2 direct PLT stubs

        let mut st = CpuState::new(mapped.initial_rip, false);
        st.regs[janus_core::state::REG_RSP as usize] = mapped.initial_rsp;
        let mut handler = LinuxSyscallHandler::new();
        eng.run_with_syscalls(
            &mapped.image,
            mapped.guest_base,
            mapped.elf.arch,
            &mut st,
            &mut handler,
        )
        .expect("run direct plt elision");
        assert_eq!(handler.exit_code, Some(5));
        assert_eq!(eng.native_thunk_hits, 2);
        // Inline BL thunk trampolines keep entry + both post-PLT continuations in 1 single region!
        assert_eq!(eng.region_count(), 1);
    }

    #[test]
    fn relocates_external_r_x86_64_64_to_shared_import_stub() {
        // Synthetic dynamic PIE ELF64 with:
        // - R_X86_64_64 @ 0x20 -> external `malloc` (sym_vaddr=0, addend=0) e.g. cJSON global_hooks
        // - R_X86_64_JUMP_SLOT @ 0x28 -> external `malloc` (must share exact same stub VA!)
        // - R_X86_64_64 @ 0x30 -> external `free` (sym_vaddr=0, addend=0)
        let mut payload = vec![0u8; 0x40];
        payload[0] = 0xC3;

        let dynstr = b"\0malloc\0free\0";
        let mut dynsym = vec![0u8; 24 * 3]; // null, malloc, free
        dynsym[24..28].copy_from_slice(&1u32.to_le_bytes());
        dynsym[28] = 0x12; // STB_GLOBAL | STT_FUNC (SHN_UNDEF, st_value=0)
        dynsym[48..52].copy_from_slice(&8u32.to_le_bytes());
        dynsym[52] = 0x12;

        let mut rela = vec![0u8; 24 * 3];
        // Entry 0: R_X86_64_64 @ 0x20 -> malloc (sym 1)
        rela[0..8].copy_from_slice(&0x20u64.to_le_bytes());
        rela[8..16].copy_from_slice(&((1u64 << 32) | (R_X86_64_64 as u64)).to_le_bytes());
        // Entry 1: R_X86_64_JUMP_SLOT @ 0x28 -> malloc (sym 1)
        rela[24..32].copy_from_slice(&0x28u64.to_le_bytes());
        rela[32..40].copy_from_slice(&((1u64 << 32) | (R_X86_64_JUMP_SLOT as u64)).to_le_bytes());
        // Entry 2: R_X86_64_64 @ 0x30 -> free (sym 2)
        rela[48..56].copy_from_slice(&0x30u64.to_le_bytes());
        rela[56..64].copy_from_slice(&((2u64 << 32) | (R_X86_64_64 as u64)).to_le_bytes());

        let mut buf = vec![0u8; 64 + 56 + payload.len()];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[72..80].copy_from_slice(&120u64.to_le_bytes());
        buf[96..104].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[104..112].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[120..120 + payload.len()].copy_from_slice(&payload);

        let dynsym_off = buf.len();
        buf.extend_from_slice(&dynsym);
        let dynstr_off = buf.len();
        buf.extend_from_slice(dynstr);
        let rela_off = buf.len();
        buf.extend_from_slice(&rela);
        let sh_off = buf.len();
        buf.resize(sh_off + 64 * 4, 0);
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&4u16.to_le_bytes());
        // Sec 1: SHT_DYNSYM (11), link = 2, entsize = 24
        let s1 = sh_off + 64;
        buf[s1 + 4..s1 + 8].copy_from_slice(&11u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&(dynsym_off as u64).to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(dynsym.len() as u64).to_le_bytes());
        buf[s1 + 40..s1 + 44].copy_from_slice(&2u32.to_le_bytes());
        buf[s1 + 56..s1 + 64].copy_from_slice(&24u64.to_le_bytes());
        // Sec 2: SHT_STRTAB (3)
        let s2 = sh_off + 128;
        buf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[s2 + 24..s2 + 32].copy_from_slice(&(dynstr_off as u64).to_le_bytes());
        buf[s2 + 32..s2 + 40].copy_from_slice(&(dynstr.len() as u64).to_le_bytes());
        // Sec 3: SHT_RELA (4), link = 1, entsize = 24
        let s3 = sh_off + 192;
        buf[s3 + 4..s3 + 8].copy_from_slice(&4u32.to_le_bytes());
        buf[s3 + 24..s3 + 32].copy_from_slice(&(rela_off as u64).to_le_bytes());
        buf[s3 + 32..s3 + 40].copy_from_slice(&(rela.len() as u64).to_le_bytes());
        buf[s3 + 40..s3 + 44].copy_from_slice(&1u32.to_le_bytes());
        buf[s3 + 56..s3 + 64].copy_from_slice(&24u64.to_le_bytes());

        let mapped = MappedElf::from_bytes(&buf).expect("map elf with external R_X86_64_64");
        assert_eq!(mapped.relocs_applied, 3);
        let malloc_data_ptr = u64::from_le_bytes(mapped.image[0x20..0x28].try_into().unwrap());
        let malloc_got_ptr = u64::from_le_bytes(mapped.image[0x28..0x30].try_into().unwrap());
        let free_data_ptr = u64::from_le_bytes(mapped.image[0x30..0x38].try_into().unwrap());
        assert_ne!(malloc_data_ptr, 0);
        assert_eq!(
            malloc_data_ptr, malloc_got_ptr,
            "&malloc (R_X86_64_64) must equal malloc@GOT (R_X86_64_JUMP_SLOT)"
        );
        assert_ne!(free_data_ptr, 0);
        assert_ne!(free_data_ptr, malloc_data_ptr);

        let syms = mapped.all_thunk_symbols();
        assert!(syms.iter().any(|(n, va)| n == "malloc" && *va == malloc_data_ptr));
        assert!(syms.iter().any(|(n, va)| n == "free" && *va == free_data_ptr));
    }

    #[test]
    fn initializes_x86_64_variant2_pt_tls_and_fs_base() {
        // ELF64 with 2 program headers: PT_LOAD (code) + PT_TLS (8B .tdata + 24B .tbss = 32B, align=16)
        let tdata = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let payload = [0xC3u8; 8];
        let code_off = 64 + 56 * 2;
        let tdata_off = code_off + payload.len();
        let mut buf = vec![0u8; tdata_off + tdata.len()];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1;
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[24..32].copy_from_slice(&0x400000u64.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&2u16.to_le_bytes());
        // PH 0: PT_LOAD
        let ph0 = 64;
        buf[ph0..ph0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[ph0 + 8..ph0 + 16].copy_from_slice(&(code_off as u64).to_le_bytes());
        buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x400000u64.to_le_bytes());
        buf[ph0 + 32..ph0 + 40].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        buf[ph0 + 40..ph0 + 48].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        // PH 1: PT_TLS (filesz=8, memsz=32, align=16)
        let ph1 = 64 + 56;
        buf[ph1..ph1 + 4].copy_from_slice(&PT_TLS.to_le_bytes());
        buf[ph1 + 8..ph1 + 16].copy_from_slice(&(tdata_off as u64).to_le_bytes());
        buf[ph1 + 32..ph1 + 40].copy_from_slice(&(tdata.len() as u64).to_le_bytes());
        buf[ph1 + 40..ph1 + 48].copy_from_slice(&32u64.to_le_bytes());
        buf[ph1 + 48..ph1 + 56].copy_from_slice(&16u64.to_le_bytes());
        buf[code_off..code_off + payload.len()].copy_from_slice(&payload);
        buf[tdata_off..tdata_off + tdata.len()].copy_from_slice(&tdata);

        let mapped = MappedElf::from_bytes(&buf).expect("map elf with PT_TLS");
        let tls = mapped.elf.tls.as_ref().expect("PT_TLS parsed");
        assert_eq!(tls.memsz, 32);
        assert_eq!(tls.align, 16);
        assert_eq!(tls.data, tdata);

        let tcb = mapped.initial_fs_base;
        assert_ne!(tcb, 0);
        assert_eq!(tcb & 15, 0, "TCB must be 16-byte aligned");
        unsafe {
            // Self-pointer at %fs:0
            assert_eq!((tcb as *const u64).read(), tcb);
            // .tdata at tcb - 32
            let got_tdata = std::slice::from_raw_parts((tcb - 32) as *const u8, 8);
            assert_eq!(got_tdata, &tdata);
            // .tbss at tcb - 24 .. tcb is zeroed
            let got_tbss = std::slice::from_raw_parts((tcb - 24) as *const u8, 24);
            assert!(got_tbss.iter().all(|&b| b == 0));
        }
    }
}
