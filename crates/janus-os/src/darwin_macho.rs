//! Zero-dependency Darwin Mach-O 64-bit (`MH_MAGIC_64` + Universal Fat) loader &
//! 4 KiB-aligned memory mapper (`MappedMachO`) for `arm64`/`arm64e` guests.

use janus_core::ir::GuestArch;
use janus_core::runtime::EngineConfig;
#[cfg(not(target_arch = "x86_64"))]
use janus_core::runtime::ExecutionEngine;
use janus_core::runtime::X86_64Runtime;
use janus_core::backend::X86HostAbi;
#[cfg(not(target_arch = "x86_64"))]
use janus_core::state::{EXIT_BRANCH, EXIT_HALT, EXIT_RETURN, REG_RDI, REG_RSP};
use janus_core::state::{CpuState, SENTINEL_RETURN_VA};
use janus_thunk::darwin_arm64::{DARWIN_FAKE_STDERR, DARWIN_FAKE_STDOUT};
use std::collections::HashMap;

const MH_MAGIC_64: u32 = 0xFEED_FACF;
const FAT_MAGIC_BE: u32 = 0xCAFE_BABE;
const FAT_CIGAM_LE: u32 = 0xBEBA_FECA;

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64E: u32 = 2;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0B;
const LC_UNIXTHREAD: u32 = 0x05;
const LC_LOAD_DYLIB: u32 = 0x0C;
const LC_MAIN: u32 = 0x8000_0028;

const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x06;
const S_LAZY_SYMBOL_POINTERS: u32 = 0x07;
const S_SYMBOL_STUBS: u32 = 0x08;
const INDIRECT_SYMBOL_LOCAL: u32 = 0x8000_0000;
const INDIRECT_SYMBOL_ABS: u32 = 0x4000_0000;

pub fn detect_macho_magic(data: &[u8]) -> Option<&'static str> {
    if data.len() < 4 {
        return None;
    }
    let m = u32::from_le_bytes(data[0..4].try_into().ok()?);
    match m {
        MH_MAGIC_64 => Some("Mach-O 64-bit (MH_MAGIC_64)"),
        0xFEED_FACE => Some("Mach-O 32-bit (MH_MAGIC)"),
        FAT_CIGAM_LE | FAT_MAGIC_BE => Some("Mach-O Universal Fat"),
        _ => None,
    }
}

/// Strip ARM64e Pointer Authentication Code (PAC) signature bits, preserving canonical 48-bit VA.
pub const fn strip_pac(ptr: u64) -> u64 {
    let masked = ptr & 0x0000_FFFF_FFFF_FFFF;
    if (masked & (1u64 << 47)) != 0 {
        masked | 0xFFFF_0000_0000_0000
    } else {
        masked
    }
}

#[derive(Debug, Clone)]
pub struct MachOSegment {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LoadedMachO {
    pub arch: GuestArch,
    pub is_arm64e: bool,
    pub entry_va: u64,
    pub min_vmaddr: u64,
    pub max_vmaddr: u64,
    pub text_range: Option<(u64, u64)>,
    pub segments: Vec<MachOSegment>,
    pub symbols: HashMap<String, u64>,
    pub stubs: HashMap<String, u64>,
    pub got_symbols: HashMap<String, u64>,
    pub dylibs: Vec<String>,
}

/// Contiguous, **4 KiB-aligned** mapped Mach-O image (so `ADRP` resolves with zero relocations),
/// paired with a 1 MiB guest stack and a 4 KiB fake Darwin pthread TSD page (`tpidrro_el0`).
pub struct MappedMachO {
    pub macho: LoadedMachO,
    backing: Box<[u8]>,
    base_offset: usize,
    image_len: usize,
    pub guest_base: u64,
    pub stack: Box<[u8]>,
    pub initial_sp: u64,
    pub initial_pc: u64,
    pub tsd_page: Box<[u8]>,
    pub tpidrro_el0: u64,
}

impl MappedMachO {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let macho = parse_macho64(data)?;
        if macho.segments.is_empty() {
            return Err("Mach-O contains no loadable non-__PAGEZERO segments".to_string());
        }
        let image_len = (macho.max_vmaddr - macho.min_vmaddr).max(4096) as usize;
        // Allocate + 4096 padding so `guest_base` is strictly 4 KiB aligned (`& 0xFFF == 0`).
        let mut backing = vec![0u8; image_len + 4096].into_boxed_slice();
        let raw_addr = backing.as_ptr() as usize;
        let aligned_addr = (raw_addr + 4095) & !4095usize;
        let base_offset = aligned_addr - raw_addr;
        let guest_base = aligned_addr as u64;
        debug_assert_eq!(guest_base & 0xFFF, 0);

        let image = &mut backing[base_offset..base_offset + image_len];
        for seg in &macho.segments {
            let off = (seg.vmaddr - macho.min_vmaddr) as usize;
            let copy_len = seg.data.len().min(image_len.saturating_sub(off));
            if copy_len > 0 {
                image[off..off + copy_len].copy_from_slice(&seg.data[..copy_len]);
            }
        }

        let stack_len = 1024 * 1024;
        let stack = vec![0u8; stack_len].into_boxed_slice();
        let initial_sp = (stack.as_ptr() as u64 + (stack_len as u64 - 64)) & !15u64;
        let mut tsd_page = vec![0u8; 4096].into_boxed_slice();
        let tpidrro_el0 = tsd_page.as_ptr() as u64;
        // Initialize fake Darwin runtime TLS/canary/stdio pointers:
        //   [0..8]   : ___stack_chk_guard canary value
        //   [8..16]  : ___stdoutp sentinel pointer
        //   [16..24] : ___stderrp sentinel pointer
        tsd_page[0..8].copy_from_slice(&0x5A5A_1234_ABCD_EF01u64.to_le_bytes());
        tsd_page[8..16].copy_from_slice(&DARWIN_FAKE_STDOUT.to_le_bytes());
        tsd_page[16..24].copy_from_slice(&DARWIN_FAKE_STDERR.to_le_bytes());

        let initial_pc = if macho.entry_va >= macho.min_vmaddr && macho.entry_va < macho.max_vmaddr {
            guest_base + (macho.entry_va - macho.min_vmaddr)
        } else {
            guest_base
        };

        let mut mapped = Self {
            macho,
            backing,
            base_offset,
            image_len,
            guest_base,
            stack,
            initial_sp,
            initial_pc,
            tsd_page,
            tpidrro_el0,
        };

        // Automatically bind well-known Darwin libSystem GOT data pointers.
        for (sym, target_ptr) in [
            ("___stack_chk_guard", tpidrro_el0),
            ("___stdoutp", tpidrro_el0 + 8),
            ("___stderrp", tpidrro_el0 + 16),
        ] {
            if let Some(&orig_va) = mapped.macho.got_symbols.get(sym) {
                if let Some(mva) = mapped.map_va(orig_va) {
                    mapped.write_u64_at_mapped_va(mva, target_ptr);
                }
            }
        }

        Ok(mapped)
    }

    pub fn map_va(&self, orig_va: u64) -> Option<u64> {
        if orig_va >= self.macho.min_vmaddr && orig_va < self.macho.max_vmaddr {
            Some(self.guest_base + (orig_va - self.macho.min_vmaddr))
        } else {
            None
        }
    }

    pub fn mapped_stubs(&self) -> HashMap<String, u64> {
        self.macho
            .stubs
            .iter()
            .filter_map(|(name, &orig_va)| Some((name.clone(), self.map_va(orig_va)?)))
            .collect()
    }

    pub fn mapped_got_symbols(&self) -> HashMap<String, u64> {
        self.macho
            .got_symbols
            .iter()
            .filter_map(|(name, &orig_va)| Some((name.clone(), self.map_va(orig_va)?)))
            .collect()
    }

    pub fn mapped_text_range(&self) -> Option<(u64, u64)> {
        let (s, e) = self.macho.text_range?;
        let ms = self.map_va(s)?;
        Some((ms, ms + (e - s)))
    }

    pub fn text_function_symbols(&self) -> Vec<(String, u64)> {
        let Some((ts, te)) = self.macho.text_range else {
            return Vec::new();
        };
        let mut out: Vec<(String, u64)> = self
            .macho
            .symbols
            .iter()
            .filter_map(|(name, &orig_va)| {
                if orig_va >= ts && orig_va < te {
                    Some((name.clone(), self.map_va(orig_va)?))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by_key(|&(_, va)| va);
        out
    }

    pub fn image(&self) -> &[u8] {
        &self.backing[self.base_offset..self.base_offset + self.image_len]
    }

    pub fn image_mut(&mut self) -> &mut [u8] {
        let s = self.base_offset;
        let e = s + self.image_len;
        &mut self.backing[s..e]
    }

    pub fn lookup_symbol(&self, name: &str) -> Option<u64> {
        let orig_va = *self.macho.symbols.get(name)?;
        if orig_va >= self.macho.min_vmaddr && orig_va < self.macho.max_vmaddr {
            Some(self.guest_base + (orig_va - self.macho.min_vmaddr))
        } else {
            None
        }
    }

    pub fn va_to_offset(&self, va: u64) -> Option<usize> {
        if va >= self.guest_base && va < self.guest_base + self.image_len as u64 {
            Some((va - self.guest_base) as usize)
        } else {
            None
        }
    }

    pub fn write_u64_at_mapped_va(&mut self, va: u64, val: u64) -> bool {
        if let Some(off) = self.va_to_offset(va) {
            if off + 8 <= self.image_len {
                self.image_mut()[off..off + 8].copy_from_slice(&val.to_le_bytes());
                return true;
            }
        }
        false
    }
}

pub fn parse_macho64(raw: &[u8]) -> Result<LoadedMachO, String> {
    let data = unwrap_universal_fat_arm64(raw)?;
    if data.len() < 32 {
        return Err("truncated mach_header_64".to_string());
    }
    let magic = read_u32_le(data, 0)?;
    if magic != MH_MAGIC_64 {
        return Err(format!("not a 64-bit little-endian Mach-O (magic=0x{magic:08x})"));
    }
    let cputype = read_u32_le(data, 4)?;
    let cpusubtype = read_u32_le(data, 8)?;
    let ncmds = read_u32_le(data, 16)? as usize;
    let sizeofcmds = read_u32_le(data, 20)? as usize;

    let arch = match cputype {
        CPU_TYPE_ARM64 => GuestArch::Arm64,
        CPU_TYPE_X86_64 => GuestArch::X86_64,
        other => return Err(format!("unsupported Mach-O cputype=0x{other:08x}")),
    };
    let is_arm64e = arch == GuestArch::Arm64 && (cpusubtype & 0xFF) == CPU_SUBTYPE_ARM64E;

    let cmds_end = 32usize.checked_add(sizeofcmds).ok_or("sizeofcmds overflow")?;
    if cmds_end > data.len() {
        return Err("Mach-O load commands extend past EOF".to_string());
    }

    let mut segments = Vec::new();
    let mut symbols = HashMap::new();
    let mut all_sym_names: Vec<String> = Vec::new();
    let mut indirect_syms: Vec<u32> = Vec::new();
    let mut indirect_sections: Vec<(u32, u64, u64, u32, u32)> = Vec::new();
    let mut text_range: Option<(u64, u64)> = None;
    let mut dylibs = Vec::new();
    let mut text_vmaddr: Option<u64> = None;
    let mut main_entryoff: Option<u64> = None;
    let mut thread_pc: Option<u64> = None;

    let mut off = 32usize;
    for _ in 0..ncmds {
        if off + 8 > cmds_end {
            break;
        }
        let cmd = read_u32_le(data, off)?;
        let cmdsize = read_u32_le(data, off + 4)? as usize;
        if cmdsize < 8 || off + cmdsize > cmds_end {
            return Err(format!("invalid Mach-O load command size={cmdsize} at 0x{off:x}"));
        }
        match cmd {
            LC_SEGMENT_64 if cmdsize >= 72 => {
                let name = parse_cstr(&data[off + 8..off + 24]);
                let vmaddr = read_u64_le(data, off + 24)?;
                let vmsize = read_u64_le(data, off + 32)?;
                let fileoff = read_u64_le(data, off + 40)?;
                let filesize = read_u64_le(data, off + 48)?;
                let nsects = read_u32_le(data, off + 64)? as usize;
                if name != "__PAGEZERO" && vmsize > 0 {
                    if name == "__TEXT" {
                        text_vmaddr = Some(vmaddr);
                    }
                    let fo = fileoff as usize;
                    let fs = filesize as usize;
                    let seg_data = if fs > 0 && fo.saturating_add(fs) <= data.len() {
                        data[fo..fo + fs].to_vec()
                    } else {
                        Vec::new()
                    };
                    segments.push(MachOSegment {
                        name,
                        vmaddr,
                        vmsize,
                        fileoff,
                        filesize,
                        data: seg_data,
                    });
                }
                for s in 0..nsects {
                    let so = off + 72 + s * 80;
                    if so + 80 > off + cmdsize {
                        break;
                    }
                    let sectname = parse_cstr(&data[so..so + 16]);
                    let segname = parse_cstr(&data[so + 16..so + 32]);
                    let s_addr = read_u64_le(data, so + 32)?;
                    let s_size = read_u64_le(data, so + 40)?;
                    let s_flags = read_u32_le(data, so + 64)? & 0xFF;
                    let s_res1 = read_u32_le(data, so + 68)?;
                    let s_res2 = read_u32_le(data, so + 72)?;
                    if segname == "__TEXT" && sectname == "__text" && s_size > 0 {
                        text_range = Some((s_addr, s_addr + s_size));
                    }
                    if matches!(
                        s_flags,
                        S_SYMBOL_STUBS | S_NON_LAZY_SYMBOL_POINTERS | S_LAZY_SYMBOL_POINTERS
                    ) && s_size > 0
                    {
                        indirect_sections.push((s_flags, s_addr, s_size, s_res1, s_res2));
                    }
                }
            }
            LC_MAIN if cmdsize >= 24 => {
                main_entryoff = Some(read_u64_le(data, off + 8)?);
            }
            LC_UNIXTHREAD if arch == GuestArch::Arm64 && cmdsize >= 16 + 33 * 8 => {
                // ARM_THREAD_STATE64: x0..x28, fp, lr, sp, pc (index 32)
                thread_pc = Some(read_u64_le(data, off + 16 + 32 * 8)?);
            }
            LC_SYMTAB if cmdsize >= 24 => {
                let symoff = read_u32_le(data, off + 8)? as usize;
                let nsyms = read_u32_le(data, off + 12)? as usize;
                let stroff = read_u32_le(data, off + 16)? as usize;
                let strsize = read_u32_le(data, off + 20)? as usize;
                if stroff.saturating_add(strsize) <= data.len() {
                    let strtab = &data[stroff..stroff + strsize];
                    all_sym_names.reserve(nsyms);
                    for i in 0..nsyms {
                        let so = symoff + i * 16; // sizeof(nlist_64) == 16
                        if so + 16 > data.len() {
                            break;
                        }
                        let strx = read_u32_le(data, so)? as usize;
                        let n_type = data[so + 4];
                        let n_value = read_u64_le(data, so + 8)?;
                        let sname = if strx < strtab.len() {
                            parse_cstr(&strtab[strx..])
                        } else {
                            String::new()
                        };
                        all_sym_names.push(sname.clone());
                        // Skip STAB debug symbols (n_type & 0xE0 != 0) and undefined (n_value == 0).
                        if (n_type & 0xE0) == 0 && n_value != 0 && !sname.is_empty() {
                            symbols.insert(sname, n_value);
                        }
                    }
                }
            }
            LC_DYSYMTAB if cmdsize >= 64 => {
                let indirectsymoff = read_u32_le(data, off + 56)? as usize;
                let nindirectsyms = read_u32_le(data, off + 60)? as usize;
                if indirectsymoff.saturating_add(nindirectsyms.saturating_mul(4)) <= data.len() {
                    indirect_syms.reserve(nindirectsyms);
                    for i in 0..nindirectsyms {
                        indirect_syms.push(read_u32_le(data, indirectsymoff + i * 4)?);
                    }
                }
            }
            LC_LOAD_DYLIB if cmdsize >= 24 => {
                let name_off = read_u32_le(data, off + 8)? as usize;
                if name_off < cmdsize {
                    let path = parse_cstr(&data[off + name_off..off + cmdsize]);
                    if !path.is_empty() {
                        dylibs.push(path);
                    }
                }
            }
            _ => {}
        }
        off += cmdsize;
    }

    let mut stubs = HashMap::new();
    let mut got_symbols = HashMap::new();
    for (s_flags, s_addr, s_size, s_res1, s_res2) in indirect_sections {
        let start = s_res1 as usize;
        if s_flags == S_SYMBOL_STUBS {
            let stride = if s_res2 > 0 { s_res2 as u64 } else { 12 };
            let count = (s_size / stride) as usize;
            for k in 0..count {
                if let Some(&sym_idx) = indirect_syms.get(start + k) {
                    if (sym_idx & (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS)) != 0 {
                        continue;
                    }
                    if let Some(name) = all_sym_names.get(sym_idx as usize) {
                        if !name.is_empty() {
                            stubs.insert(name.clone(), s_addr + (k as u64) * stride);
                        }
                    }
                }
            }
        } else {
            let count = (s_size / 8) as usize;
            for k in 0..count {
                if let Some(&sym_idx) = indirect_syms.get(start + k) {
                    if (sym_idx & (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS)) != 0 {
                        continue;
                    }
                    if let Some(name) = all_sym_names.get(sym_idx as usize) {
                        if !name.is_empty() {
                            got_symbols.insert(name.clone(), s_addr + (k as u64) * 8);
                        }
                    }
                }
            }
        }
    }

    if segments.is_empty() {
        return Err("Mach-O has no non-__PAGEZERO LC_SEGMENT_64 entries".to_string());
    }
    let min_vmaddr = segments.iter().map(|s| s.vmaddr).min().unwrap();
    let max_vmaddr = segments.iter().map(|s| s.vmaddr + s.vmsize).max().unwrap();
    let entry_va = match (main_entryoff, text_vmaddr, thread_pc) {
        (Some(eo), Some(tv), _) => tv + eo,
        (_, _, Some(pc)) => strip_pac(pc),
        _ => min_vmaddr,
    };

    Ok(LoadedMachO {
        arch,
        is_arm64e,
        entry_va,
        min_vmaddr,
        max_vmaddr,
        text_range,
        segments,
        symbols,
        stubs,
        got_symbols,
        dylibs,
    })
}

fn unwrap_universal_fat_arm64(data: &[u8]) -> Result<&[u8], String> {
    if data.len() < 8 {
        return Err("truncated Mach-O binary".to_string());
    }
    let magic_be = u32::from_be_bytes(data[0..4].try_into().unwrap());
    if magic_be != FAT_MAGIC_BE {
        return Ok(data);
    }
    let nfat = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut best: Option<(usize, usize)> = None;
    for i in 0..nfat {
        let ao = 8 + i * 20;
        if ao + 20 > data.len() {
            break;
        }
        let cputype = u32::from_be_bytes(data[ao..ao + 4].try_into().unwrap());
        let slice_off = u32::from_be_bytes(data[ao + 8..ao + 12].try_into().unwrap()) as usize;
        let slice_sz = u32::from_be_bytes(data[ao + 12..ao + 16].try_into().unwrap()) as usize;
        if slice_off.saturating_add(slice_sz) <= data.len() {
            if cputype == CPU_TYPE_ARM64 {
                best = Some((slice_off, slice_sz));
                break;
            }
            if best.is_none() {
                best = Some((slice_off, slice_sz));
            }
        }
    }
    let (so, ss) = best.ok_or_else(|| "Universal Fat Mach-O has no usable slice".to_string())?;
    Ok(&data[so..so + ss])
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32, String> {
    data.get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| format!("out-of-bounds u32 at 0x{off:x}"))
}

fn read_u64_le(data: &[u8], off: usize) -> Result<u64, String> {
    data.get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| format!("out-of-bounds u64 at 0x{off:x}"))
}

fn parse_cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).to_string()
}

/// Execute a mapped ARM64 Mach-O binary from `mapped.initial_pc` to `SENTINEL_RETURN_VA`.
///
/// - On native `x86_64` hosts (Windows x64 `reimsgo` / Linux x64), runs directly inside
///   `X86_64Runtime`'s executable arena with inline IBC + hardware `CALL`/`RET` shadow RAS.
/// - On `aarch64` hosts, runs the linked `x86_64` arena via portable round-trip execution
///   (`ARM64 -> x86_64 -> ARM64`) with auto-bound Darwin `libSystem` thunks.
pub fn run_macho_arm64(mapped: &MappedMachO, config: EngineConfig) -> Result<u64, String> {
    let mut arm_st = CpuState::new(mapped.initial_pc, false);
    arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
    arm_st.set_arm64_reg(31, mapped.initial_sp);
    arm_st.tpidrro_el0 = mapped.tpidrro_el0;

    let mapped_stubs = mapped.mapped_stubs();

    #[cfg(target_arch = "x86_64")]
    {
        let mut rt = X86_64Runtime::new(config, X86HostAbi::host_default())?;
        rt.enable_inline_thunks = true;
        janus_thunk::darwin_arm64::bind_darwin_stubs_to_x64_runtime(&mapped_stubs, &mut rt);
        rt.seed_arm64_thunk_trampolines_in_ibc();
        rt.run_arm64_native(mapped.image(), mapped.guest_base, &mut arm_st)?;
        if arm_st.exit_reason == janus_core::state::EXIT_HALT {
            return Err("guest called exit / abort / __stack_chk_fail".to_string());
        }
        Ok(arm_st.arm64_reg(0))
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut rt = X86_64Runtime::new(config, X86HostAbi::SysV)?;
        let thunks = janus_thunk::darwin_arm64::collect_darwin_stub_thunks(&mapped_stubs);
        janus_thunk::darwin_arm64::bind_darwin_stubs_to_x64_runtime(&mapped_stubs, &mut rt);
        arm_st.ibc_ptr = rt.ibc_mut_ptr();

        let mut host_stack = vec![0u8; 128 * 1024];
        let sp_off = 128 * 1024 - 128;
        host_stack[sp_off..sp_off + 8].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
        let sp = unsafe { host_stack.as_mut_ptr().add(sp_off) } as u64;

        let mut host_eng = ExecutionEngine::new(EngineConfig {
            enable_sched: false,
            count_ibc_hits: false,
            ..EngineConfig::default()
        });
        let mut last_patches = 0usize;

        for _ in 0..500_000usize {
            let pc = arm_st.rip;
            if pc == SENTINEL_RETURN_VA {
                return Ok(arm_st.arm64_reg(0));
            }
            if let Some(&thunk) = thunks.get(&pc) {
                thunk(&mut arm_st);
                if arm_st.exit_reason == EXIT_HALT {
                    return Err("guest called abort / __stack_chk_fail".to_string());
                }
                arm_st.rip = arm_st.arm64_reg(30);
                continue;
            }
            let host_entry = rt.compile_and_link(mapped.image(), mapped.guest_base, pc)?;
            if rt.direct_patches_applied != last_patches {
                host_eng.reset_ibc();
                last_patches = rt.direct_patches_applied;
            }
            let (arena_base, arena_used) = rt.arena_base_and_used();
            let arena_slice = unsafe { std::slice::from_raw_parts(arena_base, arena_used) };

            let mut host_st = CpuState::new(host_entry as u64, false);
            host_st.regs[REG_RDI as usize] = (&mut arm_st as *mut CpuState) as u64;
            host_st.regs[REG_RSP as usize] = sp;
            host_eng.call_guest_fn(
                arena_slice,
                arena_base as u64,
                GuestArch::X86_64,
                &mut host_st,
            )?;
            match arm_st.exit_reason {
                EXIT_RETURN => return Ok(arm_st.arm64_reg(0)),
                EXIT_BRANCH => {
                    if arm_st.rip == SENTINEL_RETURN_VA {
                        return Ok(arm_st.arm64_reg(0));
                    }
                }
                other => {
                    return Err(format!(
                        "ARM64 Mach-O exited with reason={other} imm={} pc=0x{:x}",
                        arm_st.exit_imm, arm_st.rip
                    ));
                }
            }
        }
        Err("exceeded max ARM64 Mach-O transitions".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use janus_core::backend::x86_64::verify_x86_64_encoding;
    use janus_core::backend::X86HostAbi;
    use janus_core::runtime::{EngineConfig, ExecutionEngine};
    use janus_core::state::{
        CpuState, EXIT_BRANCH, EXIT_RETURN, REG_RDI, REG_RSP, SENTINEL_RETURN_VA,
    };
    use std::collections::HashMap;
    use std::fs;
    use std::path::Path;

    fn build_synthetic_macho64() -> Vec<u8> {
        let mut buf = vec![0u8; 4096];
        // mach_header_64 (32 bytes): MH_MAGIC_64, ARM64, ARM64E subtype, 2 cmds, sizeofcmds = 72+24=96
        buf[0..4].copy_from_slice(&MH_MAGIC_64.to_le_bytes());
        buf[4..8].copy_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        buf[8..12].copy_from_slice(&CPU_SUBTYPE_ARM64E.to_le_bytes());
        buf[16..20].copy_from_slice(&2u32.to_le_bytes());
        buf[20..24].copy_from_slice(&96u32.to_le_bytes());
        // LC_SEGMENT_64 (72 bytes) @ 32: __TEXT vmaddr=0x100000000 vmsize=0x1000 fileoff=0 filesize=0x1000
        buf[32..36].copy_from_slice(&LC_SEGMENT_64.to_le_bytes());
        buf[36..40].copy_from_slice(&72u32.to_le_bytes());
        buf[40..46].copy_from_slice(b"__TEXT");
        buf[56..64].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[72..80].copy_from_slice(&0u64.to_le_bytes());
        buf[80..88].copy_from_slice(&0x1000u64.to_le_bytes());
        // LC_MAIN (24 bytes) @ 104: entryoff=0x200
        buf[104..108].copy_from_slice(&LC_MAIN.to_le_bytes());
        buf[108..112].copy_from_slice(&24u32.to_le_bytes());
        buf[112..120].copy_from_slice(&0x200u64.to_le_bytes());
        buf
    }

    #[test]
    fn test_macho64_parse_and_map_synthetic_and_real() {
        assert_eq!(strip_pac(0xAB12_0001_0000_0548), 0x0000_0001_0000_0548);
        assert_eq!(strip_pac(0x1234_FFFF_8000_1234), 0xFFFF_FFFF_8000_1234);

        let syn = build_synthetic_macho64();
        let m_syn = MappedMachO::from_bytes(&syn).expect("synthetic Mach-O map failed");
        assert_eq!(m_syn.macho.arch, GuestArch::Arm64);
        assert!(m_syn.macho.is_arm64e);
        assert_eq!(m_syn.guest_base & 0xFFF, 0);
        assert_eq!(m_syn.macho.entry_va, 0x1_0000_0200);
        assert_eq!(m_syn.initial_pc, m_syn.guest_base + 0x200);

        let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/real_c_native");
        if real_path.exists() {
            let bytes = fs::read(&real_path).unwrap();
            let mapped = MappedMachO::from_bytes(&bytes).expect("real_c_native Mach-O map failed");
            assert_eq!(mapped.macho.arch, GuestArch::Arm64);
            assert_eq!(mapped.guest_base & 0xFFF, 0);
            assert!(mapped.lookup_symbol("_crc32_calc").is_some());
            assert!(mapped.lookup_symbol("_qsort_u64").is_some());
            assert!(mapped.lookup_symbol("_crc_buf").is_some());
            assert!(mapped.lookup_symbol("_sort_buf").is_some());
            assert!(!mapped.macho.dylibs.is_empty());
            assert!(mapped.macho.text_range.is_some());
            assert!(mapped.macho.stubs.contains_key("_bzero"));
            assert!(mapped.macho.stubs.contains_key("_strlen"));
            assert!(mapped.macho.stubs.contains_key("_fwrite"));
            assert!(mapped.macho.got_symbols.contains_key("___stack_chk_guard"));
            assert!(mapped.macho.got_symbols.contains_key("___stdoutp"));
        }
    }

    fn run_arm64_macho_fn_via_x86_64_roundtrip(
        mapped: &MappedMachO,
        entry_va: u64,
        arm_st: &mut CpuState,
        thunks: &HashMap<u64, fn(&mut CpuState)>,
        cache: &mut HashMap<u64, janus_core::runtime::CompiledRegion>,
    ) {
        let eng = ExecutionEngine::new(EngineConfig {
            enable_sched: false,
            ..EngineConfig::default()
        });
        let mut host_eng = ExecutionEngine::new(EngineConfig {
            enable_sched: false,
            ..EngineConfig::default()
        });
        let mut stack = vec![0u8; 16384];
        stack[16000..16008].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
        let sp = unsafe { stack.as_mut_ptr().add(16000) } as u64;

        let sentinel = arm_st.arm64_reg(30);
        arm_st.rip = entry_va;

        for _ in 0..50_000 {
            let pc = arm_st.rip;
            if pc == sentinel {
                return;
            }
            if let Some(&thunk) = thunks.get(&pc) {
                thunk(arm_st);
                arm_st.rip = arm_st.arm64_reg(30);
                continue;
            }
            let reg = cache.entry(pc).or_insert_with(|| {
                let (x64, _stats) = eng
                    .compile_arm64_to_x86_64(
                        mapped.image(),
                        mapped.guest_base,
                        pc,
                        X86HostAbi::SysV,
                    )
                    .unwrap_or_else(|e| panic!("ARM64->x86_64 failed at 0x{pc:x}: {e}"));
                verify_x86_64_encoding(&x64.code)
                    .unwrap_or_else(|e| panic!("bad x86_64 at 0x{pc:x}: {e}"));
                host_eng
                    .compile_region(&x64.code, 0x3000_0000, 0x3000_0000, GuestArch::X86_64)
                    .unwrap_or_else(|e| panic!("round-trip compile failed at 0x{pc:x}: {e}"))
            });

            let mut host_st = CpuState::new(0x3000_0000, false);
            host_st.regs[REG_RDI as usize] = (arm_st as *mut CpuState) as u64;
            host_st.regs[REG_RSP as usize] = sp;
            reg.execute_once(&mut host_st);
            assert_eq!(host_st.rip, SENTINEL_RETURN_VA);
            assert!(
                matches!(arm_st.exit_reason, EXIT_RETURN | EXIT_BRANCH),
                "unexpected ARM64 exit_reason={} at 0x{:x}",
                arm_st.exit_reason,
                arm_st.rip
            );
        }
        panic!("exceeded max ARM64->x86_64 round-trip transitions");
    }

    #[test]
    fn test_real_macho_arm64_to_x86_64_roundtrip_all_5_kernels() {
        let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/real_c_native");
        if !real_path.exists() {
            return;
        }
        let bytes = fs::read(&real_path).unwrap();
        let mut mapped = MappedMachO::from_bytes(&bytes).unwrap();

        let crc_fn = mapped.lookup_symbol("_crc32_calc").unwrap();
        let crc_buf_va = mapped.lookup_symbol("_crc_buf").unwrap();
        let sha_fn = mapped.lookup_symbol("_sha256_block").unwrap();
        let sha_buf_va = mapped.lookup_symbol("_sha_buf").unwrap();
        let matmul_fn = mapped.lookup_symbol("_matmul_f32").unwrap();
        let mat_a_va = mapped.lookup_symbol("_mat_a").unwrap();
        let mat_b_va = mapped.lookup_symbol("_mat_b").unwrap();
        let mat_c_va = mapped.lookup_symbol("_mat_c").unwrap();
        let sieve_fn = mapped.lookup_symbol("_sieve").unwrap();
        let qsort_fn = mapped.lookup_symbol("_qsort_u64").unwrap();
        let sort_buf_va = mapped.lookup_symbol("_sort_buf").unwrap();

        // ___stack_chk_guard & ___stdoutp GOT slots are automatically populated by MappedMachO::from_bytes.
        let stub_thunks = janus_thunk::darwin_arm64::collect_darwin_stub_thunks(&mapped.mapped_stubs());
        assert!(
            stub_thunks.len() >= 3,
            "expected auto-bound Darwin stubs (_bzero, _strlen, _fwrite), got {}",
            stub_thunks.len()
        );

        // Audit Win64 ABI x86_64 encoding (both SSE2 and AVX2+FMA3) for ALL 5 real Apple clang -O3 kernels!
        let eng_audit = ExecutionEngine::new(EngineConfig::default());
        let eng_avx = ExecutionEngine::new(EngineConfig {
            caps: janus_core::caps::TargetCaps {
                has_avx2: true,
                has_fma: true,
                ..janus_core::caps::TargetCaps::detect_host()
            },
            ..EngineConfig::default()
        });
        let mut total_vex = 0usize;
        for (name, va) in [
            ("_crc32_calc", crc_fn),
            ("_sha256_block", sha_fn),
            ("_matmul_f32", matmul_fn),
            ("_sieve", sieve_fn),
            ("_qsort_u64", qsort_fn),
        ] {
            let (win_x64, _) = eng_audit
                .compile_arm64_to_x86_64(mapped.image(), mapped.guest_base, va, X86HostAbi::Win64)
                .unwrap_or_else(|e| panic!("Win64 compile {name} failed: {e}"));
            let n = verify_x86_64_encoding(&win_x64.code)
                .unwrap_or_else(|e| panic!("Win64 invalid encoding in {name}: {e}"));
            assert!(n > 10, "{name} Win64 code suspiciously short");

            let (avx_x64, _) = eng_avx
                .compile_arm64_to_x86_64(mapped.image(), mapped.guest_base, va, X86HostAbi::Win64)
                .unwrap_or_else(|e| panic!("Win64 AVX2/FMA3 compile {name} failed: {e}"));
            verify_x86_64_encoding(&avx_x64.code)
                .unwrap_or_else(|e| panic!("Win64 AVX2/FMA3 invalid encoding in {name}: {e}"));
            total_vex += avx_x64.vex_insts_emitted;
        }
        assert!(total_vex > 0, "expected VEX/FMA3 instructions emitted across real Mach-O kernels");

        let empty_thunks = HashMap::new();
        let mut cache = HashMap::new();

        // 1. CRC32 (256 KiB)
        let crc_off = mapped.va_to_offset(crc_buf_va).unwrap();
        let sha_off = mapped.va_to_offset(sha_buf_va).unwrap();
        for i in 0..0x40000usize {
            let b = (i.wrapping_mul(31).wrapping_add(17) ^ (i >> 5)) as u8;
            mapped.image_mut()[crc_off + i] = b;
            mapped.image_mut()[sha_off + i] = b;
        }
        let mut st_crc = CpuState::new(crc_fn, false);
        st_crc.set_arm64_reg(30, 0xDEAD_BEEF_0000);
        st_crc.set_arm64_reg(31, mapped.initial_sp);
        run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, crc_fn, &mut st_crc, &empty_thunks, &mut cache);
        assert_eq!(st_crc.arm64_reg(0) as u32, 0x1d2ccc02, "_crc32_calc mismatch");

        // 2. SHA-256 (all 4096 blocks = 256 KiB)
        let mut sha_st_mem: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        for blk in 0..4096usize {
            let mut st_sha = CpuState::new(sha_fn, false);
            st_sha.set_arm64_reg(0, sha_st_mem.as_mut_ptr() as u64);
            st_sha.set_arm64_reg(1, sha_buf_va + (blk * 64) as u64);
            st_sha.set_arm64_reg(30, 0xDEAD_BEEF_0100);
            st_sha.set_arm64_reg(31, mapped.initial_sp);
            run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, sha_fn, &mut st_sha, &empty_thunks, &mut cache);
        }
        let sha_ck = sha_st_mem[0] ^ sha_st_mem[3] ^ sha_st_mem[7];
        assert_eq!(sha_ck, 0xe41926e3, "_sha256_block mismatch");

        // 3. SGEMM 128x128 f32
        let mat_a_off = mapped.va_to_offset(mat_a_va).unwrap();
        let mat_b_off = mapped.va_to_offset(mat_b_va).unwrap();
        let mat_c_off = mapped.va_to_offset(mat_c_va).unwrap();
        for i in 0..128 * 128usize {
            let a = (((i % 17) as i32) - 8) as f32 * 0.125;
            let b = (((i % 13) as i32) - 6) as f32 * 0.25;
            mapped.image_mut()[mat_a_off + i * 4..mat_a_off + i * 4 + 4]
                .copy_from_slice(&a.to_bits().to_le_bytes());
            mapped.image_mut()[mat_b_off + i * 4..mat_b_off + i * 4 + 4]
                .copy_from_slice(&b.to_bits().to_le_bytes());
        }
        let mut st_mat = CpuState::new(matmul_fn, false);
        st_mat.set_arm64_reg(30, 0xDEAD_BEEF_0200);
        st_mat.set_arm64_reg(31, mapped.initial_sp);
        run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, matmul_fn, &mut st_mat, &empty_thunks, &mut cache);
        let mut mat_ck = 0u32;
        for i in 0..128 * 128usize {
            let u = u32::from_le_bytes(
                mapped.image()[mat_c_off + i * 4..mat_c_off + i * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            mat_ck = mat_ck.wrapping_mul(31).wrapping_add(u);
        }
        assert_eq!(mat_ck, 0x8fc40000, "_matmul_f32 mismatch");

        // 4. Sieve of Eratosthenes (N = 1,000,000) with auto-bound _bzero thunk from __stubs
        let mut st_sv = CpuState::new(sieve_fn, false);
        st_sv.set_arm64_reg(30, 0xDEAD_BEEF_0300);
        st_sv.set_arm64_reg(31, mapped.initial_sp);
        run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, sieve_fn, &mut st_sv, &stub_thunks, &mut cache);
        assert_eq!(st_sv.arm64_reg(0), 78498, "_sieve mismatch");

        // 5. Recursive _qsort_u64(0, 255)
        let n_elems = 256usize;
        let sort_off = mapped.va_to_offset(sort_buf_va).unwrap();
        let mut expected = Vec::with_capacity(n_elems);
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in 0..n_elems {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = seed ^ (seed >> 17);
            mapped.image_mut()[sort_off + i * 8..sort_off + i * 8 + 8]
                .copy_from_slice(&v.to_le_bytes());
            expected.push(v);
        }
        expected.sort_unstable();

        let mut st_qs = CpuState::new(qsort_fn, false);
        st_qs.set_arm64_reg(0, 0);
        st_qs.set_arm64_reg(1, (n_elems - 1) as u64);
        st_qs.set_arm64_reg(30, 0xDEAD_BEEF_1000);
        st_qs.set_arm64_reg(31, mapped.initial_sp);
        run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, qsort_fn, &mut st_qs, &empty_thunks, &mut cache);

        let mut got = Vec::with_capacity(n_elems);
        for i in 0..n_elems {
            let v = u64::from_le_bytes(
                mapped.image()[sort_off + i * 8..sort_off + i * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            got.push(v);
        }
        assert_eq!(got, expected, "recursive _qsort_u64 mismatch!");
    }

    #[test]
    fn test_real_macho_qsort_linked_x86_64_arena_roundtrip() {
        use janus_core::runtime::X86_64Runtime;

        let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/real_c_native");
        if !real_path.exists() {
            return;
        }
        let bytes = fs::read(&real_path).unwrap();
        let mut mapped = MappedMachO::from_bytes(&bytes).unwrap();
        let qsort_fn = mapped.lookup_symbol("_qsort_u64").unwrap();
        let sort_buf_va = mapped.lookup_symbol("_sort_buf").unwrap();

        let n_elems = 256usize;
        let sort_off = mapped.va_to_offset(sort_buf_va).unwrap();
        let mut expected = Vec::with_capacity(n_elems);
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        for i in 0..n_elems {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = seed ^ (seed >> 19);
            mapped.image_mut()[sort_off + i * 8..sort_off + i * 8 + 8]
                .copy_from_slice(&v.to_le_bytes());
            expected.push(v);
        }
        expected.sort_unstable();

        // Audit Win64 patched self-recursive _qsort_u64 encoding
        let mut win_rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::Win64).unwrap();
        win_rt
            .compile_and_link(mapped.image(), mapped.guest_base, qsort_fn)
            .unwrap();
        assert!(win_rt.direct_patches_applied >= 1);
        verify_x86_64_encoding(win_rt.region_code_slice(qsort_fn).unwrap()).unwrap();

        // SysV linked arena execution in ONE host call!
        let mut rt = X86_64Runtime::new(EngineConfig::default(), X86HostAbi::SysV).unwrap();
        let entry_ptr = rt
            .compile_and_link(mapped.image(), mapped.guest_base, qsort_fn)
            .unwrap();
        assert!(
            rt.direct_patches_applied >= 1,
            "self-recursive _qsort_u64 BL must be patched to CALL rel32"
        );
        verify_x86_64_encoding(rt.region_code_slice(qsort_fn).unwrap()).unwrap();

        let (arena_base, arena_used) = rt.arena_base_and_used();
        let arena_slice = unsafe { std::slice::from_raw_parts(arena_base, arena_used) };

        let mut host_stack = vec![0u8; 32768];
        host_stack[32000..32008].copy_from_slice(&SENTINEL_RETURN_VA.to_le_bytes());
        let host_sp = unsafe { host_stack.as_mut_ptr().add(32000) } as u64;

        let mut arm_st = CpuState::new(qsort_fn, false);
        arm_st.set_arm64_reg(0, 0);
        arm_st.set_arm64_reg(1, (n_elems - 1) as u64);
        arm_st.set_arm64_reg(30, SENTINEL_RETURN_VA);
        arm_st.set_arm64_reg(31, mapped.initial_sp);
        arm_st.ibc_ptr = rt.ibc_mut_ptr();

        let mut host_st = CpuState::new(entry_ptr as u64, false);
        host_st.regs[REG_RDI as usize] = (&mut arm_st as *mut CpuState) as u64;
        host_st.regs[REG_RSP as usize] = host_sp;

        let mut host_eng = ExecutionEngine::new(EngineConfig {
            enable_sched: false,
            ..EngineConfig::default()
        });
        host_eng
            .call_guest_fn(arena_slice, arena_base as u64, GuestArch::X86_64, &mut host_st)
            .expect("linked x86_64 _qsort_u64 round-trip failed");
        assert_eq!(host_st.rip, SENTINEL_RETURN_VA);
        assert_eq!(host_st.regs[REG_RSP as usize], host_sp + 8);
        assert_eq!(arm_st.rip, SENTINEL_RETURN_VA);

        let mut got = Vec::with_capacity(n_elems);
        for i in 0..n_elems {
            let v = u64::from_le_bytes(
                mapped.image()[sort_off + i * 8..sort_off + i * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            got.push(v);
        }
        assert_eq!(got, expected, "linked-arena _qsort_u64 mismatch!");
    }

    #[test]
    fn test_real_macho_all_9_functions_audit_win64_avx2_and_print_ms_roundtrip() {
        let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/real_c_native");
        if !real_path.exists() {
            return;
        }
        let bytes = fs::read(&real_path).unwrap();
        let mapped = MappedMachO::from_bytes(&bytes).unwrap();
        let funcs = mapped.text_function_symbols();
        assert_eq!(funcs.len(), 9, "expected 9 __text functions in real_c_native");

        let avx_eng = ExecutionEngine::new(EngineConfig {
            caps: janus_core::caps::TargetCaps {
                has_avx2: true,
                has_fma: true,
                ..janus_core::caps::TargetCaps::detect_host()
            },
            ..EngineConfig::default()
        });
        let sse_eng = ExecutionEngine::new(EngineConfig::default());

        for (name, va) in &funcs {
            let (win_avx, _) = avx_eng
                .compile_arm64_to_x86_64(mapped.image(), mapped.guest_base, *va, X86HostAbi::Win64)
                .unwrap_or_else(|e| panic!("Win64 AVX2 compile {name} failed: {e}"));
            verify_x86_64_encoding(&win_avx.code)
                .unwrap_or_else(|e| panic!("Win64 AVX2 bad encoding in {name}: {e}"));

            let (sysv_sse, _) = sse_eng
                .compile_arm64_to_x86_64(mapped.image(), mapped.guest_base, *va, X86HostAbi::SysV)
                .unwrap_or_else(|e| panic!("SysV SSE2 compile {name} failed: {e}"));
            verify_x86_64_encoding(&sysv_sse.code)
                .unwrap_or_else(|e| panic!("SysV SSE2 bad encoding in {name}: {e}"));
        }

        // Execute _print_ms(12_345_678) with auto-bound _fwrite + ___stdoutp + ___stack_chk_guard!
        let print_ms_va = mapped.lookup_symbol("_print_ms").expect("_print_ms missing");
        let thunks = janus_thunk::darwin_arm64::collect_darwin_stub_thunks(&mapped.mapped_stubs());
        let mut cache = HashMap::new();
        let mut st = CpuState::new(print_ms_va, false);
        st.set_arm64_reg(0, 12_345_678);
        st.set_arm64_reg(30, 0xDEAD_BEEF_7777);
        st.set_arm64_reg(31, mapped.initial_sp);
        run_arm64_macho_fn_via_x86_64_roundtrip(&mapped, print_ms_va, &mut st, &thunks, &mut cache);
        assert_eq!(st.rip, 0xDEAD_BEEF_7777);
    }

    #[test]
    fn test_run_macho_arm64_synthetic_entry() {
        // Synthetic ARM64 Mach-O whose entry point returns 0x2A (42).
        let mut buf = build_synthetic_macho64();
        let insns: [u32; 2] = [0xD280_0540, 0xD65F_03C0]; // mov x0, #42; ret
        for (i, w) in insns.iter().enumerate() {
            buf[0x200 + i * 4..0x200 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mapped = MappedMachO::from_bytes(&buf).unwrap();
        let rc = run_macho_arm64(&mapped, EngineConfig::default())
            .expect("synthetic run_macho_arm64 failed");
        assert_eq!(rc, 42);
    }

    fn build_synthetic_macho64_with_darwin_stubs() -> Vec<u8> {
        // Layout inside 4096B __TEXT (vmaddr=0x1_0000_0000):
        //   0x000: mach_header_64 (32B, 4 load commands: LC_SEGMENT_64+1sect, LC_MAIN, LC_SYMTAB, LC_DYSYMTAB)
        //   0x200: __text entry (calls _malloc, _memcpy, _strlcpy, _strlen, _free via __stubs -> returns 42)
        //   0x300: __stubs (5 x 12B = 60B)
        //   0x400: "Hello, Mach-O!\0"
        //   0x600: nlist_64[5] (80B)
        //   0x680: strtab
        //   0x700: indirectsymtab[5] (20B)
        let mut buf = vec![0u8; 4096];
        let seg_cmdsize = 72u32 + 80u32; // LC_SEGMENT_64 + 1 section_64 (__stubs)
        let sizeofcmds = seg_cmdsize + 24 + 24 + 80;

        // mach_header_64
        buf[0..4].copy_from_slice(&MH_MAGIC_64.to_le_bytes());
        buf[4..8].copy_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        buf[8..12].copy_from_slice(&0u32.to_le_bytes());
        buf[16..20].copy_from_slice(&4u32.to_le_bytes());
        buf[20..24].copy_from_slice(&sizeofcmds.to_le_bytes());

        // Cmd 1: LC_SEGMENT_64 (__TEXT) @ 32
        let mut off = 32usize;
        buf[off..off + 4].copy_from_slice(&LC_SEGMENT_64.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&seg_cmdsize.to_le_bytes());
        buf[off + 8..off + 14].copy_from_slice(b"__TEXT");
        buf[off + 24..off + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[off + 32..off + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[off + 40..off + 48].copy_from_slice(&0u64.to_le_bytes());
        buf[off + 48..off + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[off + 64..off + 68].copy_from_slice(&1u32.to_le_bytes()); // nsects = 1

        // Section 0: __TEXT,__stubs @ 0x300, size=60 (5 * 12B), reserved1=0, reserved2=12
        let so = off + 72;
        buf[so..so + 7].copy_from_slice(b"__stubs");
        buf[so + 16..so + 22].copy_from_slice(b"__TEXT");
        buf[so + 32..so + 40].copy_from_slice(&0x1_0000_0300u64.to_le_bytes());
        buf[so + 40..so + 48].copy_from_slice(&60u64.to_le_bytes());
        buf[so + 48..so + 52].copy_from_slice(&0x300u32.to_le_bytes());
        buf[so + 64..so + 68].copy_from_slice(&S_SYMBOL_STUBS.to_le_bytes());
        buf[so + 68..so + 72].copy_from_slice(&0u32.to_le_bytes()); // reserved1 (indirect sym index)
        buf[so + 72..so + 76].copy_from_slice(&12u32.to_le_bytes()); // reserved2 (stub stride)
        off += seg_cmdsize as usize;

        // Cmd 2: LC_MAIN @ entryoff = 0x200
        buf[off..off + 4].copy_from_slice(&LC_MAIN.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&24u32.to_le_bytes());
        buf[off + 8..off + 16].copy_from_slice(&0x200u64.to_le_bytes());
        off += 24;

        // Build strtab & nlist_64 for _malloc, _memcpy, _strlcpy, _strlen, _free
        let names = ["_malloc", "_memcpy", "_strlcpy", "_strlen", "_free"];
        let mut strtab = vec![0u8];
        let symoff = 0x600usize;
        let stroff = 0x680usize;
        for (i, name) in names.iter().enumerate() {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let no = symoff + i * 16;
            buf[no..no + 4].copy_from_slice(&strx.to_le_bytes());
            buf[no + 4] = 0x01; // N_EXT | N_UNDF
        }
        buf[stroff..stroff + strtab.len()].copy_from_slice(&strtab);

        // Indirect symbol table @ 0x700 -> [0, 1, 2, 3, 4]
        let indoff = 0x700usize;
        for i in 0..5u32 {
            let io = indoff + (i as usize) * 4;
            buf[io..io + 4].copy_from_slice(&i.to_le_bytes());
        }

        // Cmd 3: LC_SYMTAB
        buf[off..off + 4].copy_from_slice(&LC_SYMTAB.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&24u32.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&(symoff as u32).to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&5u32.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&(stroff as u32).to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
        off += 24;

        // Cmd 4: LC_DYSYMTAB (80B)
        buf[off..off + 4].copy_from_slice(&LC_DYSYMTAB.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&80u32.to_le_bytes());
        buf[off + 56..off + 60].copy_from_slice(&(indoff as u32).to_le_bytes());
        buf[off + 60..off + 64].copy_from_slice(&5u32.to_le_bytes());

        // Entry function @ 0x200 (assembled with llvm-mc):
        //   buf1 = malloc(64); memcpy(buf1, "Hello, Mach-O!", 15);
        //   buf2 = malloc(64); n1 = strlcpy(buf2, buf1, 64); n2 = strlen(buf2);
        //   free(buf2); free(buf1); return n1 + n2 + 14;  // 14 + 14 + 14 = 42
        // Note: `buf1` and `buf2` live in callee-saved x19/x20/x21 across thunk calls.
        let entry: [u32; 25] = [
            0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
            0x9100_03FD, // mov x29, sp
            0xD280_0800, // mov x0, #64
            0x9400_003D, // bl _malloc (0x300)
            0xAA00_03F3, // mov x19, x0
            0x1000_0F61, // adr x1, msg (0x400)
            0xD280_01E2, // mov x2, #15
            0x9400_003C, // bl _memcpy (0x30C)
            0xD280_0800, // mov x0, #64
            0x9400_0037, // bl _malloc (0x300)
            0xAA00_03F4, // mov x20, x0
            0xAA13_03E1, // mov x1, x19
            0xD280_0802, // mov x2, #64
            0x9400_0039, // bl _strlcpy (0x318)
            0xAA00_03F5, // mov x21, x0
            0xAA14_03E0, // mov x0, x20
            0x9400_0039, // bl _strlen (0x324)
            0x8B00_02B5, // add x21, x21, x0
            0xAA14_03E0, // mov x0, x20
            0x9400_0039, // bl _free (0x330)
            0xAA13_03E0, // mov x0, x19
            0x9400_0037, // bl _free (0x330)
            0x9100_3AA0, // add x0, x21, #14
            0xA8C2_7BFD, // ldp x29, x30, [sp], #32
            0xD65F_03C0, // ret
        ];
        for (i, w) in entry.iter().enumerate() {
            buf[0x200 + i * 4..0x200 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Stub bodies @ 0x300 (never executed; intercepted by Darwin thunks)
        for i in 0..5usize {
            let s = 0x300 + i * 12;
            buf[s..s + 4].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());
            buf[s + 4..s + 8].copy_from_slice(&0xD503_201Fu32.to_le_bytes());
            buf[s + 8..s + 12].copy_from_slice(&0xD503_201Fu32.to_le_bytes());
        }
        let msg = b"Hello, Mach-O!\0";
        buf[0x400..0x400 + msg.len()].copy_from_slice(msg);
        buf
    }

    #[test]
    fn test_run_macho_arm64_with_darwin_thunks_cross_os() {
        let raw = build_synthetic_macho64_with_darwin_stubs();
        let mapped = MappedMachO::from_bytes(&raw).expect("map synthetic Mach-O with stubs");
        let stubs = mapped.mapped_stubs();
        assert_eq!(stubs.len(), 5, "expected 5 parsed __stubs entries");
        for name in ["_malloc", "_memcpy", "_strlcpy", "_strlen", "_free"] {
            assert!(stubs.contains_key(name), "missing stub {name}");
        }
        let rc = run_macho_arm64(&mapped, EngineConfig::default())
            .expect("run_macho_arm64 with Darwin thunks failed");
        assert_eq!(rc, 42, "expected 14 (strlcpy) + 14 (strlen) + 14 = 42");
    }
}
