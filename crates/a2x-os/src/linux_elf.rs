//! Minimal static ELF64 (`EM_X86_64`) and ELF32 (`EM_386`) loader + Linux syscall handler.

use a2x_core::ir::GuestArch;
use a2x_core::runtime::SyscallHandler;
use a2x_core::state::{CpuState, REG_RAX, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI};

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
pub struct LoadedElf {
    pub arch: GuestArch,
    pub entry_va: u64,
    pub base_va: u64,
    pub flat_code: Vec<u8>,
    pub segments: Vec<ElfSegment>,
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
    build_loaded(GuestArch::X86_64, entry_va, segments)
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
    build_loaded(GuestArch::I386, entry_va, segments)
}

fn build_loaded(arch: GuestArch, entry_va: u64, segments: Vec<ElfSegment>) -> Result<LoadedElf, String> {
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
    })
}

pub struct LinuxSyscallHandler {
    pub exit_code: Option<i32>,
    pub stdout_capture: Vec<u8>,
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
        }
    }
}

impl SyscallHandler for LinuxSyscallHandler {
    fn handle_syscall(&mut self, state: &mut CpuState) -> Result<bool, String> {
        let nr = state.regs[REG_RAX as usize];
        match nr {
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

    #[test]
    fn parses_minimal_elf64_x86_64() {
        let mut buf = vec![0u8; 64 + 56 + 16];
        buf[0..4].copy_from_slice(ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = 1; // little endian
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[24..32].copy_from_slice(&0x400000u64.to_le_bytes()); // e_entry
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        // PT_LOAD
        let ph = 64;
        buf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[ph + 8..ph + 16].copy_from_slice(&120u64.to_le_bytes()); // p_offset
        buf[ph + 16..ph + 24].copy_from_slice(&0x400000u64.to_le_bytes()); // p_vaddr
        buf[ph + 32..ph + 40].copy_from_slice(&16u64.to_le_bytes()); // p_filesz
        buf[ph + 40..ph + 48].copy_from_slice(&16u64.to_le_bytes()); // p_memsz
        buf[120] = 0xC3; // ret
        let elf = parse_static_elf(&buf).expect("valid elf64");
        assert_eq!(elf.arch, GuestArch::X86_64);
        assert_eq!(elf.entry_va, 0x400000);
        assert_eq!(elf.flat_code[0], 0xC3);
    }
}
