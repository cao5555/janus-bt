pub mod arm64;
pub mod arm64_sched;
pub mod x86_64;

use crate::caps::TargetCaps;
use crate::ir::{IrRegion, SideTableEntry};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectPatchSite {
    pub host_offset: u32,
    pub target_va: u64,
    /// `false` = patch with ARM64 `B #imm26` or x86_64 `JMP rel32`;
    /// `true` = patch with ARM64 `BL #imm26` or x86_64 `CALL rel32`.
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PicSite {
    pub host_offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AotRelocKind {
    Arm64MovzMovk4 = 0,
    X64Imm64 = 1,
}

impl AotRelocKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Arm64MovzMovk4),
            1 => Some(Self::X64Imm64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AotReloc {
    pub host_offset: u32,
    pub addend: i64,
    pub kind: AotRelocKind,
}

#[derive(Debug, Clone)]
pub struct CompiledCode {
    pub code: Vec<u8>,
    pub body_entry_offset: usize,
    /// Optional pure register-leaf entry point (`is_call == true` `BL` sites only) that skips
    /// `RSP==0` check, guest stack load, and shadow-RAS compare, emitting `ADD RSP, #8; RET`.
    pub leaf_bl_offset: Option<u32>,
    pub side_table: Vec<SideTableEntry>,
    pub patch_sites: Vec<DirectPatchSite>,
    pub pic_sites: Vec<PicSite>,
    pub relocs: Vec<AotReloc>,
    pub tso_plain_loads: usize,
    pub ordered_loads: usize,
    pub addr_modes_fused: usize,
    pub imm_shifts_emitted: usize,
    pub licm_consts_hoisted: usize,
    pub ea_cse_hits: usize,
    pub arm64_insts_reordered: usize,
    pub x64_regs_remapped: usize,
    pub vex_insts_emitted: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X86HostAbi {
    SysV,
    Win64,
}

impl X86HostAbi {
    pub const fn host_default() -> Self {
        if cfg!(windows) {
            Self::Win64
        } else {
            Self::SysV
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CompileOpts {
    pub caps: TargetCaps,
    pub count_ibc_hits: bool,
    pub enable_sched: bool,
    pub enable_pic: bool,
    pub reloc_range: Option<(u64, u64)>,
}

pub trait HostBackend {
    fn compile(&self, region: &IrRegion, caps: TargetCaps) -> Result<CompiledCode, String>;
}
