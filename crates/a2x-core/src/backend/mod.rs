pub mod arm64;
pub mod x86_64;

use crate::caps::TargetCaps;
use crate::ir::{IrRegion, SideTableEntry};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectPatchSite {
    pub host_offset: u32,
    pub target_va: u64,
}

#[derive(Debug, Clone)]
pub struct CompiledCode {
    pub code: Vec<u8>,
    pub side_table: Vec<SideTableEntry>,
    pub patch_sites: Vec<DirectPatchSite>,
    pub tso_plain_loads: usize,
    pub ordered_loads: usize,
    pub addr_modes_fused: usize,
    pub imm_shifts_emitted: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct CompileOpts {
    pub caps: TargetCaps,
    pub count_ibc_hits: bool,
}

pub trait HostBackend {
    fn compile(&self, region: &IrRegion, caps: TargetCaps) -> Result<CompiledCode, String>;
}
