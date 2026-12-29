//! Phase 4 placeholder: x86_64 host backend for bidirectional `ARM64 -> x86_64`.

use crate::backend::{CompiledCode, HostBackend};
use crate::caps::TargetCaps;
use crate::ir::IrRegion;

pub struct X86_64Backend;

impl HostBackend for X86_64Backend {
    fn compile(&self, _region: &IrRegion, _caps: TargetCaps) -> Result<CompiledCode, String> {
        Err("X86_64Backend is scheduled for Phase 4 (bidirectional ARM64 -> x86_64)".to_string())
    }
}
