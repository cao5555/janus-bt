//! Phase 4 placeholder: ARM64 guest frontend for bidirectional `ARM64 -> x86_64`.

use crate::frontend::GuestFrontend;
use crate::ir::{GuestArch, IrRegion};

pub struct Arm64Frontend;

impl GuestFrontend for Arm64Frontend {
    fn lift_region(&self, _code: &[u8], _base_va: u64, _entry_va: u64, _arch: GuestArch) -> Result<IrRegion, String> {
        Err("Arm64Frontend is scheduled for Phase 4 (bidirectional ARM64 -> x86_64)".to_string())
    }
}
