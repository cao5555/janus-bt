pub mod arm64;
pub mod x86;

use crate::ir::{GuestArch, IrRegion};

pub trait GuestFrontend {
    fn lift_region(&self, code: &[u8], base_va: u64, entry_va: u64, arch: GuestArch) -> Result<IrRegion, String>;
}
