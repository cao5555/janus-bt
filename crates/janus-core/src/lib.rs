//! `janus-core`: Pure ISA-to-ISA binary translation core with zero OS coupling.

pub mod backend;
pub mod cache;
pub mod caps;
pub mod ffi;
pub mod frontend;
pub mod ir;
pub mod jit_mem;
pub mod opt;
pub mod runtime;
pub mod sched;
pub mod state;
