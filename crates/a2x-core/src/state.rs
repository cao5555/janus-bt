//! Unified guest CPU state passed across the host-to-translated-code boundary.

pub const REG_RAX: u8 = 0;
pub const REG_RCX: u8 = 1;
pub const REG_RDX: u8 = 2;
pub const REG_RBX: u8 = 3;
pub const REG_RSP: u8 = 4;
pub const REG_RBP: u8 = 5;
pub const REG_RSI: u8 = 6;
pub const REG_RDI: u8 = 7;
pub const REG_R8: u8 = 8;
pub const REG_R9: u8 = 9;
pub const REG_R10: u8 = 10;
pub const REG_R11: u8 = 11;
pub const REG_R12: u8 = 12;
pub const REG_R13: u8 = 13;
pub const REG_R14: u8 = 14;
pub const REG_R15: u8 = 15;

pub const EXIT_RETURN: u32 = 0;
pub const EXIT_SYSCALL: u32 = 1;
pub const EXIT_INT: u32 = 2;
pub const EXIT_HALT: u32 = 3;
pub const EXIT_UNIMPL: u32 = 4;

/// Fixed-layout register state shared with the ARM64 backend.
///
/// Offsets:
/// - `0..128`   : `regs[0..16]` (RAX..R15)
/// - `128..136` : `rip`
/// - `136..144` : `rflags`
/// - `144..148` : `exit_reason`
/// - `148..152` : `exit_imm`
/// - `152..156` : `is_32bit`
#[repr(C)]
#[derive(Debug, Clone)]
pub struct CpuState {
    pub regs: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub exit_reason: u32,
    pub exit_imm: u32,
    pub is_32bit: u32,
    pub _pad: u32,
}

impl Default for CpuState {
    fn default() -> Self {
        Self {
            regs: [0; 16],
            rip: 0,
            rflags: 0x2,
            exit_reason: EXIT_RETURN,
            exit_imm: 0,
            is_32bit: 0,
            _pad: 0,
        }
    }
}

impl CpuState {
    pub fn new(entry_rip: u64, is_32bit: bool) -> Self {
        Self {
            rip: entry_rip,
            is_32bit: is_32bit as u32,
            ..Self::default()
        }
    }
}

pub const OFF_REGS: u32 = 0;
pub const OFF_RIP: u32 = 128;
pub const OFF_RFLAGS: u32 = 136;
pub const OFF_EXIT_REASON: u32 = 144;
pub const OFF_EXIT_IMM: u32 = 148;
