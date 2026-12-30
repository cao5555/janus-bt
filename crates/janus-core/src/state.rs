//! Unified guest CPU state passed across the host-to-translated-code boundary.

use std::ptr;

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

pub const ARM64_REG_LR: u8 = 30;
pub const ARM64_REG_SP: u8 = 31;

pub const EXIT_RETURN: u32 = 0;
pub const EXIT_SYSCALL: u32 = 1;
pub const EXIT_INT: u32 = 2;
pub const EXIT_HALT: u32 = 3;
pub const EXIT_UNIMPL: u32 = 4;
pub const EXIT_BRANCH: u32 = 5;
pub const EXIT_PIC_MISS: u32 = 6;

pub const SENTINEL_RETURN_VA: u64 = 0xDEAD_0000_0000_0000;
pub const SENTINEL_RETURN_VA_32: u64 = 0xDEAD_0000;

/// 16K-entry inline Indirect Branch Cache (256 KiB, fits in Apple Silicon L2)
/// for low-collision `CALL`/`RET`/indirect jumps.
pub const IBC_SIZE: usize = 16384;
pub const IBC_MASK: usize = IBC_SIZE - 1;

/// 16-byte entry in the inline Indirect Branch Cache (IBC).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IbcEntry {
    pub guest_rip: u64,
    pub host_ptr: *const u8,
}

unsafe impl Send for IbcEntry {}
unsafe impl Sync for IbcEntry {}

impl Default for IbcEntry {
    fn default() -> Self {
        Self {
            guest_rip: u64::MAX,
            host_ptr: ptr::null(),
        }
    }
}

/// Fixed-layout register state shared with the ARM64 backend.
///
/// Offsets:
/// - `0..128`   : `regs[0..16]` (RAX..R15)
/// - `128..136` : `rip`
/// - `136..144` : `rflags`
/// - `144..148` : `exit_reason`
/// - `148..152` : `exit_imm`
/// - `152..156` : `is_32bit`
/// - `156..160` : `_pad`
/// - `160..168` : `ibc_ptr`
/// - `168..176` : `ibc_hits`
/// - `176..432` : `xmm[0..16]` (16-byte aligned for ARM64 `LDP`/`STP Q`)
/// - `432..440` : `fs_base`
/// - `440..448` : `gs_base`
/// - `448..576` : `regs_ext[0..16]` (ARM64 `X16..X30` + `SP` at index 15)
/// - `576..832` : `xmm_ext[0..16]` (16-byte aligned, ARM64 `V16..V31`)
/// - `832..840` : `tpidr_el0`
/// - `840..848` : `tpidrro_el0` (Apple macOS `arm64`/`arm64e` TLS/pthread pointer)
/// - `848..856` : `x64_host_sp` (host RSP anchor for x86_64 shadow-RAS unwind)
/// - `856..864` : `pic_site_ptr` (address of cold 2-slot PIC slot to patch on `EXIT_PIC_MISS`)
/// - `864..872` : `native_thunk_hits` (inline ARM64 trampoline hit counter folded by runtime)
/// - `872..880` : `call_ibc_ptr` (16K Call-IBC table storing `call_body_ptr` / `leaf_bl_offset`)
#[repr(C, align(16))]
#[derive(Debug, Clone)]
pub struct CpuState {
    pub regs: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub exit_reason: u32,
    pub exit_imm: u32,
    pub is_32bit: u32,
    pub _pad: u32,
    pub ibc_ptr: *mut IbcEntry,
    pub ibc_hits: u64,
    pub xmm: [[u64; 2]; 16],
    pub fs_base: u64,
    pub gs_base: u64,
    pub regs_ext: [u64; 16],
    pub xmm_ext: [[u64; 2]; 16],
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub x64_host_sp: u64,
    pub pic_site_ptr: u64,
    pub native_thunk_hits: u64,
    pub call_ibc_ptr: *mut IbcEntry,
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
            ibc_ptr: ptr::null_mut(),
            ibc_hits: 0,
            xmm: [[0; 2]; 16],
            fs_base: 0,
            gs_base: 0,
            regs_ext: [0; 16],
            xmm_ext: [[0; 2]; 16],
            tpidr_el0: 0,
            tpidrro_el0: 0,
            x64_host_sp: 0,
            pic_site_ptr: 0,
            native_thunk_hits: 0,
            call_ibc_ptr: ptr::null_mut(),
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

    pub fn arm64_reg(&self, r: u8) -> u64 {
        if r < 16 {
            self.regs[r as usize]
        } else if r < 32 {
            self.regs_ext[(r - 16) as usize]
        } else {
            0
        }
    }

    pub fn set_arm64_reg(&mut self, r: u8, val: u64) {
        if r < 16 {
            self.regs[r as usize] = val;
        } else if r < 32 {
            self.regs_ext[(r - 16) as usize] = val;
        }
    }

    pub fn arm64_v(&self, v: u8) -> [u64; 2] {
        if v < 16 {
            self.xmm[v as usize]
        } else if v < 32 {
            self.xmm_ext[(v - 16) as usize]
        } else {
            [0, 0]
        }
    }

    pub fn set_arm64_v(&mut self, v: u8, val: [u64; 2]) {
        if v < 16 {
            self.xmm[v as usize] = val;
        } else if v < 32 {
            self.xmm_ext[(v - 16) as usize] = val;
        }
    }
}

pub const fn arm64_reg_offset(r: u8) -> i32 {
    if r < 16 {
        (r as i32) * 8
    } else {
        448 + ((r as i32 - 16) * 8)
    }
}

pub const fn arm64_xmm_offset(v: u8) -> i32 {
    if v < 16 {
        176 + (v as i32) * 16
    } else {
        576 + ((v as i32 - 16) * 16)
    }
}

pub const OFF_REGS: u32 = 0;
pub const OFF_RIP: u32 = 128;
pub const OFF_RFLAGS: u32 = 136;
pub const OFF_EXIT_REASON: u32 = 144;
pub const OFF_EXIT_IMM: u32 = 148;
pub const OFF_IBC_PTR: u32 = 160;
pub const OFF_IBC_HITS: u32 = 168;
pub const OFF_XMM: u32 = 176;
pub const OFF_FS_BASE: u32 = 432;
pub const OFF_GS_BASE: u32 = 440;
pub const OFF_REGS_EXT: u32 = 448;
pub const OFF_XMM_EXT: u32 = 576;
pub const OFF_TPIDR_EL0: u32 = 832;
pub const OFF_TPIDRRO_EL0: u32 = 840;
pub const OFF_X64_HOST_SP: u32 = 848;
pub const OFF_PIC_SITE_PTR: u32 = 856;
pub const OFF_NATIVE_THUNK_HITS: u32 = 864;
pub const OFF_CALL_IBC_PTR: u32 = 872;
