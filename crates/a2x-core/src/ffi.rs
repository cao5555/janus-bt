//! Stable C ABI FFI layer for embedding `a2x-core` from Go/CGo (`reimsgo` on Windows x64),
//! C, or C++ hosts without pulling in OS dependencies.

use crate::backend::X86HostAbi;
use crate::caps::TargetCaps;
use crate::runtime::{EngineConfig, ExecutionEngine};
use crate::state::CpuState;
use std::ptr;
use std::slice;

pub const A2X_ABI_VERSION: u32 = 2;
pub const A2X_HOST_ABI_SYSV: u32 = 0;
pub const A2X_HOST_ABI_WIN64: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct A2xCompiledSlice {
    pub ptr: *mut u8,
    pub len: usize,
    pub body_entry_offset: usize,
    pub patch_site_count: usize,
    pub pic_site_count: usize,
}

#[no_mangle]
pub extern "C" fn a2x_abi_version() -> u32 {
    A2X_ABI_VERSION
}

/// Bitmask of detected host capabilities:
/// - bit 0: `has_tso`
/// - bit 1: `has_avx2`
/// - bit 2: `has_lse`
/// - bit 3: `has_flagm`
/// - bit 4: `has_fma`
#[no_mangle]
pub extern "C" fn a2x_host_caps_mask() -> u32 {
    let c = TargetCaps::detect_host();
    (c.has_tso as u32)
        | ((c.has_avx2 as u32) << 1)
        | ((c.has_lse as u32) << 2)
        | ((c.has_flagm as u32) << 3)
        | ((c.has_fma as u32) << 4)
}

#[no_mangle]
pub extern "C" fn a2x_engine_new(
    enable_dfe: u32,
    enable_ibc: u32,
    enable_sched: u32,
) -> *mut ExecutionEngine {
    let cfg = EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: enable_dfe != 0,
        enable_ibc: enable_ibc != 0,
        enable_inline: enable_dfe != 0,
        enable_sched: enable_sched != 0,
        count_ibc_hits: false,
        aot_cache: None,
    };
    Box::into_raw(Box::new(ExecutionEngine::new(cfg)))
}

#[no_mangle]
pub unsafe extern "C" fn a2x_engine_free(engine: *mut ExecutionEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Translate ARM64 guest machine code to x86_64 machine code (`SysV` or `Win64` ABI).
///
/// Returns:
/// - `0`  on success (`out` populated; free `out->ptr` with `a2x_code_free(out->ptr, out->len)`)
/// - `-1` on null pointer or invalid `host_abi`
/// - `-2` on translation failure
#[no_mangle]
pub unsafe extern "C" fn a2x_compile_arm64_to_x86_64(
    engine: *const ExecutionEngine,
    guest_code: *const u8,
    guest_len: usize,
    base_va: u64,
    entry_va: u64,
    host_abi: u32,
    out: *mut A2xCompiledSlice,
) -> i32 {
    if engine.is_null() || guest_code.is_null() || guest_len == 0 || out.is_null() {
        return -1;
    }
    let abi = match host_abi {
        A2X_HOST_ABI_SYSV => X86HostAbi::SysV,
        A2X_HOST_ABI_WIN64 => X86HostAbi::Win64,
        _ => return -1,
    };
    let code = slice::from_raw_parts(guest_code, guest_len);
    let eng = &*engine;
    let compiled = match eng.compile_arm64_to_x86_64(code, base_va, entry_va, abi) {
        Ok((c, _)) => c,
        Err(_) => return -2,
    };
    let body_entry_offset = compiled.body_entry_offset;
    let patch_site_count = compiled.patch_sites.len();
    let pic_site_count = compiled.pic_sites.len();
    let boxed: Box<[u8]> = compiled.code.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    *out = A2xCompiledSlice {
        ptr,
        len,
        body_entry_offset,
        patch_site_count,
        pic_site_count,
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn a2x_code_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[no_mangle]
pub extern "C" fn a2x_state_new(entry_va: u64) -> *mut CpuState {
    Box::into_raw(Box::new(CpuState::new(entry_va, false)))
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_free(state: *mut CpuState) {
    if !state.is_null() {
        drop(Box::from_raw(state));
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_set_arm64_reg(state: *mut CpuState, reg: u8, val: u64) {
    if !state.is_null() {
        (*state).set_arm64_reg(reg, val);
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_get_arm64_reg(state: *const CpuState, reg: u8) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).arm64_reg(reg)
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_set_tpidrro_el0(state: *mut CpuState, val: u64) {
    if !state.is_null() {
        (*state).tpidrro_el0 = val;
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_get_rip(state: *const CpuState) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).rip
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_get_exit_reason(state: *const CpuState) -> u32 {
    if state.is_null() {
        0
    } else {
        (*state).exit_reason
    }
}

#[no_mangle]
pub unsafe extern "C" fn a2x_state_get_pic_site_ptr(state: *const CpuState) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).pic_site_ptr
    }
}

/// Patch a 19-byte x86_64 2-slot PIC entry in-place (`mov rcx, imm64; cmp rax, rcx; je rel32`).
/// Returns `0` on success, `-1` on null pointer or out-of-range rel32.
#[no_mangle]
pub unsafe extern "C" fn a2x_patch_x64_pic_slot(
    slot_ptr: *mut u8,
    guest_va: u64,
    target_body: *const u8,
) -> i32 {
    if slot_ptr.is_null() || target_body.is_null() {
        return -1;
    }
    let Some(bytes) = crate::backend::x86_64::encode_x64_pic_slot(
        slot_ptr as usize,
        guest_va,
        target_body as usize,
    ) else {
        return -1;
    };
    ptr::copy_nonoverlapping(bytes.as_ptr(), slot_ptr, bytes.len());
    0
}
