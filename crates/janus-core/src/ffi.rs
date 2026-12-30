//! Stable C ABI FFI layer for embedding `janus-core` from Go/CGo (`reimsgo` on Windows x64),
//! C, or C++ hosts without pulling in OS dependencies.

use crate::backend::X86HostAbi;
use crate::cache::AotBundle;
use crate::caps::TargetCaps;
use crate::runtime::{EngineConfig, ExecutionEngine, X86_64Runtime};
use crate::state::{CpuState, IbcEntry};
use std::ptr;
use std::slice;

pub const JANUS_ABI_VERSION: u32 = 3;
pub const JANUS_HOST_ABI_SYSV: u32 = 0;
pub const JANUS_HOST_ABI_WIN64: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JanusRuntimeStats {
    pub regions: usize,
    pub jit_compiles: usize,
    pub direct_patches: usize,
    pub pic_patches: usize,
    pub native_thunk_hits: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JanusCompiledSlice {
    pub ptr: *mut u8,
    pub len: usize,
    pub body_entry_offset: usize,
    pub patch_site_count: usize,
    pub pic_site_count: usize,
}

#[no_mangle]
pub extern "C" fn janus_abi_version() -> u32 {
    JANUS_ABI_VERSION
}

/// Bitmask of detected host capabilities:
/// - bit 0: `has_tso`
/// - bit 1: `has_avx2`
/// - bit 2: `has_lse`
/// - bit 3: `has_flagm`
/// - bit 4: `has_fma`
#[no_mangle]
pub extern "C" fn janus_host_caps_mask() -> u32 {
    let c = TargetCaps::detect_host();
    (c.has_tso as u32)
        | ((c.has_avx2 as u32) << 1)
        | ((c.has_lse as u32) << 2)
        | ((c.has_flagm as u32) << 3)
        | ((c.has_fma as u32) << 4)
}

#[no_mangle]
pub extern "C" fn janus_engine_new(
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
pub unsafe extern "C" fn janus_engine_free(engine: *mut ExecutionEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Translate ARM64 guest machine code to x86_64 machine code (`SysV` or `Win64` ABI).
///
/// Returns:
/// - `0`  on success (`out` populated; free `out->ptr` with `janus_code_free(out->ptr, out->len)`)
/// - `-1` on null pointer or invalid `host_abi`
/// - `-2` on translation failure
#[no_mangle]
pub unsafe extern "C" fn janus_compile_arm64_to_x86_64(
    engine: *const ExecutionEngine,
    guest_code: *const u8,
    guest_len: usize,
    base_va: u64,
    entry_va: u64,
    host_abi: u32,
    out: *mut JanusCompiledSlice,
) -> i32 {
    if engine.is_null() || guest_code.is_null() || guest_len == 0 || out.is_null() {
        return -1;
    }
    let abi = match host_abi {
        JANUS_HOST_ABI_SYSV => X86HostAbi::SysV,
        JANUS_HOST_ABI_WIN64 => X86HostAbi::Win64,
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
    *out = JanusCompiledSlice {
        ptr,
        len,
        body_entry_offset,
        patch_site_count,
        pic_site_count,
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn janus_code_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[no_mangle]
pub extern "C" fn janus_state_new(entry_va: u64) -> *mut CpuState {
    Box::into_raw(Box::new(CpuState::new(entry_va, false)))
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_free(state: *mut CpuState) {
    if !state.is_null() {
        drop(Box::from_raw(state));
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_set_arm64_reg(state: *mut CpuState, reg: u8, val: u64) {
    if !state.is_null() {
        (*state).set_arm64_reg(reg, val);
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_get_arm64_reg(state: *const CpuState, reg: u8) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).arm64_reg(reg)
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_set_tpidrro_el0(state: *mut CpuState, val: u64) {
    if !state.is_null() {
        (*state).tpidrro_el0 = val;
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_get_rip(state: *const CpuState) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).rip
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_get_exit_reason(state: *const CpuState) -> u32 {
    if state.is_null() {
        0
    } else {
        (*state).exit_reason
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_state_get_pic_site_ptr(state: *const CpuState) -> u64 {
    if state.is_null() {
        0
    } else {
        (*state).pic_site_ptr
    }
}

/// Patch a 19-byte x86_64 2-slot PIC entry in-place (`mov rcx, imm64; cmp rax, rcx; je rel32`).
/// Returns `0` on success, `-1` on null pointer or out-of-range rel32.
#[no_mangle]
pub unsafe extern "C" fn janus_patch_x64_pic_slot(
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

/// Patch a 19-byte x86_64 PIC slot with a permanent `jmp +19` skip-slot.
#[no_mangle]
pub unsafe extern "C" fn janus_patch_x64_pic_skip_slot(slot_ptr: *mut u8) -> i32 {
    if slot_ptr.is_null() {
        return -1;
    }
    let skip = crate::backend::x86_64::encode_x64_pic_skip_slot();
    ptr::copy_nonoverlapping(skip.as_ptr(), slot_ptr, skip.len());
    0
}

/// Create a contiguous executable `X86_64Runtime` arena for `ARM64 -> x86_64` execution (`reimsgo`).
#[no_mangle]
pub extern "C" fn janus_x64_runtime_new(
    enable_dfe: u32,
    enable_ibc: u32,
    enable_sched: u32,
    host_abi: u32,
) -> *mut X86_64Runtime {
    let abi = match host_abi {
        JANUS_HOST_ABI_SYSV => X86HostAbi::SysV,
        JANUS_HOST_ABI_WIN64 => X86HostAbi::Win64,
        _ => return ptr::null_mut(),
    };
    let cfg = EngineConfig {
        caps: TargetCaps::detect_host(),
        enable_dfe: enable_dfe != 0,
        enable_ibc: enable_ibc != 0,
        enable_inline: enable_dfe != 0,
        enable_sched: enable_sched != 0,
        count_ibc_hits: false,
        aot_cache: None,
    };
    match X86_64Runtime::new(cfg, abi) {
        Ok(rt) => Box::into_raw(Box::new(rt)),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_free(rt: *mut X86_64Runtime) {
    if !rt.is_null() {
        drop(Box::from_raw(rt));
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_compile_and_link(
    rt: *mut X86_64Runtime,
    guest_code: *const u8,
    guest_len: usize,
    base_va: u64,
    entry_va: u64,
    out_host_ptr: *mut *const u8,
) -> i32 {
    if rt.is_null() || guest_code.is_null() || guest_len == 0 || out_host_ptr.is_null() {
        return -1;
    }
    let code = slice::from_raw_parts(guest_code, guest_len);
    match (*rt).compile_and_link(code, base_va, entry_va) {
        Ok(ptr) => {
            *out_host_ptr = ptr;
            0
        }
        Err(_) => -2,
    }
}

/// Preload an ASLR-relocatable `.janusbin` v2 bundle into `X86_64Runtime`.
/// Returns loaded region count (`>= 0`) on success, or negative error code on failure.
#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_preload_bundle(
    rt: *mut X86_64Runtime,
    bundle_bytes: *const u8,
    bundle_len: usize,
    expected_base_va: u64,
    image_bytes: *const u8,
    image_len: usize,
) -> i32 {
    if rt.is_null()
        || bundle_bytes.is_null()
        || bundle_len == 0
        || image_bytes.is_null()
        || image_len == 0
    {
        return -1;
    }
    let bslice = slice::from_raw_parts(bundle_bytes, bundle_len);
    let Some(bundle) = AotBundle::decode(bslice) else {
        return -2;
    };
    let islice = slice::from_raw_parts(image_bytes, image_len);
    let hash = AotBundle::compute_image_hash(islice);
    match (*rt).preload_aot_bundle(&bundle, expected_base_va, hash) {
        Ok(n) => n as i32,
        Err(_) => -3,
    }
}

/// Handle `JANUS_EXIT_PIC_MISS` inside `X86_64Runtime`: compiles target if needed and patches
/// the 19-byte PIC slot in-place (or emits a skip-slot).
/// Returns `1` if patched, `0` if skipped, negative on error.
#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_handle_pic_miss(
    rt: *mut X86_64Runtime,
    guest_code: *const u8,
    guest_len: usize,
    base_va: u64,
    state: *mut CpuState,
) -> i32 {
    if rt.is_null() || guest_code.is_null() || guest_len == 0 || state.is_null() {
        return -1;
    }
    let r = &mut *rt;
    let st = &mut *state;
    let slot_ptr = st.pic_site_ptr as *const u8;
    st.pic_site_ptr = 0;
    if slot_ptr.is_null() {
        return -2;
    }
    let code = slice::from_raw_parts(guest_code, guest_len);
    if r.compile_and_link(code, base_va, st.rip).is_err() {
        return -3;
    }
    let body = r.region(st.rip).map(|reg| reg.body_ptr());
    if r.patch_x64_pic_slot_or_skip(slot_ptr, st.rip, body) {
        r.pic_patches_applied += 1;
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_ibc_ptr(rt: *mut X86_64Runtime) -> *mut IbcEntry {
    if rt.is_null() {
        ptr::null_mut()
    } else {
        (*rt).ibc_mut_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_stats(
    rt: *const X86_64Runtime,
    out_stats: *mut JanusRuntimeStats,
) -> i32 {
    if rt.is_null() || out_stats.is_null() {
        return -1;
    }
    let r = &*rt;
    *out_stats = JanusRuntimeStats {
        regions: r.region_count(),
        jit_compiles: r.jit_compiles,
        direct_patches: r.direct_patches_applied,
        pic_patches: r.pic_patches_applied,
        native_thunk_hits: r.native_thunk_hits,
    };
    0
}
