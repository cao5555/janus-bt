//! C ABI shared/static library entry point (`libjanus_ffi.dylib` / `janus_ffi.dll` / `libjanus_ffi.a`)
//! for Go/CGo (`reimsgo` on Windows x64), C, and C++ hosts.

pub use janus_core::ffi::*;

use janus_core::runtime::EngineConfig;
use janus_os::darwin_macho::{run_macho_arm64, MappedMachO};
use janus_thunk::darwin_arm64::darwin_arm64_thunk_count;
use std::fs;
use std::slice;
use std::str;

// Keep every re-exported `janus-core` C ABI symbol anchored under LTO/cdylib builds.
#[repr(transparent)]
struct ExportPtr(*const ());
unsafe impl Sync for ExportPtr {}

#[used]
static JANUS_CORE_FFI_EXPORTS: [ExportPtr; 23] = [
    ExportPtr(janus_abi_version as *const ()),
    ExportPtr(janus_host_caps_mask as *const ()),
    ExportPtr(janus_engine_new as *const ()),
    ExportPtr(janus_engine_free as *const ()),
    ExportPtr(janus_compile_arm64_to_x86_64 as *const ()),
    ExportPtr(janus_code_free as *const ()),
    ExportPtr(janus_state_new as *const ()),
    ExportPtr(janus_state_free as *const ()),
    ExportPtr(janus_state_set_arm64_reg as *const ()),
    ExportPtr(janus_state_get_arm64_reg as *const ()),
    ExportPtr(janus_state_set_tpidrro_el0 as *const ()),
    ExportPtr(janus_state_get_rip as *const ()),
    ExportPtr(janus_state_get_exit_reason as *const ()),
    ExportPtr(janus_state_get_pic_site_ptr as *const ()),
    ExportPtr(janus_patch_x64_pic_slot as *const ()),
    ExportPtr(janus_patch_x64_pic_skip_slot as *const ()),
    ExportPtr(janus_x64_runtime_new as *const ()),
    ExportPtr(janus_x64_runtime_free as *const ()),
    ExportPtr(janus_x64_runtime_compile_and_link as *const ()),
    ExportPtr(janus_x64_runtime_preload_bundle as *const ()),
    ExportPtr(janus_x64_runtime_handle_pic_miss as *const ()),
    ExportPtr(janus_x64_runtime_ibc_ptr as *const ()),
    ExportPtr(janus_x64_runtime_stats as *const ()),
];

#[no_mangle]
pub extern "C" fn janus_darwin_thunk_count() -> usize {
    darwin_arm64_thunk_count()
}

#[no_mangle]
pub extern "C" fn janus_sysv_thunk_count() -> usize {
    janus_thunk::sysv_x86_64::sysv_x86_64_thunk_count()
}

/// Parse, map, auto-bind Darwin `libSystem` thunks, and execute an ARM64 Mach-O image in memory.
///
/// Returns:
/// - `0`  on success (`*out_exit_code` updated if non-null)
/// - `-1` on invalid arguments
/// - `-2` on Mach-O parse/map failure
/// - `-3` on execution failure
#[no_mangle]
pub unsafe extern "C" fn janus_run_macho_arm64_bytes(
    data: *const u8,
    len: usize,
    out_exit_code: *mut u64,
) -> i32 {
    if data.is_null() || len == 0 {
        return -1;
    }
    let bytes = slice::from_raw_parts(data, len);
    let mapped = match MappedMachO::from_bytes(bytes) {
        Ok(m) => m,
        Err(_) => return -2,
    };
    match run_macho_arm64(&mapped, EngineConfig::default()) {
        Ok(rc) => {
            if !out_exit_code.is_null() {
                *out_exit_code = rc;
            }
            0
        }
        Err(_) => -3,
    }
}

/// Load and execute an ARM64 Mach-O file from a UTF-8 path slice.
#[no_mangle]
pub unsafe extern "C" fn janus_run_macho_arm64_file(
    path_utf8: *const u8,
    path_len: usize,
    out_exit_code: *mut u64,
) -> i32 {
    if path_utf8.is_null() || path_len == 0 {
        return -1;
    }
    let path_bytes = slice::from_raw_parts(path_utf8, path_len);
    let Ok(path) = str::from_utf8(path_bytes) else {
        return -1;
    };
    let Ok(bytes) = fs::read(path) else {
        return -2;
    };
    janus_run_macho_arm64_bytes(bytes.as_ptr(), bytes.len(), out_exit_code)
}

/// Execute translated ARM64 code natively inside `JanusX64Runtime` on x86_64 hosts.
///
/// Returns:
/// - `0`  on success
/// - `-1` on invalid arguments
/// - `-2` on execution failure
/// - `-3` on non-`x86_64` hosts (native x86_64 execution unavailable)
#[no_mangle]
pub unsafe extern "C" fn janus_x64_runtime_run_arm64_native(
    rt: *mut janus_core::runtime::X86_64Runtime,
    guest_code: *const u8,
    guest_len: usize,
    base_va: u64,
    state: *mut janus_core::state::CpuState,
) -> i32 {
    if rt.is_null() || guest_code.is_null() || guest_len == 0 || state.is_null() {
        return -1;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let rt_ref = &mut *rt;
        let st_ref = &mut *state;
        let code = slice::from_raw_parts(guest_code, guest_len);
        match rt_ref.run_arm64_native(code, base_va, st_ref) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (rt, guest_code, guest_len, base_va, state);
        -3
    }
}
