/*
 * janus C ABI v3 header for embedding `libjanus_ffi` (`janus_ffi.dll` / `libjanus_ffi.dylib` / `libjanus_ffi.a`)
 * from C, C++, or Go/CGo hosts (including `reimsgo` on Windows x64).
 */
#ifndef JANUS_H
#define JANUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JANUS_ABI_VERSION 3u

#define JANUS_HOST_ABI_SYSV 0u
#define JANUS_HOST_ABI_WIN64 1u

#define JANUS_EXIT_RETURN 0u
#define JANUS_EXIT_SYSCALL 1u
#define JANUS_EXIT_INT 2u
#define JANUS_EXIT_HALT 3u
#define JANUS_EXIT_UNIMPL 4u
#define JANUS_EXIT_BRANCH 5u
#define JANUS_EXIT_PIC_MISS 6u

typedef struct JanusEngine JanusEngine;
typedef struct JanusCpuState JanusCpuState;
typedef struct JanusX64Runtime JanusX64Runtime;

typedef struct JanusIbcEntry {
    uint64_t guest_rip;
    const uint8_t *host_ptr;
} JanusIbcEntry;

typedef struct JanusCompiledSlice {
    uint8_t *ptr;
    size_t len;
    size_t body_entry_offset;
    size_t patch_site_count;
    size_t pic_site_count;
} JanusCompiledSlice;

typedef struct JanusRuntimeStats {
    size_t regions;
    size_t jit_compiles;
    size_t direct_patches;
    size_t pic_patches;
    size_t native_thunk_hits;
} JanusRuntimeStats;

/* Core ABI metadata and host capability detection */
uint32_t janus_abi_version(void);
uint32_t janus_host_caps_mask(void);

/* Execution engine lifecycle */
JanusEngine *janus_engine_new(uint32_t enable_dfe, uint32_t enable_ibc, uint32_t enable_sched);
void janus_engine_free(JanusEngine *engine);

/* ARM64 -> x86_64 ahead-of-time / JIT slice compilation */
int32_t janus_compile_arm64_to_x86_64(
    const JanusEngine *engine,
    const uint8_t *guest_code,
    size_t guest_len,
    uint64_t base_va,
    uint64_t entry_va,
    uint32_t host_abi,
    JanusCompiledSlice *out
);
void janus_code_free(uint8_t *ptr, size_t len);

/* Guest CPU state lifecycle and accessors */
JanusCpuState *janus_state_new(uint64_t entry_va);
void janus_state_free(JanusCpuState *state);
void janus_state_set_arm64_reg(JanusCpuState *state, uint8_t reg, uint64_t val);
uint64_t janus_state_get_arm64_reg(const JanusCpuState *state, uint8_t reg);
void janus_state_set_tpidrro_el0(JanusCpuState *state, uint64_t val);
uint64_t janus_state_get_rip(const JanusCpuState *state);
uint32_t janus_state_get_exit_reason(const JanusCpuState *state);
uint64_t janus_state_get_pic_site_ptr(const JanusCpuState *state);

/* In-place 19-byte x86_64 2-slot PIC patch helpers */
int32_t janus_patch_x64_pic_slot(
    uint8_t *slot_ptr,
    uint64_t guest_va,
    const uint8_t *target_body
);
int32_t janus_patch_x64_pic_skip_slot(uint8_t *slot_ptr);

/* Contiguous ARM64 -> x86_64 arena runtime (`reimsgo` Win64 / SysV) */
JanusX64Runtime *janus_x64_runtime_new(
    uint32_t enable_dfe,
    uint32_t enable_ibc,
    uint32_t enable_sched,
    uint32_t host_abi
);
void janus_x64_runtime_free(JanusX64Runtime *rt);
int32_t janus_x64_runtime_compile_and_link(
    JanusX64Runtime *rt,
    const uint8_t *guest_code,
    size_t guest_len,
    uint64_t base_va,
    uint64_t entry_va,
    const uint8_t **out_host_ptr
);
int32_t janus_x64_runtime_preload_bundle(
    JanusX64Runtime *rt,
    const uint8_t *bundle_bytes,
    size_t bundle_len,
    uint64_t expected_base_va,
    const uint8_t *image_bytes,
    size_t image_len
);
int32_t janus_x64_runtime_handle_pic_miss(
    JanusX64Runtime *rt,
    const uint8_t *guest_code,
    size_t guest_len,
    uint64_t base_va,
    JanusCpuState *state
);
JanusIbcEntry *janus_x64_runtime_ibc_ptr(JanusX64Runtime *rt);
int32_t janus_x64_runtime_stats(const JanusX64Runtime *rt, JanusRuntimeStats *out_stats);
int32_t janus_x64_runtime_run_arm64_native(
    JanusX64Runtime *rt,
    const uint8_t *guest_code,
    size_t guest_len,
    uint64_t base_va,
    JanusCpuState *state
);

/* Darwin libSystem & SysV x86_64 thunk metadata + Mach-O runner (`janus-ffi`) */
size_t janus_darwin_thunk_count(void);
size_t janus_sysv_thunk_count(void);
int32_t janus_run_macho_arm64_bytes(
    const uint8_t *data,
    size_t len,
    uint64_t *out_exit_code
);
int32_t janus_run_macho_arm64_file(
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t *out_exit_code
);

#ifdef __cplusplus
}
#endif

#endif /* JANUS_H */
