/*
 * a2x C ABI v2 header for embedding `liba2x_ffi` (`a2x_ffi.dll` / `liba2x_ffi.dylib` / `liba2x_ffi.a`)
 * from C, C++, or Go/CGo hosts (including `reimsgo` on Windows x64).
 */
#ifndef A2X_H
#define A2X_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define A2X_ABI_VERSION 2u

#define A2X_HOST_ABI_SYSV 0u
#define A2X_HOST_ABI_WIN64 1u

#define A2X_EXIT_RETURN 0u
#define A2X_EXIT_SYSCALL 1u
#define A2X_EXIT_INT 2u
#define A2X_EXIT_HALT 3u
#define A2X_EXIT_UNIMPL 4u
#define A2X_EXIT_BRANCH 5u
#define A2X_EXIT_PIC_MISS 6u

typedef struct A2xEngine A2xEngine;
typedef struct A2xCpuState A2xCpuState;

typedef struct A2xCompiledSlice {
    uint8_t *ptr;
    size_t len;
    size_t body_entry_offset;
    size_t patch_site_count;
    size_t pic_site_count;
} A2xCompiledSlice;

/* Core ABI metadata and host capability detection */
uint32_t a2x_abi_version(void);
uint32_t a2x_host_caps_mask(void);

/* Execution engine lifecycle */
A2xEngine *a2x_engine_new(uint32_t enable_dfe, uint32_t enable_ibc, uint32_t enable_sched);
void a2x_engine_free(A2xEngine *engine);

/* ARM64 -> x86_64 ahead-of-time / JIT slice compilation */
int32_t a2x_compile_arm64_to_x86_64(
    const A2xEngine *engine,
    const uint8_t *guest_code,
    size_t guest_len,
    uint64_t base_va,
    uint64_t entry_va,
    uint32_t host_abi,
    A2xCompiledSlice *out
);
void a2x_code_free(uint8_t *ptr, size_t len);

/* Guest CPU state lifecycle and accessors */
A2xCpuState *a2x_state_new(uint64_t entry_va);
void a2x_state_free(A2xCpuState *state);
void a2x_state_set_arm64_reg(A2xCpuState *state, uint8_t reg, uint64_t val);
uint64_t a2x_state_get_arm64_reg(const A2xCpuState *state, uint8_t reg);
void a2x_state_set_tpidrro_el0(A2xCpuState *state, uint64_t val);
uint64_t a2x_state_get_rip(const A2xCpuState *state);
uint32_t a2x_state_get_exit_reason(const A2xCpuState *state);
uint64_t a2x_state_get_pic_site_ptr(const A2xCpuState *state);

/* In-place 19-byte x86_64 2-slot PIC patch helper */
int32_t a2x_patch_x64_pic_slot(
    uint8_t *slot_ptr,
    uint64_t guest_va,
    const uint8_t *target_body
);

/* Darwin libSystem thunk & Mach-O runner entry points (`a2x-ffi`) */
size_t a2x_darwin_thunk_count(void);
int32_t a2x_run_macho_arm64_bytes(
    const uint8_t *data,
    size_t len,
    uint64_t *out_exit_code
);
int32_t a2x_run_macho_arm64_file(
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t *out_exit_code
);

#ifdef __cplusplus
}
#endif

#endif /* A2X_H */
