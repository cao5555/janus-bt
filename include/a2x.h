#ifndef A2X_H
#define A2X_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define A2X_ABI_VERSION     1u
#define A2X_HOST_ABI_SYSV   0u
#define A2X_HOST_ABI_WIN64  1u

#define A2X_CAP_TSO   (1u << 0)
#define A2X_CAP_AVX2  (1u << 1)
#define A2X_CAP_LSE   (1u << 2)
#define A2X_CAP_FLAGM (1u << 3)
#define A2X_CAP_FMA   (1u << 4)

typedef struct A2xEngine A2xEngine;
typedef struct A2xCpuState A2xCpuState;

typedef struct A2xCompiledSlice {
    uint8_t *ptr;
    size_t len;
    size_t body_entry_offset;
    size_t patch_site_count;
} A2xCompiledSlice;

uint32_t a2x_abi_version(void);
uint32_t a2x_host_caps_mask(void);

A2xEngine *a2x_engine_new(uint32_t enable_dfe, uint32_t enable_ibc, uint32_t enable_sched);
void a2x_engine_free(A2xEngine *engine);

/*
 * Translates ARM64 guest machine code into x86_64 machine code (SysV or Win64 ABI).
 * Returns 0 on success, -1 on invalid arguments, -2 on translation error.
 * Free out->ptr using a2x_code_free(out->ptr, out->len).
 */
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

A2xCpuState *a2x_state_new(uint64_t entry_va);
void a2x_state_free(A2xCpuState *state);

void a2x_state_set_arm64_reg(A2xCpuState *state, uint8_t reg, uint64_t val);
uint64_t a2x_state_get_arm64_reg(const A2xCpuState *state, uint8_t reg);
void a2x_state_set_tpidrro_el0(A2xCpuState *state, uint64_t val);
uint64_t a2x_state_get_rip(const A2xCpuState *state);
uint32_t a2x_state_get_exit_reason(const A2xCpuState *state);

/* High-level Darwin ARM64 Mach-O runner & thunk inventory (liba2x_ffi). */
size_t a2x_darwin_thunk_count(void);
int32_t a2x_run_macho_arm64_bytes(const uint8_t *data, size_t len, uint64_t *out_exit_code);
int32_t a2x_run_macho_arm64_file(const uint8_t *path_utf8, size_t path_len, uint64_t *out_exit_code);

#ifdef __cplusplus
}
#endif

#endif /* A2X_H */
