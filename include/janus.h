#ifndef JANUS_H
#define JANUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JANUS_ABI_VERSION     1u
#define JANUS_HOST_ABI_SYSV   0u
#define JANUS_HOST_ABI_WIN64  1u

#define JANUS_CAP_TSO   (1u << 0)
#define JANUS_CAP_AVX2  (1u << 1)
#define JANUS_CAP_LSE   (1u << 2)
#define JANUS_CAP_FLAGM (1u << 3)
#define JANUS_CAP_FMA   (1u << 4)

typedef struct JanusEngine JanusEngine;
typedef struct JanusCpuState JanusCpuState;

typedef struct JanusCompiledSlice {
    uint8_t *ptr;
    size_t len;
    size_t body_entry_offset;
    size_t patch_site_count;
} JanusCompiledSlice;

uint32_t janus_abi_version(void);
uint32_t janus_host_caps_mask(void);

JanusEngine *janus_engine_new(uint32_t enable_dfe, uint32_t enable_ibc, uint32_t enable_sched);
void janus_engine_free(JanusEngine *engine);

/*
 * Translates ARM64 guest machine code into x86_64 machine code (SysV or Win64 ABI).
 * Returns 0 on success, -1 on invalid arguments, -2 on translation error.
 * Free out->ptr using janus_code_free(out->ptr, out->len).
 */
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

JanusCpuState *janus_state_new(uint64_t entry_va);
void janus_state_free(JanusCpuState *state);

void janus_state_set_arm64_reg(JanusCpuState *state, uint8_t reg, uint64_t val);
uint64_t janus_state_get_arm64_reg(const JanusCpuState *state, uint8_t reg);
void janus_state_set_tpidrro_el0(JanusCpuState *state, uint64_t val);
uint64_t janus_state_get_rip(const JanusCpuState *state);
uint32_t janus_state_get_exit_reason(const JanusCpuState *state);

/* High-level Darwin ARM64 Mach-O runner & thunk inventory (libjanus_ffi). */
size_t janus_darwin_thunk_count(void);
int32_t janus_run_macho_arm64_bytes(const uint8_t *data, size_t len, uint64_t *out_exit_code);
int32_t janus_run_macho_arm64_file(const uint8_t *path_utf8, size_t path_len, uint64_t *out_exit_code);

#ifdef __cplusplus
}
#endif

#endif /* JANUS_H */
