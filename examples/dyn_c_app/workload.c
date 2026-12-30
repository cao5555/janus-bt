#include "workload.h"

static uint32_t fnv1a_bytes(uint32_t h, const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)p[i];
        h *= 0x01000193u;
    }
    return h;
}

uint32_t bench_memstr(void) {
    uint32_t h = 0x811c9dc5u;
    unsigned char *a = (unsigned char *)malloc(256);
    unsigned char *b = (unsigned char *)calloc(256, 1);
    char *msg = (char *)malloc(128);
    if (!a || !b || !msg) {
        return 0;
    }
    for (int i = 0; i < 1024; i++) {
        memset(a, (i * 7 + 3) & 0x7F, 256);
        memcpy(b, a, 256);
        int cmp = memcmp(a, b, 256);
        int n = snprintf(msg, 128, "rec-%04d-cmp=%d-val=%x", i, cmp, (unsigned)(i * 131));
        size_t sl = strlen(msg);
        char *hit = strstr(msg, "cmp=0");
        h = fnv1a_bytes(h, b, 16);
        h ^= (uint32_t)(n + (int)sl + (hit ? (int)(hit - msg) : -1));
        h *= 0x01000193u;
    }
    free(msg);
    free(b);
    free(a);
    return h;
}

uint32_t bench_trigwave(void) {
    double acc = 0.0;
    for (int i = 1; i <= 8192; i++) {
        double x = (double)i * 0.0017;
        double s = sin(x);
        double c = cos(x * 1.3);
        double a = atan2(s, c + 0.5);
        double r = sqrt(s * s + c * c + 1.0);
        double p = pow(r * 0.5 + 0.75, 1.5);
        acc += fmod(a + p, 3.0);
    }
    int64_t q = (int64_t)(acc * 1000.0);
    return (uint32_t)((uint64_t)q ^ ((uint64_t)q >> 32));
}

typedef uint64_t (*op_fn)(uint64_t, uint64_t);

__attribute__((noinline)) static uint64_t op_mix0(uint64_t a, uint64_t i) {
    return (a ^ (i * 0x9E3779B97F4A7C15ULL)) + (a >> 7);
}

__attribute__((noinline)) static uint64_t op_mix1(uint64_t a, uint64_t i) {
    return (a + (i ^ 0x517CC1B727220A95ULL)) ^ (a << 3);
}

__attribute__((noinline)) static uint64_t op_mix2(uint64_t a, uint64_t i) {
    return (a * 0x100000001B3ULL) ^ (i + 17);
}

__attribute__((noinline)) static uint64_t op_mix3(uint64_t a, uint64_t i) {
    return ((a << 5) | (a >> 59)) + (i * 13);
}

static volatile op_fn g_ops2[2] = {op_mix0, op_mix1};
static volatile op_fn g_ops4[4] = {op_mix0, op_mix1, op_mix2, op_mix3};

uint32_t bench_vtable2(void) {
    uint64_t acc = 0x123456789ABCDEF0ULL;
    for (uint64_t i = 0; i < 200000ULL; i++) {
        op_fn f = g_ops2[i & 1ULL];
        acc = f(acc, i);
    }
    return (uint32_t)(acc ^ (acc >> 32));
}

uint32_t bench_vtable4(void) {
    uint64_t acc = 0xFEDCBA9876543210ULL;
    for (uint64_t i = 0; i < 200000ULL; i++) {
        op_fn f = g_ops4[i & 3ULL];
        acc = f(acc, i);
    }
    return (uint32_t)(acc ^ (acc >> 32));
}
