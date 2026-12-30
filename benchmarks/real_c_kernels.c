/*
 * Real C Benchmark Suite for janus Phase 3.1
 * Compiles identically to:
 *   1. Native ARM64: clang -O3 -ffp-contract=off -DHOST_NATIVE benchmarks/real_c_kernels.c -o target/real_c_native
 *   2. Real x86_64 ELF64: clang --target=x86_64-unknown-linux-gnu -O3 -ffp-contract=off -mno-avx -fPIE -ffreestanding -fno-stack-protector -fno-builtin -c ... + rust-lld
 */
#include <stdint.h>

#ifdef HOST_NATIVE
#include <stdio.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void write_str(const char *s, uint64_t n) {
    (void)fwrite(s, 1, (size_t)n, stdout);
}

static void exit_proc(int code) { (void)code; }
#else
struct linux_timespec {
    uint64_t tv_sec;
    uint64_t tv_nsec;
};

static uint64_t now_ns(void) {
    struct linux_timespec ts;
    register long rax __asm__("rax") = 228; /* clock_gettime */
    register long rdi __asm__("rdi") = 1;   /* CLOCK_MONOTONIC */
    register long rsi __asm__("rsi") = (long)&ts;
    __asm__ volatile("syscall" : "+a"(rax) : "r"(rdi), "r"(rsi) : "rcx", "r11", "memory");
    return ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void write_str(const char *s, uint64_t n) {
    register long rax __asm__("rax") = 1; /* write */
    register long rdi __asm__("rdi") = 1; /* stdout */
    register long rsi __asm__("rsi") = (long)s;
    register long rdx __asm__("rdx") = (long)n;
    __asm__ volatile("syscall" : "+a"(rax) : "r"(rdi), "r"(rsi), "r"(rdx) : "rcx", "r11", "memory");
}

static void exit_proc(int code) {
    register long rax __asm__("rax") = 231; /* exit_group */
    register long rdi __asm__("rdi") = code;
    __asm__ volatile("syscall" : "+a"(rax) : "r"(rdi) : "rcx", "r11", "memory");
    for (;;) {}
}
#endif

static uint64_t cstrlen(const char *s) {
    uint64_t n = 0;
    while (s[n]) n++;
    return n;
}

static void print_cstr(const char *s) { write_str(s, cstrlen(s)); }

static void print_hex32(uint32_t v) {
    static const char hex[] = "0123456789abcdef";
    char buf[10];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 8; i++) {
        buf[2 + i] = hex[(v >> (28 - i * 4)) & 0xF];
    }
    write_str(buf, 10);
}

static void print_u64(uint64_t v) {
    char buf[24];
    int i = 0;
    if (v == 0) {
        buf[i++] = '0';
    } else {
        char tmp[24];
        int t = 0;
        while (v > 0) {
            tmp[t++] = (char)('0' + (v % 10));
            v /= 10;
        }
        while (t > 0) buf[i++] = tmp[--t];
    }
    write_str(buf, (uint64_t)i);
}

static void print_ms(uint64_t ns) {
    uint64_t whole = ns / 1000000ull;
    uint64_t frac = (ns % 1000000ull) / 10000ull; /* 2 decimal digits */
    print_u64(whole);
    write_str(".", 1);
    if (frac < 10) write_str("0", 1);
    print_u64(frac);
    write_str(" ms\n", 4);
}

static void print_line_hex(const char *name, uint32_t val, uint64_t ns) {
    print_cstr(name);
    print_cstr(": ");
    print_hex32(val);
    print_cstr(" | ");
    print_ms(ns);
}

static void print_line_u64(const char *name, uint64_t val, uint64_t ns) {
    print_cstr(name);
    print_cstr(": ");
    print_u64(val);
    print_cstr(" | ");
    print_ms(ns);
}

/* --- 1. CRC32 (256 KiB) --- */
#define CRC_LEN (256u * 1024u)
static uint8_t crc_buf[CRC_LEN];

__attribute__((noinline))
static uint32_t crc32_calc(const uint8_t *buf, uint64_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (uint64_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

/* --- 2. SHA-256 (4096 blocks = 256 KiB, FIPS 180-4) --- */
#define SHA_BLOCKS 4096u
static uint8_t sha_buf[SHA_BLOCKS * 64u];

static const uint32_t SHA_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__attribute__((noinline))
static void sha256_block(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

/* --- 3. SGEMM 128x128 f32 --- */
#define MAT_N 128
static float mat_a[MAT_N * MAT_N];
static float mat_b[MAT_N * MAT_N];
static float mat_c[MAT_N * MAT_N];

__attribute__((noinline))
static void matmul_f32(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
            for (int k = 0; k < n; k++) {
                s += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

/* --- 4. Prime Sieve of Eratosthenes (N = 1,000,000 -> 78498 primes) --- */
#define SIEVE_N 1000000u
static uint8_t sieve_buf[SIEVE_N + 1u];

__attribute__((noinline))
static uint64_t sieve(uint8_t *is_comp, uint64_t n) {
    for (uint64_t i = 0; i <= n; i++) is_comp[i] = 0;
    for (uint64_t p = 2; p * p <= n; p++) {
        if (!is_comp[p]) {
            for (uint64_t m = p * p; m <= n; m += p) {
                is_comp[m] = 1;
            }
        }
    }
    uint64_t cnt = 0;
    for (uint64_t i = 2; i <= n; i++) {
        cnt += (is_comp[i] == 0);
    }
    return cnt;
}

/* --- 5. Quicksort (100,000 u64s) --- */
#define SORT_N 100000
static uint64_t sort_buf[SORT_N];

__attribute__((noinline))
static void qsort_u64(uint64_t *a, int64_t lo, int64_t hi) {
    if (lo >= hi) return;
    uint64_t p = a[(lo + hi) >> 1];
    int64_t i = lo, j = hi;
    while (i <= j) {
        while (a[i] < p) i++;
        while (a[j] > p) j--;
        if (i <= j) {
            uint64_t t = a[i];
            a[i] = a[j];
            a[j] = t;
            i++;
            j--;
        }
    }
    if (lo < j) qsort_u64(a, lo, j);
    if (i < hi) qsort_u64(a, i, hi);
}

static int run_pass(const char *tag) {
    print_cstr("--- [");
    print_cstr(tag);
    print_cstr("] ---\n");

    /* Deterministic inputs (re-seeded identically before each pass) */
    for (uint32_t i = 0; i < CRC_LEN; i++) {
        crc_buf[i] = (uint8_t)((i * 31u + 17u) ^ (i >> 5));
        sha_buf[i] = crc_buf[i];
    }
    for (int i = 0; i < MAT_N * MAT_N; i++) {
        mat_a[i] = (float)((i % 17) - 8) * 0.125f;
        mat_b[i] = (float)((i % 13) - 6) * 0.25f;
    }
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (int i = 0; i < SORT_N; i++) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        sort_buf[i] = rng;
    }

    /* 1. CRC32 */
    uint64_t t0 = now_ns();
    uint32_t crc = crc32_calc(crc_buf, CRC_LEN);
    uint64_t t1 = now_ns();
    print_line_hex("CRC32    ", crc, t1 - t0);

    /* 2. SHA-256 */
    uint32_t sha_st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t t2 = now_ns();
    for (uint32_t b = 0; b < SHA_BLOCKS; b++) {
        sha256_block(sha_st, sha_buf + b * 64u);
    }
    uint64_t t3 = now_ns();
    uint32_t sha_ck = sha_st[0] ^ sha_st[3] ^ sha_st[7];
    print_line_hex("SHA256   ", sha_ck, t3 - t2);

    /* 3. SGEMM 128x128 */
    uint64_t t4 = now_ns();
    matmul_f32(mat_a, mat_b, mat_c, MAT_N);
    uint64_t t5 = now_ns();
    uint32_t mat_ck = 0;
    for (int i = 0; i < MAT_N * MAT_N; i++) {
        union { float f; uint32_t u; } cvt;
        cvt.f = mat_c[i];
        mat_ck = mat_ck * 31u + cvt.u;
    }
    print_line_hex("SGEMM128 ", mat_ck, t5 - t4);

    /* 4. Sieve 1M */
    uint64_t t6 = now_ns();
    uint64_t primes = sieve(sieve_buf, SIEVE_N);
    uint64_t t7 = now_ns();
    print_line_u64("SIEVE1M  ", primes, t7 - t6);

    /* 5. Quicksort 100K */
    uint64_t t8 = now_ns();
    qsort_u64(sort_buf, 0, SORT_N - 1);
    uint64_t t9 = now_ns();
    uint32_t sort_ck = 0;
    for (int i = 0; i < SORT_N; i++) {
        if (i > 0 && sort_buf[i] < sort_buf[i - 1]) {
            print_cstr("QSORT_UNSORTED\n");
            return 1;
        }
        sort_ck ^= (uint32_t)(sort_buf[i] ^ (sort_buf[i] >> 32));
        sort_ck = (sort_ck << 1) | (sort_ck >> 31);
    }
    print_line_hex("QSORT100K", sort_ck, t9 - t8);
    return (primes == 78498ull) ? 0 : 2;
}

static int run_all(void) {
    int rc = run_pass("COLD");
    if (rc != 0) return rc;
    return run_pass("WARM");
}

#ifdef HOST_NATIVE
int main(void) {
    return run_all();
}
#else
__attribute__((noreturn))
void _start(void) {
    int rc = run_all();
    exit_proc(rc);
    for (;;) {}
}
#endif
