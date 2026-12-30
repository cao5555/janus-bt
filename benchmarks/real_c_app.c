/*
 * Real-World C Application Benchmark Suite for janus Phase 5.4
 * Compiles identically to:
 *   1. Native ARM64 Mach-O:
 *      clang -O3 -ffp-contract=off -fno-math-errno -DHOST_NATIVE benchmarks/real_c_app.c -o target/real_c_app_native
 *   2. Freestanding x86_64 ELF64:
 *      clang --target=x86_64-unknown-linux-gnu -O3 -ffp-contract=off -fno-math-errno -mno-avx -fPIE -ffreestanding -fno-stack-protector -fno-builtin -c benchmarks/real_c_app.c -o target/real_c_app_x86_64.o
 *      rust-lld -flavor gnu -e _start target/real_c_app_x86_64.o -o target/real_c_app_x86_64.elf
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
    uint64_t frac = (ns % 1000000ull) / 10000ull;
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

/* --- 1. LZ77 Compress + Decompress (256 KiB) --- */
#define LZ_LEN (256u * 1024u)
#define LZ_HT_SIZE 4096u
#define LZ_MAX_DIST 4095u
#define LZ_MAX_MATCH 18u

static uint8_t lz_src[LZ_LEN];
static uint8_t lz_comp[LZ_LEN + 65536u];
static uint8_t lz_out[LZ_LEN];
static int32_t lz_ht[LZ_HT_SIZE];

static inline uint32_t lz_hash3(const uint8_t *p) {
    uint32_t v = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[2];
    return (v * 2654435761u) >> 20;
}

__attribute__((noinline))
static uint32_t lz77_compress(const uint8_t *src, uint32_t len, uint8_t *dst) {
    for (uint32_t i = 0; i < LZ_HT_SIZE; i++) lz_ht[i] = -1;
    uint32_t ip = 0, op = 0;
    while (ip < len) {
        uint32_t flag_pos = op++;
        uint8_t flags = 0;
        for (int bit = 0; bit < 8 && ip < len; bit++) {
            uint32_t best_len = 0;
            uint32_t best_dist = 0;
            if (ip + 3 <= len) {
                uint32_t h = lz_hash3(src + ip);
                int32_t cand = lz_ht[h];
                lz_ht[h] = (int32_t)ip;
                if (cand >= 0) {
                    uint32_t dist = ip - (uint32_t)cand;
                    if (dist >= 1 && dist <= LZ_MAX_DIST) {
                        uint32_t mlen = 0;
                        uint32_t maxm = len - ip;
                        if (maxm > LZ_MAX_MATCH) maxm = LZ_MAX_MATCH;
                        while (mlen < maxm && src[cand + mlen] == src[ip + mlen]) {
                            mlen++;
                        }
                        if (mlen >= 3) {
                            best_len = mlen;
                            best_dist = dist;
                        }
                    }
                }
            }
            if (best_len >= 3) {
                flags |= (uint8_t)(1u << bit);
                uint32_t code = ((best_dist & 0xFFFu) << 4) | ((best_len - 3u) & 0xFu);
                dst[op++] = (uint8_t)(code & 0xFFu);
                dst[op++] = (uint8_t)((code >> 8) & 0xFFu);
                ip += best_len;
            } else {
                dst[op++] = src[ip++];
            }
        }
        dst[flag_pos] = flags;
    }
    return op;
}

__attribute__((noinline))
static uint32_t lz77_decompress(const uint8_t *src, uint32_t clen, uint8_t *dst, uint32_t max_out) {
    uint32_t ip = 0, op = 0;
    while (ip < clen && op < max_out) {
        uint8_t flags = src[ip++];
        for (int bit = 0; bit < 8 && ip < clen && op < max_out; bit++) {
            if (flags & (1u << bit)) {
                if (ip + 2 > clen) return 0xFFFFFFFFu;
                uint32_t code = (uint32_t)src[ip] | ((uint32_t)src[ip + 1] << 8);
                ip += 2;
                uint32_t dist = code >> 4;
                uint32_t mlen = (code & 0xFu) + 3u;
                if (dist == 0 || dist > op || op + mlen > max_out) return 0xFFFFFFFFu;
                for (uint32_t k = 0; k < mlen; k++) {
                    dst[op] = dst[op - dist];
                    op++;
                }
            } else {
                dst[op++] = src[ip++];
            }
        }
    }
    return op;
}

static uint32_t fnv1a_32(const uint8_t *p, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

/* --- 2. Recursive-Descent JSON Lexer/Parser (~128 KiB) --- */
#define JSON_CAP (160u * 1024u)
static char json_buf[JSON_CAP];

static void json_append_str(uint32_t *pos, const char *s) {
    while (*s) json_buf[(*pos)++] = *s++;
}

static void json_append_i32(uint32_t *pos, int32_t v) {
    char tmp[16];
    int t = 0;
    uint32_t uv;
    if (v < 0) {
        json_buf[(*pos)++] = '-';
        uv = (uint32_t)(-(v + 1)) + 1u;
    } else {
        uv = (uint32_t)v;
    }
    if (uv == 0) {
        json_buf[(*pos)++] = '0';
        return;
    }
    while (uv > 0) {
        tmp[t++] = (char)('0' + (uv % 10u));
        uv /= 10u;
    }
    while (t > 0) json_buf[(*pos)++] = tmp[--t];
}

static uint32_t build_json_doc(void) {
    uint32_t p = 0;
    json_append_str(&p, "{\"items\":[");
    for (int i = 0; i < 1200; i++) {
        if (i > 0) json_buf[p++] = ',';
        json_append_str(&p, "{\"id\":");
        json_append_i32(&p, i);
        json_append_str(&p, ",\"v\":");
        json_append_i32(&p, (i * 37 - 500) % 997);
        json_append_str(&p, ",\"ok\":");
        json_append_str(&p, (i & 1) ? "true" : "false");
        json_append_str(&p, ",\"tag\":\"item_");
        json_append_i32(&p, i % 100);
        json_append_str(&p, (i % 7 == 0) ? "\\\"x\\\"\"" : "\"");
        json_append_str(&p, ",\"arr\":[");
        json_append_i32(&p, i + 1);
        json_buf[p++] = ',';
        json_append_i32(&p, i * 3);
        json_buf[p++] = ',';
        json_append_str(&p, (i % 5 == 0) ? "null" : "42");
        json_append_str(&p, "]}");
    }
    json_append_str(&p, "]}");
    json_buf[p] = '\0';
    return p;
}

typedef struct {
    const char *p;
    const char *end;
    uint32_t ck;
} JsonParser;

static void json_skip_ws(JsonParser *jp) {
    while (jp->p < jp->end) {
        char c = *jp->p;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') jp->p++;
        else break;
    }
}

static int json_parse_value(JsonParser *jp, int depth);

static int json_parse_string(JsonParser *jp) {
    if (jp->p >= jp->end || *jp->p != '"') return -1;
    jp->p++;
    uint32_t h = 0x811c9dc5u;
    while (jp->p < jp->end) {
        unsigned char c = (unsigned char)*jp->p++;
        if (c == '"') {
            jp->ck = jp->ck * 31u + h;
            return 0;
        }
        if (c == '\\') {
            if (jp->p >= jp->end) return -1;
            unsigned char e = (unsigned char)*jp->p++;
            h = (h ^ e) * 16777619u;
        } else {
            h = (h ^ c) * 16777619u;
        }
    }
    return -1;
}

static int json_parse_number(JsonParser *jp) {
    int neg = 0;
    if (jp->p < jp->end && *jp->p == '-') {
        neg = 1;
        jp->p++;
    }
    if (jp->p >= jp->end || *jp->p < '0' || *jp->p > '9') return -1;
    int32_t val = 0;
    while (jp->p < jp->end && *jp->p >= '0' && *jp->p <= '9') {
        val = val * 10 + (*jp->p - '0');
        jp->p++;
    }
    if (neg) val = -val;
    jp->ck = (jp->ck ^ (uint32_t)val) * 2654435761u;
    return 0;
}

static int json_parse_array(JsonParser *jp, int depth) {
    jp->p++; /* '[' */
    json_skip_ws(jp);
    if (jp->p < jp->end && *jp->p == ']') {
        jp->p++;
        jp->ck = jp->ck * 17u + 1u;
        return 0;
    }
    for (;;) {
        if (json_parse_value(jp, depth + 1) != 0) return -1;
        json_skip_ws(jp);
        if (jp->p >= jp->end) return -1;
        if (*jp->p == ',') {
            jp->p++;
            continue;
        }
        if (*jp->p == ']') {
            jp->p++;
            return 0;
        }
        return -1;
    }
}

static int json_parse_object(JsonParser *jp, int depth) {
    jp->p++; /* '{' */
    json_skip_ws(jp);
    if (jp->p < jp->end && *jp->p == '}') {
        jp->p++;
        jp->ck = jp->ck * 17u + 2u;
        return 0;
    }
    for (;;) {
        json_skip_ws(jp);
        if (json_parse_string(jp) != 0) return -1;
        json_skip_ws(jp);
        if (jp->p >= jp->end || *jp->p != ':') return -1;
        jp->p++;
        if (json_parse_value(jp, depth + 1) != 0) return -1;
        json_skip_ws(jp);
        if (jp->p >= jp->end) return -1;
        if (*jp->p == ',') {
            jp->p++;
            continue;
        }
        if (*jp->p == '}') {
            jp->p++;
            return 0;
        }
        return -1;
    }
}

__attribute__((noinline))
static int json_parse_value(JsonParser *jp, int depth) {
    if (depth > 32) return -1;
    json_skip_ws(jp);
    if (jp->p >= jp->end) return -1;
    char c = *jp->p;
    switch (c) {
        case '{': return json_parse_object(jp, depth);
        case '[': return json_parse_array(jp, depth);
        case '"': return json_parse_string(jp);
        case 't':
            if (jp->end - jp->p >= 4 && jp->p[1] == 'r' && jp->p[2] == 'u' && jp->p[3] == 'e') {
                jp->p += 4;
                jp->ck = jp->ck * 33u + 1u;
                return 0;
            }
            return -1;
        case 'f':
            if (jp->end - jp->p >= 5 && jp->p[1] == 'a' && jp->p[2] == 'l' && jp->p[3] == 's' && jp->p[4] == 'e') {
                jp->p += 5;
                jp->ck = jp->ck * 33u + 2u;
                return 0;
            }
            return -1;
        case 'n':
            if (jp->end - jp->p >= 4 && jp->p[1] == 'u' && jp->p[2] == 'l' && jp->p[3] == 'l') {
                jp->p += 4;
                jp->ck = jp->ck * 33u + 3u;
                return 0;
            }
            return -1;
        default:
            return json_parse_number(jp);
    }
}

__attribute__((noinline))
static uint32_t run_json_bench(const char *buf, uint32_t len, int *ok) {
    uint32_t total = 0;
    *ok = 1;
    for (int rep = 0; rep < 4; rep++) {
        JsonParser jp = { buf, buf + len, 0x12345678u ^ (uint32_t)rep };
        if (json_parse_value(&jp, 0) != 0) {
            *ok = 0;
            return 0;
        }
        total ^= jp.ck;
    }
    return total;
}

/* --- 3. Open-Addressing FNV-1a 64-bit Hash Table (131,072 slots) --- */
#define HT_CAP (1u << 17)
#define HT_MASK (HT_CAP - 1u)
#define HT_INSERTS 65536u
#define HT_PROBES 262144u

typedef struct {
    uint64_t key;
    uint64_t val;
    uint8_t used;
} HtSlot;

static HtSlot ht_slots[HT_CAP];

static inline uint64_t fnv_u64(uint64_t k) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < 8; i++) {
        h ^= (k >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

__attribute__((noinline))
static uint32_t run_hashtab(void) {
    for (uint32_t i = 0; i < HT_CAP; i++) ht_slots[i].used = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < HT_INSERTS; i++) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t key = rng | 1ull;
        uint32_t idx = (uint32_t)fnv_u64(key) & HT_MASK;
        while (ht_slots[idx].used && ht_slots[idx].key != key) {
            idx = (idx + 1u) & HT_MASK;
        }
        ht_slots[idx].key = key;
        ht_slots[idx].val = (uint64_t)i * 2654435761ull;
        ht_slots[idx].used = 1;
    }
    uint64_t acc = 0;
    rng = 0x9E3779B97F4A7C15ull;
    for (uint32_t p = 0; p < HT_PROBES; p++) {
        uint64_t key;
        if ((p & 3u) == 3u) {
            key = ((uint64_t)p * 0xBF58476D1CE4E5B9ull) | 1ull; /* mostly miss */
        } else {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            key = rng | 1ull; /* hit */
        }
        uint32_t idx = (uint32_t)fnv_u64(key) & HT_MASK;
        while (ht_slots[idx].used) {
            if (ht_slots[idx].key == key) {
                acc ^= ht_slots[idx].val;
                break;
            }
            idx = (idx + 1u) & HT_MASK;
        }
        acc = (acc << 7) | (acc >> 57);
    }
    return (uint32_t)(acc ^ (acc >> 32));
}

/* --- 4. f64 N-Body Simulation (256 bodies x 16 timesteps, hardware sqrtsd/fsqrt) --- */
#define NB_COUNT 256
#define NB_STEPS 16

typedef struct {
    double x, y, z;
    double vx, vy, vz;
    double mass;
} Body;

static Body bodies[NB_COUNT];

__attribute__((noinline))
static uint32_t run_nbody64(void) {
    for (int i = 0; i < NB_COUNT; i++) {
        double fi = (double)(i + 1);
        bodies[i].x = fi * 0.125;
        bodies[i].y = (double)((i * 7) % 19) * 0.25 - 2.0;
        bodies[i].z = (double)((i * 11) % 23) * 0.125 - 1.5;
        bodies[i].vx = 0.0;
        bodies[i].vy = 0.0;
        bodies[i].vz = 0.0;
        bodies[i].mass = (double)((i % 5) + 1) * 0.5;
    }
    const double dt = 0.01;
    const double eps2 = 0.01;
    for (int step = 0; step < NB_STEPS; step++) {
        for (int i = 0; i < NB_COUNT; i++) {
            double ax = 0.0, ay = 0.0, az = 0.0;
            double xi = bodies[i].x, yi = bodies[i].y, zi = bodies[i].z;
            for (int j = 0; j < NB_COUNT; j++) {
                double dx = bodies[j].x - xi;
                double dy = bodies[j].y - yi;
                double dz = bodies[j].z - zi;
                double d2 = dx * dx + dy * dy + dz * dz + eps2;
                double dist = __builtin_sqrt(d2);
                double inv_d3 = bodies[j].mass / (d2 * dist);
                ax += dx * inv_d3;
                ay += dy * inv_d3;
                az += dz * inv_d3;
            }
            bodies[i].vx += ax * dt;
            bodies[i].vy += ay * dt;
            bodies[i].vz += az * dt;
        }
        for (int i = 0; i < NB_COUNT; i++) {
            bodies[i].x += bodies[i].vx * dt;
            bodies[i].y += bodies[i].vy * dt;
            bodies[i].z += bodies[i].vz * dt;
        }
    }
    double sum = 0.0;
    for (int i = 0; i < NB_COUNT; i++) {
        sum += bodies[i].x + bodies[i].y + bodies[i].z;
    }
    union { double d; uint64_t u; } cvt;
    cvt.d = sum;
    return (uint32_t)(cvt.u ^ (cvt.u >> 32));
}

/* --- 5. BitMix (262,144 u64 words: ctzll, clzll, bswap64, rot, lookup) --- */
#define BM_LEN 262144u
static uint64_t bm_buf[BM_LEN];
static const uint8_t bm_lut[16] = {
    0x3, 0x9, 0xE, 0x1, 0x7, 0xC, 0x5, 0xA,
    0x0, 0xD, 0x6, 0xF, 0x2, 0x8, 0x4, 0xB
};

__attribute__((noinline))
static uint32_t run_bitmix(void) {
    uint64_t h = 0xCAFEBABE12345678ull;
    for (uint32_t i = 0; i < BM_LEN; i++) {
        uint64_t x = bm_buf[i] | 1ull;
        int tz = __builtin_ctzll(x);
        int lz = __builtin_clzll(x);
        uint64_t bs = __builtin_bswap64(x);
        uint32_t r = (uint32_t)(bs ^ (bs >> 32));
        r = (r << 13) | (r >> 19);
        uint64_t mix = ((uint64_t)r << (tz & 15)) ^ ((uint64_t)bm_lut[lz & 15] * 0x0101010101010101ull);
        h ^= mix;
        h = (h << 11) | (h >> 53);
        h += x * 0x9E3779B97F4A7C15ull;
    }
    return (uint32_t)(h ^ (h >> 32));
}

static int run_pass(const char *tag) {
    print_cstr("--- [");
    print_cstr(tag);
    print_cstr("] ---\n");

    /* Deterministic input seeding */
    const char *phrase = "janus-binary-translator-darwin-arm64-x86_64-fast-path!";
    uint32_t plen = (uint32_t)cstrlen(phrase);
    for (uint32_t i = 0; i < LZ_LEN; i++) {
        lz_src[i] = (uint8_t)(phrase[i % plen] ^ (uint8_t)((i >> 10) & 0x0Fu));
    }
    uint32_t json_len = build_json_doc();
    uint64_t rng = 0xFEDCBA9876543210ull;
    for (uint32_t i = 0; i < BM_LEN; i++) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        bm_buf[i] = rng;
    }

    /* 1. LZ77 */
    uint64_t t0 = now_ns();
    uint32_t clen = lz77_compress(lz_src, LZ_LEN, lz_comp);
    uint32_t dlen = lz77_decompress(lz_comp, clen, lz_out, LZ_LEN);
    uint64_t t1 = now_ns();
    if (dlen != LZ_LEN) {
        print_cstr("LZ77_LEN_MISMATCH\n");
        return 1;
    }
    for (uint32_t i = 0; i < LZ_LEN; i++) {
        if (lz_out[i] != lz_src[i]) {
            print_cstr("LZ77_DATA_MISMATCH\n");
            return 1;
        }
    }
    uint32_t lz_ck = fnv1a_32(lz_comp, clen) ^ clen;
    print_line_hex("LZ77     ", lz_ck, t1 - t0);

    /* 2. JSON */
    int jok = 0;
    uint64_t t2 = now_ns();
    uint32_t jck = run_json_bench(json_buf, json_len, &jok);
    uint64_t t3 = now_ns();
    if (!jok) {
        print_cstr("JSON_PARSE_ERR\n");
        return 2;
    }
    print_line_hex("JSON     ", jck, t3 - t2);

    /* 3. Hash Table */
    uint64_t t4 = now_ns();
    uint32_t hck = run_hashtab();
    uint64_t t5 = now_ns();
    print_line_hex("HASHTAB  ", hck, t5 - t4);

    /* 4. N-Body f64 */
    uint64_t t6 = now_ns();
    uint32_t nck = run_nbody64();
    uint64_t t7 = now_ns();
    print_line_hex("NBODY64  ", nck, t7 - t6);

    /* 5. BitMix */
    uint64_t t8 = now_ns();
    uint32_t bck = run_bitmix();
    uint64_t t9 = now_ns();
    print_line_hex("BITMIX   ", bck, t9 - t8);

    return 0;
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
