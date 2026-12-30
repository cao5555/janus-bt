#include "suite.h"

uint32_t bench_json_parse(void) {
    char doc[192];
    char tag[48];
    uint64_t acc = 0x9E3779B97F4A7C15ULL;

    for (int i = 0; i < 2048; i++) {
        int id = i * 3 + 7;
        int frac = (i * 29) % 1000;
        snprintf(
            doc,
            sizeof(doc),
            "{\"id\":%d,\"score\":%d.%03d,\"name\":\"node-%03d\",\"ok\":%d}",
            id,
            i % 100,
            frac,
            i & 255,
            (i & 3) != 0);

        const char *pid = strstr(doc, "\"id\":");
        long parsed_id = pid ? strtol(pid + 5, NULL, 10) : -1;

        const char *psc = strstr(doc, "\"score\":");
        double score = psc ? strtod(psc + 8, NULL) : 0.0;
        int64_t score_q = (int64_t)(score * 1000.0 + 0.5);

        const char *pnm = strstr(doc, "\"name\":\"");
        size_t nlen = 0;
        if (pnm) {
            pnm += 8;
            const char *endq = strchr(pnm, '"');
            size_t copy_n = endq ? (size_t)(endq - pnm) : 0;
            if (copy_n > 20) {
                copy_n = 20;
            }
            strncpy(tag, pnm, copy_n);
            tag[copy_n] = '\0';
            strncat(tag, ":v1", sizeof(tag) - copy_n - 1);
            nlen = strlen(tag);
        }

        acc ^= (uint64_t)parsed_id ^ ((uint64_t)score_q << 12) ^ (uint64_t)nlen;
        acc *= 0x100000001B3ULL;
    }
    return (uint32_t)(acc ^ (acc >> 32));
}

static double elapsed_ms(struct timespec a, struct timespec b) {
    double ds = (double)(b.tv_sec - a.tv_sec);
    double dn = (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
    return ds * 1000.0 + dn;
}

static void run_pass(const char *label) {
    struct timespec t0, t1;
    uint32_t ck;

    printf("--- [%s] ---\n", label);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_lz_crc32();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("LZ_CRC32    : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_bytecode_vm();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("BYTECODE_VM : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_btree_kv();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("BTREE_KV    : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_json_parse();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("JSON_PARSE  : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));
}

int main(void) {
    run_pass("COLD");
    run_pass("WARM");
    return 0;
}

#ifdef __linux__
void _start(void) {
    int rc = main();
    exit(rc);
}
#endif
