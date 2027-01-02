#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vendor/miniz.h"

#define XXH_INLINE_ALL
#include "vendor/xxhash.h"

static uint32_t fnv1a_u32(uint32_t h, uint32_t v) {
    h ^= (v & 0xFFu);
    h *= 0x01000193u;
    h ^= ((v >> 8) & 0xFFu);
    h *= 0x01000193u;
    h ^= ((v >> 16) & 0xFFu);
    h *= 0x01000193u;
    h ^= ((v >> 24) & 0xFFu);
    h *= 0x01000193u;
    return h;
}

static uint32_t fnv1a_u64(uint32_t h, uint64_t v) {
    h = fnv1a_u32(h, (uint32_t)(v & 0xFFFFFFFFu));
    h = fnv1a_u32(h, (uint32_t)(v >> 32));
    return h;
}

static void fill_payload(uint8_t *buf, size_t n, uint32_t seed) {
    static const char *phrases[4] = {
        "{\"svc\":\"ingest-a\",\"zone\":\"us-west\",\"lat\":11.25,\"bytes\":4096,\"ok\":true}\n",
        "{\"svc\":\"router-b\",\"zone\":\"eu-west\",\"lat\":2.75,\"bytes\":1024,\"ok\":true}\n",
        "{\"svc\":\"cache-c3\",\"zone\":\"ap-east\",\"lat\":64.50,\"bytes\":16384,\"ok\":false}\n",
        "{\"svc\":\"query-d9\",\"zone\":\"us-east\",\"lat\":5.125,\"bytes\":2048,\"ok\":true}\n"
    };
    uint32_t rng = seed;
    size_t pos = 0;
    while (pos < n) {
        rng = rng * 1664525u + 1013904223u;
        if ((rng & 3u) != 0u) {
            const char *ph = phrases[(rng >> 8) & 3u];
            size_t plen = strlen(ph);
            size_t copy_n = (n - pos < plen) ? (n - pos) : plen;
            memcpy(buf + pos, ph, copy_n);
            pos += copy_n;
        } else {
            size_t chunk = 24u + (size_t)((rng >> 16) & 63u);
            if (chunk > n - pos) {
                chunk = n - pos;
            }
            for (size_t k = 0; k < chunk; k++) {
                rng = rng * 1664525u + 1013904223u;
                buf[pos + k] = (uint8_t)(rng >> 24);
            }
            pos += chunk;
        }
    }
}

/* -------------------------------------------------------------------------
 * Benchmark 1: Upstream miniz 3.1.2 (DEFLATE/INFLATE, CRC32, Adler32)
 * ------------------------------------------------------------------------- */
static uint32_t bench_miniz_deflate(void) {
    const size_t src_size = 65536; /* 64 KiB */
    const mz_ulong max_dst = mz_compressBound((mz_ulong)src_size);

    uint8_t *src = (uint8_t *)malloc(src_size);
    uint8_t *dst = (uint8_t *)malloc((size_t)max_dst);
    uint8_t *out = (uint8_t *)malloc(src_size);
    if (!src || !dst || !out) {
        free(src);
        free(dst);
        free(out);
        return 0xDEAD0001u;
    }

    fill_payload(src, src_size, 0x2468ACE1u);
    uint32_t ck = 0x811C9DC5u;

    /* Test levels 1 (fast), 6 (default), and 9 (best Huffman) */
    static const int levels[3] = { 1, 6, 9 };
    for (int i = 0; i < 3; i++) {
        mz_ulong csz = max_dst;
        int rc = mz_compress2(dst, &csz, src, (mz_ulong)src_size, levels[i]);
        if (rc != MZ_OK || csz == 0) {
            ck ^= 0xBAD00001u + (uint32_t)i;
            break;
        }

        mz_ulong dsz = (mz_ulong)src_size;
        rc = mz_uncompress(out, &dsz, dst, csz);
        if (rc != MZ_OK || dsz != (mz_ulong)src_size || memcmp(src, out, src_size) != 0) {
            ck ^= 0xBAD00010u + (uint32_t)i;
            break;
        }

        mz_ulong crc = mz_crc32(MZ_CRC32_INIT, dst, (size_t)csz);
        mz_ulong adler = mz_adler32(MZ_ADLER32_INIT, out, (size_t)dsz);
        ck = fnv1a_u32(ck, (uint32_t)csz);
        ck = fnv1a_u32(ck, (uint32_t)crc);
        ck = fnv1a_u32(ck, (uint32_t)adler);

        /* Mutate buffer deterministically for next level */
        size_t off = (size_t)((i + 1) * 4099) % (src_size - 128);
        for (size_t k = 0; k < 128; k++) {
            src[off + k] ^= (uint8_t)(0x5Au + (uint32_t)i + (uint32_t)k);
        }
    }

    /* Streaming deflate/inflate pass across 4 x 16 KiB chunks */
    mz_stream cstream;
    memset(&cstream, 0, sizeof(cstream));
    if (mz_deflateInit(&cstream, MZ_DEFAULT_COMPRESSION) == MZ_OK) {
        cstream.next_out = dst;
        cstream.avail_out = (unsigned int)max_dst;
        int ok = 1;
        for (int b = 0; b < 4; b++) {
            cstream.next_in = src + (size_t)b * 16384u;
            cstream.avail_in = 16384u;
            int flush = (b == 3) ? MZ_FINISH : MZ_NO_FLUSH;
            int rc = mz_deflate(&cstream, flush);
            if (rc != (flush == MZ_FINISH ? MZ_STREAM_END : MZ_OK)) {
                ok = 0;
                break;
            }
        }
        size_t stream_csz = (size_t)cstream.total_out;
        mz_deflateEnd(&cstream);

        if (ok && stream_csz > 0) {
            mz_stream dstream;
            memset(&dstream, 0, sizeof(dstream));
            if (mz_inflateInit(&dstream) == MZ_OK) {
                dstream.next_in = dst;
                dstream.avail_in = (unsigned int)stream_csz;
                dstream.next_out = out;
                dstream.avail_out = (unsigned int)src_size;
                int rc = mz_inflate(&dstream, MZ_FINISH);
                size_t stream_dsz = (size_t)dstream.total_out;
                mz_inflateEnd(&dstream);

                if (rc != MZ_STREAM_END || stream_dsz != src_size || memcmp(src, out, src_size) != 0) {
                    ck ^= 0xBAD00020u;
                } else {
                    ck = fnv1a_u32(ck, (uint32_t)stream_csz);
                    ck = fnv1a_u32(ck, (uint32_t)mz_crc32(MZ_CRC32_INIT, dst, stream_csz));
                }
            } else {
                ck ^= 0xBAD00021u;
            }
        } else {
            ck ^= 0xBAD00022u;
        }
    } else {
        ck ^= 0xBAD00023u;
    }

    free(src);
    free(dst);
    free(out);
    return ck;
}

/* -------------------------------------------------------------------------
 * Benchmark 2: Upstream xxHash v0.8.4 (XXH32, XXH64, XXH3_64/128 SIMD)
 * ------------------------------------------------------------------------- */
static uint32_t bench_xxhash_simd(void) {
    const size_t buf_size = 65536; /* 64 KiB */
    uint8_t *buf = (uint8_t *)malloc(buf_size);
    if (!buf) {
        return 0xDEAD0002u;
    }

    fill_payload(buf, buf_size, 0x9E3779B9u);
    uint32_t ck = 0x811C9DC5u;

    /* Cover tiny, medium, and large SIMD stripe paths of XXH3 */
    static const size_t lens[] = { 0, 3, 9, 16, 37, 96, 128, 199, 240, 256, 512, 1024, 4096, 16384, 65536 };
    const int n_lens = (int)(sizeof(lens) / sizeof(lens[0]));

    for (int iter = 0; iter < 8; iter++) {
        uint64_t seed = 0x0123456789ABCDEFULL ^ ((uint64_t)iter * 0x9E3779B97F4A7C15ULL);
        for (int i = 0; i < n_lens; i++) {
            size_t len = lens[i];
            XXH32_hash_t h32 = XXH32(buf, len, (XXH32_hash_t)(seed & 0xFFFFFFFFu));
            XXH64_hash_t h64 = XXH64(buf, len, seed);
            XXH64_hash_t h3 = XXH3_64bits(buf, len);
            XXH64_hash_t h3s = XXH3_64bits_withSeed(buf, len, seed);
            XXH128_hash_t h128 = XXH3_128bits(buf, len);

            ck = fnv1a_u32(ck, h32);
            ck = fnv1a_u64(ck, h64);
            ck = fnv1a_u64(ck, h3);
            ck = fnv1a_u64(ck, h3s);
            ck = fnv1a_u64(ck, h128.low64);
            ck = fnv1a_u64(ck, h128.high64);
        }

        /* Heavy SIMD throughput loop over full 64 KiB buffer */
        for (int k = 0; k < 24; k++) {
            size_t off = (size_t)((iter * 257 + k * 521) & 1023);
            size_t len = buf_size - off;
            XXH64_hash_t h3 = XXH3_64bits_withSeed(buf + off, len, seed + (uint64_t)k);
            ck = fnv1a_u64(ck, h3);
        }

        /* Flip a byte deterministically so passes do not fold away */
        buf[(size_t)(iter * 4093) % buf_size] ^= (uint8_t)(0x3Cu + (uint32_t)iter);
    }

    /* Streaming XXH3_64bits verification against one-shot digest */
    XXH3_state_t *st = XXH3_createState();
    if (st) {
        XXH64_hash_t expected = XXH3_64bits(buf, buf_size);
        if (XXH3_64bits_reset(st) == XXH_OK) {
            size_t pos = 0;
            size_t step = 313;
            while (pos < buf_size) {
                size_t chunk = (buf_size - pos < step) ? (buf_size - pos) : step;
                XXH3_64bits_update(st, buf + pos, chunk);
                pos += chunk;
                step = (step * 3u + 17u) & 4095u;
                if (step == 0) {
                    step = 64;
                }
            }
            XXH64_hash_t got = XXH3_64bits_digest(st);
            if (got != expected) {
                ck ^= 0xBAD10001u;
            } else {
                ck = fnv1a_u64(ck, got);
            }
        }
        XXH3_freeState(st);
    }

    free(buf);
    return ck;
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
    ck = bench_miniz_deflate();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("MINIZ_DEFLATE : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_xxhash_simd();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("XXHASH_SIMD   : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));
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
