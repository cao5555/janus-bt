#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vendor/lz4.h"
#include "vendor/cJSON.h"

static uint32_t fnv1a_step(uint32_t h, uint32_t v) {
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

static uint32_t fnv1a_bytes(uint32_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)p[i];
        h *= 0x01000193u;
    }
    return h;
}

/* -------------------------------------------------------------------------
 * Benchmark 1: Upstream LZ4 v1.10.0 (block default, fast, and streaming)
 * ------------------------------------------------------------------------- */
static uint32_t bench_lz4_codec(void) {
    const int src_size = 131072; /* 128 KiB */
    const int max_dst = LZ4_compressBound(src_size);

    uint8_t *src = (uint8_t *)malloc((size_t)src_size);
    uint8_t *dst = (uint8_t *)malloc((size_t)max_dst);
    uint8_t *out = (uint8_t *)malloc((size_t)src_size);
    if (!src || !dst || !out) {
        free(src);
        free(dst);
        free(out);
        return 0xDEAD0001u;
    }

    /* Populate realistic mixed structured telemetry + dictionary phrases + LCG entropy */
    static const char *phrases[4] = {
        "{\"service\":\"gateway-edge\",\"region\":\"us-west-2\",\"status\":\"healthy\",\"latency_ms\":12.45,\"ok\":true}\n",
        "{\"service\":\"auth-signer\",\"region\":\"eu-central-1\",\"status\":\"healthy\",\"latency_ms\":3.18,\"ok\":true}\n",
        "{\"service\":\"kv-shard-07\",\"region\":\"ap-northeast-1\",\"status\":\"degraded\",\"latency_ms\":84.90,\"ok\":false}\n",
        "{\"service\":\"stream-ingest\",\"region\":\"us-east-1\",\"status\":\"healthy\",\"latency_ms\":7.62,\"ok\":true}\n"
    };

    uint32_t rng = 0x13579BDFu;
    int pos = 0;
    while (pos < src_size) {
        rng = rng * 1664525u + 1013904223u;
        if ((rng & 3u) != 0u) {
            const char *ph = phrases[(rng >> 8) & 3u];
            int plen = (int)strlen(ph);
            int copy_n = (src_size - pos < plen) ? (src_size - pos) : plen;
            memcpy(src + pos, ph, (size_t)copy_n);
            pos += copy_n;
        } else {
            int chunk = 32 + (int)((rng >> 16) & 63u);
            if (chunk > src_size - pos) {
                chunk = src_size - pos;
            }
            for (int k = 0; k < chunk; k++) {
                rng = rng * 1664525u + 1013904223u;
                src[pos + k] = (uint8_t)(rng >> 24);
            }
            pos += chunk;
        }
    }

    uint32_t ck = 0x811C9DC5u;

    /* 16 rounds of block compress + safe decompress + round-trip verification */
    for (int iter = 0; iter < 16; iter++) {
        int comp_sz;
        if ((iter & 1) == 0) {
            comp_sz = LZ4_compress_default((const char *)src, (char *)dst, src_size, max_dst);
        } else {
            comp_sz = LZ4_compress_fast((const char *)src, (char *)dst, src_size, max_dst, 2 + (iter & 3));
        }
        if (comp_sz <= 0) {
            ck ^= 0xBAD00001u;
            break;
        }

        int dec_sz = LZ4_decompress_safe((const char *)dst, (char *)out, comp_sz, src_size);
        if (dec_sz != src_size || memcmp(src, out, (size_t)src_size) != 0) {
            ck ^= 0xBAD00002u;
            break;
        }

        ck = fnv1a_step(ck, (uint32_t)comp_sz);
        /* Sample compressed + decompressed bytes deterministically */
        for (int s = 0; s < comp_sz; s += 257) {
            ck ^= (uint32_t)dst[s];
            ck *= 0x01000193u;
        }
        for (int s = iter & 15; s < src_size; s += 1021) {
            ck ^= (uint32_t)out[s];
            ck *= 0x01000193u;
        }

        /* Deterministically perturb input for the next round */
        int patch_off = (iter * 7919) % (src_size - 64);
        for (int k = 0; k < 64; k++) {
            src[patch_off + k] ^= (uint8_t)(0xA5u + (uint32_t)iter + (uint32_t)k);
        }
    }

    /* Streaming LZ4 API exercise (4 chained 16 KiB blocks with rolling dictionary) */
    LZ4_stream_t *stream = LZ4_createStream();
    if (stream) {
        const int blk_sz = 16384;
        const int blk_max = LZ4_compressBound(blk_sz);
        uint8_t *ring = (uint8_t *)malloc((size_t)(blk_sz * 4));
        uint8_t *dec_ring = (uint8_t *)malloc((size_t)(blk_sz * 4));
        if (ring && dec_ring) {
            memcpy(ring, src, (size_t)(blk_sz * 4));
            for (int b = 0; b < 4; b++) {
                const char *cur_in = (const char *)(ring + b * blk_sz);
                int csz = LZ4_compress_fast_continue(stream, cur_in, (char *)dst, blk_sz, blk_max, 1);
                if (csz <= 0) {
                    ck ^= 0xBAD00003u;
                    break;
                }
                const char *dict = (b > 0) ? (const char *)dec_ring : NULL;
                int dict_sz = b * blk_sz;
                int dsz = LZ4_decompress_safe_usingDict(
                    (const char *)dst,
                    (char *)(dec_ring + b * blk_sz),
                    csz,
                    blk_sz,
                    dict,
                    dict_sz);
                if (dsz != blk_sz || memcmp(cur_in, dec_ring + b * blk_sz, (size_t)blk_sz) != 0) {
                    ck ^= 0xBAD00004u;
                    break;
                }
                ck = fnv1a_step(ck, (uint32_t)csz);
                ck = fnv1a_bytes(ck, dec_ring + b * blk_sz, 64);
            }
        }
        free(ring);
        free(dec_ring);
        LZ4_freeStream(stream);
    }

    free(src);
    free(dst);
    free(out);
    return ck;
}

/* -------------------------------------------------------------------------
 * Benchmark 2: Upstream DaveGamble/cJSON v1.7.18 (parse, query, dup, print, minify)
 * ------------------------------------------------------------------------- */
static uint32_t hash_cjson_tree(const cJSON *node, uint32_t ck) {
    for (const cJSON *cur = node; cur != NULL; cur = cur->next) {
        ck = fnv1a_step(ck, (uint32_t)(cur->type & 0xFF));
        if (cur->string) {
            ck = fnv1a_bytes(ck, (const uint8_t *)cur->string, strlen(cur->string));
        }
        if (cJSON_IsString(cur) && cur->valuestring) {
            ck = fnv1a_bytes(ck, (const uint8_t *)cur->valuestring, strlen(cur->valuestring));
        } else if (cJSON_IsNumber(cur)) {
            int64_t q = (int64_t)(cur->valuedouble * 1000.0 + (cur->valuedouble >= 0.0 ? 0.5 : -0.5));
            ck = fnv1a_step(ck, (uint32_t)(q & 0xFFFFFFFFu));
            ck = fnv1a_step(ck, (uint32_t)((uint64_t)q >> 32));
        } else if (cur->child) {
            ck = hash_cjson_tree(cur->child, ck);
        }
    }
    return ck;
}

static uint32_t bench_cjson_dom(void) {
    const size_t buf_cap = 32768;
    char *doc = (char *)malloc(buf_cap);
    if (!doc) {
        return 0xDEAD0002u;
    }

    /* Construct a deterministic ~14 KiB nested RFC-8259 JSON payload */
    size_t off = 0;
    off += (size_t)snprintf(
        doc + off, buf_cap - off,
        "{\"cluster\":\"janus-prod-01\",\"version\":7,\"active\":true,\"canary\":null,\"nodes\":[");

    for (int i = 0; i < 48; i++) {
        int lat_i = 5 + ((i * 17) % 120);
        int lat_f = (i * 37 + 13) % 1000;
        int cpu = 12 + ((i * 23) % 85);
        int ok = (i % 7) != 0;
        off += (size_t)snprintf(
            doc + off, buf_cap - off,
            "%s{\"id\":%d,\"host\":\"node-%02d.internal\",\"zone\":\"z%d\","
            "\"metrics\":{\"latency\":%d.%03d,\"cpu\":%d,\"rps\":%d},"
            "\"tags\":[\"tier-%d\",\"rev\\u002d%02d\"],\"healthy\":%s,\"note\":%s}",
            (i == 0 ? "" : ","),
            1000 + i,
            i,
            i & 3,
            lat_i, lat_f,
            cpu,
            250 + i * 19,
            i % 3,
            i & 15,
            ok ? "true" : "false",
            (i & 7) == 0 ? "null" : "\"nominal\\tstate\"");
    }
    off += (size_t)snprintf(doc + off, buf_cap - off, "]}");

    uint32_t ck = 0x811C9DC5u;

    for (int iter = 0; iter < 12; iter++) {
        cJSON *root = cJSON_Parse(doc);
        if (!root) {
            ck ^= 0xBAD10001u;
            break;
        }

        /* Case-sensitive and case-insensitive object lookup (exercises tolower!) */
        cJSON *cluster = cJSON_GetObjectItemCaseSensitive(root, "cluster");
        cJSON *version_ci = cJSON_GetObjectItem(root, "VERSION");
        cJSON *nodes = cJSON_GetObjectItemCaseSensitive(root, "nodes");

        if (!cJSON_IsString(cluster) || !cJSON_IsNumber(version_ci) || !cJSON_IsArray(nodes)) {
            ck ^= 0xBAD10002u;
            cJSON_Delete(root);
            break;
        }

        ck = fnv1a_bytes(ck, (const uint8_t *)cluster->valuestring, strlen(cluster->valuestring));
        ck = fnv1a_step(ck, (uint32_t)version_ci->valueint);

        int count = cJSON_GetArraySize(nodes);
        ck = fnv1a_step(ck, (uint32_t)count);

        /* Deep DOM traversal */
        ck = hash_cjson_tree(root, ck);

        /* Duplicate + structural compare */
        cJSON *dup = cJSON_Duplicate(root, 1);
        if (!dup || !cJSON_Compare(root, dup, 1)) {
            ck ^= 0xBAD10003u;
            cJSON_Delete(dup);
            cJSON_Delete(root);
            break;
        }

        /* Mutate duplicated DOM */
        cJSON_AddNumberToObject(dup, "iter", (double)(iter + 1));
        cJSON_AddStringToObject(dup, "digest_tag", (iter & 1) ? "odd-pass" : "even-pass");
        cJSON *dup_nodes = cJSON_GetObjectItemCaseSensitive(dup, "nodes");
        if (dup_nodes && cJSON_GetArraySize(dup_nodes) > 4) {
            cJSON_DeleteItemFromArray(dup_nodes, iter % 4);
        }

        /* Serialize unformatted, re-parse, and verify structural equality */
        char *printed = cJSON_PrintUnformatted(dup);
        if (!printed) {
            ck ^= 0xBAD10004u;
            cJSON_Delete(dup);
            cJSON_Delete(root);
            break;
        }
        cJSON *reparsed = cJSON_Parse(printed);
        if (!reparsed || !cJSON_Compare(dup, reparsed, 1)) {
            ck ^= 0xBAD10005u;
        } else {
            ck = hash_cjson_tree(reparsed, ck);
        }
        cJSON_Delete(reparsed);
        cJSON_free(printed);

        /* Pretty-print a single node item + cJSON_Minify round-trip */
        cJSON *sample = cJSON_GetArrayItem(nodes, (iter * 3) % count);
        char *pretty = cJSON_Print(sample);
        if (pretty) {
            cJSON_Minify(pretty);
            cJSON *mini_parsed = cJSON_Parse(pretty);
            if (!mini_parsed || !cJSON_Compare(sample, mini_parsed, 1)) {
                ck ^= 0xBAD10006u;
            } else {
                ck = hash_cjson_tree(mini_parsed, ck);
            }
            cJSON_Delete(mini_parsed);
            cJSON_free(pretty);
        }

        cJSON_Delete(dup);
        cJSON_Delete(root);
    }

    free(doc);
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
    ck = bench_lz4_codec();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("LZ4_CODEC  : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_cjson_dom();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("CJSON_DOM  : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));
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
