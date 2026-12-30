#include "suite.h"

#define LZ_WIN_SIZE 32768u
#define LZ_WIN_MASK (LZ_WIN_SIZE - 1u)
#define LZ_HASH_BITS 12u
#define LZ_HASH_SIZE (1u << LZ_HASH_BITS)
#define LZ_MIN_MATCH 3u
#define LZ_MAX_MATCH 130u
#define LZ_PAYLOAD_LEN 65536u

static uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline uint32_t hash3(const uint8_t *p) {
    uint32_t v = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[2];
    return (v * 0x9E3779B1u) >> (32u - LZ_HASH_BITS);
}

static size_t lz_compress(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    int32_t *head = (int32_t *)malloc(LZ_HASH_SIZE * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc(LZ_WIN_SIZE * sizeof(int32_t));
    if (!head || !prev) {
        free(head);
        free(prev);
        return 0;
    }
    memset(head, 0xFF, LZ_HASH_SIZE * sizeof(int32_t));
    memset(prev, 0xFF, LZ_WIN_SIZE * sizeof(int32_t));

    size_t pos = 0;
    size_t op = 0;
    while (pos < in_len && op + 4 < out_cap) {
        size_t best_len = 0;
        size_t best_dist = 0;
        if (pos + LZ_MIN_MATCH <= in_len) {
            uint32_t h = hash3(in + pos);
            int32_t cand = head[h];
            int chain = 0;
            while (cand >= 0 && chain < 16) {
                size_t cpos = (size_t)cand;
                if (pos - cpos > LZ_WIN_SIZE) {
                    break;
                }
                size_t limit = in_len - pos;
                if (limit > LZ_MAX_MATCH) {
                    limit = LZ_MAX_MATCH;
                }
                size_t m = 0;
                while (m < limit && in[cpos + m] == in[pos + m]) {
                    m++;
                }
                if (m >= LZ_MIN_MATCH && m > best_len) {
                    best_len = m;
                    best_dist = pos - cpos;
                    if (m == limit) {
                        break;
                    }
                }
                cand = prev[cpos & LZ_WIN_MASK];
                chain++;
            }
            prev[pos & LZ_WIN_MASK] = head[h];
            head[h] = (int32_t)pos;
        }
        if (best_len >= LZ_MIN_MATCH) {
            uint8_t dist_lo = (uint8_t)(best_dist & 0xFFu);
            uint8_t dist_hi = (uint8_t)((best_dist >> 8) & 0xFFu);
            out[op++] = (uint8_t)(0x80u | (best_len - LZ_MIN_MATCH));
            out[op++] = dist_lo;
            out[op++] = dist_hi;
            for (size_t k = 1; k < best_len; k++) {
                if (pos + k + LZ_MIN_MATCH <= in_len) {
                    uint32_t hk = hash3(in + pos + k);
                    prev[(pos + k) & LZ_WIN_MASK] = head[hk];
                    head[hk] = (int32_t)(pos + k);
                }
            }
            pos += best_len;
        } else {
            size_t lit_start = pos;
            size_t lit_len = 1;
            while (lit_start + lit_len < in_len && lit_len < 128u) {
                uint32_t next_h = (lit_start + lit_len + LZ_MIN_MATCH <= in_len)
                                      ? hash3(in + lit_start + lit_len)
                                      : 0u;
                if (lit_start + lit_len + LZ_MIN_MATCH <= in_len && head[next_h] >= 0 &&
                    (lit_start + lit_len - (size_t)head[next_h]) <= LZ_WIN_SIZE) {
                    break;
                }
                if (lit_start + lit_len + LZ_MIN_MATCH <= in_len) {
                    prev[(lit_start + lit_len) & LZ_WIN_MASK] = head[next_h];
                    head[next_h] = (int32_t)(lit_start + lit_len);
                }
                lit_len++;
            }
            if (op + 1 + lit_len >= out_cap) {
                break;
            }
            out[op++] = (uint8_t)(lit_len - 1u);
            memcpy(out + op, in + lit_start, lit_len);
            op += lit_len;
            pos += lit_len;
        }
    }
    free(prev);
    free(head);
    return op;
}

static size_t lz_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t ip = 0;
    size_t op = 0;
    while (ip < in_len) {
        uint8_t tok = in[ip++];
        if ((tok & 0x80u) != 0u) {
            if (ip + 2 > in_len) {
                return 0;
            }
            size_t len = (size_t)(tok & 0x7Fu) + LZ_MIN_MATCH;
            size_t dist = (size_t)in[ip] | ((size_t)in[ip + 1] << 8);
            ip += 2;
            if (dist == 0 || dist > op || op + len > out_cap) {
                return 0;
            }
            for (size_t k = 0; k < len; k++) {
                out[op] = out[op - dist];
                op++;
            }
        } else {
            size_t lit_len = (size_t)(tok & 0x7Fu) + 1u;
            if (ip + lit_len > in_len || op + lit_len > out_cap) {
                return 0;
            }
            memcpy(out + op, in + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
    }
    return op;
}

uint32_t bench_lz_crc32(void) {
    uint8_t *src = (uint8_t *)malloc(LZ_PAYLOAD_LEN);
    uint8_t *comp = (uint8_t *)calloc(LZ_PAYLOAD_LEN + 4096u, 1);
    uint8_t *decomp = (uint8_t *)malloc(LZ_PAYLOAD_LEN);
    if (!src || !comp || !decomp) {
        free(src);
        free(comp);
        free(decomp);
        return 0;
    }

    size_t off = 0;
    uint32_t idx = 0;
    while (off + 96 < LZ_PAYLOAD_LEN) {
        int n = snprintf(
            (char *)(src + off),
            LZ_PAYLOAD_LEN - off,
            "{\"id\":%u,\"svc\":\"auth-gw\",\"ok\":%u,\"lat\":%u,\"msg\":\"request_handled_ok\"}\n",
            idx,
            idx & 1u,
            (idx * 37u) % 250u);
        if (n <= 0) {
            break;
        }
        off += (size_t)n;
        idx++;
    }
    if (off < LZ_PAYLOAD_LEN) {
        memset(src + off, 'Z', LZ_PAYLOAD_LEN - off);
    }

    uint32_t orig_crc = crc32_ieee(src, LZ_PAYLOAD_LEN);
    uint32_t acc = orig_crc;
    for (int round = 0; round < 3; round++) {
        size_t clen = lz_compress(src, LZ_PAYLOAD_LEN, comp, LZ_PAYLOAD_LEN + 4096u);
        size_t dlen = lz_decompress(comp, clen, decomp, LZ_PAYLOAD_LEN);
        if (dlen != LZ_PAYLOAD_LEN || memcmp(src, decomp, LZ_PAYLOAD_LEN) != 0) {
            acc = 0xDEAD0001u;
            break;
        }
        uint32_t dcrc = crc32_ieee(decomp, dlen);
        acc ^= dcrc ^ (uint32_t)(clen * (size_t)(round + 17));
        acc *= 0x01000193u;
    }

    free(decomp);
    free(comp);
    free(src);
    return acc;
}
