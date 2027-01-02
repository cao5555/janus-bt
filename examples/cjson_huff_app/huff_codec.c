#include "app.h"

#define HUFF_SYMS 256
#define HUFF_MAX_BITS 15
#define HUFF_PAYLOAD_LEN 32768u

typedef struct HuffNode {
    uint32_t freq;
    int32_t sym;
    int32_t left;
    int32_t right;
} HuffNode;

static uint32_t adler32_sum(const uint8_t *buf, size_t len) {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

static void heap_push(int32_t *heap, int *hsize, int32_t idx, const HuffNode *nodes) {
    int i = (*hsize)++;
    heap[i] = idx;
    while (i > 0) {
        int parent = (i - 1) >> 1;
        uint32_t fp = nodes[heap[parent]].freq;
        uint32_t fc = nodes[heap[i]].freq;
        if (fp < fc || (fp == fc && heap[parent] < heap[i])) {
            break;
        }
        int32_t tmp = heap[parent];
        heap[parent] = heap[i];
        heap[i] = tmp;
        i = parent;
    }
}

static int32_t heap_pop(int32_t *heap, int *hsize, const HuffNode *nodes) {
    int32_t top = heap[0];
    int n = --(*hsize);
    heap[0] = heap[n];
    int i = 0;
    while (1) {
        int l = i * 2 + 1;
        int r = l + 1;
        int best = i;
        if (l < n) {
            uint32_t fl = nodes[heap[l]].freq;
            uint32_t fb = nodes[heap[best]].freq;
            if (fl < fb || (fl == fb && heap[l] < heap[best])) {
                best = l;
            }
        }
        if (r < n) {
            uint32_t fr = nodes[heap[r]].freq;
            uint32_t fb = nodes[heap[best]].freq;
            if (fr < fb || (fr == fb && heap[r] < heap[best])) {
                best = r;
            }
        }
        if (best == i) {
            break;
        }
        int32_t tmp = heap[i];
        heap[i] = heap[best];
        heap[best] = tmp;
        i = best;
    }
    return top;
}

static void collect_depths(const HuffNode *nodes, int32_t idx, uint8_t depth, uint8_t *lens) {
    if (nodes[idx].sym >= 0) {
        lens[nodes[idx].sym] = depth ? depth : 1;
        return;
    }
    if (nodes[idx].left >= 0) {
        collect_depths(nodes, nodes[idx].left, (uint8_t)(depth + 1), lens);
    }
    if (nodes[idx].right >= 0) {
        collect_depths(nodes, nodes[idx].right, (uint8_t)(depth + 1), lens);
    }
}

static void build_canonical_codes(const uint8_t *lens, uint32_t *codes, int *max_len) {
    uint32_t bl_count[32];
    uint32_t next_code[32];
    memset(bl_count, 0, sizeof(bl_count));
    int ml = 0;
    for (int i = 0; i < HUFF_SYMS; i++) {
        if (lens[i] > 0) {
            bl_count[lens[i]]++;
            if (lens[i] > ml) {
                ml = lens[i];
            }
        }
    }
    uint32_t code = 0;
    for (int bits = 1; bits <= ml; bits++) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (int i = 0; i < HUFF_SYMS; i++) {
        uint8_t l = lens[i];
        codes[i] = l ? next_code[l]++ : 0;
    }
    *max_len = ml;
}

static size_t huff_encode(const uint8_t *in, size_t n, const uint8_t *lens, const uint32_t *codes, uint8_t *out) {
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    size_t op = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t s = in[i];
        uint8_t l = lens[s];
        bitbuf = (bitbuf << l) | codes[s];
        bitcnt += l;
        while (bitcnt >= 8) {
            bitcnt -= 8;
            out[op++] = (uint8_t)((bitbuf >> bitcnt) & 0xFFu);
        }
    }
    if (bitcnt > 0) {
        out[op++] = (uint8_t)((bitbuf << (8 - bitcnt)) & 0xFFu);
    }
    return op;
}

static size_t huff_decode(const uint8_t *in, size_t in_len, const uint8_t *lens, const uint32_t *codes, uint8_t *out, size_t out_n) {
    int32_t left[HUFF_SYMS * 2 + 4];
    int32_t right[HUFF_SYMS * 2 + 4];
    int32_t sym[HUFF_SYMS * 2 + 4];
    memset(left, 0xFF, sizeof(left));
    memset(right, 0xFF, sizeof(right));
    memset(sym, 0xFF, sizeof(sym));
    int n_nodes = 1;
    for (int s = 0; s < HUFF_SYMS; s++) {
        uint8_t l = lens[s];
        if (!l) {
            continue;
        }
        int cur = 0;
        for (int b = l - 1; b >= 0; b--) {
            int bit = (int)((codes[s] >> b) & 1u);
            int32_t *edge = bit ? &right[cur] : &left[cur];
            if (*edge < 0) {
                *edge = n_nodes++;
            }
            cur = *edge;
        }
        sym[cur] = s;
    }

    size_t op = 0;
    int cur = 0;
    for (size_t ip = 0; ip < in_len && op < out_n; ip++) {
        uint8_t byte = in[ip];
        for (int b = 7; b >= 0 && op < out_n; b--) {
            int bit = (int)((byte >> b) & 1u);
            cur = bit ? right[cur] : left[cur];
            if (cur < 0) {
                return 0;
            }
            if (sym[cur] >= 0) {
                out[op++] = (uint8_t)sym[cur];
                cur = 0;
            }
        }
    }
    return op;
}

uint32_t bench_huff_codec(void) {
    uint8_t *src = (uint8_t *)malloc(HUFF_PAYLOAD_LEN);
    uint8_t *comp = (uint8_t *)calloc(HUFF_PAYLOAD_LEN * 2, 1);
    uint8_t *dec = (uint8_t *)malloc(HUFF_PAYLOAD_LEN);
    if (!src || !comp || !dec) {
        free(src);
        free(comp);
        free(dec);
        return 0;
    }

    size_t off = 0;
    uint32_t idx = 0;
    while (off + 80 < HUFF_PAYLOAD_LEN) {
        int n = snprintf(
            (char *)(src + off),
            HUFF_PAYLOAD_LEN - off,
            "GET /api/v1/item/%u HTTP/1.1\r\nHost: janus.local\r\nX-Seq: %u\r\n\r\n",
            idx % 64u,
            idx);
        if (n <= 0) {
            break;
        }
        off += (size_t)n;
        idx++;
    }
    if (off < HUFF_PAYLOAD_LEN) {
        memset(src + off, 'A', HUFF_PAYLOAD_LEN - off);
    }

    uint32_t freq[HUFF_SYMS];
    memset(freq, 0, sizeof(freq));
    for (size_t i = 0; i < HUFF_PAYLOAD_LEN; i++) {
        freq[src[i]]++;
    }

    HuffNode nodes[HUFF_SYMS * 2 + 4];
    int32_t heap[HUFF_SYMS + 4];
    int n_nodes = 0;
    int hsize = 0;
    for (int i = 0; i < HUFF_SYMS; i++) {
        if (freq[i] > 0) {
            nodes[n_nodes].freq = freq[i];
            nodes[n_nodes].sym = i;
            nodes[n_nodes].left = -1;
            nodes[n_nodes].right = -1;
            heap_push(heap, &hsize, n_nodes, nodes);
            n_nodes++;
        }
    }
    while (hsize > 1) {
        int32_t a = heap_pop(heap, &hsize, nodes);
        int32_t b = heap_pop(heap, &hsize, nodes);
        nodes[n_nodes].freq = nodes[a].freq + nodes[b].freq;
        nodes[n_nodes].sym = -1;
        nodes[n_nodes].left = a;
        nodes[n_nodes].right = b;
        heap_push(heap, &hsize, n_nodes, nodes);
        n_nodes++;
    }

    uint8_t lens[HUFF_SYMS];
    uint32_t codes[HUFF_SYMS];
    memset(lens, 0, sizeof(lens));
    collect_depths(nodes, heap[0], 0, lens);
    int max_len = 0;
    build_canonical_codes(lens, codes, &max_len);

    size_t clen = huff_encode(src, HUFF_PAYLOAD_LEN, lens, codes, comp);
    size_t dlen = huff_decode(comp, clen, lens, codes, dec, HUFF_PAYLOAD_LEN);
    uint32_t a1 = adler32_sum(src, HUFF_PAYLOAD_LEN);
    uint32_t a2 = adler32_sum(dec, dlen);
    uint32_t res = (dlen == HUFF_PAYLOAD_LEN && a1 == a2 && memcmp(src, dec, HUFF_PAYLOAD_LEN) == 0)
                       ? (a2 ^ (uint32_t)clen ^ (uint32_t)(max_len << 20))
                       : 0xDEAD0002u;

    free(dec);
    free(comp);
    free(src);
    return res;
}
