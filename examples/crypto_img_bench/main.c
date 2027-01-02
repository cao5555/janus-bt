#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vendor/monocypher.h"

#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

#include "test_images.h"

static uint32_t fnv1a_bytes(uint32_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)p[i];
        h *= 0x01000193u;
    }
    return h;
}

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

/* -------------------------------------------------------------------------
 * Benchmark 1: Upstream Monocypher 4.0.2
 *   X25519 + Ed25519 sign/check + XChaCha20-Poly1305 AEAD (64 KiB) + BLAKE2b
 * ------------------------------------------------------------------------- */
static uint32_t bench_monocypher(void) {
    const size_t msg_len = 65536; /* 64 KiB */
    uint8_t *plain = (uint8_t *)malloc(msg_len);
    uint8_t *cipher = (uint8_t *)malloc(msg_len);
    uint8_t *opened = (uint8_t *)malloc(msg_len);
    if (!plain || !cipher || !opened) {
        free(plain);
        free(cipher);
        free(opened);
        return 0xDEAD0001u;
    }

    uint32_t rng = 0x51A7BEEFu;
    for (size_t i = 0; i < msg_len; i++) {
        rng = rng * 1664525u + 1013904223u;
        plain[i] = (uint8_t)(rng >> 24);
    }

    static const uint8_t ad[16] = {
        'j', 'a', 'n', 'u', 's', '-', 'p', 'h', 'a', 's', 'e', '-', '7', '.', '2', '!'
    };
    uint8_t alice_sk[32], alice_pk[32], bob_sk[32], bob_pk[32];
    uint8_t shared_a[32], shared_b[32];
    for (int i = 0; i < 32; i++) {
        alice_sk[i] = (uint8_t)(0x11 + i * 7);
        bob_sk[i] = (uint8_t)(0xA3 + i * 11);
    }

    uint32_t ck = 0x811C9DC5u;

    /* 1. X25519 key exchange (2 rounds) */
    crypto_x25519_public_key(alice_pk, alice_sk);
    crypto_x25519_public_key(bob_pk, bob_sk);
    crypto_x25519(shared_a, alice_sk, bob_pk);
    crypto_x25519(shared_b, bob_sk, alice_pk);
    if (memcmp(shared_a, shared_b, 32) != 0) {
        ck ^= 0xBAD00001u;
    }
    ck = fnv1a_bytes(ck, shared_a, 32);

    /* 2. Ed25519 key pair + sign + verify */
    uint8_t ed_seed[32], ed_sk[64], ed_pk[32], sig[64];
    for (int i = 0; i < 32; i++) {
        ed_seed[i] = (uint8_t)(0x55 ^ (i * 13));
    }
    crypto_eddsa_key_pair(ed_sk, ed_pk, ed_seed);
    crypto_eddsa_sign(sig, ed_sk, plain, 512);
    if (crypto_eddsa_check(sig, ed_pk, plain, 512) != 0) {
        ck ^= 0xBAD00002u;
    }
    /* Negative check: flipping 1 bit must fail verification */
    sig[0] ^= 0x01;
    if (crypto_eddsa_check(sig, ed_pk, plain, 512) == 0) {
        ck ^= 0xBAD00003u;
    }
    sig[0] ^= 0x01;
    ck = fnv1a_bytes(ck, sig, 64);

    /* 3. XChaCha20-Poly1305 AEAD lock + unlock over 64 KiB */
    uint8_t nonce[24], mac[16];
    for (int i = 0; i < 24; i++) {
        nonce[i] = (uint8_t)(0x20 + i * 3);
    }
    crypto_aead_lock(cipher, mac, shared_a, nonce, ad, sizeof(ad), plain, msg_len);
    if (crypto_aead_unlock(opened, mac, shared_b, nonce, ad, sizeof(ad), cipher, msg_len) != 0 ||
        memcmp(plain, opened, msg_len) != 0) {
        ck ^= 0xBAD00004u;
    }
    ck = fnv1a_bytes(ck, mac, 16);
    for (size_t i = 0; i < msg_len; i += 257) {
        ck ^= (uint32_t)cipher[i];
        ck *= 0x01000193u;
    }

    /* 4. BLAKE2b 64-byte digest over 64 KiB */
    uint8_t digest[64];
    crypto_blake2b(digest, sizeof(digest), cipher, msg_len);
    ck = fnv1a_bytes(ck, digest, sizeof(digest));

    free(plain);
    free(cipher);
    free(opened);
    return ck;
}

/* -------------------------------------------------------------------------
 * Benchmark 2: Upstream stb_image.h (PNG + baseline JPEG decode -> RGBA)
 * ------------------------------------------------------------------------- */
static uint32_t bench_stb_image(void) {
    uint32_t ck = 0x811C9DC5u;

    for (int iter = 0; iter < 8; iter++) {
        int w = 0, h = 0, comp = 0;
        unsigned char *png_px = stbi_load_from_memory(
            TEST_PNG_DATA, (int)sizeof(TEST_PNG_DATA), &w, &h, &comp, 4);
        if (!png_px || w != 64 || h != 64) {
            ck ^= 0xBAD10001u;
            stbi_image_free(png_px);
            break;
        }
        ck = fnv1a_u32(ck, (uint32_t)w);
        ck = fnv1a_u32(ck, (uint32_t)h);
        ck = fnv1a_u32(ck, (uint32_t)comp);
        ck = fnv1a_bytes(ck, png_px, (size_t)(w * h * 4));
        stbi_image_free(png_px);

        int jw = 0, jh = 0, jcomp = 0;
        unsigned char *jpg_px = stbi_load_from_memory(
            TEST_JPG_DATA, (int)sizeof(TEST_JPG_DATA), &jw, &jh, &jcomp, 4);
        if (!jpg_px || jw != 64 || jh != 64) {
            ck ^= 0xBAD10002u;
            stbi_image_free(jpg_px);
            break;
        }
        ck = fnv1a_u32(ck, (uint32_t)jw);
        ck = fnv1a_u32(ck, (uint32_t)jh);
        ck = fnv1a_u32(ck, (uint32_t)jcomp);
        ck = fnv1a_bytes(ck, jpg_px, (size_t)(jw * jh * 4));
        stbi_image_free(jpg_px);
    }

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
    ck = bench_monocypher();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("MONOCYPHER : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_stb_image();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("STB_IMAGE  : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));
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
