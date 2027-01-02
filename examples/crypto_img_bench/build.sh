#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TARGET_DIR="$REPO_ROOT/target"
mkdir -p "$TARGET_DIR"

CLANG="${CLANG:-/usr/bin/clang}"
if command -v rust-lld >/dev/null 2>&1; then
    LLD="$(command -v rust-lld)"
elif [ -x "$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/rust-lld" ]; then
    LLD="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/rust-lld"
else
    echo "error: rust-lld not found" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d /tmp/janus_crypto_img_bench.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

# 1. Native ARM64 macOS binary (-O3, standard system headers)
"$CLANG" -O3 -Wall -Wno-unused-function \
    -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/main.c" \
    "$SCRIPT_DIR/vendor/monocypher.c" \
    -lm \
    -o "$TARGET_DIR/crypto_img_native"

# 2. Dynamic PIE x86_64 Linux ELF (-O3 -fPIE, unmodified upstream sources)
"$CLANG" --target=x86_64-unknown-linux-gnu -O2 -fPIC -w -c \
    "$SCRIPT_DIR/stub_libc.c" -o "$TMP_DIR/stub_libc.o"
"$LLD" -flavor gnu -shared -soname libc.so.6 \
    "$TMP_DIR/stub_libc.o" -o "$TMP_DIR/libc.so.6"

X64_CFLAGS=(
    --target=x86_64-unknown-linux-gnu
    -O3
    -fPIE
    -isystem "$SCRIPT_DIR/linux_inc"
    -I"$SCRIPT_DIR"
)

"$CLANG" "${X64_CFLAGS[@]}" -c "$SCRIPT_DIR/main.c" -o "$TMP_DIR/main.o"
"$CLANG" "${X64_CFLAGS[@]}" -c "$SCRIPT_DIR/vendor/monocypher.c" -o "$TMP_DIR/monocypher.o"

"$LLD" -flavor gnu -pie \
    -dynamic-linker /lib64/ld-linux-x86-64.so.2 \
    -e _start \
    "$TMP_DIR/main.o" \
    "$TMP_DIR/monocypher.o" \
    "$TMP_DIR/libc.so.6" \
    -o "$TARGET_DIR/crypto_img_x86_64.elf"

echo "Built:"
echo "  $TARGET_DIR/crypto_img_native"
echo "  $TARGET_DIR/crypto_img_x86_64.elf"
