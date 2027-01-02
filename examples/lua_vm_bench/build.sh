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

TMP_DIR="$(mktemp -d /tmp/janus_lua_vm_bench.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

LUA_SRCS=(
    "$SCRIPT_DIR"/vendor/lapi.c
    "$SCRIPT_DIR"/vendor/lcode.c
    "$SCRIPT_DIR"/vendor/lctype.c
    "$SCRIPT_DIR"/vendor/ldebug.c
    "$SCRIPT_DIR"/vendor/ldo.c
    "$SCRIPT_DIR"/vendor/ldump.c
    "$SCRIPT_DIR"/vendor/lfunc.c
    "$SCRIPT_DIR"/vendor/lgc.c
    "$SCRIPT_DIR"/vendor/llex.c
    "$SCRIPT_DIR"/vendor/lmem.c
    "$SCRIPT_DIR"/vendor/lobject.c
    "$SCRIPT_DIR"/vendor/lopcodes.c
    "$SCRIPT_DIR"/vendor/lparser.c
    "$SCRIPT_DIR"/vendor/lstate.c
    "$SCRIPT_DIR"/vendor/lstring.c
    "$SCRIPT_DIR"/vendor/ltable.c
    "$SCRIPT_DIR"/vendor/ltm.c
    "$SCRIPT_DIR"/vendor/lundump.c
    "$SCRIPT_DIR"/vendor/lvm.c
    "$SCRIPT_DIR"/vendor/lzio.c
    "$SCRIPT_DIR"/vendor/lauxlib.c
    "$SCRIPT_DIR"/vendor/lbaselib.c
    "$SCRIPT_DIR"/vendor/lcorolib.c
    "$SCRIPT_DIR"/vendor/lmathlib.c
    "$SCRIPT_DIR"/vendor/lstrlib.c
    "$SCRIPT_DIR"/vendor/ltablib.c
    "$SCRIPT_DIR"/vendor/lutf8lib.c
)

# 1. Native ARM64 macOS binary (-O3, standard system headers)
"$CLANG" -O3 -w \
    -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/main.c" \
    "${LUA_SRCS[@]}" \
    -lm \
    -o "$TARGET_DIR/lua_vm_native"

# 2. Dynamic PIE x86_64 Linux ELF (-O3 -fPIE, unmodified upstream Lua 5.4.7)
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

OBJS=()
"$CLANG" "${X64_CFLAGS[@]}" -c "$SCRIPT_DIR/main.c" -o "$TMP_DIR/main.o"
OBJS+=("$TMP_DIR/main.o")
for src in "${LUA_SRCS[@]}"; do
    base="$(basename "$src" .c)"
    obj="$TMP_DIR/${base}.o"
    "$CLANG" "${X64_CFLAGS[@]}" -c "$src" -o "$obj"
    OBJS+=("$obj")
done

"$LLD" -flavor gnu -pie \
    -dynamic-linker /lib64/ld-linux-x86-64.so.2 \
    -e _start \
    "${OBJS[@]}" \
    "$TMP_DIR/libc.so.6" \
    -o "$TARGET_DIR/lua_vm_x86_64.elf"

echo "Built:"
echo "  $TARGET_DIR/lua_vm_native"
echo "  $TARGET_DIR/lua_vm_x86_64.elf"
