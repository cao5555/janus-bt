#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vendor/lua.h"
#include "vendor/lauxlib.h"
#include "vendor/lualib.h"

static void open_core_libs(lua_State *L) {
    static const luaL_Reg libs[] = {
        { LUA_GNAME,       luaopen_base },
        { LUA_COLIBNAME,   luaopen_coroutine },
        { LUA_TABLIBNAME,  luaopen_table },
        { LUA_STRLIBNAME,  luaopen_string },
        { LUA_MATHLIBNAME, luaopen_math },
        { LUA_UTF8LIBNAME, luaopen_utf8 },
        { NULL, NULL }
    };
    for (const luaL_Reg *lib = libs; lib->func; lib++) {
        luaL_requiref(L, lib->name, lib->func, 1);
        lua_pop(L, 1);
    }
}

/* -------------------------------------------------------------------------
 * Benchmark 1: Lua 5.4.7 VM, parser, compiler, closures, patterns, GC, pcall
 * ------------------------------------------------------------------------- */
static const char *LUA_ALGO_SCRIPT =
    "local function mix(h, v)\n"
    "  h = (h ~ (v & 0xFFFFFFFF)) & 0xFFFFFFFF\n"
    "  h = (h * 0x01000193) & 0xFFFFFFFF\n"
    "  return h\n"
    "end\n"
    "local ck = 0x811C9DC5\n"
    "-- 1. Recursive Fibonacci\n"
    "local function fib(n)\n"
    "  if n < 2 then return n end\n"
    "  return fib(n - 1) + fib(n - 2)\n"
    "end\n"
    "ck = mix(ck, fib(22))\n"
    "-- 2. Sieve of Eratosthenes (N=4000)\n"
    "local N = 4000\n"
    "local sieve = {}\n"
    "for i = 2, N do sieve[i] = true end\n"
    "local primes = 0\n"
    "for i = 2, N do\n"
    "  if sieve[i] then\n"
    "    primes = primes + 1\n"
    "    ck = mix(ck, i)\n"
    "    for j = i * i, N, i do sieve[j] = false end\n"
    "  end\n"
    "end\n"
    "ck = mix(ck, primes)\n"
    "-- 3. Closure + table quicksort (256 deterministic LCG ints)\n"
    "local rng = 0x13579BDF\n"
    "local arr = {}\n"
    "for i = 1, 256 do\n"
    "  rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF\n"
    "  arr[i] = (rng >> 8) & 0xFFFF\n"
    "end\n"
    "local function qsort(a, lo, hi)\n"
    "  if lo >= hi then return end\n"
    "  local pivot = a[(lo + hi) // 2]\n"
    "  local i, j = lo, hi\n"
    "  while i <= j do\n"
    "    while a[i] < pivot do i = i + 1 end\n"
    "    while a[j] > pivot do j = j - 1 end\n"
    "    if i <= j then\n"
    "      a[i], a[j] = a[j], a[i]\n"
    "      i = i + 1\n"
    "      j = j - 1\n"
    "    end\n"
    "  end\n"
    "  if lo < j then qsort(a, lo, j) end\n"
    "  if i < hi then qsort(a, i, hi) end\n"
    "end\n"
    "qsort(arr, 1, #arr)\n"
    "for i = 1, #arr, 7 do ck = mix(ck, arr[i]) end\n"
    "-- 4. String pattern matching & formatting\n"
    "local s = ''\n"
    "for i = 1, 32 do\n"
    "  s = s .. string.format('k%02d=%d;', i, (i * 37) % 100)\n"
    "end\n"
    "local repl, cnt = string.gsub(s, '(%d+);', function(n)\n"
    "  return tostring(tonumber(n) + 1) .. ','\n"
    "end)\n"
    "ck = mix(ck, cnt)\n"
    "for w in string.gmatch(repl, 'k(%d+)=') do ck = mix(ck, tonumber(w)) end\n"
    "-- 5. GC binary tree allocation & traversal\n"
    "local function make_tree(d)\n"
    "  if d == 0 then return { 1 } end\n"
    "  return { make_tree(d - 1), make_tree(d - 1) }\n"
    "end\n"
    "local function check_tree(t)\n"
    "  if not t[2] then return t[1] end\n"
    "  return 1 + check_tree(t[1]) + check_tree(t[2])\n"
    "end\n"
    "local tree_sum = 0\n"
    "for i = 1, 4 do\n"
    "  local tr = make_tree(9)\n"
    "  tree_sum = tree_sum + check_tree(tr)\n"
    "end\n"
    "collectgarbage('collect')\n"
    "ck = mix(ck, tree_sum)\n"
    "-- 6. Protected call error recovery (exercises setjmp/longjmp)\n"
    "local ok, err = pcall(function() error('boom:42') end)\n"
    "if not ok and string.find(tostring(err), 'boom:42', 1, true) then\n"
    "  ck = mix(ck, 0xCAFEBABE)\n"
    "else\n"
    "  ck = mix(ck, 0xDEAD0001)\n"
    "end\n"
    "return ck\n";

static uint32_t bench_lua_algo(void) {
    lua_State *L = luaL_newstate();
    if (!L) return 0xDEAD0001u;
    open_core_libs(L);
    int rc = luaL_dostring(L, LUA_ALGO_SCRIPT);
    uint32_t ck = 0xDEAD0002u;
    if (rc == LUA_OK) {
        ck = (uint32_t)(lua_tointeger(L, -1) & 0xFFFFFFFFULL);
    }
    lua_close(L);
    return ck;
}

/* -------------------------------------------------------------------------
 * Benchmark 2: Lua 5.4.7 FP N-body + math.sin/cos/sqrt + table dispatch
 * ------------------------------------------------------------------------- */
static const char *LUA_NBODY_SCRIPT =
    "local sqrt, sin, cos = math.sqrt, math.sin, math.cos\n"
    "local bodies = {\n"
    "  { x =  0.0, y =  0.0, z =  0.0, vx =  0.0, vy =  0.0, vz =  0.0, m = 1.0 },\n"
    "  { x =  4.8, y = -1.2, z = -0.1, vx =  0.6, vy =  2.8, vz = -0.1, m = 0.00095 },\n"
    "  { x =  8.3, y =  4.1, z = -0.4, vx = -1.0, vy =  1.8, vz =  0.02, m = 0.00028 },\n"
    "}\n"
    "local dt = 0.01\n"
    "for step = 1, 2000 do\n"
    "  for i = 1, #bodies - 1 do\n"
    "    local bi = bodies[i]\n"
    "    for j = i + 1, #bodies do\n"
    "      local bj = bodies[j]\n"
    "      local dx = bi.x - bj.x\n"
    "      local dy = bi.y - bj.y\n"
    "      local dz = bi.z - bj.z\n"
    "      local d2 = dx*dx + dy*dy + dz*dz + 1e-6\n"
    "      local dist = sqrt(d2)\n"
    "      local mag = dt / (d2 * dist)\n"
    "      bi.vx = bi.vx - dx * bj.m * mag\n"
    "      bi.vy = bi.vy - dy * bj.m * mag\n"
    "      bi.vz = bi.vz - dz * bj.m * mag\n"
    "      bj.vx = bj.vx + dx * bi.m * mag\n"
    "      bj.vy = bj.vy + dy * bi.m * mag\n"
    "      bj.vz = bj.vz + dz * bi.m * mag\n"
    "    end\n"
    "  end\n"
    "  for i = 1, #bodies do\n"
    "    local b = bodies[i]\n"
    "    b.x = b.x + dt * b.vx\n"
    "    b.y = b.y + dt * b.vy\n"
    "    b.z = b.z + dt * b.vz\n"
    "  end\n"
    "end\n"
    "local acc = 0.0\n"
    "for i = 1, 500 do\n"
    "  local t = i * 0.013\n"
    "  acc = acc + sin(t) * cos(t * 0.7) + sqrt(t + 1.0)\n"
    "end\n"
    "local ck = 0x811C9DC5\n"
    "local function mix(v)\n"
    "  local q = math.floor(v * 10000.0 + 0.5) & 0xFFFFFFFF\n"
    "  ck = ((ck ~ q) * 0x01000193) & 0xFFFFFFFF\n"
    "end\n"
    "for i = 1, #bodies do\n"
    "  local b = bodies[i]\n"
    "  mix(b.x); mix(b.y); mix(b.z)\n"
    "end\n"
    "mix(acc)\n"
    "return ck\n";

static uint32_t bench_lua_nbody_fp(void) {
    lua_State *L = luaL_newstate();
    if (!L) return 0xDEAD0003u;
    open_core_libs(L);
    int rc = luaL_dostring(L, LUA_NBODY_SCRIPT);
    uint32_t ck = 0xDEAD0004u;
    if (rc == LUA_OK) {
        ck = (uint32_t)(lua_tointeger(L, -1) & 0xFFFFFFFFULL);
    }
    lua_close(L);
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
    ck = bench_lua_algo();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("LUA_VM_ALGO : 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ck = bench_lua_nbody_fp();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("LUA_NBODY_FP: 0x%08x | %.2f ms\n", ck, elapsed_ms(t0, t1));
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
