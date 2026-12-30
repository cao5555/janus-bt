# Janus

**A bidirectional binary translator in Rust: `x86_64 / i386 ⇄ ARM64`.**

Janus (named after the two-faced Roman god of doorways) translates in *both* directions with one shared IR:

- **x86_64 / i386 → ARM64**: run Linux x86_64 ELF binaries on Apple Silicon / ARM64 hosts, with a Darwin-aware thunk layer.
- **ARM64 → x86_64**: run ARM64 Mach-O code on x86_64 hosts (SysV and Win64 ABIs, AVX2/BMI), aimed at Windows x64 hosts.

## Features

- Single multi-block CFG IR with explicit memory ordering (`Relaxed/Tso/Acquire/Release/SeqCst`) and flag liveness analysis.
- Optimizer: dead-flag elimination, CBZ fusion, post-index/MADD fusion, loop fusion/unrolling, optional list scheduler.
- Direct block chaining (`B`/`BL`), inline caches (IBC), polymorphic call PICs that promote to O(1) call caches, zero-stack-push calling convention, pure-leaf `BL` fast entries.
- Native host thunks for libc/libm (75 SysV x86_64, 45 Darwin libSystem) with inline fast paths (`sqrt`, `floor`, `memcpy`, ...).
- Dynamic PIE ELF linking (`.rela.dyn`/`.rela.plt`/PLT elision), persistent `.januscache` AOT region cache, and ASLR-relocatable whole-binary `.janusbin` bundles (JIT-free startup).
- C ABI (`janus.h`, ABI v3) and Go/CGo bindings (`bindings/go`).

## Workspace layout

| Crate | Role |
|---|---|
| `janus-core` | ISA-to-ISA engine: frontends, IR, optimizer, backends, JIT arena, AOT cache. **No OS dependencies.** |
| `janus-thunk` | Native libc/libm thunk registries (SysV x86_64, Darwin ARM64). |
| `janus-os` | OS personalities: Linux ELF64/ELF32 loader + syscalls, Darwin Mach-O loader. |
| `janus-cli` | `janus` command: `info`, `bench`, `run`, `run-macho`, `macho-info`, `macho-audit`, `aot-compile`. |
| `janus-ffi` | C ABI shared/static library (`libjanus_ffi`). |

Supporting directories:

| Path | Contents |
|---|---|
| `examples/dyn_c_app` | C workload (memstr / trig / vtable) used for the main benchmark |
| `examples/real_elf_suite` | LZ+CRC32, bytecode VM, B-tree KV, JSON parse suite |
| `benchmarks/` | Standalone C kernel sources |
| `bindings/go/janus` | Go/CGo bindings for `libjanus_ffi` |
| `crates/janus-ffi/include/janus.h` | Canonical C ABI header (v3) |
| `docs/ARCHITECTURE.md` | Layering, IR invariants, and design notes |

## Requirements

- Rust (edition 2021) with Cargo.
- x86_64 / i386 → ARM64 path: Apple Silicon macOS or ARM64 Linux host.
- ARM64 → x86_64 path: x86_64 Linux or Windows host.
- Building the example x86_64 ELFs uses `clang --target=x86_64-unknown-linux-gnu` and `rust-lld`.

Host capabilities (`TSO`, `FlagM`, `FlagM2`, `AFP`, `LSE`, `LRCPC`, page size) are detected at startup and shown by `janus info`.

## Build & test

```bash
cargo test --workspace
cargo build --release --workspace
./target/release/janus info
```

Example `janus info` output (Apple M6):

```text
Host CPU  : Apple M6
Host Arch : aarch64
TargetCaps: TSO=true FlagM=true FlagM2=true AFP=true LSE=true RCpc=true PageSize=16384
Backends  : arm64 (active + 16MiB JitArena + BL/RET RAS + NEON + IBC), x86_64 (SysV+Win64 + AVX2/FMA3 + hot-reg remap + inline IBC/RAS + C FFI)
Frontends : x86_64 + i386 (GPR + LSE + TLS + REP + SSE/SSE2) via iced-x86, arm64 (AArch64 + arm64e hints + 3-op SIMD/FMA + TPIDRRO_EL0)
Thunks    : 45 Darwin libSystem ARM64 + 75 SysV x86_64 symbols registered
```

Cross-checks used in development: `aarch64-unknown-linux-musl` (build), `x86_64-pc-windows-gnu` and `x86_64-unknown-linux-musl` (`cargo check`, 0 warnings). Linking a Windows DLL needs a MinGW/MSVC linker, which has not been exercised yet.

## Usage

```bash
# Run a Linux x86_64 ELF on an ARM64 host
./target/release/janus run --stats app_x86_64.elf

# Ahead-of-time compile once, then start with zero JIT compiles
./target/release/janus aot-compile -o app.janusbin app_x86_64.elf
./target/release/janus run --aot-bundle app.janusbin --stats app_x86_64.elf
```

Commands:

| Command | Purpose |
|---|---|
| `janus info` | Host CPU capabilities, backends, frontends, thunk inventory |
| `janus bench [--iters N]` | Built-in micro-benchmark |
| `janus run ... <elf>` | Run an x86_64 / i386 Linux ELF |
| `janus aot-compile ... <elf\|mach-o>` | Compile a whole-binary ASLR-relocatable `.janusbin` bundle |
| `janus run-macho ... <mach-o>` | Run ARM64 Mach-O code through the x86_64 backend |
| `janus macho-info <mach-o>` | Report Mach-O metadata |
| `janus macho-audit ... <mach-o>` | Audit ARM64 Mach-O coverage before translation |

`run` options: `--no-dfe`, `--no-tso`, `--no-ibc`, `--sched`/`--no-sched`, `--no-thunks`, `--stats`, `--aot-cache <dir>`, `--aot-bundle <file.janusbin>`, `--dump-ir`.

## Embedding

- **C ABI**: `cargo build --release -p janus-ffi` produces `libjanus_ffi.dylib` / `.so` / `.a` (or `janus_ffi.dll`); include `crates/janus-ffi/include/janus.h` (ABI v3).
- **Go**: `bindings/go/janus` links `libjanus_ffi` from `target/release` via CGo; module path `github.com/cao5555/janus-bt/bindings/go/janus`.

## Benchmarks (honest numbers)

Measured on an Apple Silicon Mac, 3 interleaved rounds, medians; checksums bit-exact against native. **Rosetta 2 was not available on the test host, so there is no Rosetta comparison.** Micro-benchmarks run in 0.1–2 ms, so jitter is significant.

| Workload (AOT, warm) | % of native speed |
|---|---:|
| `dyn_c_app` geomean (memstr / trig / vtable) | ~91% |
| `real_elf_suite` geomean (LZ+CRC32 / bytecode VM / B-tree / JSON) | ~83% |

Known weak spot: the 12-way indirect-dispatch bytecode VM runs at roughly 40–45% of native.

Reproduce with `examples/dyn_c_app` and `examples/real_elf_suite`: build each workload natively and as an x86_64 ELF, then run with `janus run --stats` (or `--aot-bundle`) and compare checksums and timings.

## Status

Experimental. Correctness bugs found by the example suites have been fixed with regression tests, but expect unsupported instructions and syscalls on real-world binaries. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
