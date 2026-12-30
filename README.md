# Janus

**A bidirectional binary translator in Rust: `x86_64 / i386 ⇄ ARM64`.**

Janus (named after the two-faced Roman god of doorways) translates in *both* directions with one shared IR:

- **x86_64 / i386 → ARM64**: run Linux x86_64 ELF binaries on Apple Silicon / ARM64 hosts, with a Darwin-aware thunk layer.
- **ARM64 → x86_64**: run ARM64 Mach-O code on x86_64 hosts (SysV and Win64 ABIs, AVX2/BMI), aimed at Windows x64 hosts.

> Crate / CLI names still use the historical prefix `a2x` (`a2x-core`, `a2x`, `a2x_ffi`). A full rename is planned.

## Features

- Single multi-block CFG IR with explicit memory ordering (`Relaxed/Tso/Acquire/Release/SeqCst`) and flag liveness analysis.
- Optimizer: dead-flag elimination, CBZ fusion, post-index/MADD fusion, loop fusion/unrolling, optional list scheduler.
- Direct block chaining (`B`/`BL`), inline caches (IBC), polymorphic call PICs that promote to O(1) call caches, zero-stack-push calling convention, pure-leaf `BL` fast entries.
- Native host thunks for libc/libm (75 SysV x86_64, 45 Darwin libSystem) with inline fast paths (`sqrt`, `floor`, `memcpy`, ...).
- Dynamic PIE ELF linking (`.rela.dyn`/`.rela.plt`/PLT elision), ASLR-relocatable AOT bundles (`.a2xbin`, JIT-free startup).
- C ABI (`a2x.h`) and Go/CGo bindings (`bindings/go`).

## Workspace layout

| Crate | Role |
|---|---|
| `a2x-core` | ISA-to-ISA engine: frontends, IR, optimizer, backends, JIT arena, AOT cache. **No OS dependencies.** |
| `a2x-thunk` | Native libc/libm thunk registries (SysV x86_64, Darwin ARM64). |
| `a2x-os` | OS personalities: Linux ELF64/ELF32 loader + syscalls, Darwin Mach-O loader. |
| `a2x-cli` | `a2x` command: `info`, `bench`, `run`, `run-macho`, `macho-audit`, `aot-compile`. |
| `a2x-ffi` | C ABI shared/static library. |

## Build & test

```bash
cargo test --workspace
cargo build --release --workspace
./target/release/a2x info
```

Cross-checks used in development: `aarch64-unknown-linux-musl` (build), `x86_64-pc-windows-gnu` and `x86_64-unknown-linux-musl` (`cargo check`, 0 warnings). Linking a Windows DLL needs a MinGW/MSVC linker, which has not been exercised yet.

## Usage

```bash
# Run a Linux x86_64 ELF on an ARM64 host
./target/release/a2x run --stats app_x86_64.elf

# Ahead-of-time compile once, then start with zero JIT compiles
./target/release/a2x aot-compile -o app.a2xbin app_x86_64.elf
./target/release/a2x run --aot-bundle app.a2xbin --stats app_x86_64.elf
```

## Benchmarks (honest numbers)

Measured on an Apple Silicon Mac, 3 interleaved rounds, medians; checksums bit-exact against native. **Rosetta 2 was not available on the test host, so there is no Rosetta comparison.** Micro-benchmarks run in 0.1–2 ms, so jitter is significant.

| Workload (AOT, warm) | % of native speed |
|---|---:|
| `dyn_c_app` geomean (memstr / trig / vtable) | ~91% |
| `real_elf_suite` geomean (LZ+CRC32 / bytecode VM / B-tree / JSON) | ~83% |

Known weak spot: the 12-way indirect-dispatch bytecode VM runs at roughly 40–45% of native. Reproduce with `examples/dyn_c_app` and `examples/real_elf_suite`.

## Status

Experimental. Correctness bugs found by the example suites have been fixed with regression tests, but expect unsupported instructions and syscalls on real-world binaries. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
