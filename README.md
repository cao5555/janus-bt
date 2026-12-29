# a2x

Apple Silicon-first, strictly decoupled bidirectional binary translator (`x86_64 / i386 ↔ ARM64`) written in Rust.

## Design Highlights

- **3-Layer Decoupling**:
  - `a2x-core`: Pure ISA-to-ISA engine (`GuestFrontend` → SSA-style multi-block CFG IR → optimizer passes → `HostBackend` + `Side-Table` + persistent `.a2xcache` + `MAP_JIT` runtime). Zero OS dependencies.
  - `a2x-thunk`: Pluggable native host library thunk registry (`memcpy`, `memset`, `memcmp`, expandable to `libm`/GPU).
  - `a2x-os`: Pluggable OS personalities (`linux-elf` ELF64/ELF32 implemented; `darwin-macho` placeholder for Phase 3 macOS 28 direct execution).
  - `a2x-cli`: `a2x info`, `a2x bench`, and `a2x run`.
- **Day-1 Anti-Rework Rules**:
  1. Strict OS/ISA separation (`a2x-core` knows nothing about Linux/Darwin/Windows).
  2. Explicit memory ordering in IR (`MemOrder::Relaxed` / `Tso` / `Acquire` / `Release` / `SeqCst`).
  3. Hardware capabilities abstracted via `TargetCaps` (`has_tso`, `has_flagm`, `has_flagm2`, `has_afp`, `has_lse`, `has_rcpc`, `has_avx2`, `has_apx`).
  4. Virtual register IR with pinned 1:1 backend allocation on `x86 → ARM64`, ready for graph-coloring allocation on `ARM64 → x86_64`.
  5. Every compiled region emits a `Side-Table` (`host_offset → guest_pc`) for precise fault recovery and SMC support.

## Quick Start

```bash
rustup run nightly-2026-11-03 cargo test --workspace
rustup run nightly-2026-11-03 cargo build --release
./target/release/a2x info
./target/release/a2x bench
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full 4-phase roadmap.
