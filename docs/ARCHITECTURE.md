# Janus (janus) Architecture

## Layered Layout

```text
+-----------------------------------------------------------------------+
|  janus-cli (info / bench / run)                                         |
+-----------------------------------------------------------------------+
|  janus-os (linux-elf ELF64/ELF32, darwin-macho stub)  |  janus-thunk      |
+-----------------------------------------------------------------------+
|  janus-core (pure ISA-to-ISA, zero OS coupling)                         |
|   - frontends: X86Frontend (iced-x86: x86_64 + i386), Arm64Frontend*  |
|   - IR: multi-block CFG, explicit MemOrder, lazy/dead flag metadata   |
|   - opt: Dead Flag Elimination (DFE) backward CFG liveness            |
|   - backends: Arm64Backend (1:1 pinned regs, TSO/LDAR-STLR), X86_64*  |
|   - runtime: MAP_JIT, persistent .januscache, Side-Table (host->guest)  |
+-----------------------------------------------------------------------+
  * Phase 4 bidirectional extension points wired from Day 1
```

## Five Day-1 Anti-Rework Invariants

1. **Zero OS coupling in `janus-core`** — syscalls and loaders live in `janus-os`.
2. **Memory order in IR** — `MemOrder::Tso` lowers to plain `LDR`/`STR` when `TargetCaps::has_tso` is enabled (Apple Silicon), and automatically upgrades to `LDAR`/`STLR` on weakly ordered ARM64 hosts.
3. **Hardware features via `TargetCaps`** — detected dynamically via `sysctlbyname` on macOS Apple Silicon (`FEAT_FlagM`, `FEAT_FlagM2`, `FEAT_AFP`, `FEAT_LSE`, `FEAT_LRCPC`, TSO).
4. **Backend-owned register allocation** — `x86_64`/`i386 → ARM64` locks guest GPRs 1:1 into `X0..X15` for zero spill; Phase 4 `ARM64 → x86_64` plugs in a graph-coloring allocator without changing the IR or optimizer.
5. **Always-on `Side-Table`** — maps every emitted ARM64 instruction group back to its original `guest_pc` for precise `SIGILL`/`SIGSEGV` recovery and SMC invalidation.

## 4-Phase Roadmap

- **Phase 1 (this workspace)**: Apple Silicon MVP (`x86_64` + `i386` → `ARM64`), multi-block CFG IR, DFE optimizer, `TargetCaps`, `MAP_JIT`, `.januscache`, `Side-Table`, static ELF64/ELF32 loader, live benchmark.
- **Phase 2**: Deep Apple Silicon acceleration — global cross-function AOT, `FlagM2`/`AFP` lowering, Indirect Branch Cache (IBC), GhostMac integration (`--translator janus` for Catalina 10.15 & Tiger 10.4.11).
- **Phase 3**: Full-scenario forward expansion — SSE4.2/AVX/AVX2/FMA/x87, full atomics & non-TSO ARM64, SMC page tracking, `darwin-macho` personality (post-Rosetta macOS 28 direct execution).
- **Phase 4**: Bidirectional closure — `Arm64Frontend` + `X86_64Backend` (graph-coloring regalloc + AVX2/AVX-512/APX).
