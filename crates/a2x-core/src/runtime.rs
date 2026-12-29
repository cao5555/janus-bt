//! Execution engine combining frontend, optimizer, backend, `.a2xcache`, `MAP_JIT`, and `Side-Table`.

use crate::backend::arm64::Arm64Backend;
use crate::backend::HostBackend;
use crate::cache::{AotCache, CachedArtifact};
use crate::caps::TargetCaps;
use crate::frontend::x86::X86Frontend;
use crate::frontend::GuestFrontend;
use crate::ir::{GuestArch, IrRegion, SideTableEntry};
use crate::jit_mem::JitMemory;
use crate::opt::{optimize_region, OptStats};
use crate::state::{CpuState, EXIT_INT, EXIT_RETURN, EXIT_SYSCALL};

pub trait SyscallHandler {
    fn handle_syscall(&mut self, state: &mut CpuState) -> Result<bool, String>;
    fn handle_int(&mut self, vec: u8, state: &mut CpuState) -> Result<bool, String>;
}

pub struct CompiledRegion {
    pub mem: JitMemory,
    pub code_len: usize,
    pub side_table: Vec<SideTableEntry>,
    pub opt_stats: OptStats,
    pub cache_hit: bool,
    pub tso_plain_loads: usize,
    pub ordered_loads: usize,
}

impl CompiledRegion {
    /// Precise `host_offset -> guest_pc` lookup using emitted `Side-Table`.
    pub fn lookup_guest_pc(&self, host_offset: u32) -> Option<u64> {
        let mut best: Option<u64> = None;
        for entry in &self.side_table {
            if entry.host_offset <= host_offset {
                best = Some(entry.guest_pc);
            } else {
                break;
            }
        }
        best
    }

    pub fn execute_once(&self, state: &mut CpuState) {
        let f = self.mem.as_fn();
        f(state as *mut CpuState);
    }
}

pub struct EngineConfig {
    pub caps: TargetCaps,
    pub enable_dfe: bool,
    pub aot_cache: Option<AotCache>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            caps: TargetCaps::detect_host(),
            enable_dfe: true,
            aot_cache: None,
        }
    }
}

pub struct ExecutionEngine {
    pub config: EngineConfig,
}

impl ExecutionEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self { config }
    }

    pub fn lift(&self, code: &[u8], base_va: u64, entry_va: u64, arch: GuestArch) -> Result<IrRegion, String> {
        X86Frontend.lift_region(code, base_va, entry_va, arch)
    }

    pub fn compile_region(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<CompiledRegion, String> {
        let key = AotCache::compute_key(code, entry_va, arch, self.config.caps, self.config.enable_dfe);
        if let Some(cache) = self.config.aot_cache.as_mut() {
            if let Some(hit) = cache.get(key) {
                let mem = JitMemory::from_code(&hit.code)?;
                return Ok(CompiledRegion {
                    mem,
                    code_len: hit.code.len(),
                    side_table: hit.side_table,
                    opt_stats: OptStats {
                        flags_before: hit.flags_before as usize,
                        flags_eliminated: hit.flags_eliminated as usize,
                    },
                    cache_hit: true,
                    tso_plain_loads: 0,
                    ordered_loads: 0,
                });
            }
        }

        let mut region = self.lift(code, base_va, entry_va, arch)?;
        let opt_stats = optimize_region(&mut region, self.config.enable_dfe);
        let compiled = Arm64Backend.compile(&region, self.config.caps)?;

        if let Some(cache) = self.config.aot_cache.as_mut() {
            let art = CachedArtifact {
                code: compiled.code.clone(),
                side_table: compiled.side_table.clone(),
                flags_before: opt_stats.flags_before as u32,
                flags_eliminated: opt_stats.flags_eliminated as u32,
            };
            let _ = cache.put(key, &art);
        }

        let mem = JitMemory::from_code(&compiled.code)?;
        Ok(CompiledRegion {
            mem,
            code_len: compiled.code.len(),
            side_table: compiled.side_table,
            opt_stats,
            cache_hit: false,
            tso_plain_loads: compiled.tso_plain_loads,
            ordered_loads: compiled.ordered_loads,
        })
    }

    pub fn run_with_syscalls(
        &mut self,
        code: &[u8],
        base_va: u64,
        arch: GuestArch,
        state: &mut CpuState,
        handler: &mut dyn SyscallHandler,
    ) -> Result<(), String> {
        let mut steps = 0usize;
        while steps < 1024 {
            steps += 1;
            let region = self.compile_region(code, base_va, state.rip, arch)?;
            region.execute_once(state);
            match state.exit_reason {
                EXIT_RETURN => return Ok(()),
                EXIT_SYSCALL => {
                    let keep_going = handler.handle_syscall(state)?;
                    if !keep_going {
                        return Ok(());
                    }
                }
                EXIT_INT => {
                    let vec = state.exit_imm as u8;
                    let keep_going = handler.handle_int(vec, state)?;
                    if !keep_going {
                        return Ok(());
                    }
                }
                other => {
                    return Err(format!(
                        "guest exited with reason={other} imm={} rip=0x{:x}",
                        state.exit_imm, state.rip
                    ));
                }
            }
        }
        Err("exceeded max runtime region transitions".to_string())
    }
}
