//! Execution engine combining frontend, optimizer, backend, `.a2xcache`, `MAP_JIT`,
//! persistent region registry, inline ARM64 IBC, and `Side-Table`.

use crate::backend::arm64::{Arm64Backend, BODY_ENTRY_OFFSET};
use crate::backend::CompileOpts;
use crate::cache::{AotCache, CachedArtifact};
use crate::caps::TargetCaps;
use crate::frontend::x86::X86Frontend;
use crate::frontend::GuestFrontend;
use crate::ir::{GuestArch, IrRegion, SideTableEntry};
use crate::jit_mem::JitMemory;
use crate::opt::{optimize_region_with_caps, OptStats};
use crate::state::{
    CpuState, IbcEntry, EXIT_BRANCH, EXIT_INT, EXIT_RETURN, EXIT_SYSCALL, IBC_MASK, IBC_SIZE,
    SENTINEL_RETURN_VA, SENTINEL_RETURN_VA_32,
};
use std::collections::HashMap;
use std::ptr;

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
    pub addr_modes_fused: usize,
    pub imm_shifts_emitted: usize,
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

    /// Direct pointer right after the prologue for inline IBC chaining.
    pub fn body_ptr(&self) -> *const u8 {
        unsafe { self.mem.as_ptr().add(BODY_ENTRY_OFFSET) }
    }

    pub fn execute_once(&self, state: &mut CpuState) {
        let f = self.mem.as_fn();
        f(state as *mut CpuState);
    }
}

pub struct EngineConfig {
    pub caps: TargetCaps,
    pub enable_dfe: bool,
    pub enable_ibc: bool,
    pub enable_inline: bool,
    pub count_ibc_hits: bool,
    pub aot_cache: Option<AotCache>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            caps: TargetCaps::detect_host(),
            enable_dfe: true,
            enable_ibc: true,
            enable_inline: true,
            count_ibc_hits: true,
            aot_cache: None,
        }
    }
}

pub struct ExecutionEngine {
    pub config: EngineConfig,
    regions: HashMap<u64, CompiledRegion>,
    ibc: Box<[IbcEntry; IBC_SIZE]>,
}

impl ExecutionEngine {
    pub fn new(config: EngineConfig) -> Self {
        let ibc = Box::new([IbcEntry::default(); IBC_SIZE]);
        Self {
            config,
            regions: HashMap::new(),
            ibc,
        }
    }

    pub fn reset_ibc(&mut self) {
        for e in self.ibc.iter_mut() {
            *e = IbcEntry::default();
        }
        self.regions.clear();
    }

    pub fn lift(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<IrRegion, String> {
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
                        ..OptStats::default()
                    },
                    cache_hit: true,
                    tso_plain_loads: 0,
                    ordered_loads: 0,
                    addr_modes_fused: 0,
                    imm_shifts_emitted: 0,
                });
            }
        }

        let (mut region, inlined_calls) = X86Frontend.lift_region_with_opts(
            code,
            base_va,
            entry_va,
            arch,
            self.config.enable_inline && self.config.enable_dfe,
        )?;
        let mut opt_stats = optimize_region_with_caps(
            &mut region,
            self.config.enable_dfe,
            self.config.caps.has_tso,
        );
        opt_stats.inlined_calls = inlined_calls;
        let compiled = Arm64Backend.compile_with_opts(
            &region,
            CompileOpts {
                caps: self.config.caps,
                count_ibc_hits: self.config.count_ibc_hits,
            },
        )?;
        opt_stats.addr_modes_fused = compiled.addr_modes_fused;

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
            addr_modes_fused: compiled.addr_modes_fused,
            imm_shifts_emitted: compiled.imm_shifts_emitted,
        })
    }

    fn ensure_region_and_ibc(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<&CompiledRegion, String> {
        if !self.regions.contains_key(&entry_va) {
            let reg = self.compile_region(code, base_va, entry_va, arch)?;
            if self.config.enable_ibc {
                let slot = ((entry_va >> 2) as usize) & IBC_MASK;
                self.ibc[slot] = IbcEntry {
                    guest_rip: entry_va,
                    host_ptr: reg.body_ptr(),
                };
            }
            self.regions.insert(entry_va, reg);
        }
        Ok(self.regions.get(&entry_va).unwrap())
    }

    /// Execute a multi-function guest call until it returns to `SENTINEL_RETURN_VA`.
    pub fn call_guest_fn(
        &mut self,
        code: &[u8],
        base_va: u64,
        arch: GuestArch,
        state: &mut CpuState,
    ) -> Result<(), String> {
        struct NoopSyscall;
        impl SyscallHandler for NoopSyscall {
            fn handle_syscall(&mut self, _state: &mut CpuState) -> Result<bool, String> {
                Err("unexpected syscall in call_guest_fn".to_string())
            }
            fn handle_int(&mut self, vec: u8, _state: &mut CpuState) -> Result<bool, String> {
                Err(format!("unexpected int 0x{vec:02x} in call_guest_fn"))
            }
        }
        let mut h = NoopSyscall;
        self.run_with_syscalls(code, base_va, arch, state, &mut h)
    }

    pub fn run_with_syscalls(
        &mut self,
        code: &[u8],
        base_va: u64,
        arch: GuestArch,
        state: &mut CpuState,
        handler: &mut dyn SyscallHandler,
    ) -> Result<(), String> {
        let sentinel = if arch == GuestArch::I386 {
            SENTINEL_RETURN_VA_32
        } else {
            SENTINEL_RETURN_VA
        };
        state.ibc_ptr = if self.config.enable_ibc {
            self.ibc.as_mut_ptr()
        } else {
            ptr::null_mut()
        };

        let max_steps = if self.config.enable_ibc {
            100_000usize
        } else {
            20_000_000usize
        };
        let mut steps = 0usize;
        while steps < max_steps {
            steps += 1;
            let cur_rip = state.rip;
            if cur_rip == sentinel {
                return Ok(());
            }
            let reg = self.ensure_region_and_ibc(code, base_va, cur_rip, arch)?;
            let f = reg.mem.as_fn();
            f(state as *mut CpuState);

            match state.exit_reason {
                EXIT_RETURN => return Ok(()),
                EXIT_BRANCH => {
                    if state.rip == sentinel {
                        return Ok(());
                    }
                    continue;
                }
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
