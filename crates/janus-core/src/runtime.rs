//! Execution engine combining frontend, optimizer, backend, `.januscache`, `MAP_JIT`
//! (both standalone `JitMemory` and contiguous 16 MiB `JitArena` for single-instruction
//! `B #imm26` direct-branch patching), persistent region registry, inline ARM64 IBC, and `Side-Table`.

use crate::backend::arm64::Arm64Backend;
use crate::backend::x86_64::X86_64Backend;
use crate::backend::{AotReloc, CompileOpts, CompiledCode, DirectPatchSite, PicSite, X86HostAbi};
use crate::cache::{apply_aot_reloc, AotBundle, AotCache, AotHostTarget, CachedArtifact};
use crate::caps::TargetCaps;
use crate::frontend::arm64::Arm64Frontend;
use crate::frontend::x86::X86Frontend;
use crate::frontend::GuestFrontend;
use crate::ir::{GuestArch, IrRegion, SideTableEntry, Terminator};
use crate::jit_mem::{JitArena, JitMemory};
use crate::opt::{optimize_region_full, OptStats};
use crate::state::{
    CpuState, IbcEntry, EXIT_BRANCH, EXIT_INT, EXIT_PIC_MISS, EXIT_RETURN, EXIT_SYSCALL,
    IBC_MASK, IBC_SIZE, SENTINEL_RETURN_VA, SENTINEL_RETURN_VA_32,
};
use std::collections::HashMap;
use std::ptr;

pub trait SyscallHandler {
    fn handle_syscall(&mut self, state: &mut CpuState) -> Result<bool, String>;
    fn handle_int(&mut self, vec: u8, state: &mut CpuState) -> Result<bool, String>;
}

/// NullMoth `janusroute`-style native host thunk interceptor operating on SysV `CpuState`.
pub type NativeThunkFn = fn(&mut CpuState);

/// Direct-ABI fast-path specification for SysV x86_64 standard C/`libm` native thunks.
/// Avoids saving/reloading caller-saved GPRs and `XMM0..XMM15` (all caller-saved in SysV AMD64 ABI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastThunkKind {
    InlineSqrtF64,
    InlineSqrtF32,
    InlineFloorF64,
    InlineCeilF64,
    DirectFp1F64(usize),
    DirectFp2F64(usize),
    DirectFp1F32(usize),
    DirectFp2F32(usize),
    DirectSysVInt3(usize),
}

extern "C" fn invoke_native_thunk_fast(state: *mut CpuState, thunk_ptr: usize) {
    let st = unsafe { &mut *state };
    let thunk: NativeThunkFn = unsafe { std::mem::transmute(thunk_ptr) };
    thunk(st);
    st.native_thunk_hits = st.native_thunk_hits.wrapping_add(1);
}

/// Built-in SysV x86_64 `memcpy(dst=rdi, src=rsi, len=rdx) -> rax=dst`.
pub fn thunk_sysv_memcpy(st: &mut CpuState) {
    let dst = st.regs[crate::state::REG_RDI as usize] as *mut u8;
    let src = st.regs[crate::state::REG_RSI as usize] as *const u8;
    let len = st.regs[crate::state::REG_RDX as usize] as usize;
    if len > 0 {
        unsafe {
            ptr::copy(src, dst, len);
        }
    }
    st.regs[crate::state::REG_RAX as usize] = dst as u64;
}

/// Built-in SysV x86_64 `memset(dst=rdi, byte=sil, len=rdx) -> rax=dst`.
pub fn thunk_sysv_memset(st: &mut CpuState) {
    let dst = st.regs[crate::state::REG_RDI as usize] as *mut u8;
    let val = (st.regs[crate::state::REG_RSI as usize] & 0xFF) as u8;
    let len = st.regs[crate::state::REG_RDX as usize] as usize;
    if len > 0 {
        unsafe {
            ptr::write_bytes(dst, val, len);
        }
    }
    st.regs[crate::state::REG_RAX as usize] = dst as u64;
}

/// Built-in SysV x86_64 `strlen(s=rdi) -> rax=len`.
pub fn thunk_sysv_strlen(st: &mut CpuState) {
    let s = st.regs[crate::state::REG_RDI as usize] as *const u8;
    let mut n = 0usize;
    unsafe {
        while *s.add(n) != 0 {
            n += 1;
        }
    }
    st.regs[crate::state::REG_RAX as usize] = n as u64;
}

enum CodeBacking {
    Owned(JitMemory),
    Arena(*const u8),
}

unsafe impl Send for CodeBacking {}
unsafe impl Sync for CodeBacking {}

impl CodeBacking {
    fn as_ptr(&self) -> *const u8 {
        match self {
            CodeBacking::Owned(m) => m.as_ptr(),
            CodeBacking::Arena(p) => *p,
        }
    }

    fn as_fn(&self) -> extern "C" fn(*mut CpuState) {
        unsafe { std::mem::transmute(self.as_ptr()) }
    }
}

pub struct CompiledRegion {
    backing: CodeBacking,
    pub code_len: usize,
    pub body_entry_offset: usize,
    pub leaf_bl_offset: Option<usize>,
    pub side_table: Vec<SideTableEntry>,
    pub patch_sites: Vec<DirectPatchSite>,
    pub pic_sites: Vec<PicSite>,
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

    pub fn host_ptr(&self) -> *const u8 {
        self.backing.as_ptr()
    }

    /// Direct pointer right after the prologue for inline IBC chaining & direct-branch patching.
    pub fn body_ptr(&self) -> *const u8 {
        unsafe { self.backing.as_ptr().add(self.body_entry_offset) }
    }

    /// Zero-stack-push `BL` entry for `is_call == true` patch sites and `call_ibc`.
    /// Pure-RSP leaves skip guest-stack traffic completely; non-leaves enter at `body_entry_offset - 4`,
    /// which pushes `X22` (`ret_va`) to `[RSP]` before falling into `body_ptr()`.
    pub fn call_body_ptr(&self) -> *const u8 {
        match self.leaf_bl_offset {
            Some(off) => unsafe { self.backing.as_ptr().add(off) },
            None => unsafe { self.backing.as_ptr().add(self.body_entry_offset - 4) },
        }
    }

    pub fn execute_once(&self, state: &mut CpuState) {
        let f = self.backing.as_fn();
        f(state as *mut CpuState);
    }
}

struct CompiledBytes {
    code: Vec<u8>,
    body_entry_offset: usize,
    leaf_bl_offset: Option<usize>,
    side_table: Vec<SideTableEntry>,
    patch_sites: Vec<DirectPatchSite>,
    pic_sites: Vec<PicSite>,
    relocs: Vec<AotReloc>,
    exit_continuations: Vec<u64>,
    opt_stats: OptStats,
    cache_hit: bool,
    tso_plain_loads: usize,
    ordered_loads: usize,
    addr_modes_fused: usize,
    imm_shifts_emitted: usize,
}

pub struct EngineConfig {
    pub caps: TargetCaps,
    pub enable_dfe: bool,
    pub enable_ibc: bool,
    pub enable_inline: bool,
    pub enable_sched: bool,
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
            enable_sched: false,
            count_ibc_hits: true,
            aot_cache: None,
        }
    }
}

pub struct ExecutionEngine {
    pub config: EngineConfig,
    arena: Option<JitArena>,
    regions: HashMap<u64, CompiledRegion>,
    pending_patches: HashMap<u64, Vec<(*const u8, bool)>>,
    native_thunks: HashMap<u64, NativeThunkFn>,
    fast_thunks: HashMap<u64, FastThunkKind>,
    thunk_trampolines: HashMap<usize, (*const u8, *const u8)>,
    fast_trampolines: HashMap<FastThunkKind, (*const u8, *const u8)>,
    ibc: Box<[IbcEntry; IBC_SIZE]>,
    call_ibc: Box<[IbcEntry; IBC_SIZE]>,
    pub direct_patches_applied: usize,
    pub pic_patches_applied: usize,
    pub native_thunk_hits: usize,
    pub jit_compiles: usize,
}

impl ExecutionEngine {
    pub fn new(config: EngineConfig) -> Self {
        let ibc = Box::new([IbcEntry::default(); IBC_SIZE]);
        let call_ibc = Box::new([IbcEntry::default(); IBC_SIZE]);
        Self {
            config,
            arena: None,
            regions: HashMap::new(),
            pending_patches: HashMap::new(),
            native_thunks: HashMap::new(),
            fast_thunks: HashMap::new(),
            thunk_trampolines: HashMap::new(),
            fast_trampolines: HashMap::new(),
            ibc,
            call_ibc,
            direct_patches_applied: 0,
            pic_patches_applied: 0,
            native_thunk_hits: 0,
            jit_compiles: 0,
        }
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    pub fn register_native_thunk(&mut self, guest_va: u64, handler: NativeThunkFn) {
        self.native_thunks.insert(guest_va, handler);
    }

    pub fn register_fast_native_thunk(
        &mut self,
        guest_va: u64,
        fallback: NativeThunkFn,
        fast: FastThunkKind,
    ) {
        self.native_thunks.insert(guest_va, fallback);
        self.fast_thunks.insert(guest_va, fast);
    }

    pub fn reset_ibc(&mut self) {
        for e in self.ibc.iter_mut() {
            *e = IbcEntry::default();
        }
        for e in self.call_ibc.iter_mut() {
            *e = IbcEntry::default();
        }
        self.regions.clear();
        self.pending_patches.clear();
        self.thunk_trampolines.clear();
        self.fast_trampolines.clear();
        if let Some(arena) = self.arena.as_mut() {
            arena.reset();
        }
        self.direct_patches_applied = 0;
        self.pic_patches_applied = 0;
        self.jit_compiles = 0;
    }

    pub fn lift(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<IrRegion, String> {
        match arch {
            GuestArch::Arm64 => Arm64Frontend.lift_region(code, base_va, entry_va, arch),
            GuestArch::X86_64 | GuestArch::I386 => {
                X86Frontend.lift_region(code, base_va, entry_va, arch)
            }
        }
    }

    /// Bidirectional translation helper: `Guest ARM64 -> Shared IR (+ Opt + Sched) -> Host x86_64`.
    pub fn compile_arm64_to_x86_64(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        abi: X86HostAbi,
    ) -> Result<(CompiledCode, OptStats), String> {
        self.compile_arm64_to_x86_64_with_reloc(code, base_va, entry_va, abi, None)
    }

    fn compile_arm64_to_x86_64_with_reloc(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        abi: X86HostAbi,
        reloc_range: Option<(u64, u64)>,
    ) -> Result<(CompiledCode, OptStats), String> {
        let mut region = Arm64Frontend.lift_region(code, base_va, entry_va, GuestArch::Arm64)?;
        let opt_stats = optimize_region_full(
            &mut region,
            self.config.enable_dfe,
            true,
            self.config.enable_sched,
        );
        let compiled = X86_64Backend.compile_with_opts(
            &region,
            CompileOpts {
                caps: self.config.caps,
                count_ibc_hits: self.config.count_ibc_hits,
                enable_sched: self.config.enable_sched,
                enable_pic: self.config.enable_ibc && !self.config.count_ibc_hits,
                reloc_range,
            },
            abi,
        )?;
        Ok((compiled, opt_stats))
    }

    fn compile_to_bytes(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<CompiledBytes, String> {
        self.compile_to_bytes_with_reloc(code, base_va, entry_va, arch, None)
    }

    fn compile_to_bytes_with_reloc(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
        reloc_range: Option<(u64, u64)>,
    ) -> Result<CompiledBytes, String> {
        let cache_key = if self.config.aot_cache.is_some() {
            // Hash only a bounded <= 4 KiB code window starting at entry_va
            // (never the full mapped image including mutable .bss!).
            let off = entry_va.saturating_sub(base_va) as usize;
            let end = code.len().min(off.saturating_add(4096));
            let window = if off < end { &code[off..end] } else { code };
            Some(AotCache::compute_key(
                window,
                entry_va,
                arch,
                self.config.caps,
                self.config.enable_dfe,
                self.config.enable_sched,
            ))
        } else {
            None
        };
        if let (Some(key), Some(cache)) = (cache_key, self.config.aot_cache.as_mut()) {
            if let Some(hit) = cache.get(key) {
                return Ok(CompiledBytes {
                    code: hit.code,
                    body_entry_offset: hit.body_entry_offset as usize,
                    leaf_bl_offset: (hit.leaf_bl_offset != 0).then_some(hit.leaf_bl_offset as usize),
                    side_table: hit.side_table,
                    patch_sites: hit.patch_sites,
                    pic_sites: hit.pic_sites,
                    relocs: hit.relocs,
                    exit_continuations: Vec::new(),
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

        let (mut region, inlined_calls, discovered_jump_targets) = X86Frontend
            .lift_region_with_targets(
                code,
                base_va,
                entry_va,
                arch,
                self.config.enable_inline && self.config.enable_dfe,
            )?;
        let mut opt_stats = optimize_region_full(
            &mut region,
            self.config.enable_dfe,
            self.config.caps.has_tso,
            self.config.enable_sched,
        );
        opt_stats.inlined_calls = inlined_calls;
        let mut exit_continuations = discovered_jump_targets;
        for blk in &region.blocks {
            match blk.term {
                Terminator::Exit { next_rip, reason }
                    if next_rip != 0
                        && (reason == EXIT_SYSCALL
                            || reason == EXIT_INT
                            || reason == EXIT_BRANCH) =>
                {
                    exit_continuations.push(next_rip);
                }
                Terminator::DirectBranchExt { target_va } => {
                    exit_continuations.push(target_va);
                }
                Terminator::DirectCallExt {
                    target_va, ret_va, ..
                } => {
                    exit_continuations.push(target_va);
                    exit_continuations.push(ret_va);
                }
                Terminator::IndirectCallExt { ret_va, .. }
                | Terminator::IndirectMemCallExt { ret_va, .. } => {
                    exit_continuations.push(ret_va);
                }
                _ => {}
            }
        }
        exit_continuations.sort_unstable();
        exit_continuations.dedup();

        let compiled = Arm64Backend.compile_with_opts(
            &region,
            CompileOpts {
                caps: self.config.caps,
                count_ibc_hits: self.config.count_ibc_hits,
                enable_sched: self.config.enable_sched,
                enable_pic: self.config.enable_ibc && !self.config.count_ibc_hits,
                reloc_range,
            },
        )?;
        opt_stats.addr_modes_fused = compiled.addr_modes_fused;
        opt_stats.licm_consts_hoisted = compiled.licm_consts_hoisted;
        opt_stats.ea_cse_hits = compiled.ea_cse_hits;
        opt_stats.arm64_insts_reordered = compiled.arm64_insts_reordered;

        if let (Some(key), Some(cache)) = (cache_key, self.config.aot_cache.as_mut()) {
            let art = CachedArtifact {
                code: compiled.code.clone(),
                body_entry_offset: compiled.body_entry_offset as u32,
                leaf_bl_offset: compiled.leaf_bl_offset.unwrap_or(0),
                side_table: compiled.side_table.clone(),
                patch_sites: compiled.patch_sites.clone(),
                pic_sites: compiled.pic_sites.clone(),
                relocs: compiled.relocs.clone(),
                flags_before: opt_stats.flags_before as u32,
                flags_eliminated: opt_stats.flags_eliminated as u32,
            };
            let _ = cache.put(key, &art);
        }

        Ok(CompiledBytes {
            code: compiled.code,
            body_entry_offset: compiled.body_entry_offset,
            leaf_bl_offset: compiled.leaf_bl_offset.map(|x| x as usize),
            side_table: compiled.side_table,
            patch_sites: compiled.patch_sites,
            pic_sites: compiled.pic_sites,
            relocs: compiled.relocs,
            exit_continuations,
            opt_stats,
            cache_hit: false,
            tso_plain_loads: compiled.tso_plain_loads,
            ordered_loads: compiled.ordered_loads,
            addr_modes_fused: compiled.addr_modes_fused,
            imm_shifts_emitted: compiled.imm_shifts_emitted,
        })
    }

    pub fn compile_region(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<CompiledRegion, String> {
        let cb = self.compile_to_bytes(code, base_va, entry_va, arch)?;
        self.jit_compiles += 1;
        let mem = JitMemory::from_code(&cb.code)?;
        Ok(CompiledRegion {
            backing: CodeBacking::Owned(mem),
            code_len: cb.code.len(),
            body_entry_offset: cb.body_entry_offset,
            leaf_bl_offset: cb.leaf_bl_offset,
            side_table: cb.side_table,
            patch_sites: cb.patch_sites,
            pic_sites: cb.pic_sites,
            opt_stats: cb.opt_stats,
            cache_hit: cb.cache_hit,
            tso_plain_loads: cb.tso_plain_loads,
            ordered_loads: cb.ordered_loads,
            addr_modes_fused: cb.addr_modes_fused,
            imm_shifts_emitted: cb.imm_shifts_emitted,
        })
    }

    fn patch_branch_if_in_range(
        arena: &JitArena,
        site_ptr: *const u8,
        target_body: *const u8,
        is_call: bool,
    ) -> bool {
        let rel_bytes = (target_body as isize) - (site_ptr as isize);
        const MAX_DISP: isize = 128 * 1024 * 1024;
        if (rel_bytes & 3) != 0 || rel_bytes < -MAX_DISP || rel_bytes >= MAX_DISP {
            return false;
        }
        let rel_words = rel_bytes >> 2;
        let op = if is_call { 0x9400_0000u32 } else { 0x1400_0000u32 };
        let word = op | ((rel_words as u32) & 0x03FF_FFFF);
        arena.patch_u32(site_ptr, word);
        true
    }

    fn ensure_arm64_thunk_trampoline(
        &mut self,
        thunk: NativeThunkFn,
    ) -> Result<(*const u8, *const u8), String> {
        let key = thunk as usize;
        if let Some(&pair) = self.thunk_trampolines.get(&key) {
            return Ok(pair);
        }
        if self.arena.is_none() {
            self.arena = Some(JitArena::new(JitArena::DEFAULT_CAPACITY)?);
        }
        let (code, tail_off) = crate::backend::arm64::emit_arm64_thunk_trampoline(
            key,
            invoke_native_thunk_fast as *const () as usize,
        );
        let call_ptr = self.arena.as_mut().unwrap().alloc_code(&code)?;
        let tail_ptr = unsafe { call_ptr.add(tail_off) };
        let pair = (call_ptr, tail_ptr);
        self.thunk_trampolines.insert(key, pair);
        Ok(pair)
    }

    fn ensure_arm64_thunk_trampoline_for_va(
        &mut self,
        va: u64,
        fallback: NativeThunkFn,
    ) -> Result<(*const u8, *const u8), String> {
        if let Some(&fast) = self.fast_thunks.get(&va) {
            if let Some(&pair) = self.fast_trampolines.get(&fast) {
                return Ok(pair);
            }
            if self.arena.is_none() {
                self.arena = Some(JitArena::new(JitArena::DEFAULT_CAPACITY)?);
            }
            let (code, tail_off) = crate::backend::arm64::emit_arm64_fast_thunk_trampoline(fast);
            let call_ptr = self.arena.as_mut().unwrap().alloc_code(&code)?;
            let tail_ptr = unsafe { call_ptr.add(tail_off) };
            let pair = (call_ptr, tail_ptr);
            self.fast_trampolines.insert(fast, pair);
            return Ok(pair);
        }
        self.ensure_arm64_thunk_trampoline(fallback)
    }

    fn seed_x64_thunk_trampolines_in_ibc(&mut self) {
        if !self.config.enable_ibc || self.native_thunks.is_empty() {
            return;
        }
        let entries: Vec<(u64, NativeThunkFn)> =
            self.native_thunks.iter().map(|(&va, &t)| (va, t)).collect();
        for (va, thunk) in entries {
            if let Ok((call_ptr, tail_ptr)) = self.ensure_arm64_thunk_trampoline_for_va(va, thunk) {
                let slot = ((va >> 2) as usize) & IBC_MASK;
                self.ibc[slot] = IbcEntry {
                    guest_rip: va,
                    host_ptr: tail_ptr,
                };
                self.call_ibc[slot] = IbcEntry {
                    guest_rip: va,
                    host_ptr: call_ptr,
                };
            }
        }
    }

    fn patch_arm64_pic_slot(
        arena: &JitArena,
        slot_ptr: *const u8,
        target_va: u64,
        target_body: Option<*const u8>,
        is_call: bool,
    ) -> bool {
        if !arena.contains(slot_ptr) || !arena.contains(unsafe { slot_ptr.add(20) }) {
            return false;
        }
        if let Some(body) = target_body {
            if target_va < (1u64 << 48) {
                let hw0 = (target_va & 0xFFFF) as u32;
                let hw1 = ((target_va >> 16) & 0xFFFF) as u32;
                let hw2 = ((target_va >> 32) & 0xFFFF) as u32;
                const MAX_DISP: isize = 128 * 1024 * 1024;
                if hw1 == 0 {
                    // Shorter 5-insn critical path when bits 16..31 are 0 (macOS 0x70_0000_xxxx / Linux 0x3_0000_xxxx).
                    let rel_bytes = (body as isize) - ((slot_ptr as isize) + 16);
                    if (rel_bytes & 3) == 0 && rel_bytes >= -MAX_DISP && rel_bytes < MAX_DISP {
                        let w0 = 0xD280_0000u32 | (hw0 << 5) | 17;
                        let w1 = 0xF2C0_0000u32 | (hw2 << 5) | 17;
                        let w2 = 0xEB11_021Fu32; // cmp x16, x17
                        let w3 = if is_call { 0x5400_0081u32 } else { 0x5400_0061u32 }; // b.ne +16 / +12
                        let br_op = if is_call { 0x9400_0000u32 } else { 0x1400_0000u32 };
                        let w4 = br_op | (((rel_bytes >> 2) as u32) & 0x03FF_FFFF);
                        let mut w5 = 0xD503_201Fu32; // NOP (falls into w6 = B fallthrough for is_call)
                        if is_call {
                            // Fold trailing `B fallthrough` from w6 into w5 to save 1 cycle on return.
                            let w6 = u32::from_le_bytes(unsafe {
                                std::slice::from_raw_parts(slot_ptr.add(24), 4)
                            }.try_into().unwrap());
                            if (w6 & 0xFC00_0000) == 0x1400_0000 {
                                let rel6 = ((w6 as i32) << 6) >> 6;
                                w5 = 0x1400_0000u32 | (((rel6 + 1) as u32) & 0x03FF_FFFF);
                            }
                        }
                        let mut tail = [0u8; 20];
                        for (i, w) in [w1, w2, w3, w4, w5].into_iter().enumerate() {
                            tail[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                        }
                        arena.patch_bytes(unsafe { slot_ptr.add(4) }, &tail);
                        arena.patch_u32(slot_ptr, w0);
                        return true;
                    }
                } else {
                    let rel_bytes = (body as isize) - ((slot_ptr as isize) + 20);
                    if (rel_bytes & 3) == 0 && rel_bytes >= -MAX_DISP && rel_bytes < MAX_DISP {
                        let w0 = 0xD280_0000u32 | (hw0 << 5) | 17;
                        let w1 = 0xF2A0_0000u32 | (hw1 << 5) | 17;
                        let w2 = 0xF2C0_0000u32 | (hw2 << 5) | 17;
                        let w3 = 0xEB11_021Fu32; // cmp x16, x17
                        let w4 = if is_call { 0x5400_0061u32 } else { 0x5400_0041u32 }; // b.ne +12 / +8
                        let br_op = if is_call { 0x9400_0000u32 } else { 0x1400_0000u32 };
                        let w5 = br_op | (((rel_bytes >> 2) as u32) & 0x03FF_FFFF);
                        let mut tail = [0u8; 20];
                        for (i, w) in [w1, w2, w3, w4, w5].into_iter().enumerate() {
                            tail[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                        }
                        arena.patch_bytes(unsafe { slot_ptr.add(4) }, &tail);
                        arena.patch_u32(slot_ptr, w0);
                        return true;
                    }
                }
            }
        }
        arena.patch_u32(slot_ptr, if is_call { 0x1400_0007 } else { 0x1400_0006 }); // skip slot forever
        false
    }

    /// Compile all reachable x86/i386 regions into a single whole-binary `.janusbin` AOT bundle.
    pub fn compile_aot_bundle(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
        extra_entries: &[u64],
    ) -> Result<AotBundle, String> {
        use std::collections::{BTreeSet, VecDeque};
        let end_va = base_va + code.len() as u64;
        let mut seen = BTreeSet::new();
        let mut work = VecDeque::new();
        for &va in std::iter::once(&entry_va).chain(extra_entries.iter()) {
            if va >= base_va && va < end_va && seen.insert(va) {
                work.push_back(va);
            }
        }
        let mut regions = Vec::new();
        const MAX_REGIONS: usize = 4096;
        while let Some(va) = work.pop_front() {
            if regions.len() >= MAX_REGIONS {
                break;
            }
            if self.native_thunks.contains_key(&va) {
                continue;
            }
            if let Ok(cb) =
                self.compile_to_bytes_with_reloc(code, base_va, va, arch, Some((base_va, end_va)))
            {
                for target_va in cb
                    .patch_sites
                    .iter()
                    .map(|ps| ps.target_va)
                    .chain(cb.exit_continuations.iter().copied())
                {
                    if target_va >= base_va
                        && target_va < end_va
                        && !self.native_thunks.contains_key(&target_va)
                        && seen.insert(target_va)
                    {
                        work.push_back(target_va);
                    }
                }
                regions.push((
                    va,
                    CachedArtifact {
                        code: cb.code,
                        body_entry_offset: cb.body_entry_offset as u32,
                        leaf_bl_offset: cb.leaf_bl_offset.unwrap_or(0) as u32,
                        side_table: cb.side_table,
                        patch_sites: cb.patch_sites,
                        pic_sites: cb.pic_sites,
                        relocs: cb.relocs,
                        flags_before: cb.opt_stats.flags_before as u32,
                        flags_eliminated: cb.opt_stats.flags_eliminated as u32,
                    },
                ));
            }
        }
        Ok(AotBundle {
            guest_arch: arch,
            host_target: AotHostTarget::Arm64,
            caps_bits: self.config.caps.cache_key_bits(),
            enable_dfe: self.config.enable_dfe,
            enable_sched: self.config.enable_sched,
            base_va,
            entry_va,
            image_len: code.len() as u64,
            image_hash: AotBundle::compute_image_hash(code),
            regions,
        })
    }

    /// Compile all specified ARM64 entry points into a single relocatable x86_64 `.janusbin` v2 bundle.
    pub fn compile_arm64_to_x86_64_aot_bundle(
        &self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        entries: &[u64],
        abi: X86HostAbi,
    ) -> Result<AotBundle, String> {
        let reloc_range = Some((base_va, base_va + code.len() as u64));
        let mut regions = Vec::with_capacity(entries.len());
        for &va in entries {
            let (compiled, opt_stats) =
                self.compile_arm64_to_x86_64_with_reloc(code, base_va, va, abi, reloc_range)?;
            regions.push((
                va,
                CachedArtifact {
                    code: compiled.code,
                    body_entry_offset: compiled.body_entry_offset as u32,
                    leaf_bl_offset: compiled.leaf_bl_offset.unwrap_or(0),
                    side_table: compiled.side_table,
                    patch_sites: compiled.patch_sites,
                    pic_sites: compiled.pic_sites,
                    relocs: compiled.relocs,
                    flags_before: opt_stats.flags_before as u32,
                    flags_eliminated: opt_stats.flags_eliminated as u32,
                },
            ));
        }
        let host_target = match abi {
            X86HostAbi::SysV => AotHostTarget::X86_64SysV,
            X86HostAbi::Win64 => AotHostTarget::X86_64Win64,
        };
        Ok(AotBundle {
            guest_arch: GuestArch::Arm64,
            host_target,
            caps_bits: self.config.caps.cache_key_bits(),
            enable_dfe: self.config.enable_dfe,
            enable_sched: self.config.enable_sched,
            base_va,
            entry_va,
            image_len: code.len() as u64,
            image_hash: AotBundle::compute_image_hash(code),
            regions,
        })
    }

    /// Preload and link a whole-binary ASLR-relocatable ARM64 `.janusbin` v2 bundle into `JitArena`.
    pub fn preload_aot_bundle(
        &mut self,
        bundle: &AotBundle,
        expected_base_va: u64,
        expected_hash: u128,
    ) -> Result<usize, String> {
        if bundle.host_target != AotHostTarget::Arm64 {
            return Err("AOT bundle host target mismatch (expected Arm64)".to_string());
        }
        if bundle.image_hash != expected_hash {
            return Err("AOT bundle image hash mismatch".to_string());
        }
        if bundle.caps_bits != self.config.caps.cache_key_bits() {
            return Err("AOT bundle target caps mismatch".to_string());
        }
        if self.arena.is_none() {
            self.arena = Some(JitArena::new(JitArena::DEFAULT_CAPACITY)?);
        }
        let arena = self.arena.as_mut().unwrap();
        let old_base = bundle.base_va;
        let old_end = old_base.wrapping_add(bundle.image_len);
        let delta = expected_base_va.wrapping_sub(old_base);
        let in_old_img = |va: u64| va >= old_base && va < old_end;
        let mut loaded = 0usize;
        for (va, art) in &bundle.regions {
            let new_va = if delta != 0 && in_old_img(*va) {
                va.wrapping_add(delta)
            } else {
                *va
            };
            if self.regions.contains_key(&new_va) {
                continue;
            }
            let code_buf = if delta != 0 && !art.relocs.is_empty() {
                let mut tmp = art.code.clone();
                for r in &art.relocs {
                    if !apply_aot_reloc(&mut tmp, *r, expected_base_va) {
                        return Err("AOT bundle relocation out of bounds".to_string());
                    }
                }
                tmp
            } else {
                art.code.clone()
            };
            let host_ptr = arena.alloc_code(&code_buf)?;
            let body_ptr = unsafe { host_ptr.add(art.body_entry_offset as usize) };
            if self.config.enable_ibc {
                let slot = ((new_va >> 2) as usize) & IBC_MASK;
                self.ibc[slot] = IbcEntry {
                    guest_rip: new_va,
                    host_ptr: body_ptr,
                };
                let call_body_ptr = if art.leaf_bl_offset != 0 {
                    unsafe { host_ptr.add(art.leaf_bl_offset as usize) }
                } else {
                    unsafe { host_ptr.add(art.body_entry_offset as usize - 4) }
                };
                self.call_ibc[slot] = IbcEntry {
                    guest_rip: new_va,
                    host_ptr: call_body_ptr,
                };
            }
            let mut side_table = art.side_table.clone();
            let mut patch_sites = art.patch_sites.clone();
            if delta != 0 {
                for st in &mut side_table {
                    if in_old_img(st.guest_pc) {
                        st.guest_pc = st.guest_pc.wrapping_add(delta);
                    }
                }
                for ps in &mut patch_sites {
                    if in_old_img(ps.target_va) {
                        ps.target_va = ps.target_va.wrapping_add(delta);
                    }
                }
            }
            self.regions.insert(
                new_va,
                CompiledRegion {
                    backing: CodeBacking::Arena(host_ptr),
                    code_len: code_buf.len(),
                    body_entry_offset: art.body_entry_offset as usize,
                    leaf_bl_offset: (art.leaf_bl_offset != 0).then_some(art.leaf_bl_offset as usize),
                    side_table,
                    patch_sites,
                    pic_sites: art.pic_sites.clone(),
                    opt_stats: OptStats {
                        flags_before: art.flags_before as usize,
                        flags_eliminated: art.flags_eliminated as usize,
                        ..OptStats::default()
                    },
                    cache_hit: true,
                    tso_plain_loads: 0,
                    ordered_loads: 0,
                    addr_modes_fused: 0,
                    imm_shifts_emitted: 0,
                },
            );
            loaded += 1;
        }
        if self.config.enable_ibc {
            let mut thunk_targets: Vec<(u64, NativeThunkFn)> = Vec::new();
            let mut patches = Vec::new();
            let mut pending = Vec::new();
            for reg in self.regions.values() {
                for ps in &reg.patch_sites {
                    let site_ptr = unsafe { reg.host_ptr().add(ps.host_offset as usize) };
                    if let Some(target_reg) = self.regions.get(&ps.target_va) {
                        let dst = if ps.is_call {
                            target_reg.call_body_ptr()
                        } else {
                            target_reg.body_ptr()
                        };
                        patches.push((site_ptr, dst, ps.is_call));
                    } else if let Some(&thunk) = self.native_thunks.get(&ps.target_va) {
                        if bundle.guest_arch == GuestArch::X86_64 {
                            thunk_targets.push((ps.target_va, thunk));
                        }
                    } else {
                        pending.push((ps.target_va, site_ptr, ps.is_call));
                    }
                }
            }
            for (tva, site_ptr, is_call) in pending {
                self.pending_patches
                    .entry(tva)
                    .or_default()
                    .push((site_ptr, is_call));
            }
            let mut resolved_thunks: HashMap<u64, (*const u8, *const u8)> = HashMap::new();
            for (tva, thunk) in thunk_targets {
                if !resolved_thunks.contains_key(&tva) {
                    if let Ok(pair) = self.ensure_arm64_thunk_trampoline_for_va(tva, thunk) {
                        resolved_thunks.insert(tva, pair);
                    }
                }
            }
            if !resolved_thunks.is_empty() {
                for reg in self.regions.values() {
                    for ps in &reg.patch_sites {
                        if let Some(&(call_ptr, tail_ptr)) = resolved_thunks.get(&ps.target_va) {
                            let site_ptr = unsafe { reg.host_ptr().add(ps.host_offset as usize) };
                            let dst = if ps.is_call { call_ptr } else { tail_ptr };
                            patches.push((site_ptr, dst, ps.is_call));
                        }
                    }
                }
            }
            let arena = self.arena.as_ref().unwrap();
            for (site_ptr, target_body, is_call) in patches {
                if Self::patch_branch_if_in_range(arena, site_ptr, target_body, is_call) {
                    self.direct_patches_applied += 1;
                }
            }
        }
        Ok(loaded)
    }

    fn compile_into_arena(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<Vec<u64>, String> {
        let cb = self.compile_to_bytes(code, base_va, entry_va, arch)?;
        self.jit_compiles += 1;
        if self.arena.is_none() {
            self.arena = Some(JitArena::new(JitArena::DEFAULT_CAPACITY)?);
        }
        let arena = self.arena.as_mut().unwrap();
        let host_ptr = arena.alloc_code(&cb.code)?;
        let new_body = unsafe { host_ptr.add(cb.body_entry_offset) };
        let new_call_body = match cb.leaf_bl_offset {
            Some(off) => unsafe { host_ptr.add(off) },
            None => unsafe { host_ptr.add(cb.body_entry_offset - 4) },
        };
        let end_va = base_va + code.len() as u64;
        let mut unresolved_calls = Vec::new();

        if self.config.enable_ibc {
            let slot = ((entry_va >> 2) as usize) & IBC_MASK;
            self.ibc[slot] = IbcEntry {
                guest_rip: entry_va,
                host_ptr: new_body,
            };
            self.call_ibc[slot] = IbcEntry {
                guest_rip: entry_va,
                host_ptr: new_call_body,
            };

            // Back-patch any earlier sites waiting for `entry_va`.
            if let Some(sites) = self.pending_patches.remove(&entry_va) {
                for (site_ptr, is_call) in sites {
                    let dst = if is_call { new_call_body } else { new_body };
                    if Self::patch_branch_if_in_range(arena, site_ptr, dst, is_call) {
                        self.direct_patches_applied += 1;
                    }
                }
            }

            // Forward-patch this region's outgoing direct branches/calls (or queue them).
            let mut thunk_patches: Vec<(*const u8, u64, NativeThunkFn, bool)> = Vec::new();
            for ps in &cb.patch_sites {
                let site_ptr = unsafe { host_ptr.add(ps.host_offset as usize) };
                if ps.target_va == entry_va {
                    let dst = if ps.is_call { new_call_body } else { new_body };
                    if Self::patch_branch_if_in_range(arena, site_ptr, dst, ps.is_call) {
                        self.direct_patches_applied += 1;
                    }
                } else if let Some(target_reg) = self.regions.get(&ps.target_va) {
                    let dst = if ps.is_call {
                        target_reg.call_body_ptr()
                    } else {
                        target_reg.body_ptr()
                    };
                    if Self::patch_branch_if_in_range(arena, site_ptr, dst, ps.is_call) {
                        self.direct_patches_applied += 1;
                    }
                } else if let Some(&thunk) = self.native_thunks.get(&ps.target_va) {
                    if arch == GuestArch::X86_64 {
                        thunk_patches.push((site_ptr, ps.target_va, thunk, ps.is_call));
                    }
                } else {
                    self.pending_patches
                        .entry(ps.target_va)
                        .or_default()
                        .push((site_ptr, ps.is_call));
                    if ps.is_call
                        && ps.target_va >= base_va
                        && ps.target_va < end_va
                    {
                        unresolved_calls.push(ps.target_va);
                    }
                }
            }
            for (site_ptr, tva, thunk, is_call) in thunk_patches {
                if let Ok((call_ptr, tail_ptr)) = self.ensure_arm64_thunk_trampoline_for_va(tva, thunk) {
                    let dst = if is_call { call_ptr } else { tail_ptr };
                    if let Some(ar) = self.arena.as_ref() {
                        if Self::patch_branch_if_in_range(ar, site_ptr, dst, is_call) {
                            self.direct_patches_applied += 1;
                        }
                    }
                }
            }
        }

        let reg = CompiledRegion {
            backing: CodeBacking::Arena(host_ptr),
            code_len: cb.code.len(),
            body_entry_offset: cb.body_entry_offset,
            leaf_bl_offset: cb.leaf_bl_offset,
            side_table: cb.side_table,
            patch_sites: cb.patch_sites,
            pic_sites: cb.pic_sites,
            opt_stats: cb.opt_stats,
            cache_hit: cb.cache_hit,
            tso_plain_loads: cb.tso_plain_loads,
            ordered_loads: cb.ordered_loads,
            addr_modes_fused: cb.addr_modes_fused,
            imm_shifts_emitted: cb.imm_shifts_emitted,
        };
        self.regions.insert(entry_va, reg);
        Ok(unresolved_calls)
    }

    fn ensure_region_and_ibc(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
        arch: GuestArch,
    ) -> Result<&CompiledRegion, String> {
        if !self.regions.contains_key(&entry_va) {
            let mut work = self.compile_into_arena(code, base_va, entry_va, arch)?;
            if self.config.enable_ibc {
                // Bounded eager call-graph linking so direct `CALL`s are patched to `BL callee_body`
                // before iteration 1 executes (avoids cold return splitting into a duplicate region!).
                let mut eager_count = 0usize;
                const MAX_EAGER: usize = 16;
                while let Some(callee_va) = work.pop() {
                    if eager_count >= MAX_EAGER {
                        break;
                    }
                    if self.regions.contains_key(&callee_va)
                        || self.native_thunks.contains_key(&callee_va)
                    {
                        continue;
                    }
                    eager_count += 1;
                    if let Ok(more) = self.compile_into_arena(code, base_va, callee_va, arch) {
                        for next in more {
                            if !self.regions.contains_key(&next) {
                                work.push(next);
                            }
                        }
                    }
                }
            }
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
        if arch == GuestArch::X86_64 && self.config.enable_ibc && !self.native_thunks.is_empty() {
            self.seed_x64_thunk_trampolines_in_ibc();
        }
        state.ibc_ptr = if self.config.enable_ibc {
            self.ibc.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        state.call_ibc_ptr = if self.config.enable_ibc {
            self.call_ibc.as_mut_ptr()
        } else {
            ptr::null_mut()
        };

        let max_steps = if self.config.enable_ibc {
            2_000_000usize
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
            // NullMoth `janusroute`-style native host thunk interception.
            if let Some(&thunk) = self.native_thunks.get(&cur_rip) {
                thunk(state);
                let sp = state.regs[crate::state::REG_RSP as usize];
                let ret_va = if arch == GuestArch::I386 {
                    let v = unsafe { (sp as *const u32).read_unaligned() } as u64;
                    state.regs[crate::state::REG_RSP as usize] = sp.wrapping_add(4);
                    v
                } else {
                    let v = unsafe { (sp as *const u64).read_unaligned() };
                    state.regs[crate::state::REG_RSP as usize] = sp.wrapping_add(8);
                    v
                };
                state.rip = ret_va;
                self.native_thunk_hits += 1;
                continue;
            }
            let reg = self.ensure_region_and_ibc(code, base_va, cur_rip, arch)?;
            let f = reg.backing.as_fn();
            f(state as *mut CpuState);
            if state.native_thunk_hits != 0 {
                self.native_thunk_hits += state.native_thunk_hits as usize;
                state.native_thunk_hits = 0;
            }

            match state.exit_reason {
                EXIT_RETURN => return Ok(()),
                EXIT_BRANCH => {
                    if state.rip == sentinel {
                        return Ok(());
                    }
                    continue;
                }
                EXIT_PIC_MISS => {
                    if state.rip == sentinel {
                        return Ok(());
                    }
                    const PIC_PROMOTE_CALL_IMM: u32 = 0x300;
                    let slot_ptr = state.pic_site_ptr as *const u8;
                    let exit_imm = state.exit_imm;
                    let is_call = (exit_imm & 0x100) != 0;
                    state.pic_site_ptr = 0;
                    let thunk_opt = self.native_thunks.get(&state.rip).copied();
                    let target_body = if let Some(thunk) = thunk_opt {
                        if arch == GuestArch::X86_64 {
                            let (call_ptr, tail_ptr) =
                                self.ensure_arm64_thunk_trampoline_for_va(state.rip, thunk)?;
                            Some(if is_call { call_ptr } else { tail_ptr })
                        } else {
                            None
                        }
                    } else {
                        let reg = self.ensure_region_and_ibc(code, base_va, state.rip, arch)?;
                        Some(if is_call {
                            reg.call_body_ptr()
                        } else {
                            reg.body_ptr()
                        })
                    };
                    if let Some(arena) = self.arena.as_ref() {
                        if !slot_ptr.is_null() {
                            if exit_imm == PIC_PROMOTE_CALL_IMM {
                                if arena.contains(slot_ptr) {
                                    let mut inlined = false;
                                    if !self.config.count_ibc_hits
                                        && arena.contains(unsafe { slot_ptr.add(21 * 4) })
                                    {
                                        let read_w = |idx: usize| -> u32 {
                                            unsafe {
                                                std::ptr::read(slot_ptr.add(idx * 4) as *const u32)
                                            }
                                        };
                                        let reloc_imm19 = |w: u32, delta: i32| -> Option<u32> {
                                            let raw = ((w >> 5) & 0x7_FFFF) as i32;
                                            let imm = (raw << 13) >> 13;
                                            let new_imm = imm.checked_add(delta)?;
                                            if !(-(1 << 18)..(1 << 18)).contains(&new_imm) {
                                                return None;
                                            }
                                            Some(
                                                (w & !((0x7_FFFFu32) << 5))
                                                    | (((new_imm as u32) & 0x7_FFFF) << 5),
                                            )
                                        };
                                        let reloc_imm26 = |w: u32, delta: i32| -> Option<u32> {
                                            let raw = (w & 0x03FF_FFFF) as i32;
                                            let imm = (raw << 6) >> 6;
                                            let new_imm = imm.checked_add(delta)?;
                                            if !(-(1 << 25)..(1 << 25)).contains(&new_imm) {
                                                return None;
                                            }
                                            Some(
                                                (w & !0x03FF_FFFF)
                                                    | ((new_imm as u32) & 0x03FF_FFFF),
                                            )
                                        };
                                        let (w0, w1, w2, w3, w4, w5, w6, b_ft) = (
                                            read_w(15),
                                            read_w(16),
                                            read_w(17),
                                            read_w(18),
                                            read_w(19),
                                            read_w(20),
                                            read_w(21),
                                            read_w(6),
                                        );
                                        let pattern_ok = (w0 & 0xFF00_001F) == 0xB400_0017 // cbz x23, miss
                                            && (w1 & 0xFFC0_0000) == 0xD340_0000 // ubfx
                                            && (w2 & 0xFF00_0000) == 0x8B00_0000 // add (shifted reg)
                                            && (w3 & 0xFFC0_0000) == 0xA940_0000 // ldp (signed offset)
                                            && (w4 & 0xFFE0_001F) == 0xEB00_001F // subs xzr, ..., ...
                                            && (w5 & 0xFF00_001F) == 0x5400_0001 // b.ne miss
                                            && w6 == 0xD63F_0220 // blr x17
                                            && (b_ft & 0xFC00_0000) == 0x1400_0000; // b fallthrough
                                        if pattern_ok {
                                            if let (Some(nw0), Some(nw5), Some(nb_ft)) = (
                                                reloc_imm19(w0, 15),
                                                reloc_imm19(w5, 15),
                                                reloc_imm26(b_ft, -1),
                                            ) {
                                                // Inline the 7-word call_ibc probe into slot 0 (+ adjusted B fallthrough at [7])
                                                // to eliminate the unconditional B +15 hop on megamorphic Call-PIC sites.
                                                let words = [nw0, w1, w2, w3, w4, nw5, w6, nb_ft];
                                                for (i, &w) in words.iter().enumerate().skip(1) {
                                                    arena.patch_u32(
                                                        unsafe { slot_ptr.add(i * 4) },
                                                        w,
                                                    );
                                                }
                                                arena.patch_u32(slot_ptr, words[0]);
                                                inlined = true;
                                            }
                                        }
                                    }
                                    if !inlined {
                                        // Fallback: promote polymorphic 2-slot Call-PIC via B +15 words (+60B).
                                        arena.patch_u32(slot_ptr, 0x1400_000Fu32);
                                    }
                                    self.pic_patches_applied += 1;
                                }
                            } else if Self::patch_arm64_pic_slot(
                                arena,
                                slot_ptr,
                                state.rip,
                                target_body,
                                is_call,
                            ) {
                                self.pic_patches_applied += 1;
                            }
                        }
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

/// Metadata for an ARM64 region compiled and linked inside `X86_64Runtime`'s contiguous `JitArena`.
pub struct X64CompiledRegion {
    pub host_ptr: *const u8,
    pub body_entry_offset: usize,
    pub code_len: usize,
    pub patch_sites: Vec<DirectPatchSite>,
}

unsafe impl Send for X64CompiledRegion {}
unsafe impl Sync for X64CompiledRegion {}

impl X64CompiledRegion {
    pub fn body_ptr(&self) -> *const u8 {
        unsafe { self.host_ptr.add(self.body_entry_offset) }
    }
}

/// Contiguous executable arena runtime for `ARM64 -> x86_64` translation with:
/// - In-place 5-byte `JMP/CALL rel32` (`E9/E8`) direct-branch patching
/// - Inline 16K-entry Indirect Branch Cache (IBC)
/// - Hardware x86_64 `CALL`/`RET` shadow RAS
/// - Bounded eager call-graph linking (`MAX_EAGER = 16`)
///
/// Works portably on Windows x64 (`Win64` ABI + `VirtualAlloc`), Linux x64 (`SysV` + `mmap`),
/// and ARM64 hosts (for encoding verification & round-trip execution tests).
pub struct X86_64Runtime {
    pub config: EngineConfig,
    pub abi: X86HostAbi,
    arena: JitArena,
    regions: HashMap<u64, X64CompiledRegion>,
    pending_patches: HashMap<u64, Vec<(*const u8, bool)>>,
    native_thunks: HashMap<u64, NativeThunkFn>,
    thunk_trampolines: HashMap<usize, *const u8>,
    ibc: Box<[IbcEntry; IBC_SIZE]>,
    pub direct_patches_applied: usize,
    pub pic_patches_applied: usize,
    pub native_thunk_hits: usize,
    pub jit_compiles: usize,
    /// Inline `CALL rel32` native thunk trampolines (enabled by default on native x86_64 hosts;
    /// disabled on ARM64 roundtrip hosts where `invoke_native_thunk_fast` is not x86_64 code).
    pub enable_inline_thunks: bool,
}

unsafe impl Send for X86_64Runtime {}
unsafe impl Sync for X86_64Runtime {}

impl X86_64Runtime {
    pub fn new(config: EngineConfig, abi: X86HostAbi) -> Result<Self, String> {
        let arena = JitArena::new(JitArena::DEFAULT_CAPACITY)?;
        let ibc = Box::new([IbcEntry::default(); IBC_SIZE]);
        Ok(Self {
            config,
            abi,
            arena,
            regions: HashMap::new(),
            pending_patches: HashMap::new(),
            native_thunks: HashMap::new(),
            thunk_trampolines: HashMap::new(),
            ibc,
            direct_patches_applied: 0,
            pic_patches_applied: 0,
            native_thunk_hits: 0,
            jit_compiles: 0,
            enable_inline_thunks: cfg!(target_arch = "x86_64"),
        })
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    pub fn register_native_thunk(&mut self, guest_va: u64, handler: NativeThunkFn) {
        self.native_thunks.insert(guest_va, handler);
    }

    fn ensure_x64_thunk_trampoline(&mut self, thunk: NativeThunkFn) -> Result<*const u8, String> {
        let key = thunk as usize;
        if let Some(&ptr) = self.thunk_trampolines.get(&key) {
            return Ok(ptr);
        }
        let code = crate::backend::x86_64::emit_x64_arm64_thunk_trampoline(
            key,
            invoke_native_thunk_fast as *const () as usize,
            self.abi,
        );
        let ptr = self.arena.alloc_code(&code)?;
        self.thunk_trampolines.insert(key, ptr);
        Ok(ptr)
    }

    pub fn seed_arm64_thunk_trampolines_in_ibc(&mut self) {
        if !self.enable_inline_thunks || !self.config.enable_ibc || self.native_thunks.is_empty() {
            return;
        }
        let entries: Vec<(u64, NativeThunkFn)> =
            self.native_thunks.iter().map(|(&va, &t)| (va, t)).collect();
        for (va, thunk) in entries {
            if let Ok(tramp_ptr) = self.ensure_x64_thunk_trampoline(thunk) {
                let slot = ((va >> 2) as usize) & IBC_MASK;
                self.ibc[slot] = IbcEntry {
                    guest_rip: va,
                    host_ptr: tramp_ptr,
                };
            }
        }
    }

    pub fn patch_x64_branch_if_in_range(
        arena: &JitArena,
        site_ptr: *const u8,
        target_body: *const u8,
        is_call: bool,
    ) -> bool {
        let rel = (target_body as isize) - ((site_ptr as isize) + 5);
        if rel < (i32::MIN as isize) || rel > (i32::MAX as isize) {
            return false;
        }
        let disp = (rel as i32).to_le_bytes();
        let bytes = [
            if is_call { 0xE8 } else { 0xE9 },
            disp[0],
            disp[1],
            disp[2],
            disp[3],
        ];
        arena.patch_bytes(site_ptr, &bytes);
        true
    }

    pub fn patch_x64_pic_slot(
        &self,
        slot_ptr: *const u8,
        guest_va: u64,
        target_body: *const u8,
    ) -> bool {
        if !self.arena.contains(slot_ptr) || !self.arena.contains(unsafe { slot_ptr.add(18) }) {
            return false;
        }
        let Some(bytes) = crate::backend::x86_64::encode_x64_pic_slot(
            slot_ptr as usize,
            guest_va,
            target_body as usize,
        ) else {
            return false;
        };
        self.arena.patch_bytes(slot_ptr, &bytes);
        true
    }

    /// Patch a 19-byte x86_64 PIC slot if `target_body` is `Some` and in `rel32` range;
    /// otherwise emit a permanent `jmp +19` skip-slot so future calls bypass the cold stub.
    pub fn patch_x64_pic_slot_or_skip(
        &self,
        slot_ptr: *const u8,
        guest_va: u64,
        target_body: Option<*const u8>,
    ) -> bool {
        if !self.arena.contains(slot_ptr) || !self.arena.contains(unsafe { slot_ptr.add(18) }) {
            return false;
        }
        if let Some(body) = target_body {
            if let Some(bytes) = crate::backend::x86_64::encode_x64_pic_slot(
                slot_ptr as usize,
                guest_va,
                body as usize,
            ) {
                self.arena.patch_bytes(slot_ptr, &bytes);
                return true;
            }
        }
        let skip = crate::backend::x86_64::encode_x64_pic_skip_slot();
        self.arena.patch_bytes(slot_ptr, &skip);
        false
    }

    /// Preload and link an ASLR-relocatable `ARM64 -> x86_64` `.janusbin` v2 bundle into this runtime's arena.
    pub fn preload_aot_bundle(
        &mut self,
        bundle: &AotBundle,
        expected_base_va: u64,
        expected_hash: u128,
    ) -> Result<usize, String> {
        let expected_target = match self.abi {
            X86HostAbi::SysV => AotHostTarget::X86_64SysV,
            X86HostAbi::Win64 => AotHostTarget::X86_64Win64,
        };
        if bundle.host_target != expected_target {
            return Err(format!(
                "AOT bundle host target mismatch (bundle={:?}, expected={:?})",
                bundle.host_target, expected_target
            ));
        }
        if bundle.image_hash != expected_hash {
            return Err("AOT bundle image hash mismatch".to_string());
        }
        if bundle.caps_bits != self.config.caps.cache_key_bits() {
            return Err("AOT bundle target caps mismatch".to_string());
        }
        let old_base = bundle.base_va;
        let old_end = old_base.wrapping_add(bundle.image_len);
        let delta = expected_base_va.wrapping_sub(old_base);
        let in_old_img = |va: u64| va >= old_base && va < old_end;
        let mut loaded = 0usize;
        for (va, art) in &bundle.regions {
            let new_va = if delta != 0 && in_old_img(*va) {
                va.wrapping_add(delta)
            } else {
                *va
            };
            if self.regions.contains_key(&new_va) {
                continue;
            }
            let code_buf = if delta != 0 && !art.relocs.is_empty() {
                let mut tmp = art.code.clone();
                for r in &art.relocs {
                    if !apply_aot_reloc(&mut tmp, *r, expected_base_va) {
                        return Err("AOT bundle relocation out of bounds".to_string());
                    }
                }
                tmp
            } else {
                art.code.clone()
            };
            let host_ptr = self.arena.alloc_code(&code_buf)?;
            let body_ptr = unsafe { host_ptr.add(art.body_entry_offset as usize) };
            if self.config.enable_ibc {
                let slot = ((new_va >> 2) as usize) & IBC_MASK;
                self.ibc[slot] = IbcEntry {
                    guest_rip: new_va,
                    host_ptr: body_ptr,
                };
            }
            let mut patch_sites = art.patch_sites.clone();
            if delta != 0 {
                for ps in &mut patch_sites {
                    if in_old_img(ps.target_va) {
                        ps.target_va = ps.target_va.wrapping_add(delta);
                    }
                }
            }
            self.regions.insert(
                new_va,
                X64CompiledRegion {
                    host_ptr,
                    body_entry_offset: art.body_entry_offset as usize,
                    code_len: code_buf.len(),
                    patch_sites,
                },
            );
            loaded += 1;
        }
        if self.config.enable_ibc {
            let mut patches = Vec::new();
            let mut thunk_targets: Vec<(u64, NativeThunkFn)> = Vec::new();
            for reg in self.regions.values() {
                for ps in &reg.patch_sites {
                    let site_ptr = unsafe { reg.host_ptr.add(ps.host_offset as usize) };
                    if let Some(target_reg) = self.regions.get(&ps.target_va) {
                        patches.push((site_ptr, target_reg.body_ptr(), ps.is_call));
                    } else if let Some(&thunk) = self.native_thunks.get(&ps.target_va) {
                        if self.enable_inline_thunks && ps.is_call {
                            thunk_targets.push((ps.target_va, thunk));
                        }
                    } else {
                        self.pending_patches
                            .entry(ps.target_va)
                            .or_default()
                            .push((site_ptr, ps.is_call));
                    }
                }
            }
            let mut resolved_thunks: HashMap<u64, *const u8> = HashMap::new();
            for (tva, thunk) in thunk_targets {
                if !resolved_thunks.contains_key(&tva) {
                    if let Ok(tp) = self.ensure_x64_thunk_trampoline(thunk) {
                        resolved_thunks.insert(tva, tp);
                    }
                }
            }
            if !resolved_thunks.is_empty() {
                for reg in self.regions.values() {
                    for ps in &reg.patch_sites {
                        if ps.is_call {
                            if let Some(&tp) = resolved_thunks.get(&ps.target_va) {
                                let site_ptr = unsafe { reg.host_ptr.add(ps.host_offset as usize) };
                                patches.push((site_ptr, tp, true));
                            }
                        }
                    }
                }
            }
            for (site_ptr, target_body, is_call) in patches {
                if Self::patch_x64_branch_if_in_range(&self.arena, site_ptr, target_body, is_call) {
                    self.direct_patches_applied += 1;
                }
            }
        }
        Ok(loaded)
    }

    fn compile_into_arena(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
    ) -> Result<Vec<u64>, String> {
        let mut ir = Arm64Frontend.lift_region(code, base_va, entry_va, GuestArch::Arm64)?;
        let _opt_stats = optimize_region_full(
            &mut ir,
            self.config.enable_dfe,
            true,
            self.config.enable_sched,
        );
        let compiled = X86_64Backend.compile_with_opts(
            &ir,
            CompileOpts {
                caps: self.config.caps,
                count_ibc_hits: self.config.count_ibc_hits,
                enable_sched: self.config.enable_sched,
                enable_pic: self.config.enable_ibc && !self.config.count_ibc_hits,
                reloc_range: None,
            },
            self.abi,
        )?;
        let host_ptr = self.arena.alloc_code(&compiled.code)?;
        self.jit_compiles += 1;
        let new_body = unsafe { host_ptr.add(compiled.body_entry_offset) };
        let end_va = base_va + code.len() as u64;
        let mut unresolved_calls = Vec::new();

        if self.config.enable_ibc {
            let slot = ((entry_va >> 2) as usize) & IBC_MASK;
            self.ibc[slot] = IbcEntry {
                guest_rip: entry_va,
                host_ptr: new_body,
            };

            if let Some(sites) = self.pending_patches.remove(&entry_va) {
                for (site_ptr, is_call) in sites {
                    if Self::patch_x64_branch_if_in_range(&self.arena, site_ptr, new_body, is_call)
                    {
                        self.direct_patches_applied += 1;
                    }
                }
            }

            for ps in &compiled.patch_sites {
                let site_ptr = unsafe { host_ptr.add(ps.host_offset as usize) };
                if ps.target_va == entry_va {
                    if Self::patch_x64_branch_if_in_range(
                        &self.arena,
                        site_ptr,
                        new_body,
                        ps.is_call,
                    ) {
                        self.direct_patches_applied += 1;
                    }
                } else if let Some(target_reg) = self.regions.get(&ps.target_va) {
                    if Self::patch_x64_branch_if_in_range(
                        &self.arena,
                        site_ptr,
                        target_reg.body_ptr(),
                        ps.is_call,
                    ) {
                        self.direct_patches_applied += 1;
                    }
                } else if let Some(&thunk) = self.native_thunks.get(&ps.target_va) {
                    if self.enable_inline_thunks && ps.is_call {
                        if let Ok(tp) = self.ensure_x64_thunk_trampoline(thunk) {
                            if Self::patch_x64_branch_if_in_range(&self.arena, site_ptr, tp, true) {
                                self.direct_patches_applied += 1;
                            }
                        }
                    }
                } else {
                    self.pending_patches
                        .entry(ps.target_va)
                        .or_default()
                        .push((site_ptr, ps.is_call));
                    if ps.is_call
                        && ps.target_va >= base_va
                        && ps.target_va < end_va
                    {
                        unresolved_calls.push(ps.target_va);
                    }
                }
            }
        }

        self.regions.insert(
            entry_va,
            X64CompiledRegion {
                host_ptr,
                body_entry_offset: compiled.body_entry_offset,
                code_len: compiled.code.len(),
                patch_sites: compiled.patch_sites,
            },
        );
        Ok(unresolved_calls)
    }

    pub fn compile_and_link(
        &mut self,
        code: &[u8],
        base_va: u64,
        entry_va: u64,
    ) -> Result<*const u8, String> {
        if !self.regions.contains_key(&entry_va) {
            let mut work = self.compile_into_arena(code, base_va, entry_va)?;
            if self.config.enable_ibc {
                let mut eager_count = 0usize;
                const MAX_EAGER: usize = 16;
                while let Some(callee_va) = work.pop() {
                    if eager_count >= MAX_EAGER {
                        break;
                    }
                    if self.regions.contains_key(&callee_va)
                        || self.native_thunks.contains_key(&callee_va)
                    {
                        continue;
                    }
                    eager_count += 1;
                    if let Ok(more) = self.compile_into_arena(code, base_va, callee_va) {
                        for next in more {
                            if !self.regions.contains_key(&next) {
                                work.push(next);
                            }
                        }
                    }
                }
            }
        }
        Ok(self.regions.get(&entry_va).unwrap().host_ptr)
    }

    pub fn region_code_slice(&self, entry_va: u64) -> Option<&[u8]> {
        let reg = self.regions.get(&entry_va)?;
        Some(unsafe { std::slice::from_raw_parts(reg.host_ptr, reg.code_len) })
    }

    pub fn region(&self, entry_va: u64) -> Option<&X64CompiledRegion> {
        self.regions.get(&entry_va)
    }

    pub fn arena_base_and_used(&self) -> (*const u8, usize) {
        (self.arena.base_ptr(), self.arena.used())
    }

    pub fn ibc_mut_ptr(&mut self) -> *mut IbcEntry {
        self.ibc.as_mut_ptr()
    }

    /// Execute translated ARM64 code directly on a native x86_64 host (Windows x64 / Linux x64).
    #[cfg(target_arch = "x86_64")]
    pub fn run_arm64_native(
        &mut self,
        code: &[u8],
        base_va: u64,
        state: &mut CpuState,
    ) -> Result<(), String> {
        self.seed_arm64_thunk_trampolines_in_ibc();
        state.ibc_ptr = if self.config.enable_ibc {
            self.ibc.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let max_steps = if self.config.enable_ibc {
            2_000_000usize
        } else {
            20_000_000usize
        };
        for _ in 0..max_steps {
            let cur_pc = state.rip;
            if cur_pc == SENTINEL_RETURN_VA {
                return Ok(());
            }
            if let Some(&thunk) = self.native_thunks.get(&cur_pc) {
                thunk(state);
                state.rip = state.arm64_reg(crate::state::ARM64_REG_LR);
                self.native_thunk_hits += 1;
                continue;
            }
            let host_ptr = self.compile_and_link(code, base_va, cur_pc)?;
            let f: extern "C" fn(*mut CpuState) = unsafe { std::mem::transmute(host_ptr) };
            f(state as *mut CpuState);
            if state.native_thunk_hits != 0 {
                self.native_thunk_hits += state.native_thunk_hits as usize;
                state.native_thunk_hits = 0;
            }
            match state.exit_reason {
                EXIT_RETURN => return Ok(()),
                EXIT_BRANCH => {
                    if state.rip == SENTINEL_RETURN_VA {
                        return Ok(());
                    }
                }
                EXIT_PIC_MISS => {
                    if state.rip == SENTINEL_RETURN_VA {
                        return Ok(());
                    }
                    let slot_ptr = state.pic_site_ptr as *const u8;
                    state.pic_site_ptr = 0;
                    let thunk_opt = self.native_thunks.get(&state.rip).copied();
                    let target_body = if let Some(thunk) = thunk_opt {
                        if self.enable_inline_thunks {
                            Some(self.ensure_x64_thunk_trampoline(thunk)?)
                        } else {
                            None
                        }
                    } else {
                        let _ = self.compile_and_link(code, base_va, state.rip)?;
                        self.regions.get(&state.rip).map(|r| r.body_ptr())
                    };
                    if !slot_ptr.is_null()
                        && self.patch_x64_pic_slot_or_skip(slot_ptr, state.rip, target_body)
                    {
                        self.pic_patches_applied += 1;
                    }
                }
                other => {
                    return Err(format!(
                        "ARM64 guest exited with reason={other} imm={} pc=0x{:x}",
                        state.exit_imm, state.rip
                    ));
                }
            }
        }
        Err("exceeded max ARM64->x86_64 runtime transitions".to_string())
    }
}
