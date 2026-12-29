//! Persistent `.a2xcache` AOT code cache.

use crate::backend::DirectPatchSite;
use crate::caps::TargetCaps;
use crate::ir::{GuestArch, SideTableEntry};
use std::fs;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"A2XCH003";

#[derive(Debug, Clone)]
pub struct CachedArtifact {
    pub code: Vec<u8>,
    pub side_table: Vec<SideTableEntry>,
    pub patch_sites: Vec<DirectPatchSite>,
    pub flags_before: u32,
    pub flags_eliminated: u32,
}

pub struct AotCache {
    dir: PathBuf,
    pub hits: usize,
    pub misses: usize,
}

impl AotCache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn compute_key(
        guest_bytes: &[u8],
        entry_va: u64,
        arch: GuestArch,
        caps: TargetCaps,
        enable_dfe: bool,
        enable_sched: bool,
    ) -> u128 {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &b in guest_bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100_0000_01b3);
            h2 ^= b as u64;
            h2 = h2.wrapping_mul(0x0100_0000_01b3_u64.rotate_left(17));
        }
        for v in [
            entry_va,
            arch as u64,
            caps.cache_key_bits() as u64,
            enable_dfe as u64,
            enable_sched as u64,
        ] {
            for b in v.to_le_bytes() {
                h1 ^= b as u64;
                h1 = h1.wrapping_mul(0x100_0000_01b3);
                h2 ^= b as u64;
                h2 = h2.wrapping_mul(0x0100_0000_01b3_u64.rotate_left(17));
            }
        }
        ((h1 as u128) << 64) | (h2 as u128)
    }

    fn path_for(&self, key: u128) -> PathBuf {
        self.dir.join(format!("{key:032x}.a2xcache"))
    }

    pub fn get(&mut self, key: u128) -> Option<CachedArtifact> {
        let path = self.path_for(key);
        let data = fs::read(path).ok()?;
        let parsed = decode(&data)?;
        self.hits += 1;
        Some(parsed)
    }

    pub fn put(&mut self, key: u128, artifact: &CachedArtifact) -> std::io::Result<PathBuf> {
        self.misses += 1;
        fs::create_dir_all(&self.dir)?;
        let path = self.path_for(key);
        let bytes = encode(artifact);
        fs::write(&path, bytes)?;
        Ok(path)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

fn encode(a: &CachedArtifact) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        28 + a.code.len() + a.side_table.len() * 12 + a.patch_sites.len() * 13,
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(a.code.len() as u32).to_le_bytes());
    out.extend_from_slice(&(a.side_table.len() as u32).to_le_bytes());
    out.extend_from_slice(&(a.patch_sites.len() as u32).to_le_bytes());
    out.extend_from_slice(&a.flags_before.to_le_bytes());
    out.extend_from_slice(&a.flags_eliminated.to_le_bytes());
    out.extend_from_slice(&a.code);
    for st in &a.side_table {
        out.extend_from_slice(&st.host_offset.to_le_bytes());
        out.extend_from_slice(&st.guest_pc.to_le_bytes());
    }
    for ps in &a.patch_sites {
        out.extend_from_slice(&ps.host_offset.to_le_bytes());
        out.extend_from_slice(&ps.target_va.to_le_bytes());
        out.push(ps.is_call as u8);
    }
    out
}

fn decode(data: &[u8]) -> Option<CachedArtifact> {
    if data.len() < 28 || &data[0..8] != MAGIC {
        return None;
    }
    let code_len = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let st_len = u32::from_le_bytes(data[12..16].try_into().ok()?) as usize;
    let ps_len = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let flags_before = u32::from_le_bytes(data[20..24].try_into().ok()?);
    let flags_eliminated = u32::from_le_bytes(data[24..28].try_into().ok()?);
    let need = 28 + code_len + st_len * 12 + ps_len * 13;
    if data.len() != need {
        return None;
    }
    let code = data[28..28 + code_len].to_vec();
    let mut side_table = Vec::with_capacity(st_len);
    let mut off = 28 + code_len;
    for _ in 0..st_len {
        let host_offset = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        let guest_pc = u64::from_le_bytes(data[off + 4..off + 12].try_into().ok()?);
        side_table.push(SideTableEntry { host_offset, guest_pc });
        off += 12;
    }
    let mut patch_sites = Vec::with_capacity(ps_len);
    for _ in 0..ps_len {
        let host_offset = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        let target_va = u64::from_le_bytes(data[off + 4..off + 12].try_into().ok()?);
        let is_call = data[off + 12] != 0;
        patch_sites.push(DirectPatchSite {
            host_offset,
            target_va,
            is_call,
        });
        off += 13;
    }
    Some(CachedArtifact {
        code,
        side_table,
        patch_sites,
        flags_before,
        flags_eliminated,
    })
}
