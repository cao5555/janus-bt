//! Persistent `.januscache` AOT region cache (v6) and ASLR-relocatable `.janusbin` v3 bundle.

use crate::backend::{AotReloc, AotRelocKind, DirectPatchSite, PicSite};
use crate::caps::TargetCaps;
use crate::ir::{GuestArch, SideTableEntry};
use std::fs;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"JNSCH008";
const BUNDLE_MAGIC: &[u8; 8] = b"JNSBIN05";

/// Rewrite a recorded guest-VA immediate inside translated machine code for `new_base_va`.
pub fn apply_aot_reloc(code: &mut [u8], reloc: AotReloc, new_base_va: u64) -> bool {
    let off = reloc.host_offset as usize;
    let new_va = new_base_va.wrapping_add(reloc.addend as u64);
    match reloc.kind {
        AotRelocKind::Arm64MovzMovk4 => {
            if off.checked_add(16).is_none_or(|e| e > code.len()) {
                return false;
            }
            let w0_orig = u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
            let rd = w0_orig & 0x1F;
            let hw0 = (new_va & 0xFFFF) as u32;
            let hw1 = ((new_va >> 16) & 0xFFFF) as u32;
            let hw2 = ((new_va >> 32) & 0xFFFF) as u32;
            let hw3 = ((new_va >> 48) & 0xFFFF) as u32;
            let words = [
                0xD280_0000 | (hw0 << 5) | rd, // MOVZ Xd, #hw0
                0xF2A0_0000 | (hw1 << 5) | rd, // MOVK Xd, #hw1, lsl #16
                0xF2C0_0000 | (hw2 << 5) | rd, // MOVK Xd, #hw2, lsl #32
                0xF2E0_0000 | (hw3 << 5) | rd, // MOVK Xd, #hw3, lsl #48
            ];
            for (i, w) in words.into_iter().enumerate() {
                code[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            true
        }
        AotRelocKind::X64Imm64 => {
            if off.checked_add(8).is_none_or(|e| e > code.len()) {
                return false;
            }
            code[off..off + 8].copy_from_slice(&new_va.to_le_bytes());
            true
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AotHostTarget {
    Arm64 = 0,
    X86_64SysV = 1,
    X86_64Win64 = 2,
}

impl AotHostTarget {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Arm64),
            1 => Some(Self::X86_64SysV),
            2 => Some(Self::X86_64Win64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedArtifact {
    pub code: Vec<u8>,
    pub body_entry_offset: u32,
    pub leaf_bl_offset: u32,
    pub side_table: Vec<SideTableEntry>,
    pub patch_sites: Vec<DirectPatchSite>,
    pub pic_sites: Vec<PicSite>,
    pub relocs: Vec<AotReloc>,
    pub flags_before: u32,
    pub flags_eliminated: u32,
}

#[derive(Debug, Clone)]
pub struct AotBundle {
    pub guest_arch: GuestArch,
    pub host_target: AotHostTarget,
    pub caps_bits: u32,
    pub enable_dfe: bool,
    pub enable_sched: bool,
    pub base_va: u64,
    pub entry_va: u64,
    pub image_len: u64,
    pub image_hash: u128,
    pub regions: Vec<(u64, CachedArtifact)>,
}

impl AotBundle {
    pub fn compute_image_hash(image: &[u8]) -> u128 {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        // Hash total length + full image bytes for sound bundle invalidation.
        for b in (image.len() as u64).to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100_0000_01b3);
            h2 ^= b as u64;
            h2 = h2.wrapping_mul(0x0100_0000_01b3_u64.rotate_left(17));
        }
        for &b in image {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100_0000_01b3);
            h2 ^= b as u64;
            h2 = h2.wrapping_mul(0x0100_0000_01b3_u64.rotate_left(17));
        }
        ((h1 as u128) << 64) | (h2 as u128)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.regions.len() * 128);
        out.extend_from_slice(BUNDLE_MAGIC);
        out.push(self.guest_arch as u8);
        out.push(self.host_target as u8);
        out.push(self.enable_dfe as u8);
        out.push(self.enable_sched as u8);
        out.extend_from_slice(&self.caps_bits.to_le_bytes());
        out.extend_from_slice(&self.base_va.to_le_bytes());
        out.extend_from_slice(&self.entry_va.to_le_bytes());
        out.extend_from_slice(&self.image_len.to_le_bytes());
        out.extend_from_slice(&self.image_hash.to_le_bytes());
        out.extend_from_slice(&(self.regions.len() as u32).to_le_bytes());
        for (va, art) in &self.regions {
            let blob = encode_artifact(art);
            out.extend_from_slice(&va.to_le_bytes());
            out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            out.extend_from_slice(&blob);
        }
        out
    }

    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < 60 || &data[0..8] != BUNDLE_MAGIC {
            return None;
        }
        let guest_arch = match data[8] {
            x if x == GuestArch::X86_64 as u8 => GuestArch::X86_64,
            x if x == GuestArch::I386 as u8 => GuestArch::I386,
            x if x == GuestArch::Arm64 as u8 => GuestArch::Arm64,
            _ => return None,
        };
        let host_target = AotHostTarget::from_u8(data[9])?;
        let enable_dfe = data[10] != 0;
        let enable_sched = data[11] != 0;
        let caps_bits = u32::from_le_bytes(data[12..16].try_into().ok()?);
        let base_va = u64::from_le_bytes(data[16..24].try_into().ok()?);
        let entry_va = u64::from_le_bytes(data[24..32].try_into().ok()?);
        let image_len = u64::from_le_bytes(data[32..40].try_into().ok()?);
        let image_hash = u128::from_le_bytes(data[40..56].try_into().ok()?);
        let count = u32::from_le_bytes(data[56..60].try_into().ok()?) as usize;
        let mut off = 60usize;
        let mut regions = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            if off + 12 > data.len() {
                return None;
            }
            let va = u64::from_le_bytes(data[off..off + 8].try_into().ok()?);
            let blob_len = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            off += 12;
            let end = off.checked_add(blob_len)?;
            if end > data.len() {
                return None;
            }
            let art = decode_artifact(&data[off..end])?;
            regions.push((va, art));
            off = end;
        }
        if off != data.len() {
            return None;
        }
        Some(Self {
            guest_arch,
            host_target,
            caps_bits,
            enable_dfe,
            enable_sched,
            base_va,
            entry_va,
            image_len,
            image_hash,
            regions,
        })
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.encode())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("failed to read AOT bundle: {e}"))?;
        Self::decode(&data).ok_or_else(|| "invalid or corrupt .janusbin AOT bundle".to_string())
    }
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
        self.dir.join(format!("{key:032x}.januscache"))
    }

    pub fn get(&mut self, key: u128) -> Option<CachedArtifact> {
        let path = self.path_for(key);
        let data = fs::read(path).ok()?;
        let parsed = decode_artifact(&data)?;
        self.hits += 1;
        Some(parsed)
    }

    pub fn put(&mut self, key: u128, artifact: &CachedArtifact) -> std::io::Result<PathBuf> {
        self.misses += 1;
        fs::create_dir_all(&self.dir)?;
        let path = self.path_for(key);
        let bytes = encode_artifact(artifact);
        fs::write(&path, bytes)?;
        Ok(path)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

fn encode_artifact(a: &CachedArtifact) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        44 + a.code.len()
            + a.side_table.len() * 12
            + a.patch_sites.len() * 13
            + a.pic_sites.len() * 4
            + a.relocs.len() * 13,
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(a.code.len() as u32).to_le_bytes());
    out.extend_from_slice(&a.body_entry_offset.to_le_bytes());
    out.extend_from_slice(&a.leaf_bl_offset.to_le_bytes());
    out.extend_from_slice(&(a.side_table.len() as u32).to_le_bytes());
    out.extend_from_slice(&(a.patch_sites.len() as u32).to_le_bytes());
    out.extend_from_slice(&(a.pic_sites.len() as u32).to_le_bytes());
    out.extend_from_slice(&(a.relocs.len() as u32).to_le_bytes());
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
    for pic in &a.pic_sites {
        out.extend_from_slice(&pic.host_offset.to_le_bytes());
    }
    for r in &a.relocs {
        out.extend_from_slice(&r.host_offset.to_le_bytes());
        out.extend_from_slice(&r.addend.to_le_bytes());
        out.push(r.kind as u8);
    }
    out
}

fn decode_artifact(data: &[u8]) -> Option<CachedArtifact> {
    if data.len() < 44 || &data[0..8] != MAGIC {
        return None;
    }
    let code_len = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let body_entry_offset = u32::from_le_bytes(data[12..16].try_into().ok()?);
    let leaf_bl_offset = u32::from_le_bytes(data[16..20].try_into().ok()?);
    let st_len = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
    let ps_len = u32::from_le_bytes(data[24..28].try_into().ok()?) as usize;
    let pic_len = u32::from_le_bytes(data[28..32].try_into().ok()?) as usize;
    let reloc_len = u32::from_le_bytes(data[32..36].try_into().ok()?) as usize;
    let flags_before = u32::from_le_bytes(data[36..40].try_into().ok()?);
    let flags_eliminated = u32::from_le_bytes(data[40..44].try_into().ok()?);
    let need = 44usize
        .checked_add(code_len)?
        .checked_add(st_len.checked_mul(12)?)?
        .checked_add(ps_len.checked_mul(13)?)?
        .checked_add(pic_len.checked_mul(4)?)?
        .checked_add(reloc_len.checked_mul(13)?)?;
    if data.len() != need {
        return None;
    }
    let code = data[44..44 + code_len].to_vec();
    let mut side_table = Vec::with_capacity(st_len);
    let mut off = 44 + code_len;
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
    let mut pic_sites = Vec::with_capacity(pic_len);
    for _ in 0..pic_len {
        let host_offset = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        pic_sites.push(PicSite { host_offset });
        off += 4;
    }
    let mut relocs = Vec::with_capacity(reloc_len);
    for _ in 0..reloc_len {
        let host_offset = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        let addend = i64::from_le_bytes(data[off + 4..off + 12].try_into().ok()?);
        let kind = AotRelocKind::from_u8(data[off + 12])?;
        relocs.push(AotReloc {
            host_offset,
            addend,
            kind,
        });
        off += 13;
    }
    Some(CachedArtifact {
        code,
        body_entry_offset,
        leaf_bl_offset,
        side_table,
        patch_sites,
        pic_sites,
        relocs,
        flags_before,
        flags_eliminated,
    })
}
