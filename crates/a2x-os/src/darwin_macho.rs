//! Phase 3 placeholder: native Darwin Mach-O personality for post-Rosetta macOS 28+.

pub fn detect_macho_magic(data: &[u8]) -> Option<&'static str> {
    if data.len() < 4 {
        return None;
    }
    let m = u32::from_le_bytes(data[0..4].try_into().ok()?);
    match m {
        0xFEED_FACF => Some("Mach-O 64-bit (MH_MAGIC_64)"),
        0xFEED_FACE => Some("Mach-O 32-bit (MH_MAGIC)"),
        0xBEBA_FECA | 0xCAFE_BABE => Some("Mach-O Universal Fat"),
        _ => None,
    }
}
