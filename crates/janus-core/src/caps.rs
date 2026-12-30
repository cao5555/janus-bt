//! Host hardware capability detection (`TargetCaps`).
//!
//! All Apple Silicon hardware shortcuts (TSO, FlagM, FlagM2, AFP, LSE) are
//! abstracted behind `TargetCaps` so the IR and optimizer remain portable to
//! weakly ordered ARM64 hosts and future x86_64 backends.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCaps {
    pub has_tso: bool,
    pub has_flagm: bool,
    pub has_flagm2: bool,
    pub has_afp: bool,
    pub has_lse: bool,
    pub has_rcpc: bool,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_apx: bool,
    pub page_size: usize,
}

impl Default for TargetCaps {
    fn default() -> Self {
        Self::detect_host()
    }
}

impl TargetCaps {
    /// Detect real hardware capabilities of the current host.
    pub fn detect_host() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_default();
            let is_apple_silicon = brand.contains("Apple") || sysctl_i32("hw.optional.arm64") == Some(1);
            let has_flagm = sysctl_i32("hw.optional.arm.FEAT_FlagM") == Some(1);
            let has_flagm2 = sysctl_i32("hw.optional.arm.FEAT_FlagM2") == Some(1);
            let has_afp = sysctl_i32("hw.optional.arm.FEAT_AFP") == Some(1);
            let has_lse = sysctl_i32("hw.optional.arm.FEAT_LSE") == Some(1);
            let has_rcpc = sysctl_i32("hw.optional.arm.FEAT_LRCPC") == Some(1);
            let page_size = sysctl_i32("hw.pagesize").unwrap_or(16384) as usize;
            Self {
                // Apple Silicon M1+ implements hardware x86 TSO memory ordering.
                has_tso: is_apple_silicon,
                has_flagm,
                has_flagm2,
                has_afp,
                has_lse,
                has_rcpc,
                has_avx2: false,
                has_fma: false,
                has_apx: false,
                page_size,
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let features_line = cpuinfo
                .lines()
                .find(|l| l.starts_with("Features"))
                .unwrap_or("");
            let has_feat = |tok: &str| features_line.split_whitespace().any(|w| w == tok);
            extern "C" {
                fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
            }
            const _SC_PAGESIZE: std::ffi::c_int = 30;
            let page_size = unsafe { sysconf(_SC_PAGESIZE) };
            let page_size = if page_size > 0 { page_size as usize } else { 4096 };
            Self {
                has_tso: false,
                has_flagm: has_feat("flagm"),
                has_flagm2: has_feat("flagm2"),
                has_afp: has_feat("afp"),
                has_lse: has_feat("atomics"),
                has_rcpc: has_feat("lrcpc"),
                has_avx2: false,
                has_fma: false,
                has_apx: false,
                page_size,
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                has_tso: true,
                has_flagm: false,
                has_flagm2: false,
                has_afp: false,
                has_lse: false,
                has_rcpc: false,
                has_avx2: std::is_x86_feature_detected!("avx2"),
                has_fma: std::is_x86_feature_detected!("fma"),
                has_apx: false,
                page_size: 4096,
            }
        }
        #[cfg(not(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "aarch64"),
            target_arch = "x86_64"
        )))]
        {
            Self {
                has_tso: false,
                has_flagm: false,
                has_flagm2: false,
                has_afp: false,
                has_lse: false,
                has_rcpc: false,
                has_avx2: false,
                has_fma: false,
                has_apx: false,
                page_size: 4096,
            }
        }
    }

    /// Encode capability flags into a compact bitmask for cache keying.
    pub fn cache_key_bits(&self) -> u32 {
        (self.has_tso as u32)
            | ((self.has_flagm as u32) << 1)
            | ((self.has_flagm2 as u32) << 2)
            | ((self.has_afp as u32) << 3)
            | ((self.has_lse as u32) << 4)
            | ((self.has_rcpc as u32) << 5)
            | ((self.has_avx2 as u32) << 6)
            | ((self.has_apx as u32) << 7)
            | ((self.has_fma as u32) << 8)
    }

    pub fn host_brand() -> String {
        #[cfg(target_os = "macos")]
        {
            sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_string())
        }
        #[cfg(not(target_os = "macos"))]
        {
            std::env::consts::ARCH.to_string()
        }
    }
}

impl fmt::Display for TargetCaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TSO={} FlagM={} FlagM2={} AFP={} LSE={} RCpc={} PageSize={}",
            self.has_tso,
            self.has_flagm,
            self.has_flagm2,
            self.has_afp,
            self.has_lse,
            self.has_rcpc,
            self.page_size
        )?;
        if self.has_avx2 {
            write!(f, " AVX2=true")?;
        }
        if self.has_fma {
            write!(f, " FMA=true")?;
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
extern "C" {
    fn sysctlbyname(
        name: *const std::ffi::c_char,
        oldp: *mut std::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut std::ffi::c_void,
        newlen: usize,
    ) -> std::ffi::c_int;
}

#[cfg(target_os = "macos")]
fn sysctl_i32(name: &str) -> Option<i32> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut val: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    let rc = unsafe {
        sysctlbyname(
            c.as_ptr(),
            (&mut val as *mut i32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut len: usize = 0;
    let rc = unsafe { sysctlbyname(c.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    let rc = unsafe { sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    if rc != 0 {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}
