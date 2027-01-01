//! Cross-process `/dev/shm/dsgb10-mem-credit.shm` aggregate `HttpBody` lease client (C05 / C07 / T15 / T25).
//!
//! 100% compatible with `HostCreditShm` ABI v1 (4096 B, `magic=0x4843524453474231`, `floor_bytes=4096 MiB` @ 80).
//! Zero external crate dependencies: uses direct POSIX/Linux `extern "C"` bindings.

#![allow(dead_code)]

use std::io;
#[cfg(test)]
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const SHM_MAGIC: u64 = 0x4843_5244_5347_4231;
pub const SHM_VERSION: u32 = 1;
pub const SHM_DEFAULT_FLOOR_BYTES: u64 = 4096 << 20;
pub const ROLE_FLOOR_DELTA: u32 = 101;
pub const ROLE_ENGINE_PENDING: u32 = 102;
pub const ROLE_HTTP_BODY: u32 = 103;

pub const SLOT_FREE: u32 = 0;
pub const SLOT_IDLE_RESERVE: u32 = 1;
pub const SLOT_ALLOCATING: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct LeaseSlot {
    pub lease_id: u64,
    pub pid: i32,
    pub state: u32,
    pub pid_start_ticks: u64,
    pub reserved_bytes: u64,
    pub materialized_bytes: u64,
    pub created_mono_ns: u64,
    pub role: u32,
    pub pad: u32,
}

#[repr(C)]
pub struct HostCreditShm {
    pub magic: u64,
    pub version: u32,
    pub initialized: u32,
    pub mutex_storage: [u8; 64],
    pub floor_bytes: u64,
    pub engram_unfilled_bytes: u64,
    pub next_lease_id: u64,
    pub reserved_hdr: [u8; 24],
    pub slots: [LeaseSlot; 64],
    pub tail_pad: [u8; 384],
}

const _: () = {
    assert!(std::mem::size_of::<HostCreditShm>() == 4096);
    assert!(std::mem::size_of::<LeaseSlot>() == 56);
    assert!(std::mem::offset_of!(HostCreditShm, mutex_storage) == 16);
    assert!(std::mem::offset_of!(HostCreditShm, floor_bytes) == 80);
    assert!(std::mem::offset_of!(HostCreditShm, engram_unfilled_bytes) == 88);
    assert!(std::mem::offset_of!(HostCreditShm, next_lease_id) == 96);
    assert!(std::mem::offset_of!(HostCreditShm, slots) == 128);
    assert!(std::mem::offset_of!(HostCreditShm, tail_pad) == 3712);
};

/// Computes remaining host credit under `HostCreditShm` ABI v1:
/// `MemAvailable - shm.floor_bytes - shm.engram_unfilled_bytes - sum(active max(reserved - materialized, 0))`.
pub fn shm_remaining(shm: &HostCreditShm, avail_bytes: u64) -> i64 {
    let mut left: i128 =
        i128::from(avail_bytes) - i128::from(shm.floor_bytes) - i128::from(shm.engram_unfilled_bytes);
    for slot in &shm.slots {
        if slot.state != SLOT_FREE && slot.reserved_bytes > slot.materialized_bytes {
            left -= i128::from(slot.reserved_bytes - slot.materialized_bytes);
        }
    }
    left.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Resolves unified `DS41_HOST_CREDIT_SHM` (fallback `DSGB10_HOST_CREDIT_SHM` only when unset).
/// Returns `None` iff explicitly disabled (`"0"`/`"off"`/`"false"`); otherwise returns the SHM path.
pub fn resolve_shm_path_from_env() -> Option<std::ffi::OsString> {
    let raw = std::env::var_os("DS41_HOST_CREDIT_SHM")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("DSGB10_HOST_CREDIT_SHM").filter(|v| !v.is_empty()));
    match raw {
        Some(v) => {
            if let Some(s) = v.to_str() {
                let t = s.trim();
                if matches!(t, "0" | "off" | "OFF" | "false" | "FALSE") {
                    return None;
                }
                if matches!(t, "1" | "on" | "ON" | "true" | "TRUE") {
                    return Some("/dev/shm/dsgb10-mem-credit.shm".into());
                }
            }
            Some(v)
        }
        None => Some("/dev/shm/dsgb10-mem-credit.shm".into()),
    }
}

/// Resolves explicit host credit floor bytes from `(DS41_HOST_CREDIT_FLOOR_MIB, DSGB10_HOST_CREDIT_FLOOR_MIB)`.
/// Prioritizes non-empty `DS41_HOST_CREDIT_FLOOR_MIB` and falls back to non-empty
/// `DSGB10_HOST_CREDIT_FLOOR_MIB` only when `DS41_HOST_CREDIT_FLOOR_MIB` is unset or empty (`""`).
/// Returns `Ok(None)` when both are unset/empty, and `Err(InvalidInput)` on whitespace-only,
/// non-UTF-8, non-ASCII-digit, zero, or overflowing values (without falling back to legacy on invalid `DS41`).
pub fn resolve_floor_override_from_values(
    ds41_raw: Option<&std::ffi::OsStr>,
    legacy_raw: Option<&std::ffi::OsStr>,
) -> io::Result<Option<u64>> {
    let raw = ds41_raw
        .filter(|v| !v.is_empty())
        .or_else(|| legacy_raw.filter(|v| !v.is_empty()));
    let Some(raw) = raw else {
        return Ok(None);
    };
    let bytes = raw
        .to_str()
        .map(str::trim)
        .filter(|v| !v.is_empty() && v.bytes().all(|c| c.is_ascii_digit()))
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&mib| mib > 0)
        .and_then(|mib| mib.checked_mul(1 << 20))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid host credit floor"))?;
    Ok(Some(bytes))
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, ErrorKind, Read};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};
    use std::ptr::{addr_of, addr_of_mut, NonNull};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    const SIZE: usize = 4096;
    const DEFAULT_LOCK_TIMEOUT_MS: u64 = 2_000;
    const CLOCK_MONOTONIC: i32 = 1;
    const PTHREAD_PROCESS_SHARED: i32 = 1;
    const PTHREAD_MUTEX_ROBUST: i32 = 1;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 1;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const LOCK_SH: c_int = 1;
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    const LOCK_UN: c_int = 8;
    const O_RDWR: c_int = 2;
    const O_NONBLOCK: c_int = 0x800;
    const O_CLOEXEC: c_int = 0o2000000;
    const __O_TMPFILE: c_int = 0o20000000;
    const AT_FDCWD: c_int = -100;
    const AT_SYMLINK_FOLLOW: c_int = 0x400;
    const EBUSY: i32 = 16;
    const EEXIST: i32 = 17;
    const EISDIR: i32 = 21;
    const EOPNOTSUPP: i32 = 95;
    const EOWNERDEAD: i32 = 130;
    const ENOTRECOVERABLE: i32 = 131;
    const ENOENT: i32 = 2;
    const ESRCH: i32 = 3;
    const GLIBC_PTHREAD_MUTEX_NOTRECOVERABLE: u32 = 0x7fff_fffe;

    #[cfg(target_arch = "aarch64")]
    const O_NOFOLLOW: c_int = 0x8000;
    #[cfg(not(target_arch = "aarch64"))]
    const O_NOFOLLOW: c_int = 0x20000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECTORY: c_int = 0x4000;
    #[cfg(not(target_arch = "aarch64"))]
    const O_DIRECTORY: c_int = 0x10000;
    const O_TMPFILE: c_int = __O_TMPFILE | O_DIRECTORY;

    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    #[repr(C)]
    struct PthreadMutexAttr([u64; 8]);

    #[repr(C)]
    struct PthreadMutex([u64; 8]);

    extern "C" {
        fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn fchmod(fd: c_int, mode: c_uint) -> c_int;
        fn posix_fallocate(fd: c_int, offset: i64, len: i64) -> c_int;
        fn linkat(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: c_int,
        ) -> c_int;
        fn flock(fd: i32, operation: i32) -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn geteuid() -> u32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        fn pthread_mutexattr_init(attr: *mut PthreadMutexAttr) -> i32;
        fn pthread_mutexattr_destroy(attr: *mut PthreadMutexAttr) -> i32;
        fn pthread_mutexattr_setpshared(attr: *mut PthreadMutexAttr, pshared: i32) -> i32;
        fn pthread_mutexattr_setrobust(attr: *mut PthreadMutexAttr, robustness: i32) -> i32;
        fn pthread_mutex_init(mutex: *mut PthreadMutex, attr: *const PthreadMutexAttr) -> i32;
        fn pthread_mutex_trylock(mutex: *mut PthreadMutex) -> i32;
        fn pthread_mutex_unlock(mutex: *mut PthreadMutex) -> i32;
        fn pthread_mutex_consistent(mutex: *mut PthreadMutex) -> i32;
    }

    fn checked(rc: i32) -> io::Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(rc))
        }
    }

    pub(super) fn pid_ns_ino() -> u64 {
        fs::metadata("/proc/self/ns/pid").map(|m| m.ino()).unwrap_or(0)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ProcStatus {
        Alive(u64),
        ConfirmedDead,
        Indeterminate,
    }

    pub fn process_identity(pid: i32) -> ProcStatus {
        let stat = match fs::read(format!("/proc/{pid}/stat")) {
            Ok(b) => b,
            Err(e) => {
                if e.kind() == io::ErrorKind::NotFound
                    || matches!(e.raw_os_error(), Some(ENOENT | ESRCH))
                {
                    return ProcStatus::ConfirmedDead;
                }
                return ProcStatus::Indeterminate;
            }
        };
        let Some(end) = stat.iter().rposition(|&c| c == b')') else {
            return ProcStatus::Indeterminate;
        };
        let Ok(tail) = std::str::from_utf8(&stat[end + 1..]) else {
            return ProcStatus::Indeterminate;
        };
        let mut fields = tail.split_ascii_whitespace();
        let Some(state) = fields.next() else {
            return ProcStatus::Indeterminate;
        };
        if matches!(state, "Z" | "X") {
            return ProcStatus::ConfirmedDead;
        }
        match fields.nth(18).and_then(|s| s.parse::<u64>().ok()) {
            Some(ticks) if ticks > 0 => ProcStatus::Alive(ticks),
            _ => ProcStatus::Indeterminate,
        }
    }

    pub fn now_ns() -> u64 {
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe {
            clock_gettime(CLOCK_MONOTONIC, &mut ts);
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }

    pub fn mem_available() -> u64 {
        fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("MemAvailable:")?
                        .split_ascii_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
            })
            .unwrap_or(0)
            .saturating_mul(1024)
    }

    struct FlockGuard(Option<File>);
    impl FlockGuard {
        fn new(file: &File) -> io::Result<Self> {
            Ok(Self(Some(file.try_clone()?)))
        }
        fn disarm(mut self) {
            let _ = self.0.take();
        }
    }
    impl Drop for FlockGuard {
        fn drop(&mut self) {
            if let Some(ref f) = self.0 {
                unsafe {
                    let _ = flock(f.as_raw_fd(), LOCK_UN);
                }
            }
        }
    }

    fn lifecycle_lock_path(path: &Path) -> PathBuf {
        let mut s = path.as_os_str().to_os_string();
        s.push(".lock");
        PathBuf::from(s)
    }

    fn acquire_flock_mode_until(
        file: &File,
        mode: c_int,
        flock_deadline: Instant,
        timeout_msg: &'static str,
    ) -> io::Result<FlockGuard> {
        let dup = file.try_clone()?;
        loop {
            if Instant::now() >= flock_deadline {
                return Err(io::Error::new(ErrorKind::TimedOut, timeout_msg));
            }
            if unsafe { flock(dup.as_raw_fd(), mode | LOCK_NB) } == 0 {
                let guard = FlockGuard(Some(dup));
                if Instant::now() > flock_deadline {
                    drop(guard);
                    return Err(io::Error::new(ErrorKind::TimedOut, timeout_msg));
                }
                return Ok(guard);
            }
            let e = io::Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted {
                continue;
            }
            if e.kind() == ErrorKind::WouldBlock {
                let now = Instant::now();
                if now >= flock_deadline {
                    return Err(io::Error::new(ErrorKind::TimedOut, timeout_msg));
                }
                let rem = flock_deadline.saturating_duration_since(now);
                std::thread::sleep(rem.min(Duration::from_millis(10)));
                continue;
            }
            return Err(e);
        }
    }

    fn acquire_flock_mode(file: &File, mode: c_int, timeout_msg: &'static str) -> io::Result<FlockGuard> {
        acquire_flock_mode_until(file, mode, Instant::now() + Duration::from_secs(5), timeout_msg)
    }

    fn acquire_init_flock(file: &File) -> io::Result<FlockGuard> {
        acquire_flock_mode(
            file,
            LOCK_EX,
            "timed out waiting for host credit ledger initialization lock",
        )
    }

    fn open_lifecycle_lock(
        path: &Path,
        create: bool,
        try_exclusive: bool,
    ) -> io::Result<Option<(File, PathBuf, u64, u64, bool)>> {
        let lock_path = lifecycle_lock_path(path);
        let mut opts = OpenOptions::new();
        opts.read(true)
            .write(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK);
        if create {
            opts.create(true).mode(0o600);
        }
        let file = match opts.open(&lock_path) {
            Ok(f) => f,
            Err(e) if !create && e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        if !meta.is_file() || (meta.mode() & 0o7777) != 0o600 || meta.uid() != unsafe { geteuid() } {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "expected a private host credit lifecycle lock file",
            ));
        }
        let mut exclusive = false;
        let guard = if try_exclusive {
            let dup = file.try_clone()?;
            if unsafe { flock(dup.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
                exclusive = true;
                FlockGuard(Some(dup))
            } else {
                drop(dup);
                acquire_flock_mode(
                    &file,
                    LOCK_SH,
                    "timed out waiting for host credit ledger lifecycle lock (cutover in progress)",
                )?
            }
        } else {
            acquire_flock_mode(
                &file,
                LOCK_SH,
                "timed out waiting for host credit ledger lifecycle lock (cutover in progress)",
            )?
        };
        let pm = fs::symlink_metadata(&lock_path).map_err(|e| {
            io::Error::new(e.kind(), format!("host credit lifecycle lock vanished during open: {e}"))
        })?;
        if !pm.file_type().is_file() || pm.dev() != meta.dev() || pm.ino() != meta.ino() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "host credit lifecycle lock was replaced during open",
            ));
        }
        guard.disarm();
        Ok(Some((file, lock_path, meta.dev(), meta.ino(), exclusive)))
    }

    pub(super) fn validate_initialized_header(
        magic: u64,
        version: u32,
        initialized: u32,
        existing_floor: u64,
        next_lease_id: u64,
        stored_ns: u64,
        requested_floor: u64,
    ) -> io::Result<bool> {
        if initialized == 1 && magic == SHM_MAGIC && version == SHM_VERSION {
            if existing_floor == 0 || existing_floor != requested_floor {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "host credit floor mismatch: existing ledger has {:.3} GiB ({existing_floor} bytes), requested {:.3} GiB ({requested_floor} bytes); stop all colocated participants and remove the stale ledger before switching floor",
                        existing_floor as f64 / 1_073_741_824.0,
                        requested_floor as f64 / 1_073_741_824.0,
                    ),
                ));
            }
            if next_lease_id == 0 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit ledger has invalid next_lease_id=0",
                ));
            }
            let my_ns = pid_ns_ino();
            if stored_ns != 0 && (my_ns == 0 || stored_ns != my_ns) {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit PID namespace mismatch or unavailable",
                ));
            }
            return Ok(true);
        }
        if initialized != 0
            || (magic != 0 && magic != SHM_MAGIC)
            || (version != 0 && version != SHM_VERSION)
        {
            return Err(io::Error::new(ErrorKind::InvalidData, "incompatible host credit ABI"));
        }
        Ok(false)
    }

    struct MmapGuard(NonNull<HostCreditShm>);
    impl Drop for MmapGuard {
        fn drop(&mut self) {
            unsafe {
                munmap(self.0.as_ptr().cast(), SIZE);
            }
        }
    }

    unsafe fn initialize_unpublished_page(page: *mut HostCreditShm, floor: u64) -> io::Result<()> {
        if floor == 0 {
            return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
        }
        std::ptr::write_bytes(page, 0, 1);
        let mut attr = PthreadMutexAttr([0u64; 8]);
        checked(pthread_mutexattr_init(&mut attr))?;
        let mutex_ptr: *mut PthreadMutex = addr_of_mut!((*page).mutex_storage).cast();
        let rc = (|| {
            checked(pthread_mutexattr_setpshared(&mut attr, PTHREAD_PROCESS_SHARED))?;
            checked(pthread_mutexattr_setrobust(&mut attr, PTHREAD_MUTEX_ROBUST))?;
            checked(pthread_mutex_init(mutex_ptr, &attr))
        })();
        pthread_mutexattr_destroy(&mut attr);
        rc?;
        (*page).magic = SHM_MAGIC;
        (*page).version = SHM_VERSION;
        (*page).floor_bytes = floor;
        (*page).next_lease_id = 1;
        let my_ns = pid_ns_ino();
        if my_ns == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "cannot determine /proc/self/ns/pid inode before creating host credit ledger",
            ));
        }
        let ns_bytes = my_ns.to_ne_bytes();
        std::ptr::copy_nonoverlapping(ns_bytes.as_ptr(), addr_of_mut!((*page).reserved_hdr).cast::<u8>(), 8);
        AtomicU32::from_ptr(addr_of_mut!((*page).initialized)).store(1, Ordering::Release);
        Ok(())
    }

    fn create_and_publish_fresh_ledger(path: &Path, floor: u64) -> io::Result<bool> {
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let parent_c = CString::new(parent.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "invalid host credit parent path"))?;
        let path_c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "invalid host credit path"))?;
        let raw_fd = unsafe {
            open(
                parent_c.as_ptr(),
                O_TMPFILE | O_RDWR | O_CLOEXEC,
                0o600 as c_uint,
            )
        };
        if raw_fd >= 0 {
            let file = unsafe { File::from_raw_fd(raw_fd) };
            if unsafe { fchmod(file.as_raw_fd(), 0o600) } != 0 {
                return Err(io::Error::last_os_error());
            }
            checked(unsafe { posix_fallocate(file.as_raw_fd(), 0, SIZE as i64) })?;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    SIZE,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let mmap_guard = MmapGuard(NonNull::new(ptr.cast()).expect("non-null mmap"));
            unsafe { initialize_unpublished_page(mmap_guard.0.as_ptr(), floor)?; }
            drop(mmap_guard);
            let proc_fd = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()))
                .expect("numeric /proc/self/fd path has no NUL");
            let rc = unsafe {
                linkat(
                    AT_FDCWD,
                    proc_fd.as_ptr(),
                    AT_FDCWD,
                    path_c.as_ptr(),
                    AT_SYMLINK_FOLLOW,
                )
            };
            if rc == 0 {
                return Ok(true);
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EEXIST) {
                return Ok(false);
            }
            if !matches!(err.raw_os_error(), Some(EOPNOTSUPP | EISDIR)) {
                return Err(err);
            }
        } else {
            let err = io::Error::last_os_error();
            if !matches!(err.raw_os_error(), Some(EOPNOTSUPP | EISDIR)) {
                return Err(err);
            }
        }

        // O_CREAT | O_EXCL fallback ONLY when O_TMPFILE/linkat is unsupported (EOPNOTSUPP / EISDIR),
        // while holding LOCK_EX on `{shm}.lock`.
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => return Ok(false),
            Err(e) => return Err(e),
        };
        let _flock_guard = acquire_init_flock(&file)?;
        if unsafe { fchmod(file.as_raw_fd(), 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        checked(unsafe { posix_fallocate(file.as_raw_fd(), 0, SIZE as i64) })?;
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                SIZE,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mmap_guard = MmapGuard(NonNull::new(ptr.cast()).expect("non-null mmap"));
        unsafe { initialize_unpublished_page(mmap_guard.0.as_ptr(), floor)?; }
        drop(mmap_guard);
        Ok(true)
    }

    pub struct Ledger {
        page: NonNull<HostCreditShm>,
        ledger_file: File,
        floor_bytes: u64,
        stored_pid_ns: AtomicU64,
        min_next_lease_id: AtomicU64,
        lost: AtomicBool,
        path: PathBuf,
        dev: u64,
        ino: u64,
        lock_path: PathBuf,
        lock_dev: u64,
        lock_ino: u64,
        lifecycle_lock: File,
    }

    unsafe impl Send for Ledger {}
    unsafe impl Sync for Ledger {}

    impl Drop for Ledger {
        fn drop(&mut self) {
            unsafe {
                munmap(self.page.as_ptr().cast(), SIZE);
                let _ = flock(self.lifecycle_lock.as_raw_fd(), LOCK_UN);
            }
        }
    }

    impl Ledger {
        /// Validate an already-present shared ledger without creating or modifying an absent file.
        pub fn preflight_existing(path: &Path, floor: u64) -> io::Result<()> {
            if floor == 0 {
                return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
            }
            let _lifecycle = open_lifecycle_lock(path, false, false)?;
            let _lifecycle_guard = _lifecycle
                .as_ref()
                .map(|(f, _, _, _, _)| FlockGuard::new(f))
                .transpose()?;
            let mut legacy_init_deadline: Option<Instant> = None;
            loop {
                let mut file = match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(O_NOFOLLOW | O_NONBLOCK)
                    .open(path)
                {
                    Ok(f) => f,
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                    Err(e) => return Err(e),
                };
                let flock_guard = if let Some(dl) = legacy_init_deadline {
                    acquire_flock_mode_until(
                        &file,
                        LOCK_EX,
                        dl,
                        "timed out waiting for legacy host credit ledger initialization",
                    )?
                } else {
                    acquire_init_flock(&file)?
                };
                let meta = file.metadata()?;
                if !meta.is_file() || (meta.mode() & 0o7777) != 0o600 || meta.uid() != unsafe { geteuid() } {
                    return Err(io::Error::new(ErrorKind::PermissionDenied, "expected a private host credit file"));
                }
                let path_meta = fs::symlink_metadata(path).map_err(|e| {
                    io::Error::new(e.kind(), format!("host credit ledger path vanished while validating: {e}"))
                })?;
                if !path_meta.file_type().is_file() || path_meta.dev() != meta.dev() || path_meta.ino() != meta.ino() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit ledger path was replaced while validating",
                    ));
                }
                if meta.len() != SIZE as u64 {
                    if meta.len() == 0 {
                        let now = Instant::now();
                        let dl = *legacy_init_deadline.get_or_insert_with(|| now + Duration::from_millis(500));
                        if now < dl {
                            drop(flock_guard);
                            drop(file);
                            std::thread::sleep(dl.saturating_duration_since(now).min(Duration::from_millis(10)));
                            if Instant::now() < dl {
                                continue;
                            }
                        }
                    }
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "existing host credit ledger is truncated or uninitialized; recover via fenced cutover after verifying zero live holders",
                    ));
                }
                let mut hdr = [0u8; 128];
                file.read_exact(&mut hdr)?;
                let magic = u64::from_ne_bytes(hdr[0..8].try_into().unwrap());
                let version = u32::from_ne_bytes(hdr[8..12].try_into().unwrap());
                let initialized = u32::from_ne_bytes(hdr[12..16].try_into().unwrap());
                let mtx_owner = u32::from_ne_bytes(hdr[24..28].try_into().unwrap());
                let existing_floor = u64::from_ne_bytes(hdr[80..88].try_into().unwrap());
                let next_lease_id = u64::from_ne_bytes(hdr[96..104].try_into().unwrap());
                let stored_ns = u64::from_ne_bytes(hdr[104..112].try_into().unwrap());
                if mtx_owner == GLIBC_PTHREAD_MUTEX_NOTRECOVERABLE {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "existing host credit robust mutex is unrecoverable; recover via fenced cutover after verifying zero live holders",
                    ));
                }
                if !validate_initialized_header(magic, version, initialized, existing_floor, next_lease_id, stored_ns, floor)? {
                    let now = Instant::now();
                    let dl = *legacy_init_deadline.get_or_insert_with(|| now + Duration::from_millis(500));
                    if now < dl {
                        drop(flock_guard);
                        drop(file);
                        std::thread::sleep(dl.saturating_duration_since(now).min(Duration::from_millis(10)));
                        if Instant::now() < dl {
                            continue;
                        }
                    }
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "existing host credit ledger is uninitialized; recover via fenced cutover after verifying zero live holders",
                    ));
                }
                return Ok(());
            }
        }

        pub fn ensure_path_live(&self) -> io::Result<()> {
            if self.lost.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit ledger was previously lost or corrupted",
                ));
            }
            let check = (|| -> io::Result<()> {
                let my_uid = unsafe { geteuid() };
                let fd_meta = self.ledger_file.metadata()?;
                if !fd_meta.is_file() || (fd_meta.mode() & 0o7777) != 0o600 || fd_meta.uid() != my_uid {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "host credit ledger permissions or owner changed after open",
                    ));
                }
                if fd_meta.len() != SIZE as u64 {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        format!("host credit ledger descriptor resized after open (len={})", fd_meta.len()),
                    ));
                }
                let pm = fs::symlink_metadata(&self.path).map_err(|e| {
                    io::Error::new(e.kind(), format!("host credit ledger path vanished after open: {e}"))
                })?;
                if !pm.file_type().is_file() || pm.dev() != self.dev || pm.ino() != self.ino {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit ledger path was replaced after open",
                    ));
                }
                if (pm.mode() & 0o7777) != 0o600 || pm.uid() != my_uid {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "host credit ledger path permissions or owner changed after open",
                    ));
                }
                if pm.len() != SIZE as u64 {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        format!("host credit ledger truncated or resized after open (len={})", pm.len()),
                    ));
                }
                let lm = fs::symlink_metadata(&self.lock_path).map_err(|e| {
                    io::Error::new(e.kind(), format!("host credit lifecycle lock vanished after open: {e}"))
                })?;
                if !lm.file_type().is_file() || lm.dev() != self.lock_dev || lm.ino() != self.lock_ino {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit lifecycle lock was replaced after open",
                    ));
                }
                if (lm.mode() & 0o7777) != 0o600 || lm.uid() != my_uid {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "host credit lifecycle lock permissions or owner changed after open",
                    ));
                }
                let min_id = self.min_next_lease_id.load(Ordering::Acquire);
                let mut hdr = [0u8; 128];
                self.ledger_file.read_exact_at(&mut hdr, 0)?;
                let magic = u64::from_ne_bytes(hdr[0..8].try_into().unwrap());
                let version = u32::from_ne_bytes(hdr[8..12].try_into().unwrap());
                let initialized = u32::from_ne_bytes(hdr[12..16].try_into().unwrap());
                let mtx_owner = u32::from_ne_bytes(hdr[24..28].try_into().unwrap());
                let floor_bytes = u64::from_ne_bytes(hdr[80..88].try_into().unwrap());
                let next_lease_id = u64::from_ne_bytes(hdr[96..104].try_into().unwrap());
                let stored_ns = u64::from_ne_bytes(hdr[104..112].try_into().unwrap());
                if mtx_owner == GLIBC_PTHREAD_MUTEX_NOTRECOVERABLE {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit robust mutex is unrecoverable",
                    ));
                }
                if initialized != 1
                    || magic != SHM_MAGIC
                    || version != SHM_VERSION
                    || floor_bytes == 0
                    || floor_bytes != self.floor_bytes
                {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit ledger header erased or corrupted after open",
                    ));
                }
                let exp_ns = self.stored_pid_ns.load(Ordering::Acquire);
                if stored_ns != exp_ns {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit ledger PID namespace changed after open",
                    ));
                }
                if next_lease_id == 0 || next_lease_id < min_id {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit ledger generation regressed after open",
                    ));
                }
                self.min_next_lease_id.fetch_max(next_lease_id, Ordering::Release);
                Ok(())
            })();
            if let Err(ref e) = check {
                if !matches!(
                    e.kind(),
                    ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                ) {
                    self.lost.store(true, Ordering::Release);
                }
            }
            check
        }

        pub fn is_permanently_lost(&self) -> bool {
            if self.lost.load(Ordering::Acquire) {
                return true;
            }
            let _ = self.ensure_path_live();
            self.lost.load(Ordering::Acquire)
        }

        pub fn is_live(&self) -> bool {
            self.ensure_path_live().is_ok()
        }

        unsafe fn attach_initialized(&self, floor: u64) -> io::Result<()> {
            let page = self.page.as_ptr();
            let initialized = AtomicU32::from_ptr(addr_of_mut!((*page).initialized)).load(Ordering::Acquire);
            let mut stored = [0u8; 8];
            std::ptr::copy_nonoverlapping(addr_of!((*page).reserved_hdr).cast::<u8>(), stored.as_mut_ptr(), 8);
            let stored_ns = u64::from_ne_bytes(stored);
            // Validate immutable header publication fields first; mutable `next_lease_id`
            // is validated and captured strictly under the robust SHM mutex in `Ledger::open`.
            if validate_initialized_header(
                (*page).magic,
                (*page).version,
                initialized,
                (*page).floor_bytes,
                1,
                stored_ns,
                floor,
            )? {
                self.stored_pid_ns.store(stored_ns, Ordering::Release);
                return Ok(());
            }
            Err(io::Error::new(
                ErrorKind::InvalidData,
                "refusing to initialize pre-existing uninitialized host credit inode; recover via fenced cutover after verifying zero live holders",
            ))
        }

        pub fn open(path: &Path, expected_floor: Option<u64>) -> io::Result<Self> {
            let floor = match expected_floor {
                Some(f) => f,
                None => default_shm_floor_bytes()?,
            };
            if floor == 0 {
                return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
            }
            let election_deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let (lifecycle_lock, lock_path, lock_dev, lock_ino, has_exclusive) =
                    open_lifecycle_lock(path, true, true)?
                        .expect("create=true always returns a lifecycle lock file");
                let lifecycle_guard = FlockGuard::new(&lifecycle_lock)?;

                let mut published_fresh = false;
                let mut retry_election = false;
                for _ in 0..2 {
                    match OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
                        .open(path)
                    {
                        Ok(file) => {
                            let _flock_guard = acquire_init_flock(&file)?;
                            let meta = file.metadata()?;
                            if !meta.is_file() || (meta.mode() & 0o7777) != 0o600 || meta.uid() != unsafe { geteuid() } {
                                return Err(io::Error::new(ErrorKind::PermissionDenied, "expected a private host credit file"));
                            }
                            let pm = fs::symlink_metadata(path).map_err(|e| {
                                io::Error::new(e.kind(), format!("host credit ledger path vanished while opening: {e}"))
                            })?;
                            if !pm.file_type().is_file() || pm.dev() != meta.dev() || pm.ino() != meta.ino() {
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger path was replaced while opening",
                                ));
                            }
                            if meta.len() != SIZE as u64 {
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "existing host credit ledger is truncated or uninitialized; recover via fenced cutover after verifying zero live holders",
                                ));
                            }
                            let addr = unsafe {
                                mmap(
                                    std::ptr::null_mut(),
                                    SIZE,
                                    PROT_READ | PROT_WRITE,
                                    MAP_SHARED,
                                    file.as_raw_fd(),
                                    0,
                                )
                            };
                            if addr == MAP_FAILED {
                                return Err(io::Error::last_os_error());
                            }
                            lifecycle_guard.disarm();
                            let ledger = Self {
                                page: NonNull::new(addr.cast()).expect("non-null mmap"),
                                ledger_file: file,
                                floor_bytes: floor,
                                stored_pid_ns: AtomicU64::new(0),
                                min_next_lease_id: AtomicU64::new(1),
                                lost: AtomicBool::new(false),
                                path: path.to_path_buf(),
                                dev: meta.dev(),
                                ino: meta.ino(),
                                lock_path,
                                lock_dev,
                                lock_ino,
                                lifecycle_lock,
                            };
                            unsafe { ledger.attach_initialized(floor)?; }
                            if has_exclusive {
                                let sh_guard = acquire_flock_mode(
                                    &ledger.lifecycle_lock,
                                    LOCK_SH,
                                    "timed out downgrading host credit lifecycle lock",
                                )?;
                                sh_guard.disarm();
                            }
                            let next_id = ledger.locked(|shm| shm.next_lease_id)?;
                            if next_id == 0 {
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger has invalid next_lease_id=0",
                                ));
                            }
                            ledger.min_next_lease_id.fetch_max(next_id, Ordering::Release);
                            ledger.ensure_path_live()?;
                            return Ok(ledger);
                        }
                        Err(e) if e.kind() == ErrorKind::NotFound => {
                            if published_fresh {
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger vanished immediately after publication",
                                ));
                            }
                            if !has_exclusive {
                                if Instant::now() < election_deadline {
                                    retry_election = true;
                                    break;
                                }
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger is absent while existing mappings hold the lifecycle lock",
                                ));
                            }
                            published_fresh = create_and_publish_fresh_ledger(path, floor)?;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if retry_election {
                    drop(lifecycle_guard);
                    drop(lifecycle_lock);
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit ledger raced repeatedly during creation",
                ));
            }
        }

        pub fn sweep(slots: &mut [LeaseSlot], now: u64) {
            for s in slots {
                if s.state == SLOT_FREE {
                    continue;
                }
                let dead_or_exited = s.pid <= 0
                    || ((unsafe { kill(s.pid, 0) }) == -1
                        && io::Error::last_os_error().raw_os_error() == Some(ESRCH))
                    || match process_identity(s.pid) {
                        ProcStatus::ConfirmedDead => true,
                        ProcStatus::Alive(ticks) => s.pid_start_ticks == 0 || ticks != s.pid_start_ticks,
                        ProcStatus::Indeterminate => false,
                    };
                let idle_expired = s.state == SLOT_IDLE_RESERVE
                    && now >= s.created_mono_ns
                    && (now - s.created_mono_ns) >= 60_000_000_000;
                if dead_or_exited || idle_expired {
                    *s = LeaseSlot::default();
                }
            }
        }

        pub fn locked<T>(&self, f: impl FnOnce(&mut HostCreditShm) -> T) -> io::Result<T> {
            self.locked_with_timeout(DEFAULT_LOCK_TIMEOUT_MS, f)
        }

        pub fn locked_with_timeout<T>(
            &self,
            timeout_ms: u64,
            f: impl FnOnce(&mut HostCreditShm) -> T,
        ) -> io::Result<T> {
            self.ensure_path_live()?;
            unsafe {
                let p = self.page.as_ptr();
                let mu: *mut PthreadMutex = addr_of_mut!((*p).mutex_storage).cast();
                let mut rc = pthread_mutex_trylock(mu);
                if rc == EBUSY {
                    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
                    let mut sleep_us: u64 = 250;
                    loop {
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(io::Error::new(
                                ErrorKind::TimedOut,
                                "host credit mutex lock timed out",
                            ));
                        }
                        let wait = Duration::from_micros(sleep_us).min(deadline.saturating_duration_since(now));
                        sleep_us = (sleep_us * 2).min(2_000);
                        std::thread::sleep(wait);
                        self.ensure_path_live()?;
                        if Instant::now() >= deadline {
                            return Err(io::Error::new(
                                ErrorKind::TimedOut,
                                "host credit mutex lock timed out",
                            ));
                        }
                        rc = pthread_mutex_trylock(mu);
                        if rc != EBUSY {
                            break;
                        }
                    }
                }
                if rc == ENOTRECOVERABLE {
                    self.lost.store(true, Ordering::Release);
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "host credit robust mutex is unrecoverable",
                    ));
                }
                if rc != EOWNERDEAD {
                    checked(rc)?;
                }
                struct Unlock<'a>(&'a Ledger, *mut PthreadMutex);
                impl Drop for Unlock<'_> {
                    fn drop(&mut self) {
                        if self.0.ledger_file.metadata().map(|m| m.len() == SIZE as u64).unwrap_or(false) {
                            unsafe {
                                pthread_mutex_unlock(self.1);
                            }
                        } else {
                            self.0.lost.store(true, Ordering::Release);
                        }
                    }
                }
                let _unlock = Unlock(self, mu);
                if let Err(e) = self.ensure_path_live() {
                    return Err(e);
                }
                Self::sweep(&mut (*p).slots, now_ns());
                if rc == EOWNERDEAD {
                    let c_rc = pthread_mutex_consistent(mu);
                    if c_rc != 0 {
                        self.lost.store(true, Ordering::Release);
                        checked(c_rc)?;
                    }
                }
                Ok(f(&mut *p))
            }
        }

        pub fn raw_page(&self) -> *mut HostCreditShm {
            self.page.as_ptr()
        }
    }

    pub(super) fn explicit_floor_override() -> io::Result<Option<u64>> {
        resolve_floor_override_from_values(
            std::env::var_os("DS41_HOST_CREDIT_FLOOR_MIB").as_deref(),
            std::env::var_os("DSGB10_HOST_CREDIT_FLOOR_MIB").as_deref(),
        )
    }

    pub(super) fn default_shm_floor_bytes() -> io::Result<u64> {
        Ok(explicit_floor_override()?.unwrap_or(SHM_DEFAULT_FLOOR_BYTES))
    }

    #[derive(Debug, Default)]
    struct AggregateState {
        slot_id: u64,
        committed: u64,
        materialized: u64,
        dirty: bool,
    }

    /// Fixed long-lived aggregate `kRoleHttpBody (103)` lease controller.
    /// Maintains invariant `0 <= materialized <= committed` under `state` -> SHM mutex order.
    pub struct HttpBodyLedger {
        ledger: Arc<Ledger>,
        state: Mutex<AggregateState>,
        avail_fn: fn() -> u64,
        sync_active: AtomicBool,
    }

    impl HttpBodyLedger {
        pub fn attach(path: &Path, expected_floor: Option<u64>, avail_fn: fn() -> u64) -> io::Result<Arc<Self>> {
            let ledger = Arc::new(Ledger::open(path, expected_floor)?);
            let pid = std::process::id() as i32;
            let ticks = match process_identity(pid) {
                ProcStatus::Alive(t) => t,
                _ => return Err(io::Error::other("missing /proc/self/stat start time")),
            };
            let slot_id = ledger.locked(|shm| -> io::Result<u64> {
                if shm.next_lease_id == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "host credit ledger has invalid next_lease_id=0",
                    ));
                }
                let slot = shm
                    .slots
                    .iter_mut()
                    .find(|s| s.state == SLOT_FREE)
                    .ok_or_else(|| io::Error::other("host credit 64-slot table full"))?;
                let id = shm.next_lease_id;
                let next_id = id.checked_add(1).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "host credit lease IDs exhausted")
                })?;
                shm.next_lease_id = next_id;
                ledger.min_next_lease_id.fetch_max(next_id, Ordering::Release);
                *slot = LeaseSlot {
                    lease_id: id,
                    pid,
                    state: SLOT_FREE,
                    pid_start_ticks: ticks,
                    reserved_bytes: 0,
                    materialized_bytes: 0,
                    created_mono_ns: now_ns(),
                    role: ROLE_HTTP_BODY,
                    pad: 0,
                };
                unsafe {
                    AtomicU32::from_ptr(&raw mut slot.state).store(SLOT_ALLOCATING, Ordering::Release);
                }
                Ok(id)
            })??;
            Ok(Arc::new(Self {
                ledger,
                state: Mutex::new(AggregateState {
                    slot_id,
                    committed: 0,
                    materialized: 0,
                    dirty: false,
                }),
                avail_fn,
                sync_active: AtomicBool::new(false),
            }))
        }

        fn find_or_reinsert_slot(
            ledger: &Ledger,
            shm: &mut HostCreditShm,
            pid: i32,
            st: &mut AggregateState,
        ) -> io::Result<usize> {
            let ticks = match process_identity(pid) {
                ProcStatus::Alive(t) => t,
                _ => return Err(io::Error::other("missing process start time")),
            };
            if let Some(idx) = shm.slots.iter().position(|s| {
                s.state == SLOT_ALLOCATING
                    && s.pid == pid
                    && s.lease_id == st.slot_id
                    && s.role == ROLE_HTTP_BODY
                    && s.pid_start_ticks == ticks
            }) {
                return Ok(idx);
            }
            if st.committed > 0 || st.materialized > 0 {
                ledger.lost.store(true, Ordering::Release);
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit HTTP body slot disappeared while holding committed bytes",
                ));
            }
            if shm.next_lease_id == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "host credit ledger has invalid next_lease_id=0",
                ));
            }
            let idx = shm
                .slots
                .iter()
                .position(|s| s.state == SLOT_FREE)
                .ok_or_else(|| io::Error::other("host credit 64-slot table full"))?;
            let id = shm.next_lease_id;
            let next_id = id.checked_add(1).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "host credit lease IDs exhausted")
            })?;
            shm.next_lease_id = next_id;
            ledger.min_next_lease_id.fetch_max(next_id, Ordering::Release);
            shm.slots[idx] = LeaseSlot {
                lease_id: id,
                pid,
                state: SLOT_FREE,
                pid_start_ticks: ticks,
                reserved_bytes: st.committed,
                materialized_bytes: st.materialized.min(st.committed),
                created_mono_ns: now_ns(),
                role: ROLE_HTTP_BODY,
                pad: 0,
            };
            unsafe {
                AtomicU32::from_ptr(&raw mut shm.slots[idx].state).store(SLOT_ALLOCATING, Ordering::Release);
            }
            st.slot_id = id;
            Ok(idx)
        }

        /// Atomically checks `shm_remaining >= delta` under the SHM robust mutex and adds `delta`
        /// to `kRoleHttpBody.reserved_bytes` (`committed`).
        pub fn try_reserve_committed(&self, delta: u64) -> io::Result<()> {
            if delta == 0 {
                return Ok(());
            }
            let pid = std::process::id() as i32;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_committed = st
                .committed
                .checked_add(delta)
                .ok_or_else(|| io::Error::other("http body committed overflow"))?;
            let mat = st.materialized.min(st.committed);
            let avail_fn = self.avail_fn;
            self.ledger.locked(|shm| -> io::Result<()> {
                let idx = Self::find_or_reinsert_slot(&self.ledger, shm, pid, &mut st)?;
                // Sync any deferred shrink before checking remaining credit.
                shm.slots[idx].reserved_bytes = st.committed;
                shm.slots[idx].materialized_bytes = mat;
                let rem = shm_remaining(shm, avail_fn());
                if rem < 0 || delta > rem as u64 {
                    return Err(io::Error::other("insufficient SHM host credit"));
                }
                shm.slots[idx].reserved_bytes = next_committed;
                shm.slots[idx].materialized_bytes = mat;
                st.committed = next_committed;
                st.dirty = false;
                Ok(())
            })?
        }

        /// Records `delta` newly materialized bytes (`0 <= materialized <= committed`).
        pub fn add_materialized(self: &Arc<Self>, delta: u64) -> io::Result<()> {
            if delta == 0 {
                return Ok(());
            }
            let pid = std::process::id() as i32;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.materialized = st.materialized.saturating_add(delta).min(st.committed);
            let committed = st.committed;
            let materialized = st.materialized;
            match self.ledger.locked(|shm| -> io::Result<()> {
                let idx = Self::find_or_reinsert_slot(&self.ledger, shm, pid, &mut st)?;
                shm.slots[idx].reserved_bytes = committed;
                shm.slots[idx].materialized_bytes = materialized;
                st.dirty = false;
                Ok(())
            }) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) | Err(e) => {
                    st.dirty = true;
                    self.spawn_syncer();
                    Err(e)
                }
            }
        }

        /// Shrinks / releases committed and materialized bytes while preserving `0 <= materialized <= committed`.
        pub fn release_bytes(self: &Arc<Self>, dec_committed: u64, dec_materialized: u64) -> io::Result<()> {
            if dec_committed == 0 && dec_materialized == 0 {
                return Ok(());
            }
            let pid = std::process::id() as i32;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.committed = st.committed.saturating_sub(dec_committed);
            st.materialized = st
                .materialized
                .saturating_sub(dec_materialized)
                .min(st.committed);
            let committed = st.committed;
            let materialized = st.materialized;
            match self.ledger.locked(|shm| -> io::Result<()> {
                let idx = Self::find_or_reinsert_slot(&self.ledger, shm, pid, &mut st)?;
                shm.slots[idx].reserved_bytes = committed;
                shm.slots[idx].materialized_bytes = materialized;
                st.dirty = false;
                Ok(())
            }) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) | Err(e) => {
                    st.dirty = true;
                    self.spawn_syncer();
                    Err(e)
                }
            }
        }

        pub fn snapshot_totals(&self) -> (u64, u64) {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.committed, st.materialized)
        }

        pub fn remaining_credit(&self) -> io::Result<i64> {
            let avail_fn = self.avail_fn;
            self.ledger.locked(|shm| shm_remaining(shm, avail_fn()))
        }

        pub fn shm_floor_bytes(&self) -> io::Result<u64> {
            self.ledger.ensure_path_live()?;
            Ok(self.ledger.floor_bytes)
        }

        pub fn ledger(&self) -> &Arc<Ledger> {
            &self.ledger
        }

        pub fn is_live(&self) -> bool {
            self.ledger.is_live()
        }

        fn spawn_syncer(self: &Arc<Self>) {
            if self
                .sync_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            let me = Arc::clone(self);
            if std::thread::Builder::new()
                .name("host-credit-sync".into())
                .spawn(move || {
                    let mut backoff_ms = 25u64;
                    loop {
                        if me.ledger.is_permanently_lost() {
                            me.sync_active.store(false, Ordering::Release);
                            break;
                        }
                        let need_sync = me.state.lock().unwrap_or_else(|e| e.into_inner()).dirty;
                        if !need_sync {
                            me.sync_active.store(false, Ordering::Release);
                            let recheck = me.state.lock().unwrap_or_else(|e| e.into_inner()).dirty;
                            if !recheck
                                || me
                                    .sync_active
                                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                                    .is_err()
                            {
                                break;
                            }
                        }
                        let pid = std::process::id() as i32;
                        let synced = {
                            let mut st = me.state.lock().unwrap_or_else(|e| e.into_inner());
                            let c = st.committed;
                            let m = st.materialized.min(c);
                            matches!(
                                me.ledger.locked(|shm| -> io::Result<()> {
                                    let idx = Self::find_or_reinsert_slot(&me.ledger, shm, pid, &mut st)?;
                                    shm.slots[idx].reserved_bytes = c;
                                    shm.slots[idx].materialized_bytes = m;
                                    st.dirty = false;
                                    Ok(())
                                }),
                                Ok(Ok(()))
                            )
                        };
                        if synced {
                            backoff_ms = 25;
                        } else if me.ledger.is_permanently_lost() {
                            me.sync_active.store(false, Ordering::Release);
                            break;
                        } else {
                            std::thread::sleep(Duration::from_millis(backoff_ms));
                            backoff_ms = (backoff_ms * 2).min(500);
                        }
                    }
                })
                .is_err()
            {
                self.sync_active.store(false, Ordering::Release);
            }
        }
    }

    impl Drop for HttpBodyLedger {
        fn drop(&mut self) {
            let pid = std::process::id() as i32;
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.slot_id != 0 {
                let id = st.slot_id;
                let _ = self.ledger.locked_with_timeout(200, |shm| {
                    for s in &mut shm.slots {
                        if s.state != SLOT_FREE && s.pid == pid && s.lease_id == id {
                            *s = LeaseSlot::default();
                        }
                    }
                });
            }
        }
    }

    static GLOBAL_BODY_LEDGER: OnceLock<Arc<HttpBodyLedger>> = OnceLock::new();
    static GLOBAL_INIT_LOCK: Mutex<()> = Mutex::new(());

    /// Eagerly maps `/dev/shm/dsgb10-mem-credit.shm` (or `DS41_HOST_CREDIT_SHM` / fallback `DSGB10_HOST_CREDIT_SHM`)
    /// at startup and acquires the fixed `kRoleHttpBody (103)` aggregate lease slot.
    pub fn eager_init() -> io::Result<Arc<HttpBodyLedger>> {
        if let Some(l) = GLOBAL_BODY_LEDGER.get() {
            return Ok(Arc::clone(l));
        }
        let _g = GLOBAL_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = GLOBAL_BODY_LEDGER.get() {
            return Ok(Arc::clone(l));
        }
        let Some(path) = resolve_shm_path_from_env() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "DS41_HOST_CREDIT_SHM explicitly disabled",
            ));
        };
        let floor_bytes = default_shm_floor_bytes()?;
        let attached = HttpBodyLedger::attach(Path::new(&path), Some(floor_bytes), mem_available)?;
        Ok(Arc::clone(GLOBAL_BODY_LEDGER.get_or_init(|| attached)))
    }

    pub fn global() -> Option<&'static Arc<HttpBodyLedger>> {
        GLOBAL_BODY_LEDGER.get()
    }

    pub fn is_mapped() -> bool {
        GLOBAL_BODY_LEDGER.get().is_some()
    }

    pub fn is_live() -> bool {
        GLOBAL_BODY_LEDGER.get().map_or(true, |l| l.is_live())
    }
}

#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub use linux::{eager_init, global, is_live, is_mapped, mem_available, HttpBodyLedger, Ledger};

#[cfg(not(target_os = "linux"))]
mod fallback {
    use super::*;
    pub struct HttpBodyLedger {
        state: Mutex<(u64, u64)>,
    }
    impl HttpBodyLedger {
        pub fn try_reserve_committed(&self, delta: u64) -> io::Result<()> {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.0 = g.0.checked_add(delta).ok_or_else(|| io::Error::other("overflow"))?;
            Ok(())
        }
        pub fn add_materialized(&self, delta: u64) -> io::Result<()> {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.1 = g.1.saturating_add(delta).min(g.0);
            Ok(())
        }
        pub fn release_bytes(self: &Arc<Self>, dec_committed: u64, dec_materialized: u64) -> io::Result<()> {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.0 = g.0.saturating_sub(dec_committed);
            g.1 = g.1.saturating_sub(dec_materialized).min(g.0);
            Ok(())
        }
        pub fn snapshot_totals(&self) -> (u64, u64) {
            *self.state.lock().unwrap_or_else(|e| e.into_inner())
        }
        pub fn is_live(&self) -> bool {
            true
        }
    }
    static GLOBAL: OnceLock<Arc<HttpBodyLedger>> = OnceLock::new();
    pub fn eager_init() -> io::Result<Arc<HttpBodyLedger>> {
        Ok(Arc::clone(GLOBAL.get_or_init(|| Arc::new(HttpBodyLedger { state: Mutex::new((0, 0)) }))))
    }
    pub fn global() -> Option<&'static Arc<HttpBodyLedger>> {
        GLOBAL.get()
    }
    pub fn is_mapped() -> bool {
        GLOBAL.get().is_some()
    }
    pub fn is_live() -> bool {
        true
    }
}

#[cfg(not(target_os = "linux"))]
pub use fallback::{eager_init, global, is_live, is_mapped, HttpBodyLedger};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_remaining_partial_materialization_interleaving() {
        // C05 / H03 invariant:
        // Total MemAvailable = 1024 MiB (after kernel pages already lost to materialized RAM),
        // SHM floor = 4096 MiB? Use realistic host scale: 16 GiB initial MemAvailable, 4096 MiB SHM floor,
        // 1024 MiB kRoleFloorDelta (engine 5120 - shm 4096 = 1024).
        const MIB: u64 = 1 << 20;
        let mut shm = HostCreditShm {
            magic: SHM_MAGIC,
            version: SHM_VERSION,
            initialized: 1,
            mutex_storage: [0; 64],
            floor_bytes: SHM_DEFAULT_FLOOR_BYTES, // 4096 MiB
            engram_unfilled_bytes: 0,
            next_lease_id: 4,
            reserved_hdr: [0; 24],
            slots: [LeaseSlot::default(); 64],
            tail_pad: [0; 384],
        };
        shm.slots[0] = LeaseSlot {
            lease_id: 1,
            pid: 100,
            state: SLOT_ALLOCATING,
            pid_start_ticks: 1,
            reserved_bytes: 1024 * MIB,
            materialized_bytes: 0,
            created_mono_ns: 1,
            role: ROLE_FLOOR_DELTA,
            pad: 0,
        };
        // Case A: 384 MiB committed / 128 MiB materialized -> MemAvailable dropped by 128 MiB,
        // SHM slot deducts (384 - 128) = 256 MiB -> total deducted across MemAvailable + SHM = 384 MiB!
        let base_avail = 16 * 1024 * MIB;
        shm.slots[1] = LeaseSlot {
            lease_id: 2,
            pid: 101,
            state: SLOT_ALLOCATING,
            pid_start_ticks: 1,
            reserved_bytes: 384 * MIB,
            materialized_bytes: 128 * MIB,
            created_mono_ns: 1,
            role: ROLE_HTTP_BODY,
            pad: 0,
        };
        let avail_after_128 = base_avail - 128 * MIB;
        let rem_a = shm_remaining(&shm, avail_after_128);
        assert_eq!(rem_a, (base_avail - 5120 * MIB - 384 * MIB) as i64);

        // Case B: 384 MiB committed / 192 MiB materialized -> MemAvailable dropped by 192 MiB,
        // SHM slot deducts (384 - 192) = 192 MiB -> total deducted still == 384 MiB (zero double-counting!).
        shm.slots[1].materialized_bytes = 192 * MIB;
        let avail_after_192 = base_avail - 192 * MIB;
        let rem_b = shm_remaining(&shm, avail_after_192);
        assert_eq!(rem_b, (base_avail - 5120 * MIB - 384 * MIB) as i64);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_http_body_ledger_partial_materialization_and_64_slot_fail_closed() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static AVAIL: AtomicU64 = AtomicU64::new(0);
        fn sample() -> u64 {
            AVAIL.load(Ordering::Acquire)
        }
        const MIB: u64 = 1 << 20;
        let base_avail = 8192 * MIB;
        AVAIL.store(base_avail, Ordering::Release);

        let path = std::env::temp_dir().join(format!("ds41-hc-rust-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let body_ledger = HttpBodyLedger::attach(&path, Some(SHM_DEFAULT_FLOOR_BYTES), sample).unwrap();
        assert_eq!(body_ledger.shm_floor_bytes().unwrap(), SHM_DEFAULT_FLOOR_BYTES);
        // Remaining = 8192 - 4096 = 4096 MiB
        assert_eq!(body_ledger.remaining_credit().unwrap(), (4096 * MIB) as i64);

        // Commit 384 MiB -> remaining = 4096 - 384 = 3712 MiB
        body_ledger.try_reserve_committed(384 * MIB).unwrap();
        assert_eq!(body_ledger.snapshot_totals(), (384 * MIB, 0));
        assert_eq!(body_ledger.remaining_credit().unwrap(), (3712 * MIB) as i64);

        // Materialize 128 MiB (kernel MemAvailable drops 128 MiB) -> SHM slot deducts 256 MiB -> remaining stays 3712 MiB!
        AVAIL.store(base_avail - 128 * MIB, Ordering::Release);
        body_ledger.add_materialized(128 * MIB).unwrap();
        assert_eq!(body_ledger.snapshot_totals(), (384 * MIB, 128 * MIB));
        assert_eq!(body_ledger.remaining_credit().unwrap(), (3712 * MIB) as i64);

        // Materialize another 64 MiB (192 MiB total) -> SHM slot deducts 192 MiB -> remaining STILL 3712 MiB!
        AVAIL.store(base_avail - 192 * MIB, Ordering::Release);
        body_ledger.add_materialized(64 * MIB).unwrap();
        assert_eq!(body_ledger.snapshot_totals(), (384 * MIB, 192 * MIB));
        assert_eq!(body_ledger.remaining_credit().unwrap(), (3712 * MIB) as i64);

        // Trying to reserve 3713 MiB must fail closed and preserve 384 / 192!
        assert!(body_ledger.try_reserve_committed(3713 * MIB).is_err());
        assert_eq!(body_ledger.snapshot_totals(), (384 * MIB, 192 * MIB));

        // Release -> back to (0, 0)
        AVAIL.store(base_avail, Ordering::Release);
        body_ledger.release_bytes(384 * MIB, 192 * MIB).unwrap();
        assert_eq!(body_ledger.snapshot_totals(), (0, 0));
        assert_eq!(body_ledger.remaining_credit().unwrap(), (4096 * MIB) as i64);

        // 64-slot full fail-closed check
        let pid = std::process::id() as i32;
        let linux::ProcStatus::Alive(ticks) = linux::process_identity(pid) else {
            panic!("expected alive self /proc/self/stat");
        };
        body_ledger
            .ledger()
            .locked(|shm| {
                for s in &mut shm.slots {
                    if s.state == SLOT_FREE {
                        *s = LeaseSlot {
                            lease_id: 9999,
                            pid,
                            state: SLOT_ALLOCATING,
                            pid_start_ticks: ticks,
                            reserved_bytes: 0,
                            materialized_bytes: 0,
                            created_mono_ns: linux::now_ns(),
                            role: 99,
                            pad: 0,
                        };
                    }
                }
            })
            .unwrap();
        assert!(HttpBodyLedger::attach(&path, Some(SHM_DEFAULT_FLOOR_BYTES), sample).is_err());

        drop(body_ledger);
        let _ = std::fs::remove_file(&path);
        let mut lock_path = path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let _ = std::fs::remove_file(lock_path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_host_credit_v2_header_validation_lock_liveness_and_no_resize() {
        use std::os::unix::fs::OpenOptionsExt as _;
        let floor = SHM_DEFAULT_FLOOR_BYTES;
        let ns = linux::pid_ns_ino();
        assert!(ns != 0, "expected readable /proc/self/ns/pid");

        // 1. Header validation: initialized v1 rejects zero floor, mismatched floor, mismatched ns, and next_lease_id == 0;
        // stored_ns == 0 remains permitted for legacy compatibility.
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, floor, 1, ns, floor).unwrap());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, floor, 1, 0, floor).unwrap());
        assert!(!linux::validate_initialized_header(0, 0, 0, 0, 0, 0, floor).unwrap());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, floor, 1, ns.wrapping_add(1), floor).is_err());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, 0, 1, ns, floor).is_err());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, floor + (1 << 20), 1, ns, floor).is_err());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION, 1, floor, 0, ns, floor).is_err());
        assert!(linux::validate_initialized_header(SHM_MAGIC, SHM_VERSION + 1, 1, floor, 1, ns, floor).is_err());

        let base = std::env::temp_dir().join(format!("ds41-hc-v2-{}", std::process::id()));
        let mut base_lock = base.as_os_str().to_os_string();
        base_lock.push(".lock");
        let _ = std::fs::remove_file(&base);
        let _ = std::fs::remove_file(&base_lock);

        // 2. Creator election creates valid initialized ledger + permanent .lock sidecar.
        let ledger = Ledger::open(&base, Some(floor)).unwrap();
        assert!(std::path::Path::new(&base_lock).exists());
        assert!(ledger.ensure_path_live().is_ok());
        unsafe {
            assert_eq!((*ledger.raw_page()).magic, SHM_MAGIC);
            assert_eq!((*ledger.raw_page()).version, SHM_VERSION);
            assert_eq!((*ledger.raw_page()).initialized, 1);
            assert_eq!((*ledger.raw_page()).floor_bytes, floor);
            assert!((*ledger.raw_page()).next_lease_id >= 1);
        }

        // 3. Replacing .lock breaks ensure_path_live() immediately.
        let _ = std::fs::remove_file(&base_lock);
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&base_lock)
            .unwrap();
        assert!(ledger.ensure_path_live().is_err());

        drop(ledger);
        let _ = std::fs::remove_file(&base);
        let _ = std::fs::remove_file(&base_lock);

        // 4. Pre-existing 0600 zero-byte file is NEVER truncated/resized/initialized by non-creator opener.
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&base)
            .unwrap();
        let err = match Ledger::open(&base, Some(floor)) {
            Ok(_) => panic!("empty pre-existing SHM path must fail closed"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "expected InvalidData, got {err:?}");
        assert_eq!(std::fs::metadata(&base).unwrap().len(), 0);
        let _ = std::fs::remove_file(&base);
        let _ = std::fs::remove_file(&base_lock);
    }

    #[test]
    fn resolve_shm_path_prefers_ds41_over_legacy_and_honors_disable() {
        let prev_new = std::env::var_os("DS41_HOST_CREDIT_SHM");
        let prev_old = std::env::var_os("DSGB10_HOST_CREDIT_SHM");
        std::env::remove_var("DS41_HOST_CREDIT_SHM");
        std::env::remove_var("DSGB10_HOST_CREDIT_SHM");
        assert_eq!(
            resolve_shm_path_from_env().as_deref(),
            Some(std::ffi::OsStr::new("/dev/shm/dsgb10-mem-credit.shm"))
        );
        std::env::set_var("DSGB10_HOST_CREDIT_SHM", "/dev/shm/legacy.shm");
        assert_eq!(
            resolve_shm_path_from_env().as_deref(),
            Some(std::ffi::OsStr::new("/dev/shm/legacy.shm"))
        );
        std::env::set_var("DS41_HOST_CREDIT_SHM", "/dev/shm/primary.shm");
        assert_eq!(
            resolve_shm_path_from_env().as_deref(),
            Some(std::ffi::OsStr::new("/dev/shm/primary.shm"))
        );
        std::env::set_var("DS41_HOST_CREDIT_SHM", "0");
        assert!(resolve_shm_path_from_env().is_none());
        match prev_new {
            Some(v) => std::env::set_var("DS41_HOST_CREDIT_SHM", v),
            None => std::env::remove_var("DS41_HOST_CREDIT_SHM"),
        }
        match prev_old {
            Some(v) => std::env::set_var("DSGB10_HOST_CREDIT_SHM", v),
            None => std::env::remove_var("DSGB10_HOST_CREDIT_SHM"),
        }
    }

    #[test]
    fn resolve_floor_override_precedence_and_validation() {
        use std::ffi::OsStr;

        // Unset / empty -> Ok(None)
        assert_eq!(resolve_floor_override_from_values(None, None).unwrap(), None);
        assert_eq!(
            resolve_floor_override_from_values(Some(OsStr::new("")), None).unwrap(),
            None
        );
        assert_eq!(
            resolve_floor_override_from_values(None, Some(OsStr::new(""))).unwrap(),
            None
        );
        assert_eq!(
            resolve_floor_override_from_values(Some(OsStr::new("")), Some(OsStr::new(""))).unwrap(),
            None
        );

        // DS41_HOST_CREDIT_FLOOR_MIB=5120 alone -> Some(5120 << 20)
        assert_eq!(
            resolve_floor_override_from_values(Some(OsStr::new("5120")), None).unwrap(),
            Some(5120u64 << 20)
        );
        // Leading/trailing whitespace is trimmed identically to router
        assert_eq!(
            resolve_floor_override_from_values(Some(OsStr::new(" 5120 ")), None).unwrap(),
            Some(5120u64 << 20)
        );

        // DS41_HOST_CREDIT_FLOOR_MIB=5120 + DSGB10_HOST_CREDIT_FLOOR_MIB=6144 -> DS41 wins
        assert_eq!(
            resolve_floor_override_from_values(
                Some(OsStr::new("5120")),
                Some(OsStr::new("6144")),
            )
            .unwrap(),
            Some(5120u64 << 20)
        );

        // DS41_HOST_CREDIT_FLOOR_MIB="" + DSGB10_HOST_CREDIT_FLOOR_MIB=6144 -> fallback
        assert_eq!(
            resolve_floor_override_from_values(
                Some(OsStr::new("")),
                Some(OsStr::new("6144")),
            )
            .unwrap(),
            Some(6144u64 << 20)
        );
        assert_eq!(
            resolve_floor_override_from_values(None, Some(OsStr::new("6144"))).unwrap(),
            Some(6144u64 << 20)
        );

        // Zero, whitespace-only, non-digit, signed, and overflowing values fail closed
        // and MUST NOT silently fall back to DSGB10_HOST_CREDIT_FLOOR_MIB.
        for bad in [
            "0",
            " 0 ",
            "   ",
            "bad",
            "-1",
            "+5120",
            "5120MiB",
            "17592186044416",       // 1u64 << 44 -> overflows checked_mul(1 << 20)
            "18446744073709551616", // u64::MAX + 1 -> parse overflow
        ] {
            let err = resolve_floor_override_from_values(
                Some(OsStr::new(bad)),
                Some(OsStr::new("6144")),
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "DS41={bad:?}");

            let err_legacy = resolve_floor_override_from_values(
                Some(OsStr::new("")),
                Some(OsStr::new(bad)),
            )
            .unwrap_err();
            assert_eq!(err_legacy.kind(), io::ErrorKind::InvalidInput, "DSGB10={bad:?}");
        }

        // Non-UTF-8 rejection (must not silently fall back to legacy).
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let non_utf8 = OsStr::from_bytes(&[0xff, 0xfe]);
            let err = resolve_floor_override_from_values(
                Some(non_utf8),
                Some(OsStr::new("6144")),
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

            let err_legacy = resolve_floor_override_from_values(
                Some(OsStr::new("")),
                Some(non_utf8),
            )
            .unwrap_err();
            assert_eq!(err_legacy.kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_http_body_ledger_ds41_floor_override_both_init_orders() {
        const CHILD_ENV: &str = "HOST_CREDIT_TEST_FLOOR_OVERRIDE_MODE";
        const TEST_NAME: &str =
            "host_credit::tests::linux_http_body_ledger_ds41_floor_override_both_init_orders";
        const FLOOR_5120_BYTES: u64 = 5120u64 << 20;
        const MIB: u64 = 1 << 20;

        fn remove_ledger_and_lock(path: &Path) {
            let _ = std::fs::remove_file(path);
            let mut lock_path = path.as_os_str().to_os_string();
            lock_path.push(".lock");
            let _ = std::fs::remove_file(lock_path);
        }

        fn sample_8192_mib() -> u64 {
            8192u64 << 20
        }

        let Some(mode) = std::env::var_os(CHILD_ENV) else {
            let pid = std::process::id();
            let existing_shm =
                std::env::temp_dir().join(format!("ds41-hc-ds41floor-existing-{pid}"));
            let out_5120 = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST_NAME])
                .env(CHILD_ENV, "5120")
                .env("DS41_HOST_CREDIT_FLOOR_MIB", "5120")
                .env_remove("DSGB10_HOST_CREDIT_FLOOR_MIB")
                .env("DS41_HOST_CREDIT_SHM", &existing_shm)
                .env_remove("DSGB10_HOST_CREDIT_SHM")
                .output()
                .unwrap();
            remove_ledger_and_lock(&existing_shm);
            let stdout_5120 = String::from_utf8_lossy(&out_5120.stdout);
            let stderr_5120 = String::from_utf8_lossy(&out_5120.stderr);
            assert!(
                out_5120.status.success() && stdout_5120.contains("running 1 test"),
                "child mode=5120 failed:\nstdout:\n{stdout_5120}\nstderr:\n{stderr_5120}"
            );

            let out_invalid = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST_NAME])
                .env(CHILD_ENV, "invalid")
                .env("DS41_HOST_CREDIT_FLOOR_MIB", "bad")
                .env("DSGB10_HOST_CREDIT_FLOOR_MIB", "6144")
                .output()
                .unwrap();
            let stdout_invalid = String::from_utf8_lossy(&out_invalid.stdout);
            let stderr_invalid = String::from_utf8_lossy(&out_invalid.stderr);
            assert!(
                out_invalid.status.success() && stdout_invalid.contains("running 1 test"),
                "child mode=invalid failed:\nstdout:\n{stdout_invalid}\nstderr:\n{stderr_invalid}"
            );
            return;
        };

        match mode.to_str() {
            Some("invalid") => {
                assert_eq!(
                    linux::explicit_floor_override().unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
                assert_eq!(
                    linux::default_shm_floor_bytes().unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
                let invalid_path = std::env::temp_dir()
                    .join(format!("ds41-hc-ds41floor-bad-{}", std::process::id()));
                remove_ledger_and_lock(&invalid_path);
                let err = match HttpBodyLedger::attach(&invalid_path, None, sample_8192_mib) {
                    Ok(_) => panic!("invalid DS41_HOST_CREDIT_FLOOR_MIB must fail closed"),
                    Err(e) => e,
                };
                assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
                assert!(!invalid_path.exists());
                remove_ledger_and_lock(&invalid_path);
            }
            Some("5120") => {
                assert_eq!(
                    linux::explicit_floor_override().unwrap(),
                    Some(FLOOR_5120_BYTES)
                );
                assert_eq!(linux::default_shm_floor_bytes().unwrap(), FLOOR_5120_BYTES);

                // Init order 1: frontend creates a fresh 5120 MiB ledger from DS41_HOST_CREDIT_FLOOR_MIB alone.
                let fresh_path = std::env::temp_dir()
                    .join(format!("ds41-hc-ds41floor-fresh-{}", std::process::id()));
                remove_ledger_and_lock(&fresh_path);
                {
                    let created =
                        HttpBodyLedger::attach(&fresh_path, None, sample_8192_mib).unwrap();
                    assert_eq!(created.shm_floor_bytes().unwrap(), FLOOR_5120_BYTES);
                    unsafe {
                        assert_eq!((*created.ledger().raw_page()).floor_bytes, FLOOR_5120_BYTES);
                    }
                    // 8192 MiB avail - 5120 MiB floor = 3072 MiB remaining.
                    assert_eq!(created.remaining_credit().unwrap(), (3072 * MIB) as i64);
                    // A mismatched 4096 MiB opener must fail closed; a matching 5120 MiB peer attaches cleanly.
                    assert!(Ledger::open(&fresh_path, Some(SHM_DEFAULT_FLOOR_BYTES)).is_err());
                    let peer = Ledger::open(&fresh_path, Some(FLOOR_5120_BYTES)).unwrap();
                    drop(peer);
                    drop(created);
                }
                remove_ledger_and_lock(&fresh_path);

                // Init order 2: peer (e.g., router) creates a pre-existing 5120 MiB ledger first,
                // then frontend attaches via DS41_HOST_CREDIT_FLOOR_MIB alone (both HttpBodyLedger::attach(None) and eager_init).
                let existing_path = std::path::PathBuf::from(
                    std::env::var_os("DS41_HOST_CREDIT_SHM")
                        .expect("DS41_HOST_CREDIT_SHM set in child"),
                );
                remove_ledger_and_lock(&existing_path);
                {
                    let peer = Ledger::open(&existing_path, Some(FLOOR_5120_BYTES)).unwrap();
                    let attached =
                        HttpBodyLedger::attach(&existing_path, None, sample_8192_mib).unwrap();
                    assert_eq!(attached.shm_floor_bytes().unwrap(), FLOOR_5120_BYTES);
                    assert_eq!(attached.remaining_credit().unwrap(), (3072 * MIB) as i64);
                    attached.try_reserve_committed(100 * MIB).unwrap();
                    assert_eq!(attached.remaining_credit().unwrap(), (2972 * MIB) as i64);
                    let peer_rem = peer
                        .locked(|shm| shm_remaining(shm, sample_8192_mib()))
                        .unwrap();
                    assert_eq!(peer_rem, (2972 * MIB) as i64);

                    let eager = eager_init().unwrap();
                    assert_eq!(eager.shm_floor_bytes().unwrap(), FLOOR_5120_BYTES);

                    drop(attached);
                    drop(peer);
                }
                remove_ledger_and_lock(&existing_path);
            }
            other => panic!("unexpected {CHILD_ENV}={other:?}"),
        }
    }
}
