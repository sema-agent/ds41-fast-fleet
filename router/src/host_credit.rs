//! Shared host memory credit ABI v1, also used by pico-engine and dsfront.
//! The robust mutex protects the ledger; flock only serializes initialization.

pub const DEFAULT_PATH: &str = "/dev/shm/dsgb10-mem-credit.shm";
pub const DEFAULT_FLOOR_MIB: u64 = 4096;
pub const DEFAULT_FLOOR_BYTES: u64 = DEFAULT_FLOOR_MIB << 20;

/// Result of resolving `DS41_HOST_CREDIT_SHM` (falling back to `DSGB10_HOST_CREDIT_SHM`
/// only when unset or empty), matching `front/src/host_credit.rs::resolve_shm_path_from_env`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvHostCreditShm {
    /// Neither env var is set/non-empty.
    Unset,
    /// Explicitly disabled via `"0" | "off" | "OFF" | "false" | "FALSE"`.
    Disabled,
    /// Explicitly enabled via `"1" | "on" | "ON" | "true" | "TRUE"` (uses `DEFAULT_PATH`).
    EnabledDefault,
    /// Explicit custom SHM path.
    Path(std::path::PathBuf),
}

/// Pure resolver for `(DS41_HOST_CREDIT_SHM, DSGB10_HOST_CREDIT_SHM)` values.
pub fn resolve_shm_env_values(
    ds41: Option<std::ffi::OsString>,
    dsgb10: Option<std::ffi::OsString>,
) -> EnvHostCreditShm {
    let raw = ds41
        .filter(|v| !v.is_empty())
        .or_else(|| dsgb10.filter(|v| !v.is_empty()));
    match raw {
        None => EnvHostCreditShm::Unset,
        Some(v) => {
            if let Some(s) = v.to_str() {
                let t = s.trim();
                if matches!(t, "0" | "off" | "OFF" | "false" | "FALSE") {
                    return EnvHostCreditShm::Disabled;
                }
                if matches!(t, "1" | "on" | "ON" | "true" | "TRUE") {
                    return EnvHostCreditShm::EnabledDefault;
                }
            }
            EnvHostCreditShm::Path(std::path::PathBuf::from(v))
        }
    }
}

/// Resolve `DS41_HOST_CREDIT_SHM` (fallback `DSGB10_HOST_CREDIT_SHM`) from the process environment.
pub fn resolve_shm_env() -> EnvHostCreditShm {
    resolve_shm_env_values(
        std::env::var_os("DS41_HOST_CREDIT_SHM"),
        std::env::var_os("DSGB10_HOST_CREDIT_SHM"),
    )
}

/// Resolve effective `(host_credit_enabled, host_credit_shm)` from CLI overrides, env vars, and
/// platform default (`cfg!(target_os = "linux")`).
///
/// Precedence:
/// - Path: `--host-credit-shm <PATH>` > non-boolean env path > [`DEFAULT_PATH`].
/// - Enabled: `--host-credit-enabled[=true|false]` > env boolean (`0`/`off`/`false` disables,
///   `1`/`on`/`true` enables with [`DEFAULT_PATH`] when `--host-credit-shm` is unset) >
///   `default_enabled`. When `--host-credit-enabled=true` is explicitly set alongside an env
///   disable (`"0"/"off"/"false"`), CLI wins and [`DEFAULT_PATH`] (or `--host-credit-shm`) is used.
pub fn resolve_host_credit_config(
    cli_enabled: Option<bool>,
    cli_shm: Option<&str>,
    env_shm: EnvHostCreditShm,
    default_enabled: bool,
) -> (bool, std::path::PathBuf) {
    let default_path = std::path::PathBuf::from(DEFAULT_PATH);
    if let Some(path) = cli_shm {
        return (cli_enabled.unwrap_or(default_enabled), std::path::PathBuf::from(path));
    }
    match env_shm {
        EnvHostCreditShm::Unset => (cli_enabled.unwrap_or(default_enabled), default_path),
        EnvHostCreditShm::Disabled => (cli_enabled.unwrap_or(false), default_path),
        EnvHostCreditShm::EnabledDefault => (cli_enabled.unwrap_or(true), default_path),
        EnvHostCreditShm::Path(path) => (cli_enabled.unwrap_or(default_enabled), path),
    }
}

/// Resolve host credit floor bytes from `(DS41_HOST_CREDIT_FLOOR_MIB, DSGB10_HOST_CREDIT_FLOOR_MIB)`.
/// Prioritizes non-empty `DS41_HOST_CREDIT_FLOOR_MIB`, falling back to non-empty
/// `DSGB10_HOST_CREDIT_FLOOR_MIB`, or [`DEFAULT_FLOOR_BYTES`] (`4096 MiB`) when neither is set.
/// Rejects `0` MiB, negative/non-digit values, whitespace-only values, and overflow, matching
/// `front/src/host_credit.rs`.
pub fn resolve_floor_bytes_from_values(
    ds41: Option<std::ffi::OsString>,
    dsgb10: Option<std::ffi::OsString>,
) -> std::io::Result<u64> {
    let raw = ds41
        .filter(|v| !v.is_empty())
        .or_else(|| dsgb10.filter(|v| !v.is_empty()));
    let Some(raw) = raw else {
        return Ok(DEFAULT_FLOOR_BYTES);
    };
    raw.to_str()
        .map(str::trim)
        .filter(|v| !v.is_empty() && v.bytes().all(|c| c.is_ascii_digit()))
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&mib| mib > 0)
        .and_then(|mib| mib.checked_mul(1 << 20))
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid host credit floor"))
}

#[cfg(target_os = "linux")]
pub use linux::{HostCreditLease, HostCreditShm};

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::CString;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, ErrorKind, Read};
    use std::marker::PhantomData;
    use std::mem::{align_of, offset_of, size_of, MaybeUninit};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};
    use std::ptr::{addr_of, addr_of_mut, NonNull};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    const SIZE: usize = 4096;
    const MAGIC: u64 = 0x4843524453474231;
    const FLOOR: u64 = super::DEFAULT_FLOOR_BYTES;
    const FREE: u32 = 0;
    const IDLE_RESERVE: u32 = 1;
    const ALLOCATING: u32 = 2;
    const IDLE_TTL_NS: u64 = 60_000_000_000;
    const DEFAULT_LOCK_TIMEOUT_MS: u64 = 500;
    // glibc NPTL sentinel written to `pthread_mutex_t.__data.__owner` (offset 8 of mutex_storage,
    // i.e. offset 24 of Page) when an owner-dead robust mutex is unlocked without consistent().
    // Note: on Linux glibc, a first `pthread_mutex_trylock` returns ENOTRECOVERABLE while leaving
    // `__lock` non-zero, causing subsequent `trylock` calls to return EBUSY; checking `__owner`
    // via descriptor `pread` catches the poisoned state immediately on every readiness/open/lock check!
    const GLIBC_PTHREAD_MUTEX_NOTRECOVERABLE: u32 = 0x7fff_fffe;

    fn pid_ns_ino() -> u64 {
        fs::metadata("/proc/self/ns/pid").map(|m| m.ino()).unwrap_or(0)
    }

    fn lock_timeout_ms() -> u64 {
        std::env::var("DS41_HOST_CREDIT_LOCK_TIMEOUT_MS")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("DSGB10_HOST_CREDIT_LOCK_TIMEOUT_MS").ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_LOCK_TIMEOUT_MS)
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LeaseSlot {
        lease_id: u64,
        pid: i32,
        state: u32,
        pid_start_ticks: u64,
        reserved_bytes: u64,
        materialized_bytes: u64,
        created_mono_ns: u64,
        role: u32,
        pad: u32,
    }

    #[repr(C)]
    struct Page {
        magic: u64,
        version: u32,
        initialized: u32,
        mutex_storage: [u8; 64],
        floor_bytes: u64,
        engram_unfilled_bytes: u64,
        next_lease_id: u64,
        reserved_hdr: [u8; 24],
        slots: [LeaseSlot; 64],
        tail_pad: [u8; 384],
    }

    // Check the C peer's contract at compile time, including pthread alignment.
    const _: () = {
        assert!(size_of::<Page>() == SIZE);
        assert!(size_of::<libc::pthread_mutex_t>() <= 64);
        assert!(16 % align_of::<libc::pthread_mutex_t>() == 0);
        assert!(offset_of!(Page, version) == 8);
        assert!(offset_of!(Page, initialized) == 12);
        assert!(offset_of!(Page, mutex_storage) == 16);
        assert!(offset_of!(Page, floor_bytes) == 80);
        assert!(offset_of!(Page, engram_unfilled_bytes) == 88);
        assert!(offset_of!(Page, next_lease_id) == 96);
        assert!(offset_of!(Page, reserved_hdr) == 104);
        assert!(offset_of!(Page, slots) == 128);
        assert!(offset_of!(Page, tail_pad) == 3712);
        assert!(size_of::<LeaseSlot>() == 56);
        assert!(offset_of!(LeaseSlot, pid) == 8);
        assert!(offset_of!(LeaseSlot, state) == 12);
        assert!(offset_of!(LeaseSlot, pid_start_ticks) == 16);
        assert!(offset_of!(LeaseSlot, reserved_bytes) == 24);
        assert!(offset_of!(LeaseSlot, materialized_bytes) == 32);
        assert!(offset_of!(LeaseSlot, created_mono_ns) == 40);
        assert!(offset_of!(LeaseSlot, role) == 48);
        assert!(offset_of!(LeaseSlot, pad) == 52);
    };

    fn pthread(rc: libc::c_int) -> io::Result<()> {
        if rc == 0 { Ok(()) } else { Err(io::Error::from_raw_os_error(rc)) }
    }

    fn mono_ns() -> io::Result<u64> {
        let mut t = MaybeUninit::uninit();
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, t.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let t = unsafe { t.assume_init() };
        Ok(t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
    }

    // Every participant must agree on the floor even if it opens the page first.
    fn configured_floor() -> io::Result<u64> {
        super::resolve_floor_bytes_from_values(
            std::env::var_os("DS41_HOST_CREDIT_FLOOR_MIB"),
            std::env::var_os("DSGB10_HOST_CREDIT_FLOOR_MIB"),
        )
    }

    fn mem_available() -> io::Result<u64> {
        fs::read_to_string("/proc/meminfo")?.lines().find_map(|line| {
            let mut v = line.strip_prefix("MemAvailable:")?.split_ascii_whitespace();
            let kb: u64 = v.next()?.parse().ok()?;
            (v.next() == Some("kB")).then(|| kb.checked_mul(1024)).flatten()
        }).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "missing MemAvailable"))
    }

    // comm in /proc/<pid>/stat may contain ')', spaces and non-UTF-8 bytes.
    fn pid_identity(pid: i32) -> io::Result<(u8, u64)> {
        let stat = fs::read(format!("/proc/{pid}/stat"))?;
        let invalid = || io::Error::new(ErrorKind::InvalidData, "invalid process identity");
        let end = stat.iter().rposition(|&b| b == b')').ok_or_else(invalid)?;
        let mut fields = stat[end + 1..].split(u8::is_ascii_whitespace).filter(|f| !f.is_empty());
        let state = *fields.next().and_then(|s| s.first()).ok_or_else(invalid)?; // field 3
        let raw = fields.nth(18).ok_or_else(invalid)?; // field 22
        let ticks = std::str::from_utf8(raw).ok().and_then(|s| s.parse().ok()).ok_or_else(invalid)?;
        Ok((state, ticks))
    }

    fn dead_owner(slot: &LeaseSlot) -> bool {
        if slot.pid <= 0 { return true; }
        match pid_identity(slot.pid) {
            Ok((state, ticks)) => state == b'Z' || state == b'X' || ticks != slot.pid_start_ticks,
            // With hidepid or a restricted procfs, ENOENT alone is not proof.
            Err(_) => unsafe {
                libc::kill(slot.pid, 0) == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            },
        }
    }

    #[derive(Debug)]
    struct Mapping {
        page: NonNull<Page>,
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
        pending_releases: Mutex<Vec<(usize, i32, u64)>>,
        reclaimer_active: AtomicBool,
    }

    // All slot/header mutations after initialization occur under the process-shared
    // mutex. No Rust reference to the entire page (including the mutex) is created.
    unsafe impl Send for Mapping {}
    unsafe impl Sync for Mapping {}

    impl Drop for Mapping {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.page.as_ptr().cast(), SIZE);
                let _ = libc::flock(self.lifecycle_lock.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }

    impl Mapping {
        fn ensure_path_live(&self) -> io::Result<()> {
            if self.lost.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit ledger was previously lost or corrupted",
                ));
            }
            let check = (|| -> io::Result<()> {
                let my_uid = unsafe { libc::geteuid() };
                let fd_meta = self.ledger_file.metadata()?;
                if !fd_meta.is_file() || fd_meta.mode() & 0o777 != 0o600 || fd_meta.uid() != my_uid {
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
                if pm.mode() & 0o777 != 0o600 || pm.uid() != my_uid {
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
                if lm.mode() & 0o777 != 0o600 || lm.uid() != my_uid {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "host credit lifecycle lock permissions or owner changed after open",
                    ));
                }
                // Sample `min_next_lease_id` BEFORE kernel `pread` so a concurrent reservation on
                // this mapping that advances both (*page).next_lease_id and min_next_lease_id
                // cannot race an older pread against a newer minimum and falsely latch `lost`.
                // Note: regular `/dev/shm` files do not support memfd `F_SEAL_SHRINK`, so an
                // adversarial same-UID/root truncate inside the mutex instruction window is out
                // of scope; all pre-lock, post-wait, readiness, metrics, and reclaimer paths
                // check liveness via descriptor reads before touching mapped slots.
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
                    || magic != MAGIC
                    || version != 1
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
                Ok(())
            })();
            if check.is_err() {
                self.lost.store(true, Ordering::Release);
            }
            check
        }

        fn mutex(&self) -> *mut libc::pthread_mutex_t {
            unsafe { addr_of_mut!((*self.page.as_ptr()).mutex_storage).cast() }
        }

        // Caller holds flock on a pre-existing ledger file. NEVER reinitializes or zeroes an
        // existing inode (a legacy peer that does not take `.lock` could still map it).
        unsafe fn attach_initialized(&self, floor: u64) -> io::Result<()> {
            let page = self.page.as_ptr();
            let initialized = AtomicU32::from_ptr(addr_of_mut!((*page).initialized)).load(Ordering::Acquire);
            let mut stored = [0u8; 8];
            std::ptr::copy_nonoverlapping(addr_of!((*page).reserved_hdr).cast::<u8>(), stored.as_mut_ptr(), 8);
            let stored_ns = u64::from_ne_bytes(stored);
            if validate_initialized_header(
                (*page).magic,
                (*page).version,
                initialized,
                (*page).floor_bytes,
                stored_ns,
                floor,
            )? {
                self.stored_pid_ns.store(stored_ns, Ordering::Release);
                self.min_next_lease_id.store((*page).next_lease_id.max(1), Ordering::Release);
                return Ok(());
            }
            Err(io::Error::new(
                ErrorKind::InvalidData,
                "refusing to initialize pre-existing uninitialized host credit inode; recover via fenced cutover after verifying zero live holders",
            ))
        }

        fn enqueue_pending_release(&self, idx: usize, pid: i32, id: u64) {
            if id == 0 { return; }
            let entry = (idx, pid, id);
            let mut q = self.pending_releases.lock().unwrap_or_else(|e| e.into_inner());
            if !q.contains(&entry) { q.push(entry); }
        }

        fn drain_pending_locked(&self, slots: &mut [LeaseSlot; 64]) {
            let pending = {
                let mut q = self.pending_releases.lock().unwrap_or_else(|e| e.into_inner());
                if q.is_empty() { return; }
                std::mem::take(&mut *q)
            };
            let my_pid = std::process::id() as i32;
            for (idx, pid, id) in pending {
                if pid != my_pid || id == 0 || idx >= slots.len() { continue; }
                let slot = &mut slots[idx];
                if slot.state != FREE && slot.pid == my_pid && slot.lease_id == id {
                    *slot = LeaseSlot::default();
                }
            }
        }

        fn spawn_reclaimer(self: &Arc<Self>) {
            if self.reclaimer_active.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
                return;
            }
            let mapping = Arc::clone(self);
            if std::thread::Builder::new().name("router-credit-reclaim".into()).spawn(move || {
                let mut backoff_ms = 25u64;
                loop {
                    if mapping.ensure_path_live().is_err() {
                        mapping.pending_releases.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        mapping.reclaimer_active.store(false, Ordering::Release);
                        break;
                    }
                    let empty = mapping.pending_releases.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
                    if empty {
                        mapping.reclaimer_active.store(false, Ordering::Release);
                        let still_empty = mapping.pending_releases.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
                        if still_empty || mapping.reclaimer_active.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
                            break;
                        }
                    }
                    if mapping.lock_timeout(lock_timeout_ms()).is_ok() {
                        backoff_ms = 25;
                    } else if mapping.lost.load(Ordering::Acquire) {
                        mapping.pending_releases.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        mapping.reclaimer_active.store(false, Ordering::Release);
                        break;
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                        backoff_ms = (backoff_ms * 2).min(250);
                    }
                }
            }).is_err() {
                self.reclaimer_active.store(false, Ordering::Release);
            }
        }

        fn lock(&self) -> io::Result<Locked<'_>> {
            self.lock_timeout(lock_timeout_ms())
        }

        fn lock_timeout(&self, timeout_ms: u64) -> io::Result<Locked<'_>> {
            // Check backing-file liveness + descriptor header immediately BEFORE every mapped
            // mutex access and use deadline-bounded nonblocking retries on contention so neither
            // foreground paths nor the background reclaimer block inside a mapped futex call
            // across an in-place truncation or lost ledger.
            self.ensure_path_live()?;
            let mut rc = unsafe { libc::pthread_mutex_trylock(self.mutex()) };
            if rc == libc::EBUSY {
                let retry = || -> io::Result<libc::c_int> {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
                    let mut sleep_us: u64 = 250;
                    loop {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            return Err(io::Error::new(ErrorKind::TimedOut, "host credit mutex lock timed out"));
                        }
                        let wait = std::time::Duration::from_micros(sleep_us)
                            .min(deadline.saturating_duration_since(now));
                        sleep_us = (sleep_us * 2).min(2_000);
                        std::thread::sleep(wait);
                        self.ensure_path_live()?;
                        let next_rc = unsafe { libc::pthread_mutex_trylock(self.mutex()) };
                        if next_rc != libc::EBUSY {
                            return Ok(next_rc);
                        }
                    }
                };
                let in_mt = tokio::runtime::Handle::try_current()
                    .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
                rc = if in_mt { tokio::task::block_in_place(retry)? } else { retry()? };
            }
            if rc == libc::ENOTRECOVERABLE {
                self.lost.store(true, Ordering::Release);
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit robust mutex is unrecoverable",
                ));
            }
            if rc != libc::EOWNERDEAD { pthread(rc)?; }
            let mut guard = Locked { mapping: self, _thread_bound: PhantomData };
            // Re-verify liveness AFTER acquisition before sweeping/draining slots.
            if let Err(e) = self.ensure_path_live() {
                // If we acquired an owner-dead mutex on a lost/unlinked ledger, leave guard
                // unlocked only if the backing file is intact; note self.lost is already latched.
                return Err(e);
            }
            self.drain_pending_locked(guard.slots());
            guard.sweep(mono_ns().ok());
            if rc == libc::EOWNERDEAD {
                let c_rc = unsafe { libc::pthread_mutex_consistent(self.mutex()) };
                if c_rc != 0 {
                    self.lost.store(true, Ordering::Release);
                    pthread(c_rc)?;
                }
            }
            Ok(guard)
        }
    }

    struct Locked<'a> {
        mapping: &'a Mapping,
        // pthread requires the locking thread to unlock.
        _thread_bound: PhantomData<*mut ()>,
    }
    impl Locked<'_> {
        fn sweep(&mut self, now: Option<u64>) {
            for slot in self.slots() {
                if slot.state == FREE { continue; }
                let idle_expired = slot.state == IDLE_RESERVE && now.is_some_and(|t| {
                    t.saturating_sub(slot.created_mono_ns) >= IDLE_TTL_NS
                });
                if dead_owner(slot) || idle_expired {
                    *slot = LeaseSlot::default();
                }
            }
        }

        fn check_credit(&mut self, bytes: u64, available: u64) -> io::Result<()> {
            let page = self.mapping.page.as_ptr();
            let (floor, engram) = unsafe { ((*page).floor_bytes, (*page).engram_unfilled_bytes) };
            let remaining = self.slots().iter().filter(|s| s.state != FREE)
                .fold(available.saturating_sub(floor).saturating_sub(engram), |credit, s| {
                    credit.saturating_sub(s.reserved_bytes.saturating_sub(s.materialized_bytes))
                });
            if remaining < bytes { return Err(io::Error::new(ErrorKind::WouldBlock, "insufficient host credit")); }
            Ok(())
        }

        fn slots(&mut self) -> &mut [LeaseSlot; 64] {
            unsafe { &mut *addr_of_mut!((*self.mapping.page.as_ptr()).slots) }
        }
    }
    impl Drop for Locked<'_> {
        fn drop(&mut self) {
            if self.mapping.ledger_file.metadata().map(|m| m.len() == SIZE as u64).unwrap_or(false) {
                unsafe { libc::pthread_mutex_unlock(self.mapping.mutex()); }
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct HostCreditShm {
        mapping: Arc<Mapping>,
    }

    struct FlockGuard(Option<File>);
    impl FlockGuard {
        fn new(file: &File) -> io::Result<Self> {
            Ok(Self(Some(file.try_clone()?)))
        }
        fn disarm(mut self) {
            // Close the duplicated fd without releasing LOCK_EX/LOCK_SH (caller keeps original File).
            let _ = self.0.take();
        }
    }
    impl Drop for FlockGuard {
        fn drop(&mut self) {
            // Explicit LOCK_UN is mandatory: mmap(MAP_SHARED, fd) keeps a
            // struct file reference alive until munmap, so close(fd) alone
            // does NOT release a BSD flock on Linux. Holding an owned dup File
            // ensures LOCK_UN always targets the locked open file description
            // even if the original File was moved and closed on an error path.
            if let Some(ref f) = self.0 {
                unsafe {
                    let _ = libc::flock(f.as_raw_fd(), libc::LOCK_UN);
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
        mode: libc::c_int,
        flock_deadline: std::time::Instant,
        timeout_msg: &'static str,
    ) -> io::Result<FlockGuard> {
        let dup = file.try_clone()?;
        loop {
            if std::time::Instant::now() >= flock_deadline {
                return Err(io::Error::new(ErrorKind::TimedOut, timeout_msg));
            }
            if unsafe { libc::flock(dup.as_raw_fd(), mode | libc::LOCK_NB) } == 0 {
                let guard = FlockGuard(Some(dup));
                if std::time::Instant::now() > flock_deadline {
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
                let now = std::time::Instant::now();
                if now >= flock_deadline {
                    return Err(io::Error::new(ErrorKind::TimedOut, timeout_msg));
                }
                let rem = flock_deadline.saturating_duration_since(now);
                std::thread::sleep(rem.min(std::time::Duration::from_millis(10)));
                continue;
            }
            return Err(e);
        }
    }

    fn acquire_flock_mode(file: &File, mode: libc::c_int, timeout_msg: &'static str) -> io::Result<FlockGuard> {
        acquire_flock_mode_until(
            file,
            mode,
            std::time::Instant::now() + std::time::Duration::from_secs(5),
            timeout_msg,
        )
    }

    fn acquire_init_flock(file: &File) -> io::Result<FlockGuard> {
        acquire_flock_mode(
            file,
            libc::LOCK_EX,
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
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        if create {
            opts.create(true).mode(0o600);
        }
        let file = match opts.open(&lock_path) {
            Ok(f) => f,
            Err(e) if !create && e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        if !meta.is_file() || meta.mode() & 0o777 != 0o600 || meta.uid() != unsafe { libc::geteuid() } {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "expected a private host credit lifecycle lock file",
            ));
        }
        let mut exclusive = false;
        let guard = if try_exclusive {
            let dup = file.try_clone()?;
            if unsafe { libc::flock(dup.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                exclusive = true;
                FlockGuard(Some(dup))
            } else {
                drop(dup);
                acquire_flock_mode(
                    &file,
                    libc::LOCK_SH,
                    "timed out waiting for host credit ledger lifecycle lock (cutover in progress)",
                )?
            }
        } else {
            acquire_flock_mode(
                &file,
                libc::LOCK_SH,
                "timed out waiting for host credit ledger lifecycle lock (cutover in progress)",
            )?
        };
        // Verify descriptor-to-path identity AFTER acquiring flock so we never hold a lock
        // on a superseded/unlinked sidecar inode while cutover locks a replacement.
        let pm = fs::symlink_metadata(&lock_path).map_err(|e| {
            io::Error::new(e.kind(), format!("host credit lifecycle lock vanished during open: {e}"))
        })?;
        if !pm.file_type().is_file() || pm.dev() != meta.dev() || pm.ino() != meta.ino() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "host credit lifecycle lock was replaced during open",
            ));
        }
        // Ownership of the lock transfers to the returned File (unlocked in Mapping::drop
        // or on close for preflight); close our dup fd without unlocking.
        guard.disarm();
        Ok(Some((file, lock_path, meta.dev(), meta.ino(), exclusive)))
    }

    fn validate_initialized_header(
        magic: u64,
        version: u32,
        initialized: u32,
        existing_floor: u64,
        stored_ns: u64,
        requested_floor: u64,
    ) -> io::Result<bool> {
        if initialized == 1 && magic == MAGIC && version == 1 {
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
            let my_ns = pid_ns_ino();
            if stored_ns != 0 && my_ns != 0 && stored_ns != my_ns {
                return Err(io::Error::new(ErrorKind::InvalidData, "host credit PID namespace mismatch"));
            }
            return Ok(true);
        }
        if initialized != 0
            || (magic != 0 && magic != MAGIC)
            || (version != 0 && version != 1)
        {
            return Err(io::Error::new(ErrorKind::InvalidData, "incompatible host credit ABI"));
        }
        Ok(false)
    }

    struct MmapGuard(NonNull<Page>);
    impl Drop for MmapGuard {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.0.as_ptr().cast(), SIZE);
            }
        }
    }

    unsafe fn initialize_unpublished_page(page: *mut Page, floor: u64) -> io::Result<()> {
        if floor == 0 {
            return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
        }
        std::ptr::write_bytes(page, 0, 1);
        let mut attr = MaybeUninit::uninit();
        pthread(libc::pthread_mutexattr_init(attr.as_mut_ptr()))?;
        let attr = attr.as_mut_ptr();
        let mutex_ptr: *mut libc::pthread_mutex_t = addr_of_mut!((*page).mutex_storage).cast();
        let result = (|| {
            pthread(libc::pthread_mutexattr_setpshared(attr, libc::PTHREAD_PROCESS_SHARED))?;
            pthread(libc::pthread_mutexattr_setrobust(attr, libc::PTHREAD_MUTEX_ROBUST))?;
            pthread(libc::pthread_mutex_init(mutex_ptr, attr))
        })();
        libc::pthread_mutexattr_destroy(attr);
        result?;
        (*page).magic = MAGIC;
        (*page).version = 1;
        (*page).floor_bytes = floor;
        (*page).next_lease_id = 1;
        let my_ns = pid_ns_ino();
        let ns_bytes = my_ns.to_ne_bytes();
        std::ptr::copy_nonoverlapping(ns_bytes.as_ptr(), addr_of_mut!((*page).reserved_hdr).cast::<u8>(), 8);
        AtomicU32::from_ptr(addr_of_mut!((*page).initialized)).store(1, Ordering::Release);
        Ok(())
    }

    /// Create an unnamed Linux `O_TMPFILE` inode in `path.parent()`, initialize its 4096-byte
    /// ABI v1 header + robust mutex, unmap the staging mapping, and atomically materialize it at
    /// canonical `path` via `linkat(/proc/self/fd/<fd>, path, AT_SYMLINK_FOLLOW)` without replacing
    /// any existing file. Because the staging inode has no directory entry prior to `linkat`, a
    /// SIGKILL at any point before publication leaves zero stray files in the ledger directory, and
    /// reopening/mapping through canonical `path` guarantees `/proc/<pid>/maps` shows `path` (never
    /// a `(deleted)` staging alias).
    /// Returns `Ok(true)` if published by this caller, or `Ok(false)` if another opener published
    /// `path` first (`EEXIST`).
    fn create_and_publish_fresh_ledger(path: &Path, floor: u64) -> io::Result<bool> {
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let parent_c = CString::new(parent.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "invalid host credit parent path"))?;
        let path_c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "invalid host credit path"))?;
        let raw_fd = unsafe {
            libc::open(
                parent_c.as_ptr(),
                libc::O_TMPFILE | libc::O_RDWR | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(raw_fd) };
        if unsafe { libc::fchmod(file.as_raw_fd(), 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        file.set_len(SIZE as u64)?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mmap_guard = MmapGuard(NonNull::new(ptr.cast()).expect("non-null mmap"));
        unsafe { initialize_unpublished_page(mmap_guard.0.as_ptr(), floor)?; }
        // Unmap the unnamed staging descriptor BEFORE linking; caller will open & mmap canonical `path`.
        drop(mmap_guard);
        let proc_fd = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()))
            .expect("numeric /proc/self/fd path has no NUL");
        let rc = unsafe {
            libc::linkat(
                libc::AT_FDCWD,
                proc_fd.as_ptr(),
                libc::AT_FDCWD,
                path_c.as_ptr(),
                libc::AT_SYMLINK_FOLLOW,
            )
        };
        if rc == 0 {
            Ok(true)
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                Ok(false)
            } else {
                Err(err)
            }
        }
    }

    impl HostCreditShm {
        pub fn configured_floor_bytes() -> io::Result<u64> {
            configured_floor()
        }

        /// Validate an already-present shared ledger without creating or modifying an absent file.
        /// Returns `Ok(())` when `path` does not exist yet or is an already-initialized valid ABI v1
        /// ledger matching `floor`; fails closed on pre-existing empty/uninitialized inodes, floor
        /// mismatch, stalled flock, bad mode/uid/size, ABI mismatch, or PID-ns mismatch.
        pub fn preflight_existing(path: &Path, floor: u64) -> io::Result<()> {
            if floor == 0 {
                return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
            }
            let _lifecycle = open_lifecycle_lock(path, false, false)?;
            let _lifecycle_guard = _lifecycle
                .as_ref()
                .map(|(f, _, _, _, _)| FlockGuard::new(f))
                .transpose()?;
            // A healthy legacy creator exposes `path` via O_CREAT before taking its initialization
            // flock. If we briefly observe a 0-byte or uninitialized inode, establish ONE absolute
            // 500ms deadline covering ALL subsequent init-lock waits and retry sleeps (keeping the
            // existing inode strictly read-only) before failing closed.
            let mut legacy_init_deadline: Option<std::time::Instant> = None;
            loop {
                let mut file = match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(path)
                {
                    Ok(f) => f,
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                    Err(e) => return Err(e),
                };
                let flock_guard = if let Some(dl) = legacy_init_deadline {
                    acquire_flock_mode_until(
                        &file,
                        libc::LOCK_EX,
                        dl,
                        "timed out waiting for legacy host credit ledger initialization",
                    )?
                } else {
                    acquire_init_flock(&file)?
                };
                let meta = file.metadata()?;
                if !meta.is_file() || meta.mode() & 0o777 != 0o600 || meta.uid() != unsafe { libc::geteuid() } {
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
                        let now = std::time::Instant::now();
                        let dl = *legacy_init_deadline.get_or_insert_with(|| now + std::time::Duration::from_millis(500));
                        if now < dl {
                            drop(flock_guard);
                            drop(file);
                            std::thread::sleep(dl.saturating_duration_since(now).min(std::time::Duration::from_millis(10)));
                            if std::time::Instant::now() < dl {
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
                if !validate_initialized_header(magic, version, initialized, existing_floor, stored_ns, floor)? {
                    let now = std::time::Instant::now();
                    let dl = *legacy_init_deadline.get_or_insert_with(|| now + std::time::Duration::from_millis(500));
                    if now < dl {
                        drop(flock_guard);
                        drop(file);
                        std::thread::sleep(dl.saturating_duration_since(now).min(std::time::Duration::from_millis(10)));
                        if std::time::Instant::now() < dl {
                            continue;
                        }
                    }
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "existing host credit ledger is uninitialized; recover via fenced cutover after verifying zero live holders",
                    ));
                }
                if next_lease_id < 1 {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "existing host credit ledger has invalid next_lease_id=0; recover via fenced cutover after verifying zero live holders",
                    ));
                }
                return Ok(());
            }
        }

        pub fn open(path: &Path) -> io::Result<Self> {
            let floor = configured_floor()?;
            Self::open_with_floor(path, floor)
        }

        pub fn open_with_floor_bytes(path: &Path, floor: u64) -> io::Result<Self> {
            Self::open_with_floor(path, floor)
        }

        pub fn floor_bytes(&self) -> u64 {
            // Return the startup-validated floor from process memory rather than dereferencing
            // the mmap page, preventing SIGBUS on /metrics scrapes if the backing file is truncated.
            self.mapping.floor_bytes
        }

        /// True iff both the ledger path and its lifecycle lock sidecar still name the mapped inodes.
        pub fn is_live(&self) -> bool {
            self.mapping.ensure_path_live().is_ok()
        }

        fn open_with_floor(path: &Path, floor: u64) -> io::Result<Self> {
            if floor == 0 {
                return Err(io::Error::new(ErrorKind::InvalidInput, "host credit floor must be > 0"));
            }
            // Try LOCK_EX|LOCK_NB first so a cold boot or sole creator can atomically publish a
            // brand-new ledger when `path` is absent; concurrent attachers wait for LOCK_SH and
            // attach to the already-initialized page. If a waiter acquires LOCK_SH and finds `path`
            // still absent (e.g. creator died before `linkat` or raced with a transient preflight
            // LOCK_SH), release LOCK_SH and retry creator election until a bounded deadline. We
            // NEVER initialize or resize a pre-existing inode (even with LOCK_EX on the sidecar),
            // because a legacy peer without `.lock` could still hold it mapped.
            let election_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                let (lifecycle_lock, lock_path, lock_dev, lock_ino, has_exclusive) =
                    open_lifecycle_lock(path, true, true)?
                        .expect("create=true always returns a lifecycle lock file");
                // Ensure LOCK_UN on any early error return before Mapping takes ownership.
                let lifecycle_guard = FlockGuard::new(&lifecycle_lock)?;

                let mut published_fresh = false;
                let mut retry_election = false;
                for _ in 0..2 {
                    match OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                        .open(path)
                    {
                        Ok(file) => {
                            let _flock_guard = acquire_init_flock(&file)?;
                            let meta = file.metadata()?;
                            if !meta.is_file() || meta.mode() & 0o777 != 0o600 || meta.uid() != unsafe { libc::geteuid() } {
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
                            let ptr = unsafe {
                                libc::mmap(
                                    std::ptr::null_mut(),
                                    SIZE,
                                    libc::PROT_READ | libc::PROT_WRITE,
                                    libc::MAP_SHARED,
                                    file.as_raw_fd(),
                                    0,
                                )
                            };
                            if ptr == libc::MAP_FAILED {
                                return Err(io::Error::last_os_error());
                            }
                            lifecycle_guard.disarm();
                            let map = Mapping {
                                page: NonNull::new(ptr.cast()).expect("non-null mmap"),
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
                                pending_releases: Mutex::new(Vec::new()),
                                reclaimer_active: AtomicBool::new(false),
                            };
                            unsafe { map.attach_initialized(floor)?; }
                            if has_exclusive {
                                if unsafe { libc::flock(map.lifecycle_lock.as_raw_fd(), libc::LOCK_SH) } != 0 {
                                    return Err(io::Error::last_os_error());
                                }
                            }
                            // Verify the attached ledger's robust mutex is actually acquirable (rejects
                            // ENOTRECOVERABLE poisoned ledgers at startup instead of silently attaching).
                            {
                                let _probe = map.lock()?;
                            }
                            map.ensure_path_live()?;
                            return Ok(Self { mapping: Arc::new(map) });
                        }
                        Err(e) if e.kind() == ErrorKind::NotFound => {
                            if published_fresh {
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger vanished immediately after publication",
                                ));
                            }
                            if !has_exclusive {
                                if std::time::Instant::now() < election_deadline {
                                    retry_election = true;
                                    break;
                                }
                                return Err(io::Error::new(
                                    ErrorKind::InvalidData,
                                    "host credit ledger is absent while existing mappings hold the lifecycle lock",
                                ));
                            }
                            published_fresh = create_and_publish_fresh_ledger(path, floor)?;
                            // Reopen & mmap through the canonical `path` so `/proc/<pid>/maps` always
                            // shows `path` (never a `(deleted)` staging name).
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if retry_election {
                    drop(lifecycle_guard);
                    drop(lifecycle_lock);
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "host credit ledger raced repeatedly during creation",
                ));
            }
        }

        pub fn reserve(&self, bytes: u64) -> io::Result<HostCreditLease> {
            self.reserve_with(bytes, mem_available)
        }

        /// Pre-allocate a zero-byte shared-memory lease slot so slot contention is resolved
        /// before upstream work begins without consuming byte credit until `try_grow`.
        pub fn reserve_slot(&self) -> io::Result<HostCreditLease> {
            self.mapping.ensure_path_live()?;
            let pid = std::process::id() as i32;
            let (_, ticks) = pid_identity(pid)?;
            let mut guard = self.mapping.lock()?;
            self.mapping.ensure_path_live()?;
            let page = self.mapping.page.as_ptr();
            let idx = guard.slots().iter().position(|s| s.state == FREE)
                .ok_or_else(|| io::Error::new(ErrorKind::WouldBlock, "host credit slots full"))?;
            let id = unsafe { (*page).next_lease_id };
            if id == 0 {
                return Err(io::Error::new(ErrorKind::InvalidData, "host credit lease IDs exhausted"));
            }
            let created_mono_ns = mono_ns()?;
            let next_id = id.wrapping_add(1);
            unsafe { (*page).next_lease_id = next_id; }
            self.mapping.min_next_lease_id.fetch_max(next_id, Ordering::Release);
            let slot = &mut guard.slots()[idx];
            *slot = LeaseSlot { lease_id: id, pid, state: FREE, pid_start_ticks: ticks,
                reserved_bytes: 0, materialized_bytes: 0, created_mono_ns, role: 4, pad: 0 };
            unsafe { AtomicU32::from_ptr(&mut slot.state).store(ALLOCATING, Ordering::Release); }
            Ok(HostCreditLease { shm: self.clone(), idx, id, pid })
        }

        fn reserve_with(&self, bytes: u64, available: impl FnOnce() -> io::Result<u64>) -> io::Result<HostCreditLease> {
            if bytes == 0 { return Err(io::Error::new(ErrorKind::InvalidInput, "empty reservation")); }
            self.mapping.ensure_path_live()?;
            let pid = std::process::id() as i32;
            let (_, ticks) = pid_identity(pid)?;
            let mut guard = self.mapping.lock()?;
            self.mapping.ensure_path_live()?;
            let page = self.mapping.page.as_ptr();
            guard.check_credit(bytes, available()?)?;
            let idx = guard.slots().iter().position(|s| s.state == FREE)
                .ok_or_else(|| io::Error::new(ErrorKind::WouldBlock, "host credit slots full"))?;
            let id = unsafe { (*page).next_lease_id };
            if id == 0 {
                return Err(io::Error::new(ErrorKind::InvalidData, "host credit lease IDs exhausted"));
            }
            let created_mono_ns = mono_ns()?;
            let next_id = id.wrapping_add(1);
            unsafe { (*page).next_lease_id = next_id; }
            self.mapping.min_next_lease_id.fetch_max(next_id, Ordering::Release);
            let slot = &mut guard.slots()[idx];
            *slot = LeaseSlot { lease_id: id, pid, state: FREE, pid_start_ticks: ticks,
                reserved_bytes: bytes, materialized_bytes: 0, created_mono_ns, role: 4, pad: 0 };
            // A dead writer can leave unused fields in a free slot. A visible
            // allocating slot always has a complete PID, start time and byte count.
            unsafe { AtomicU32::from_ptr(&mut slot.state).store(ALLOCATING, Ordering::Release); }
            Ok(HostCreditLease { shm: self.clone(), idx, id, pid })
        }
    }

    #[derive(Debug)]
    pub struct HostCreditLease {
        shm: HostCreditShm,
        idx: usize,
        id: u64,
        pid: i32,
    }
    impl HostCreditLease {
        pub fn try_grow(&self, delta: u64) -> io::Result<()> {
            self.try_grow_with(delta, mem_available)
        }

        fn try_grow_with(&self, delta: u64, available: impl FnOnce() -> io::Result<u64>) -> io::Result<()> {
            self.shm.mapping.ensure_path_live()?;
            let mut guard = self.shm.mapping.lock()?;
            self.shm.mapping.ensure_path_live()?;
            guard.check_credit(delta, available()?)?;
            let slot = self.owned_slot(&mut guard)?;
            slot.reserved_bytes = slot.reserved_bytes.checked_add(delta)
                .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "host credit reservation overflow"))?;
            Ok(())
        }

        fn owned_slot<'a>(&self, guard: &'a mut Locked<'_>) -> io::Result<&'a mut LeaseSlot> {
            let slot = &mut guard.slots()[self.idx];
            if self.pid != std::process::id() as i32 || slot.pid != self.pid
                || slot.lease_id != self.id || slot.state != ALLOCATING {
                return Err(io::Error::new(ErrorKind::InvalidData, "invalid host credit lease"));
            }
            Ok(slot)
        }

        /// Publish touched pages during a staged upload, preserving its unfilled quota.
        pub fn mark_prefix_materialized(&self, actual: u64) -> io::Result<()> {
            self.set_materialized(actual, false)
        }

        /// On completion, return any unfilled part of the reservation.
        pub fn mark_materialized(&self, actual: u64) -> io::Result<()> {
            self.set_materialized(actual, true)
        }

        fn set_materialized(&self, actual: u64, complete: bool) -> io::Result<()> {
            self.shm.mapping.ensure_path_live()?;
            let mut guard = self.shm.mapping.lock()?;
            self.shm.mapping.ensure_path_live()?;
            let slot = self.owned_slot(&mut guard)?;
            if actual < slot.materialized_bytes || actual > slot.reserved_bytes {
                return Err(io::Error::new(ErrorKind::InvalidData, "invalid materialized byte count"));
            }
            slot.materialized_bytes = actual;
            if complete { slot.reserved_bytes = actual; }
            Ok(())
        }
    }

    impl Drop for HostCreditLease {
        fn drop(&mut self) {
            if self.pid == std::process::id() as i32 && self.shm.is_live() {
                if let Ok(mut guard) = self.shm.mapping.lock() {
                    let slot = &mut guard.slots()[self.idx];
                    if slot.lease_id == self.id && slot.pid == self.pid {
                        *slot = LeaseSlot::default();
                    }
                } else {
                    self.shm.mapping.enqueue_pending_release(self.idx, self.pid, self.id);
                    self.shm.mapping.spawn_reclaimer();
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::unix::process::ExitStatusExt;
        use std::path::PathBuf;
        use std::process::{Command, Stdio};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Barrier;
        use std::thread;
        use std::time::{Duration, Instant};

        static SEQ: AtomicUsize = AtomicUsize::new(0);
        struct Fixture(PathBuf);

        impl Fixture {
            fn new() -> Self {
                let dir = std::env::temp_dir().join(format!("hostcredit-{}-{}",
                    std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
                fs::create_dir(&dir).unwrap();
                Self(dir)
            }
            fn path(&self) -> PathBuf { self.0.join("page") }
            fn open(&self) -> HostCreditShm { HostCreditShm::open_with_floor(&self.path(), FLOOR).unwrap() }
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.path());
                let _ = fs::remove_file(lifecycle_lock_path(&self.path()));
                let _ = fs::remove_dir(&self.0);
            }
        }

        fn reserve(ledger: &HostCreditShm, bytes: u64, headroom: u64) -> io::Result<HostCreditLease> {
            ledger.reserve_with(bytes, || Ok(FLOOR + headroom))
        }

        #[test]
        fn separate_mappings_linearize_and_release() {
            const MIB: u64 = 1 << 20;
            let tmp = Fixture::new();
            let start = Barrier::new(2);
            // Each thread independently opens the page (including initialization
            // contention). Both keep their winning lease until they've both tried.
            let leases = thread::scope(|scope| {
                let other = scope.spawn(|| {
                    let ledger = tmp.open();
                    start.wait();
                    reserve(&ledger, 200 * MIB, 266 * MIB)
                });
                let ledger = tmp.open();
                start.wait();
                let own = reserve(&ledger, 200 * MIB, 266 * MIB);
                [own, other.join().unwrap()]
            });
            assert_eq!(leases.iter().filter(|v| v.is_ok()).count(), 1);
            assert_eq!(leases.iter().find_map(|v| v.as_ref().err()).unwrap().kind(), ErrorKind::WouldBlock);
            drop(leases);
            let lease = reserve(&tmp.open(), 266 * MIB, 266 * MIB).unwrap();
            // 100 MiB has been touched and deducted from the later MemAvailable.
            lease.mark_materialized(100 * MIB).unwrap();
            assert!(reserve(&tmp.open(), 166 * MIB, 166 * MIB).is_ok());
            assert!(lease.mark_materialized(267 * MIB).is_err());
        }

        #[test]
        fn grow_checks_shared_headroom_without_consuming_another_slot() {
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let other = tmp.open();
            let leases: Vec<_> = (0..64).map(|_| reserve(&ledger, 1, 100).unwrap()).collect();
            assert!(reserve(&other, 1, 100).is_err());
            assert!(leases[0].try_grow_with(37, || Ok(FLOOR + 100)).is_err());
            assert_eq!(ledger.mapping.lock().unwrap().slots()[leases[0].idx].reserved_bytes, 1);
            leases[0].try_grow_with(36, || Ok(FLOOR + 100)).unwrap();
            assert!(leases[1].try_grow_with(1, || Ok(FLOOR + 100)).is_err());
            // 30 bytes have become resident, and the physical headroom has dropped
            // by those same bytes. The remaining reservation still protects its seven unfilled bytes.
            leases[0].mark_prefix_materialized(30).unwrap();
            assert!(leases[0].try_grow_with(1, || Ok(FLOOR + 70)).is_err());
            leases[0].try_grow_with(5, || Ok(FLOOR + 75)).unwrap();
            assert_eq!(ledger.mapping.lock().unwrap().slots()[leases[0].idx].reserved_bytes, 42);
            drop(leases);
            assert!(reserve(&other, 100, 100).is_ok());
        }

        #[test]
        fn allocating_never_expires_and_pid_reuse_is_swept() {
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let live = reserve(&ledger, 73, 100).unwrap();
            {
                let mut guard = ledger.mapping.lock().unwrap();
                let slots = guard.slots();
                slots[1] = LeaseSlot { state: IDLE_RESERVE, ..slots[live.idx] };
                slots[2] = LeaseSlot { pid_start_ticks: slots[live.idx].pid_start_ticks + 1,
                    ..slots[live.idx] };
                slots[3] = LeaseSlot { pid: 0, ..slots[live.idx] };
                slots[4] = LeaseSlot { pid: -1, ..slots[live.idx] };
                guard.sweep(Some(u64::MAX));
                assert_eq!(guard.slots()[3].state, FREE);
                assert_eq!(guard.slots()[4].state, FREE);
                assert_eq!(guard.slots()[live.idx].state, ALLOCATING);
                assert_eq!(guard.slots()[1].state, FREE);
                assert_eq!(guard.slots()[2].state, FREE);
                unsafe { (*ledger.mapping.page.as_ptr()).engram_unfilled_bytes = 7; }
            }
            assert_eq!(reserve(&ledger, 21, 100).unwrap_err().kind(), ErrorKind::WouldBlock);
            assert!(reserve(&ledger, 20, 100).is_ok());
        }

        // Re-exec the same test binary instead of allocating in a forked thread of
        // libtest. A dead mutex owner with a live unrelated lease is the hard case.
        #[test]
        fn sigkill_robust_host_credit_recovery() {
            const CHILD_PATH: &str = "DS_ROUTER_TEST_CRASH_HOST_CREDIT";
            if let Some(path) = std::env::var_os(CHILD_PATH) {
                let ledger = HostCreditShm::open_with_floor(Path::new(&path), FLOOR).unwrap();
                let _lease = reserve(&ledger, 50, 100).unwrap();
                let _held = ledger.mapping.lock().unwrap();
                unsafe { libc::raise(libc::SIGKILL); }
                panic!("SIGKILL unexpectedly returned");
            }

            let tmp = Fixture::new();
            let ledger = tmp.open();
            let live = reserve(&ledger, 40, 100).unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("sigkill_robust_host_credit_recovery").env(CHILD_PATH, tmp.path())
                .stdin(Stdio::null()).spawn().unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() { break status; }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("crash helper did not acquire mutex");
                }
                thread::sleep(Duration::from_millis(10));
            };
            assert_eq!(status.signal(), Some(libc::SIGKILL));
            let mut guard = ledger.mapping.lock().unwrap();
            assert_eq!(guard.slots()[live.idx].lease_id, live.id);
            assert_eq!(guard.slots().iter().filter(|s| s.state != FREE).count(), 1);
            drop(guard);
            // Exercises a second acquisition; missing consistent() poisons the lock.
            assert!(reserve(&ledger, 60, 100).is_ok());
            assert!(reserve(&ledger, 61, 100).is_err());
        }

        #[test]
        fn c_abi_wire_layout_and_version_guard() {
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let lease = reserve(&ledger, 987654321, 987654321).unwrap();
            let buf = fs::read(tmp.path()).unwrap();
            assert_eq!(buf.len(), SIZE);
            assert_eq!(&buf[0..8], &MAGIC.to_ne_bytes());
            assert_eq!(&buf[8..12], &1u32.to_ne_bytes());
            assert_eq!(&buf[12..16], &1u32.to_ne_bytes());
            assert_eq!(&buf[80..88], &FLOOR.to_ne_bytes());
            assert_eq!(&buf[96..104], &2u64.to_ne_bytes());
            assert_eq!(&buf[128..136], &lease.id.to_ne_bytes());
            assert_eq!(&buf[136..140], &lease.pid.to_ne_bytes());
            assert_eq!(&buf[140..144], &2u32.to_ne_bytes());
            assert_eq!(&buf[144..152], &pid_identity(lease.pid).unwrap().1.to_ne_bytes());
            assert_eq!(&buf[152..160], &987654321u64.to_ne_bytes());
            assert_eq!(&buf[176..180], &4u32.to_ne_bytes());
            drop(lease);
            drop(ledger);
            let mut incompatible = buf;
            incompatible[8..12].copy_from_slice(&3u32.to_ne_bytes());
            fs::write(tmp.path(), &incompatible).unwrap();
            assert_eq!(HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(fs::read(tmp.path()).unwrap(), incompatible);
        }

        #[test]
        fn open_rejects_unlinked_or_replaced_inode_race() {
            let tmp = Fixture::new();
            let first = tmp.open();
            drop(first);
            // Hold flock on the existing ledger while another thread calls open_with_floor;
            // unlink & replace the path before releasing flock -> open_with_floor must reject
            // attaching to the unlinked inode!
            let holder = OpenOptions::new().read(true).write(true).open(tmp.path()).unwrap();
            assert_eq!(unsafe { libc::flock(holder.as_raw_fd(), libc::LOCK_EX) }, 0);
            let p = tmp.path();
            let t = std::thread::spawn(move || HostCreditShm::open_with_floor(&p, FLOOR));
            std::thread::sleep(std::time::Duration::from_millis(80));
            fs::remove_file(tmp.path()).unwrap();
            assert_eq!(unsafe { libc::flock(holder.as_raw_fd(), libc::LOCK_UN) }, 0);
            drop(holder);
            let err = t.join().unwrap().unwrap_err();
            assert_eq!(err.kind(), ErrorKind::NotFound, "unlinked inode race must fail: {err}");
        }

        #[test]
        fn lifecycle_shared_lock_blocks_exclusive_removal_and_post_open_replacement_fails_closed() {
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let lease = ledger.reserve_slot().unwrap();
            // While ledger is attached, LOCK_SH is held on <path>.lock -> exclusive removal lock MUST fail WouldBlock!
            let lf = OpenOptions::new()
                .read(true)
                .write(true)
                .open(lifecycle_lock_path(&tmp.path()))
                .unwrap();
            assert_eq!(unsafe { libc::flock(lf.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, -1);
            assert_eq!(io::Error::last_os_error().kind(), ErrorKind::WouldBlock);

            // Even if an unmanaged caller unlinks and replaces the path after open, reserve / reserve_slot /
            // try_grow MUST fail closed instead of granting split-brain credit on the orphaned inode!
            fs::remove_file(tmp.path()).unwrap();
            fs::write(tmp.path(), vec![0u8; SIZE]).unwrap();
            assert_eq!(reserve(&ledger, 1024, 1 << 20).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(ledger.reserve_slot().unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(lease.try_grow_with(1024, || Ok(FLOOR + (1 << 20))).unwrap_err().kind(), ErrorKind::InvalidData);
            drop(lease);
            drop(ledger);

            // Once all mappings drop, exclusive cutover lock succeeds immediately!
            assert_eq!(unsafe { libc::flock(lf.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);
            assert_eq!(unsafe { libc::flock(lf.as_raw_fd(), libc::LOCK_UN) }, 0);

            // Replacing the `.lock` sidecar while a mapping is live MUST also flip is_live() false
            // and fail closed on new reservations (preventing a split lifecycle fence)!
            fs::remove_file(tmp.path()).unwrap();
            let ledger2 = tmp.open();
            assert!(ledger2.is_live());
            let lock_p = lifecycle_lock_path(&tmp.path());
            fs::remove_file(&lock_p).unwrap();
            let _ = OpenOptions::new().read(true).write(true).create(true).mode(0o600).open(&lock_p).unwrap();
            assert!(!ledger2.is_live());
            assert_eq!(reserve(&ledger2, 1024, 1 << 20).unwrap_err().kind(), ErrorKind::InvalidData);
            drop(ledger2);

            // In-place truncation preserves (dev, ino) but shrinks length to 0, AND subsequent
            // same-inode regrowth back to 4096 bytes MUST NOT restore false readiness or allow
            // same-inode reinitialization while the existing mapping remains attached!
            // Also verify background reclaimer with a queued pending release exits cleanly without SIGBUS.
            fs::remove_file(tmp.path()).unwrap();
            let ledger3 = tmp.open();
            let lease3 = ledger3.reserve_slot().unwrap();
            assert!(ledger3.is_live());
            // Enqueue a pending release and truncate to 0 before spawning reclaimer -> must exit cleanly!
            ledger3.mapping.enqueue_pending_release(lease3.idx, lease3.pid, lease3.id);
            let tf = OpenOptions::new().write(true).open(tmp.path()).unwrap();
            tf.set_len(0).unwrap();
            drop(tf);
            ledger3.mapping.spawn_reclaimer();
            let deadline = Instant::now() + Duration::from_secs(2);
            while ledger3.mapping.reclaimer_active.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "reclaimer did not exit after ledger truncation");
                thread::sleep(Duration::from_millis(10));
            }
            assert!(!ledger3.is_live());
            assert_eq!(ledger3.floor_bytes(), FLOOR);
            assert_eq!(reserve(&ledger3, 1024, 1 << 20).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(ledger3.reserve_slot().unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(lease3.try_grow_with(1024, || Ok(FLOOR + (1 << 20))).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(lease3.mark_materialized(0).unwrap_err().kind(), ErrorKind::InvalidData);
            // Regrowing the SAME inode back to 4096 bytes (zeroed) keeps ledger3 failed (both latched
            // and header check), AND another open_with_floor MUST refuse same-inode reinitialization
            // while ledger3 still holds LOCK_SH on the lifecycle sidecar!
            OpenOptions::new().write(true).open(tmp.path()).unwrap().set_len(SIZE as u64).unwrap();
            assert!(!ledger3.is_live());
            assert_eq!(
                HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap_err().kind(),
                ErrorKind::InvalidData,
                "same-inode reinit while existing mapping is attached must be rejected"
            );
            // Also verify a fresh mapping observes header erasure even if truncation+regrowth happened
            // completely BETWEEN two is_live() checks (never seeing len==0)!
            drop(lease3);
            drop(ledger3);
            fs::remove_file(tmp.path()).unwrap();
            let ledger4 = tmp.open();
            assert!(ledger4.is_live());
            {
                let f4 = OpenOptions::new().write(true).open(tmp.path()).unwrap();
                f4.set_len(0).unwrap();
                f4.set_len(SIZE as u64).unwrap();
            }
            assert!(!ledger4.is_live(), "truncate+regrowth between checks must flip is_live() false via pread header check");
            assert_eq!(reserve(&ledger4, 1024, 1 << 20).unwrap_err().kind(), ErrorKind::InvalidData);
            drop(ledger4);

            // Concurrent reservations + is_live() checks must NEVER falsely latch `lost` when
            // next_lease_id advances concurrently!
            fs::remove_file(tmp.path()).unwrap();
            let ledger_c = tmp.open();
            let go = Barrier::new(4);
            thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        go.wait();
                        for _ in 0..250 {
                            let l = ledger_c.reserve_slot().unwrap();
                            drop(l);
                        }
                    });
                }
                for _ in 0..2 {
                    scope.spawn(|| {
                        go.wait();
                        for _ in 0..500 {
                            assert!(ledger_c.is_live(), "concurrent reservation must never falsely latch lost");
                        }
                    });
                }
            });
            assert!(ledger_c.is_live());
            drop(ledger_c);
        }

        #[test]
        fn contended_lock_wait_detects_truncation_before_retry_without_sigbus() {
            // Thread 1 holds the mapped mutex so Thread 2 hits EBUSY and enters the retry loop.
            // Truncating the ledger while Thread 2 is retrying MUST fail with InvalidData on the
            // next liveness recheck BEFORE calling pthread_mutex_trylock again (zero SIGBUS).
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let held = Barrier::new(2);
            let done = Barrier::new(2);
            let t0 = std::time::Instant::now();
            thread::scope(|scope| {
                scope.spawn(|| {
                    let _guard = ledger.mapping.lock_timeout(500).unwrap();
                    held.wait();
                    done.wait();
                    // _guard drops safely even after truncation because Locked::drop checks file len.
                });
                held.wait();
                let truncate_path = tmp.path();
                scope.spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(15));
                    OpenOptions::new().write(true).open(&truncate_path).unwrap().set_len(0).unwrap();
                });
                let err = ledger.mapping.lock_timeout(2_000).err().expect("lock_timeout must fail on truncation");
                assert_eq!(err.kind(), ErrorKind::InvalidData);
                assert!(t0.elapsed() < std::time::Duration::from_millis(500), "must fail promptly on truncation, not time out");
                done.wait();
            });
            assert!(!ledger.is_live());
        }

        #[test]
        fn first_upgrade_from_legacy_without_sidecar_accepts_0600_cutover_lock_and_blocks_while_held() {
            // Simulates upgrading from legacy `main` (existing 5 GiB ledger, NO `.lock` sidecar yet):
            // 1. Cutover creates `.lock` with mode 0600 owned by router UID and acquires LOCK_EX,
            // 2. While LOCK_EX is held, preflight/open times out instead of racing unlink,
            // 3. After removing stale ledger and releasing LOCK_EX, upgraded router opens with 4 GiB cleanly!
            let tmp = Fixture::new();
            let lock_p = lifecycle_lock_path(&tmp.path());
            assert!(!lock_p.exists());
            let lock_f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&lock_p)
                .unwrap();
            assert_eq!(unsafe { libc::flock(lock_f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);
            // Release immediately after verifying mode 0600 + exclusive ownership -> upgraded router attaches!
            assert_eq!(unsafe { libc::flock(lock_f.as_raw_fd(), libc::LOCK_UN) }, 0);
            drop(lock_f);
            let floor_4g = 4096u64 << 20;
            let hc = HostCreditShm::open_with_floor_bytes(&tmp.path(), floor_4g).unwrap();
            assert_eq!(hc.floor_bytes(), floor_4g);
            // A wrong-mode (0644) sidecar MUST still be rejected fail-closed.
            drop(hc);
            fs::remove_file(&lock_p).unwrap();
            let bad_lock = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .mode(0o644)
                .open(&lock_p)
                .unwrap();
            let mut perms = bad_lock.metadata().unwrap().permissions();
            std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o644);
            fs::set_permissions(&lock_p, perms).unwrap();
            drop(bad_lock);
            assert_eq!(
                HostCreditShm::open_with_floor_bytes(&tmp.path(), floor_4g).unwrap_err().kind(),
                ErrorKind::PermissionDenied,
            );
        }

        #[test]
        fn router_restart_with_exclusive_sidecar_refuses_to_reinitialize_existing_inode_under_legacy_peer() {
            // Simulates a legacy peer that still maps `tmp.path()` WITHOUT taking `.lock`:
            // 1. Router drops its own mapping (so `.lock` is completely unlocked; restart gets LOCK_EX!).
            // 2. An out-of-band truncation shrinks the existing inode to 0 bytes (or regrows 4096 zeroed bytes).
            // 3. Both preflight_existing and open_with_floor MUST fail closed (InvalidData) and MUST NOT
            //    resize or reinitialize the pre-existing inode while the legacy peer could still map it!
            let tmp = Fixture::new();
            let first = tmp.open();
            let orig_ino = fs::symlink_metadata(tmp.path()).unwrap().ino();
            // Legacy peer holds an open fd (and conceptually mmap) without holding `.lock`.
            let _legacy_peer_fd = OpenOptions::new().read(true).write(true).open(tmp.path()).unwrap();
            drop(first);

            // Case 1: existing inode truncated to 0 bytes -> both preflight & open MUST reject and leave size 0!
            OpenOptions::new().write(true).open(tmp.path()).unwrap().set_len(0).unwrap();
            assert_eq!(HostCreditShm::preflight_existing(&tmp.path(), FLOOR).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap_err().kind(), ErrorKind::InvalidData);
            let st0 = fs::symlink_metadata(tmp.path()).unwrap();
            assert_eq!((st0.ino(), st0.len()), (orig_ino, 0), "must not resize pre-existing truncated inode");

            // Case 2: existing inode regrown to 4096 zeroed bytes (uninitialized) -> MUST reject and leave zeroed!
            OpenOptions::new().write(true).open(tmp.path()).unwrap().set_len(SIZE as u64).unwrap();
            assert_eq!(HostCreditShm::preflight_existing(&tmp.path(), FLOOR).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(fs::read(tmp.path()).unwrap(), vec![0u8; SIZE], "must not reinitialize pre-existing uninitialized inode");

            // Case 3: once fenced cutover verifies zero live holders and unlinks the stale inode,
            // creating a fresh ledger atomically publishes a NEW initialized inode!
            drop(_legacy_peer_fd);
            fs::remove_file(tmp.path()).unwrap();
            assert!(HostCreditShm::preflight_existing(&tmp.path(), FLOOR).is_ok());
            let fresh = HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap();
            assert!(fresh.is_live());
            assert_eq!(fresh.floor_bytes(), FLOOR);
            // Verify first-creator mapping in /proc/self/maps shows the EXACT canonical path
            // (never a `(deleted)` staging path) AND zero extra staging files remain in the dir!
            let fresh_meta = fs::symlink_metadata(tmp.path()).unwrap();
            let maps = fs::read_to_string("/proc/self/maps").unwrap();
            let canonical_s = tmp.path().to_string_lossy().into_owned();
            let matching_lines: Vec<&str> = maps
                .lines()
                .filter(|ln| {
                    let cols: Vec<&str> = ln.split_whitespace().collect();
                    cols.len() >= 5 && cols[4].parse::<u64>().ok() == Some(fresh_meta.ino())
                })
                .collect();
            assert!(!matching_lines.is_empty(), "expected mapping for fresh inode in /proc/self/maps");
            for ln in &matching_lines {
                assert!(!ln.contains("(deleted)"), "first-creator mapping must never appear (deleted): {ln}");
                assert!(ln.ends_with(&canonical_s), "first-creator mapping must show canonical path {canonical_s}: {ln}");
            }
            let mut entries: Vec<String> = fs::read_dir(&tmp.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            entries.sort();
            assert_eq!(entries, vec!["page".to_string(), "page.lock".to_string()]);
        }

        #[test]
        fn waiting_opener_retries_creator_election_after_transient_shared_lock_or_dead_creator() {
            // Simulates a waiter losing initial LOCK_EX to a transient LOCK_SH holder (or a creator
            // that dies before linkat) while `path` is absent: once the transient holder releases
            // its lock, open_with_floor retries creator election, acquires LOCK_EX, and publishes!
            let tmp = Fixture::new();
            let lock_p = lifecycle_lock_path(&tmp.path());
            let transient = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&lock_p)
                .unwrap();
            assert_eq!(unsafe { libc::flock(transient.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) }, 0);
            let p = tmp.path();
            let opener = thread::spawn(move || HostCreditShm::open_with_floor(&p, FLOOR));
            thread::sleep(Duration::from_millis(50));
            assert_eq!(unsafe { libc::flock(transient.as_raw_fd(), libc::LOCK_UN) }, 0);
            drop(transient);
            let hc = opener.join().unwrap().unwrap();
            assert!(hc.is_live());
            assert_eq!(hc.floor_bytes(), FLOOR);
        }

        #[test]
        fn enotrecoverable_mutex_latches_lost_and_blocks_reattach() {
            // Re-exec child that acquires the robust mutex and dies via SIGKILL -> parent
            // manually acquires EOWNERDEAD and unlocks WITHOUT pthread_mutex_consistent,
            // leaving the kernel robust mutex permanently ENOTRECOVERABLE.
            // Both live reservations (latching is_live() == false so /readiness flips 503) AND
            // fresh open_with_floor MUST reject the poisoned ledger with InvalidData!
            const CHILD_ENV: &str = "DS_ROUTER_TEST_POISON_MUTEX";
            if let Some(path) = std::env::var_os(CHILD_ENV) {
                let ledger = HostCreditShm::open_with_floor(Path::new(&path), FLOOR).unwrap();
                let _held = ledger.mapping.lock().unwrap();
                unsafe { libc::raise(libc::SIGKILL); }
                panic!("SIGKILL unexpectedly returned");
            }
            let tmp = Fixture::new();
            let ledger = tmp.open();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("enotrecoverable_mutex_latches_lost_and_blocks_reattach")
                .env(CHILD_ENV, tmp.path())
                .stdin(Stdio::null())
                .spawn()
                .unwrap();
            let status = child.wait().unwrap();
            assert_eq!(status.signal(), Some(libc::SIGKILL));
            // Acquire EOWNERDEAD directly via libc and unlock WITHOUT consistent() -> ENOTRECOVERABLE!
            let rc = unsafe { libc::pthread_mutex_trylock(ledger.mapping.mutex()) };
            assert_eq!(rc, libc::EOWNERDEAD);
            assert_eq!(unsafe { libc::pthread_mutex_unlock(ledger.mapping.mutex()) }, 0);
            // Live mapping detects ENOTRECOVERABLE and latches is_live() == false!
            assert_eq!(ledger.reserve_slot().unwrap_err().kind(), ErrorKind::InvalidData);
            assert!(!ledger.is_live(), "ENOTRECOVERABLE must latch lost so /readiness flips 503");
            // Both preflight_existing and fresh open_with_floor MUST ALSO reject the poisoned ledger immediately!
            assert_eq!(
                HostCreditShm::preflight_existing(&tmp.path(), FLOOR).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            assert_eq!(
                HostCreditShm::open_with_floor(&tmp.path(), FLOOR).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
        }

        #[test]
        fn post_open_chmod_permissive_latches_lost() {
            use std::os::unix::fs::PermissionsExt;
            let tmp = Fixture::new();
            let ledger = tmp.open();
            assert!(ledger.is_live());
            fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o666)).unwrap();
            assert_eq!(ledger.reserve_slot().unwrap_err().kind(), ErrorKind::PermissionDenied);
            assert!(!ledger.is_live(), "permissive mode drift must latch lost so /readiness flips 503");
        }

        #[test]
        fn preflight_retries_briefly_during_legacy_creator_init_gap() {
            let tmp = Fixture::new();
            let p = tmp.path();
            // Simulate a healthy legacy creator that exposes a 0-byte 0600 file before taking
            // its initialization flock, then populates the valid initialized page ~60ms later.
            let stub = OpenOptions::new().create_new(true).read(true).write(true).mode(0o600).open(&p).unwrap();
            drop(stub);
            let p_bg = p.clone();
            let creator = thread::spawn(move || {
                thread::sleep(Duration::from_millis(60));
                let f = OpenOptions::new().read(true).write(true).open(&p_bg).unwrap();
                let _g = acquire_init_flock(&f).unwrap();
                f.set_len(SIZE as u64).unwrap();
                let ptr = unsafe {
                    libc::mmap(std::ptr::null_mut(), SIZE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, f.as_raw_fd(), 0)
                };
                assert_ne!(ptr, libc::MAP_FAILED);
                let _mg = MmapGuard(NonNull::new(ptr.cast()).unwrap());
                unsafe { initialize_unpublished_page(ptr.cast(), FLOOR).unwrap(); }
            });
            HostCreditShm::preflight_existing(&p, FLOOR).expect("preflight must wait out brief legacy init gap");
            creator.join().unwrap();
            let attached = HostCreditShm::open_with_floor(&p, FLOOR).unwrap();
            assert!(attached.is_live());
        }

        #[test]
        fn preflight_legacy_init_gap_deadline_bounds_lock_contention() {
            let tmp = Fixture::new();
            let p = tmp.path();
            // Create a 0-byte 0600 stub, let preflight observe the legacy gap and enter its
            // 500ms retry window, then hold LOCK_EX across the deadline (1.4s): preflight MUST
            // fail closed with TimedOut near the 500ms deadline instead of blocking 5s!
            let stub = OpenOptions::new().create_new(true).read(true).write(true).mode(0o600).open(&p).unwrap();
            drop(stub);
            let p_bg = p.clone();
            let holder = thread::spawn(move || {
                thread::sleep(Duration::from_millis(30));
                let f = OpenOptions::new().read(true).write(true).open(&p_bg).unwrap();
                let _g = acquire_init_flock(&f).unwrap();
                thread::sleep(Duration::from_millis(1400));
            });
            let t0 = Instant::now();
            let err = HostCreditShm::preflight_existing(&p, FLOOR).unwrap_err();
            let elapsed = t0.elapsed();
            assert_eq!(err.kind(), ErrorKind::TimedOut, "expected TimedOut, got {err:?}");
            assert!(
                elapsed < Duration::from_millis(1100),
                "legacy gap deadline must bound lock contention (~500ms), took {elapsed:?}"
            );
            holder.join().unwrap();
        }

        #[test]
        fn default_4096_mib_floor_interoperates_in_both_init_orders_and_env_override() {
            const FLOOR_CHILD_ENV: &str = "DS_ROUTER_TEST_FLOOR_ENV_OVERRIDE";
            if let Some(expected_str) = std::env::var_os(FLOOR_CHILD_ENV) {
                let expected: u64 = expected_str.to_str().unwrap().parse().unwrap();
                assert_eq!(HostCreditShm::configured_floor_bytes().unwrap(), expected);
                return;
            }
            const FRONT_DEFAULT_FLOOR: u64 = 4096 << 20;
            const ROLE_HTTP_BODY: u32 = 103;
            const MIB: u64 = 1 << 20;
            assert_eq!(FLOOR, FRONT_DEFAULT_FLOOR);

            // Order 1: router initializes first with default 4096 MiB floor; peer attaches same inode
            // and verifies ABI v1 header bytes match `front/src/host_credit.rs` (4096 << 20).
            let tmp_router_first = Fixture::new();
            let router_led = HostCreditShm::open_with_floor_bytes(&tmp_router_first.path(), FLOOR).unwrap();
            assert_eq!(router_led.floor_bytes(), FRONT_DEFAULT_FLOOR);
            let raw_buf = fs::read(tmp_router_first.path()).unwrap();
            assert_eq!(raw_buf.len(), SIZE);
            assert_eq!(&raw_buf[0..8], &MAGIC.to_ne_bytes());
            assert_eq!(&raw_buf[8..12], &1u32.to_ne_bytes());
            assert_eq!(&raw_buf[12..16], &1u32.to_ne_bytes());
            assert_eq!(&raw_buf[80..88], &FRONT_DEFAULT_FLOOR.to_ne_bytes());
            let r_lease = router_led.reserve_with(128 * MIB, || Ok(FRONT_DEFAULT_FLOOR + 200 * MIB)).unwrap();
            let peer_led = HostCreditShm::open_with_floor_bytes(&tmp_router_first.path(), FRONT_DEFAULT_FLOOR).unwrap();
            // Peer observes router's 128 MiB reservation on the same inode (only 72 MiB left).
            assert_eq!(
                peer_led.reserve_with(80 * MIB, || Ok(FRONT_DEFAULT_FLOOR + 200 * MIB)).unwrap_err().kind(),
                ErrorKind::WouldBlock
            );
            assert!(peer_led.reserve_with(72 * MIB, || Ok(FRONT_DEFAULT_FLOOR + 200 * MIB)).is_ok());
            drop(r_lease);
            drop(peer_led);
            drop(router_led);

            // Order 2: frontend initializes a 4096 MiB ABI v1 ledger first (without `.lock` sidecar)
            // and holds an active `ROLE_HTTP_BODY (103)` reservation; router preflights & attaches
            // cleanly and accounts for the frontend's reservation against the 4096 MiB floor.
            let tmp_front_first = Fixture::new();
            let front_path = tmp_front_first.path();
            {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&front_path)
                    .unwrap();
                f.set_len(SIZE as u64).unwrap();
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        SIZE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        f.as_raw_fd(),
                        0,
                    )
                };
                assert_ne!(ptr, libc::MAP_FAILED);
                let _mg = MmapGuard(NonNull::new(ptr.cast()).unwrap());
                unsafe {
                    initialize_unpublished_page(ptr.cast(), FRONT_DEFAULT_FLOOR).unwrap();
                    let page: *mut Page = ptr.cast();
                    let my_pid = std::process::id() as i32;
                    let (_, my_ticks) = pid_identity(my_pid).unwrap();
                    (*page).slots[0] = LeaseSlot {
                        lease_id: 1,
                        pid: my_pid,
                        state: ALLOCATING,
                        pid_start_ticks: my_ticks,
                        reserved_bytes: 150 * MIB,
                        materialized_bytes: 20 * MIB, // 130 MiB unfilled
                        created_mono_ns: mono_ns().unwrap(),
                        role: ROLE_HTTP_BODY,
                        pad: 0,
                    };
                    (*page).next_lease_id = 2;
                }
            }
            HostCreditShm::preflight_existing(&front_path, FLOOR).unwrap();
            let attached = HostCreditShm::open_with_floor_bytes(&front_path, FLOOR).unwrap();
            assert_eq!(attached.floor_bytes(), FRONT_DEFAULT_FLOOR);
            // Available = floor + 200 MiB; frontend holds 130 MiB unfilled -> 70 MiB left for router.
            assert_eq!(
                attached.reserve_with(71 * MIB, || Ok(FRONT_DEFAULT_FLOOR + 200 * MIB)).unwrap_err().kind(),
                ErrorKind::WouldBlock
            );
            assert!(attached.reserve_with(70 * MIB, || Ok(FRONT_DEFAULT_FLOOR + 200 * MIB)).is_ok());

            // Explicit `DS41_HOST_CREDIT_FLOOR_MIB` override prioritized over `DSGB10_HOST_CREDIT_FLOOR_MIB`
            // (re-exec isolated so env vars never race sibling tests).
            for (ds41, dsgb10, expected) in [
                (None, None, FRONT_DEFAULT_FLOOR),
                (Some("3072"), Some("5120"), 3072u64 << 20),
                (Some(""), Some("5120"), 5120u64 << 20),
                (None, Some("2048"), 2048u64 << 20),
            ] {
                let mut cmd = Command::new(std::env::current_exe().unwrap());
                cmd.args([
                    "--exact",
                    "host_credit::linux::tests::default_4096_mib_floor_interoperates_in_both_init_orders_and_env_override",
                ])
                .env(FLOOR_CHILD_ENV, expected.to_string())
                .env_remove("DS41_HOST_CREDIT_FLOOR_MIB")
                .env_remove("DSGB10_HOST_CREDIT_FLOOR_MIB")
                .stdin(Stdio::null());
                if let Some(v) = ds41 {
                    cmd.env("DS41_HOST_CREDIT_FLOOR_MIB", v);
                }
                if let Some(v) = dsgb10 {
                    cmd.env("DSGB10_HOST_CREDIT_FLOOR_MIB", v);
                }
                let st = cmd.status().unwrap();
                assert!(st.success(), "child floor check failed for ds41={ds41:?} dsgb10={dsgb10:?}");
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod unsupported {
    use std::{io, path::Path};

    #[derive(Clone, Debug)]
    pub struct HostCreditShm(());
    #[derive(Debug)]
    pub struct HostCreditLease(());

    fn unsupported() -> io::Error {
        io::Error::new(io::ErrorKind::Unsupported, "host credit requires Linux robust pthread mutexes")
    }
    impl HostCreditShm {
        pub fn configured_floor_bytes() -> io::Result<u64> { Err(unsupported()) }
        pub fn preflight_existing(_: &Path, _: u64) -> io::Result<()> { Err(unsupported()) }
        pub fn open(_: &Path) -> io::Result<Self> { Err(unsupported()) }
        pub fn open_with_floor_bytes(_: &Path, _: u64) -> io::Result<Self> { Err(unsupported()) }
        pub fn floor_bytes(&self) -> u64 { 0 }
        pub fn is_live(&self) -> bool { true }
        pub fn reserve(&self, _: u64) -> io::Result<HostCreditLease> { Err(unsupported()) }
        pub fn reserve_slot(&self) -> io::Result<HostCreditLease> { Err(unsupported()) }
    }
    impl HostCreditLease {
        pub fn try_grow(&self, _: u64) -> io::Result<()> { Err(unsupported()) }
        pub fn mark_prefix_materialized(&self, _: u64) -> io::Result<()> { Err(unsupported()) }
        pub fn mark_materialized(&self, _: u64) -> io::Result<()> { Err(unsupported()) }
    }
}
#[cfg(not(target_os = "linux"))]
pub use unsupported::{HostCreditLease, HostCreditShm};

#[cfg(test)]
mod env_resolution_tests {
    use super::*;
    use std::ffi::OsString;
    use std::path::PathBuf;

    fn os(s: &str) -> Option<OsString> {
        Some(OsString::from(s))
    }

    #[test]
    fn shm_env_resolution_matches_frontend_precedence_and_booleans() {
        assert_eq!(resolve_shm_env_values(None, None), EnvHostCreditShm::Unset);
        assert_eq!(resolve_shm_env_values(os(""), os("")), EnvHostCreditShm::Unset);

        // DS41_HOST_CREDIT_SHM takes precedence over DSGB10_HOST_CREDIT_SHM.
        assert_eq!(
            resolve_shm_env_values(os("/dev/shm/ds41.shm"), os("/dev/shm/legacy.shm")),
            EnvHostCreditShm::Path(PathBuf::from("/dev/shm/ds41.shm"))
        );
        // Empty DS41_HOST_CREDIT_SHM falls back to DSGB10_HOST_CREDIT_SHM.
        assert_eq!(
            resolve_shm_env_values(os(""), os("/dev/shm/legacy.shm")),
            EnvHostCreditShm::Path(PathBuf::from("/dev/shm/legacy.shm"))
        );
        assert_eq!(
            resolve_shm_env_values(None, os("/dev/shm/legacy.shm")),
            EnvHostCreditShm::Path(PathBuf::from("/dev/shm/legacy.shm"))
        );

        // Boolean disable values (including whitespace trim and overriding legacy path).
        for off in ["0", "off", "OFF", "false", "FALSE", " off "] {
            assert_eq!(
                resolve_shm_env_values(os(off), os("/dev/shm/legacy.shm")),
                EnvHostCreditShm::Disabled,
                "DS41={off:?}"
            );
            assert_eq!(
                resolve_shm_env_values(None, os(off)),
                EnvHostCreditShm::Disabled,
                "DSGB10={off:?}"
            );
        }

        // Boolean enable values select default `/dev/shm/dsgb10-mem-credit.shm`.
        for on in ["1", "on", "ON", "true", "TRUE", " true "] {
            assert_eq!(
                resolve_shm_env_values(os(on), os("/dev/shm/legacy.shm")),
                EnvHostCreditShm::EnabledDefault,
                "DS41={on:?}"
            );
            assert_eq!(
                resolve_shm_env_values(None, os(on)),
                EnvHostCreditShm::EnabledDefault,
                "DSGB10={on:?}"
            );
        }
    }

    #[test]
    fn host_credit_config_cli_and_env_precedence() {
        let def = PathBuf::from(DEFAULT_PATH);
        let custom = PathBuf::from("/dev/shm/custom-credit.shm");

        // Unset env follows platform default unless CLI overrides.
        assert_eq!(
            resolve_host_credit_config(None, None, EnvHostCreditShm::Unset, true),
            (true, def.clone())
        );
        assert_eq!(
            resolve_host_credit_config(None, None, EnvHostCreditShm::Unset, false),
            (false, def.clone())
        );

        // Env disable turns off host credit unless CLI `--host-credit-enabled=true` overrides.
        assert_eq!(
            resolve_host_credit_config(None, None, EnvHostCreditShm::Disabled, true),
            (false, def.clone())
        );
        assert_eq!(
            resolve_host_credit_config(Some(true), None, EnvHostCreditShm::Disabled, true),
            (true, def.clone())
        );

        // Env enable keeps default path and enables unless CLI `--host-credit-enabled=false` overrides.
        assert_eq!(
            resolve_host_credit_config(None, None, EnvHostCreditShm::EnabledDefault, true),
            (true, def.clone())
        );
        assert_eq!(
            resolve_host_credit_config(Some(false), None, EnvHostCreditShm::EnabledDefault, true),
            (false, def.clone())
        );

        // Custom env path preserves enabled default; CLI `--host-credit-shm` overrides env path and env disable.
        assert_eq!(
            resolve_host_credit_config(None, None, EnvHostCreditShm::Path(custom.clone()), true),
            (true, custom.clone())
        );
        assert_eq!(
            resolve_host_credit_config(None, Some("/dev/shm/cli.shm"), EnvHostCreditShm::Path(custom), true),
            (true, PathBuf::from("/dev/shm/cli.shm"))
        );
        assert_eq!(
            resolve_host_credit_config(None, Some("/dev/shm/cli.shm"), EnvHostCreditShm::Disabled, true),
            (true, PathBuf::from("/dev/shm/cli.shm"))
        );
        assert_eq!(
            resolve_host_credit_config(Some(false), Some("/dev/shm/cli.shm"), EnvHostCreditShm::EnabledDefault, true),
            (false, PathBuf::from("/dev/shm/cli.shm"))
        );
    }

    #[test]
    fn floor_env_resolution_defaults_to_4096_mib_and_prioritizes_ds41() {
        assert_eq!(DEFAULT_FLOOR_BYTES, 4096 << 20);
        assert_eq!(resolve_floor_bytes_from_values(None, None).unwrap(), 4096 << 20);
        assert_eq!(resolve_floor_bytes_from_values(os(""), os("")).unwrap(), 4096 << 20);
        assert_eq!(
            resolve_floor_bytes_from_values(os("3072"), os("5120")).unwrap(),
            3072 << 20
        );
        assert_eq!(
            resolve_floor_bytes_from_values(os(""), os("5120")).unwrap(),
            5120 << 20
        );
        assert_eq!(
            resolve_floor_bytes_from_values(None, os(" 4096 ")).unwrap(),
            4096 << 20
        );
        // Zero MiB is rejected identically to front/src/host_credit.rs (and does not fall back).
        assert_eq!(
            resolve_floor_bytes_from_values(os("0"), None).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            resolve_floor_bytes_from_values(os(" 0 "), None).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            resolve_floor_bytes_from_values(os("0"), os("4096")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            resolve_floor_bytes_from_values(None, os("0")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        // Invalid or overflowing DS41 fails closed rather than silently falling back to DSGB10.
        assert!(resolve_floor_bytes_from_values(os("bad"), os("4096")).is_err());
        assert!(resolve_floor_bytes_from_values(os("-1"), None).is_err());
        assert!(resolve_floor_bytes_from_values(os("   "), os("4096")).is_err());
        assert!(resolve_floor_bytes_from_values(os("18446744073709551615"), os("4096")).is_err());
    }
}
