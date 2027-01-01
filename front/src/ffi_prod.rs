//! Entry points of the engine that the production frontend uses and upstream's library does not have. Each one is optional:
//! it is looked up when the library is loaded, and without it the frontend leaves out what needs it. The structs are those
//! of the production library (`include/ds41_fast.h` there, ABI 4 of that line), so the engine can take them over as they are.

use super::*;

#[cfg(test)]
pub const DS41_RANK_MEM_MISSING: u32 = 0;
pub const DS41_RANK_MEM_OK: u32 = 1;
pub const DS41_RANK_MEM_BUSY: u32 = 2;
pub const DS41_RANK_MEM_TIMEOUT: u32 = 3;
pub const DS41_RANK_MEM_DEAD: u32 = 4;
pub const DS41_RANK_MEM_FAULTED: u32 = 5;
pub const DS41_SCHED_SWITCHES_VERSION: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41ClusterMemV2 {
    pub engine_gen: u64,
    pub sample_gen: u64,
    pub avail_mib: [u64; 4],
    pub credit_mib: [i64; 4],
    pub sampled_mono_ns: [u64; 4],
    pub sampled_unix_ms: [u64; 4],
    pub rank_status: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41RuntimeStats {
    pub engine_gen: u64,
    pub prefill_rem_tokens: u64,
    pub disk_tier_used_bytes: u64,
    pub vision_roce_dir0_bytes: u64,
    pub vision_roce_dir1_bytes: u64,
    pub vision_tcp_bytes: u64,
    pub active_decode_reqs: u32,
    pub disk_tier_active: u32,
    pub fault_latch: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41SchedSwitches {
    pub version: u32,
    pub struct_size: u32,
    pub early_done: u8,
    pub late_pause: u8,
    pub pf_merge_held: u8,
    pub nested_prefill_enabled: u8,
    pub copy_spec: u8,
    pub slice_enabled: u8,
    pub reuse_exact: u8,
    pub reserved0: u8,
    pub admit_k: i32,
    pub admit_ms: i32,
    pub pf_yield_new: i32,
    pub pf_merge: i32,
    pub prefill_slice_tokens: i32,
    pub max_slots: u32,
    pub bgate_a: f64,
    pub bgate_b: f64,
    pub pf_yield_ms: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Ds41ClusterIdentity {
    pub startup_digest: u64,
    pub deploy_generation: u64,
    pub engine_gen: u64,
    pub receipt_seq: u64,
    pub world_size: u32,
    pub rank: u32,
    pub startup_nonce_digest: [u8; 32],
    pub instance_nonce: [u8; 16],
    pub deploy_tx_id: [c_char; 128],
}
impl Default for Ds41ClusterIdentity {
    fn default() -> Self {
        Self {
            startup_digest: 0,
            deploy_generation: 0,
            engine_gen: 0,
            receipt_seq: 0,
            world_size: 0,
            rank: 0,
            startup_nonce_digest: [0u8; 32],
            instance_nonce: [0u8; 16],
            deploy_tx_id: [0; 128],
        }
    }
}
impl Ds41ClusterIdentity {
    pub fn deploy_tx_id_str(&self) -> String {
        let bytes: Vec<u8> = self
            .deploy_tx_id
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Ds41ClusterMemV2>() == 160);
    assert!(offset_of!(Ds41ClusterMemV2, sampled_mono_ns) == 80);
    assert!(offset_of!(Ds41ClusterMemV2, sampled_unix_ms) == 112);
    assert!(offset_of!(Ds41ClusterMemV2, rank_status) == 144);
    assert!(size_of::<Ds41RuntimeStats>() == 64);
    assert!(offset_of!(Ds41RuntimeStats, vision_roce_dir0_bytes) == 24);
    assert!(offset_of!(Ds41RuntimeStats, vision_roce_dir1_bytes) == 32);
    assert!(offset_of!(Ds41RuntimeStats, fault_latch) == 56);
    assert!(size_of::<Ds41SchedSwitches>() == 64);
    assert!(offset_of!(Ds41SchedSwitches, pf_yield_ms) == 56);
    assert!(size_of::<Ds41ClusterIdentity>() == 216);
    assert!(offset_of!(Ds41ClusterIdentity, startup_nonce_digest) == 40);
    assert!(offset_of!(Ds41ClusterIdentity, deploy_tx_id) == 88);
};

/// What `ds41_engine_cluster_mem_mib` wrote (optional symbol): one entry per rank, sizes in MiB.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterMem {
    pub avail_mib: [u64; 4],
    pub credit_mib: [i64; 4],
    /// How old each sample was at the call, by the engine's monotonic clock.
    pub age_ms: [u64; 4],
    /// The name of each sample, for the router. 0 = the engine has no sample of that rank.
    pub sampled_unix_ms: [u64; 4],
}

/// `ds41_mock_cluster_mem_t` of src/mock_engine.cpp.
#[cfg(test)]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MockClusterMem {
    pub status: i32,
    /// 1: as a rank that is sampled all the time: the time written is the clock at the call less
    /// `age_ms[r]`, and `sampled_unix_ms` is not used (`u64::MAX` in `age_ms[r]`: no sample).
    pub live: u32,
    pub sleep_ms: u32,
    pub reserved: u32,
    pub avail_mib: [u64; 4],
    pub credit_mib: [i64; 4],
    pub age_ms: [u64; 4],
    pub sampled_unix_ms: [u64; 4],
}

/// `ds41_mock_cluster_mem_calls_t` of src/mock_engine.cpp.
#[cfg(test)]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MockClusterMemCalls {
    pub total: u64,
    /// By another thread than the one that last called `ds41_engine_step`.
    pub off_step_thread: u64,
    /// While a request was active.
    pub with_requests: u64,
    /// The shortest time from the return of one call to the entry of the next (`u64::MAX`: fewer
    /// than two calls).
    pub min_gap_us: u64,
}

type FnClusterMem = unsafe extern "C" fn(*const c_void, *mut u64, *mut i64, *mut u64, *mut u64) -> i32;
type FnRead<T> = unsafe extern "C" fn(*const c_void, *mut T) -> i32;
type FnVerifyClusterRelease = unsafe extern "C" fn(*mut c_void, u64, *const u8, u32) -> i32;

#[derive(Default)]
pub struct ProdFns {
    cluster_mem: Option<FnClusterMem>,
    cluster_mem_v2: Option<FnRead<Ds41ClusterMemV2>>,
    runtime_stats: Option<FnRead<Ds41RuntimeStats>>,
    cluster_identity: Option<FnRead<Ds41ClusterIdentity>>,
    sched_switches: Option<FnRead<Ds41SchedSwitches>>,
    verify_cluster_release: Option<FnVerifyClusterRelease>,
    math_prov_sig: Option<unsafe extern "C" fn(*const c_void) -> u64>,
    /// The memory of the ranks as the load endpoint reports it (`xs_contract.rs`).
    pub xs_mem: OnceLock<Arc<crate::xs_contract::EngineMem>>,
}

impl ProdFns {
    /// `sym` finds a function of the loaded library, null if it is not there.
    ///
    /// # Safety
    /// What it returns has to be the function of that name in `ds41_fast.h`.
    pub unsafe fn find(sym: impl Fn(&std::ffi::CStr) -> *mut c_void) -> Self {
        use std::mem::transmute;
        // An Option of a function pointer has the size of the pointer, and null is None.
        Self {
            cluster_mem: transmute::<*mut c_void, Option<FnClusterMem>>(sym(c"ds41_engine_cluster_mem_mib")),
            cluster_mem_v2: transmute::<*mut c_void, Option<FnRead<Ds41ClusterMemV2>>>(sym(c"ds41_engine_cluster_mem_v2")),
            runtime_stats: transmute::<*mut c_void, Option<FnRead<Ds41RuntimeStats>>>(sym(c"ds41_engine_runtime_stats")),
            cluster_identity: transmute::<*mut c_void, Option<FnRead<Ds41ClusterIdentity>>>(sym(c"ds41_engine_cluster_identity")),
            sched_switches: transmute::<*mut c_void, Option<FnRead<Ds41SchedSwitches>>>(sym(c"ds41_engine_sched_switches")),
            verify_cluster_release: transmute::<*mut c_void, Option<FnVerifyClusterRelease>>(sym(c"ds41_engine_verify_cluster_release")),
            math_prov_sig: transmute::<*mut c_void, Option<unsafe extern "C" fn(*const c_void) -> u64>>(sym(c"ds41_engine_math_prov_sig")),
            xs_mem: OnceLock::new(),
        }
    }

    /// The names the load report and the admin socket would like to have and the library lacks.
    pub fn missing(&self) -> Vec<&'static str> {
        [
            ("ds41_engine_cluster_mem_v2", self.cluster_mem_v2.is_none() && self.cluster_mem.is_none()),
            ("ds41_engine_runtime_stats", self.runtime_stats.is_none()),
            ("ds41_engine_cluster_identity", self.cluster_identity.is_none()),
            ("ds41_engine_verify_cluster_release", self.verify_cluster_release.is_none()),
            ("ds41_engine_sched_switches", self.sched_switches.is_none()),
        ]
        .into_iter()
        .filter_map(|(name, missing)| missing.then_some(name))
        .collect()
    }
}

impl LoadedEngine {
    fn read<T: Default>(&self, f: Option<FnRead<T>>) -> Result<T, i32> {
        let Some(f) = f else { return Err(DS41_ERR_NOT_FOUND) };
        let mut out = T::default();
        match unsafe { f(self.eng, &mut out) } {
            DS41_OK => Ok(out),
            rc => Err(rc),
        }
    }

    /// 0: the stock arithmetic, also of a library that does not say.
    pub fn math_prov_sig(&self) -> u64 {
        self.prod.math_prov_sig.map_or(0, |f| unsafe { f(self.eng) })
    }

    pub fn cluster_mem_v2(&self) -> Result<Ds41ClusterMemV2, i32> {
        self.read(self.prod.cluster_mem_v2)
    }

    /// Answers of a test in the place of those of the library.
    #[cfg(test)]
    pub fn answer_with(&mut self, stats: FnRead<Ds41RuntimeStats>, rdp: super::FnRdpInfo) {
        self.prod.runtime_stats = Some(stats);
        self.fn_rdp_info = Some(rdp);
    }

    pub fn has_runtime_stats(&self) -> bool {
        self.prod.runtime_stats.is_some()
    }

    pub fn runtime_stats(&self) -> Result<Ds41RuntimeStats, i32> {
        self.read(self.prod.runtime_stats)
    }

    pub fn cluster_identity(&self) -> Result<Ds41ClusterIdentity, i32> {
        self.read(self.prod.cluster_identity)
    }

    pub fn sched_switches(&self) -> Result<Ds41SchedSwitches, i32> {
        self.read(self.prod.sched_switches).and_then(|s| {
            if s.version == DS41_SCHED_SWITCHES_VERSION
                && (s.struct_size as usize) == std::mem::size_of::<Ds41SchedSwitches>()
            {
                Ok(s)
            } else {
                Err(DS41_ERR_ABI_MISMATCH)
            }
        })
    }

    pub fn verify_cluster_release(&self, expected_generation: u64, expected_nonce_digest: &[u8; 32], timeout_ms: u32) -> i32 {
        match self.prod.verify_cluster_release {
            Some(f) => unsafe { f(self.eng, expected_generation, expected_nonce_digest.as_ptr(), timeout_ms) },
            None => DS41_ERR_NOT_FOUND,
        }
    }

    /// `ds41_engine_cluster_mem_mib`. `None`: the library does not have the symbol. `Err(rc)`: the
    /// engine's status when it is not DS41_OK. The engine's contract (include/ds41_fast.h) allows
    /// this call once at startup, before the first step, by the thread that created the engine, and
    /// after that only by the thread that calls `step` or `step_early`, between steps; never two
    /// at a time.
    pub fn cluster_mem_mib(&self) -> Option<Result<ClusterMem, i32>> {
        let f = self.prod.cluster_mem?;
        // Zeroed first: a rank the engine did not write has no sample.
        let mut m = ClusterMem::default();
        let rc = unsafe {
            f(
                self.eng,
                m.avail_mib.as_mut_ptr(),
                m.credit_mib.as_mut_ptr(),
                m.age_ms.as_mut_ptr(),
                m.sampled_unix_ms.as_mut_ptr(),
            )
        };
        Some(if rc == DS41_OK { Ok(m) } else { Err(rc) })
    }

    /// Hook of the mock library: sets what `ds41_engine_cluster_mem_mib` answers (`None` leaves it),
    /// and returns how the engine was asked so far.
    #[cfg(test)]
    pub fn mock_cluster_mem(&self, set: Option<&MockClusterMem>) -> MockClusterMemCalls {
        type FnMock = unsafe extern "C" fn(*mut c_void, *const MockClusterMem, *mut MockClusterMemCalls) -> i32;
        let mut calls = MockClusterMemCalls::default();
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_cluster_mem".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            let set = set.map_or(std::ptr::null(), |s| s as *const MockClusterMem);
            assert_eq!(std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, set, &mut calls), DS41_OK);
        }
        calls
    }

    /// As a library that does not export `ds41_engine_cluster_mem_mib`.
    #[cfg(test)]
    pub fn forget_cluster_mem(&mut self) {
        self.prod.cluster_mem = None;
    }

    /// As a library whose `ds41_engine_idle_tick` is `tick` (the mock library has none).
    #[cfg(test)]
    pub fn fake_idle_tick(&mut self, tick: unsafe extern "C" fn(*mut c_void, *mut u32) -> i32) {
        self.fn_idle_tick = Some(tick);
    }
}
