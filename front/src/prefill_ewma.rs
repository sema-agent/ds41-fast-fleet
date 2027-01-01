//! How fast this ring computes a new prompt, as `/health/load` reports it to the router (`ewma_prefill_us_per_ktok` and its
//! counters). Moved out of the production frontend's main.rs unchanged; the driver thread feeds it.

use crate::ffi;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Atomic snapshot of prefill EWMA value and observability counters exposed via `/health/load`.
///
/// Accounting semantics:
/// - `accepted_samples`: Solo calibration samples and qualifying concurrent slow confirmations
///   that updated or renewed the published EWMA.
/// - `rejected_samples`: observed first-token samples discarded by eligibility/plausibility gates
///   (pre-token cancellations removed via `remove()`/`clear()` never form a sample and are excluded).
/// - `stale_resets`: TTL expirations and concurrent fast-recovery clears that reset published EWMA to `0`.
/// - `last_sample_at`: monotonic timestamp of the most recent accepted sample/renewal backing the
///   currently published non-zero `ewma_us_per_ktok` (`None` iff `ewma_us_per_ktok == 0`).
/// - `expires_at`: monotonic deadline at which the currently published non-zero `ewma_us_per_ktok`
///   expires (minimum of the 180s/1800s TTL and the 600s elevated renewal hard cap), enforced
///   independently by `/health/load` even while the driver thread is busy in a long native call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EwmaTelemetry {
    pub ewma_us_per_ktok: u64,
    pub accepted_samples: u64,
    pub rejected_samples: u64,
    pub stale_resets: u64,
    /// Monotonic timestamp of the sample/renewal backing the active non-zero `ewma_us_per_ktok`.
    /// Always `Some(_)` iff `ewma_us_per_ktok > 0`, and `None` iff `ewma_us_per_ktok == 0`.
    pub last_sample_at: Option<Instant>,
    /// Monotonic expiry deadline for the published non-zero `ewma_us_per_ktok`, enforced on read.
    pub expires_at: Option<Instant>,
}

impl EwmaTelemetry {
    /// Returns `(effective_ewma_us_per_ktok, effective_sample_age_s)` at `now`, enforcing
    /// `expires_at` independently of driver-loop cadence so published recovery never exceeds
    /// 180s / 600s / 1800s even during a long native `engine.step()` or `prompt_logprobs()` call.
    pub(crate) fn effective_at(&self, now: Instant) -> (u64, Option<u64>) {
        if self.ewma_us_per_ktok == 0 || self.expires_at.is_some_and(|exp| now >= exp) {
            return (0, None);
        }
        let age_s = self
            .last_sample_at
            .map(|ts| now.saturating_duration_since(ts).as_secs());
        (self.ewma_us_per_ktok, age_s)
    }
}

/// Thread-safe holder for `EwmaTelemetry` so `/health/load` observes a consistent snapshot
/// without tearing between `ewma_prefill_us_per_ktok`, counters, and sample age.
#[derive(Debug, Default)]
pub(crate) struct EwmaState {
    inner: Mutex<EwmaTelemetry>,
}

impl EwmaState {
    pub(crate) fn snapshot(&self) -> EwmaTelemetry {
        *self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn ewma_us_per_ktok(&self) -> u64 {
        self.snapshot().ewma_us_per_ktok
    }

    fn store(&self, snap: EwmaTelemetry) {
        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) = snap;
    }
}

/// Minimum newly-computed text tokens required to calibrate/update `ewma_prefill_us_per_ktok`.
/// - Pure cold starts (`DS41_PREFIX_KIND_MISS`, `reused == 0`) have zero KV/state replay overhead,
///   so 2,048 newly-computed tokens cleanly amortizes fixed first-token overhead.
/// - Warm checkpoint continuations (`DS41_PREFIX_KIND_CKPT`, `reused > 0`) carry prefix state
///   overhead and require 4,096 newly-computed tokens (aligned with `PICO-DS41F` `kDirectMinRows`).
/// - `EXACT`, `RESUME` (hidden cone-replay rows), vision requests, overlapping prefills or
///   concurrent active decoding streams (preventing decode-pause double-counting with router),
///   and absent/failed native `ds41_engine_prefix_info` (`None`) never update EWMA.
const EWMA_COLD_MIN_RECOMPUTED: usize = 2_048;
const EWMA_WARM_MIN_RECOMPUTED: usize = 4_096;
/// Physical lower guard (5 ms/ktok = 200,000 tok/s, >10x above GB10 TP4 prefill roofline).
/// Discards impossible samples (e.g., misattributed cache hit or instant mock step) so a rogue
/// low EWMA can never collapse `min_ms_per_ktok` in `deepseek-router` and starve sibling rings.
const EWMA_MIN_PLAUSIBLE_US_PER_KTOK: u64 = 5_000;
/// Elevated EWMA threshold (250 ms/ktok): above this level a single-ring slowdown can trigger
/// `deepseek-router`'s 3.5x penalty against an ~80 ms/ktok peer. If no fresh qualifying sample
/// arrives for `EWMA_ELEVATED_STALE_TTL`, reset EWMA to `0` (peer-rate inheritance) so a transient
/// slow outlier can never self-lock a ring into permanent starvation; genuinely degraded rings
/// immediately re-measure slow on the next admitted cold request.
const EWMA_ELEVATED_THRESHOLD_US_PER_KTOK: u64 = 250_000;
const EWMA_DEGRADED_CONFIRM_US_PER_KTOK: u64 = 500_000;
const EWMA_ELEVATED_STALE_TTL: Duration = Duration::from_secs(180);
/// Hard cap on how long concurrent slow confirmations may renew an elevated EWMA without a
/// fresh uncontended Solo calibration, preventing indefinite renewal of stale outliers.
const EWMA_MAX_DEGRADED_RENEW_TTL: Duration = Duration::from_secs(600);
/// Healthy EWMA samples also expire after 30 minutes without a qualifying refresh so stale
/// telemetry never lingers indefinitely across long idle windows.
const EWMA_HEALTHY_STALE_TTL: Duration = Duration::from_secs(1_800);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EwmaSampleKind {
    /// Solo uncontended qualifying text prefill: sole authority for calibrating and updating `ewma`.
    Solo,
    /// Only decode streams were active (`active_senders` non-empty, zero overlapping prefills,
    /// encodes, or draining cancels): never calibrates or mutates `ewma` (preventing decode-pause
    /// double-counting and keeping `ewma` strictly pure Solo), and never 1-shot clears an elevated
    /// baseline. While `ewma` is elevated (>250 ms/ktok), a severely slow sample (>500 ms/ktok)
    /// within the 600s Solo hard cap renews `last_sample_at` so genuine sustained degradation under
    /// concurrency does not prematurely expire.
    DecodeContended,
    /// Ineligible (short, warm delta <4096, vision, overlapping prefill, encode, cancel, or unknown prefix).
    Ineligible,
}

#[derive(Debug, Clone, Copy)]
struct PendingPrefill {
    start: Instant,
    recomputed_tokens: usize,
    sample_kind: EwmaSampleKind,
}

#[derive(Debug, Default)]
pub(crate) struct PrefillEwmaTracker {
    pending: HashMap<u64, PendingPrefill>,
    /// Single pure Solo EWMA baseline (`0` when uncalibrated or expired; never overwritten by
    /// `DecodeContended` samples and never retained past expiry).
    ewma: u64,
    /// Consecutive healthy Solo samples (`<= 250 ms/ktok`) observed while `ewma` remained elevated.
    /// The 1st healthy Solo blends via 7/8 without extending elevated TTL clocks; the 2nd consecutive
    /// healthy Solo immediately re-anchors `ewma = sample` so isolated spikes heal in 2 samples
    /// (or <= 180s) while real slowdown with an occasional fast sample never false-recovers.
    elevated_healthy_streak: u8,
    /// TTL clock anchor for 180s elevated / 1800s healthy expiry (NOT extended by a 1st healthy Solo
    /// sample that still leaves `ewma > 250 ms/ktok`).
    last_sample_at: Option<Instant>,
    /// Hard-cap anchor (600s) for concurrent slow confirmations since the last Solo TTL refresh.
    last_solo_sample_at: Option<Instant>,
    /// Observation timestamp of the most recent accepted sample/renewal backing `ewma`
    /// (published as `ewma_prefill_sample_age_s` on `/health/load`).
    last_observed_at: Option<Instant>,
    accepted_samples: u64,
    rejected_samples: u64,
    anomalous_rejections: u64,
    stale_resets: u64,
}

impl PrefillEwmaTracker {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_admit(
        &mut self,
        req_id: u64,
        prompt_len: usize,
        native_prefix: Option<ffi::Ds41PrefixInfo>,
        has_images: bool,
        has_other_active_decode: bool,
        has_hard_contention: bool,
        now: Instant,
    ) {
        let overlap_prefill = !self.pending.is_empty();
        if overlap_prefill {
            self.mark_all_contended();
        }
        let (recomputed_tokens, sample_kind) = if overlap_prefill || has_hard_contention || has_images {
            (0, EwmaSampleKind::Ineligible)
        } else if let Some(pinfo) = native_prefix {
            let prompt_matches = pinfo.prompt_tokens == 0 || pinfo.prompt_tokens as usize == prompt_len;
            let reused = (pinfo.reused_tokens as usize).min(prompt_len);
            let recomputed = prompt_len.saturating_sub(reused);
            let ok = prompt_matches
                && match pinfo.kind {
                    ffi::DS41_PREFIX_KIND_MISS => reused == 0 && recomputed >= EWMA_COLD_MIN_RECOMPUTED,
                    ffi::DS41_PREFIX_KIND_CKPT => recomputed >= EWMA_WARM_MIN_RECOMPUTED,
                    _ => false,
                };
            if ok {
                let kind = if has_other_active_decode {
                    EwmaSampleKind::DecodeContended
                } else {
                    EwmaSampleKind::Solo
                };
                (recomputed, kind)
            } else {
                (recomputed, EwmaSampleKind::Ineligible)
            }
        } else {
            (0, EwmaSampleKind::Ineligible)
        };
        // Always track the in-flight prefill (even when ineligible) so any concurrent request
        // admitted while this prefill is running observes `overlap_prefill == true`.
        self.pending.insert(
            req_id,
            PendingPrefill {
                start: now,
                recomputed_tokens,
                sample_kind,
            },
        );
    }

    pub(crate) fn mark_all_contended(&mut self) {
        for p in self.pending.values_mut() {
            p.sample_kind = EwmaSampleKind::Ineligible;
        }
    }

    /// Removes a pre-token pending entry (e.g. cancelled/reaped before producing any token).
    /// Intentionally does not increment `rejected_samples` because no prefill sample completed.
    pub(crate) fn remove(&mut self, req_id: u64) {
        self.pending.remove(&req_id);
    }

    /// Forgets the requests that are gone, as `remove` does.
    pub(crate) fn retain(&mut self, active: impl Fn(u64) -> bool) {
        self.pending.retain(|&id, _| active(id));
    }

    /// Clears pre-token pending entries when idle/faulted; does not touch sample counters.
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }

    fn published_expires_at(&self) -> Option<Instant> {
        if self.ewma == 0 {
            return None;
        }
        let elevated = self.ewma > EWMA_ELEVATED_THRESHOLD_US_PER_KTOK;
        let ttl = if elevated {
            EWMA_ELEVATED_STALE_TTL
        } else {
            EWMA_HEALTHY_STALE_TTL
        };
        let ttl_deadline = self.last_sample_at.map(|ts| ts + ttl);
        if elevated {
            let cap_deadline = self.last_solo_sample_at.map(|ts| ts + EWMA_MAX_DEGRADED_RENEW_TTL);
            match (ttl_deadline, cap_deadline) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        } else {
            ttl_deadline
        }
    }

    fn snapshot(&self) -> EwmaTelemetry {
        EwmaTelemetry {
            ewma_us_per_ktok: self.ewma,
            accepted_samples: self.accepted_samples,
            rejected_samples: self.rejected_samples,
            stale_resets: self.stale_resets,
            last_sample_at: if self.ewma > 0 {
                self.last_observed_at
            } else {
                None
            },
            expires_at: self.published_expires_at(),
        }
    }

    fn publish(&self, state: &EwmaState) {
        state.store(self.snapshot());
    }

    pub(crate) fn expire_if_stale(&mut self, state: &EwmaState, now: Instant) -> bool {
        let cur = self.ewma;
        if cur == 0 {
            self.elevated_healthy_streak = 0;
            self.last_sample_at = None;
            self.last_solo_sample_at = None;
            self.last_observed_at = None;
            return false;
        }
        let elevated = cur > EWMA_ELEVATED_THRESHOLD_US_PER_KTOK;
        let ttl = if elevated {
            EWMA_ELEVATED_STALE_TTL
        } else {
            EWMA_HEALTHY_STALE_TTL
        };
        let ttl_expired = match self.last_sample_at {
            Some(ts) => now.saturating_duration_since(ts) >= ttl,
            None => true,
        };
        let renew_cap_expired = elevated
            && match self.last_solo_sample_at {
                Some(solo_ts) => now.saturating_duration_since(solo_ts) >= EWMA_MAX_DEGRADED_RENEW_TTL,
                None => true,
            };
        if ttl_expired || renew_cap_expired {
            self.ewma = 0;
            self.elevated_healthy_streak = 0;
            self.last_sample_at = None;
            self.last_solo_sample_at = None;
            self.last_observed_at = None;
            self.stale_resets = self.stale_resets.saturating_add(1);
            self.publish(state);
            return true;
        }
        false
    }

    pub(crate) fn observe_tokens(&mut self, state: &EwmaState, tokens: &[ffi::Ds41StepToken]) {
        self.observe_tokens_at(state, tokens, Instant::now());
    }

    fn observe_tokens_at(
        &mut self,
        state: &EwmaState,
        tokens: &[ffi::Ds41StepToken],
        now: Instant,
    ) {
        let mut changed = false;
        for t in tokens {
            let Some(entry) = self.pending.remove(&t.request_id) else {
                continue;
            };
            changed = true;
            // `finish_reason`: 0=none, 1=eos/grammar, 2=length, 3=cancelled, 4=fault.
            if t.is_finished != 0 && !matches!(t.finish_reason, 0 | 1 | 2) {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                let n = self.anomalous_rejections.saturating_add(1);
                self.anomalous_rejections = n;
                if n <= 8 || n.is_power_of_two() {
                    eprintln!(
                        "[ds41_ewma] rejected#{} req={} kind={:?} recomp={} finish_reason={} reason=abnormal_finish",
                        n, t.request_id, entry.sample_kind, entry.recomputed_tokens, t.finish_reason
                    );
                }
                continue;
            }
            if entry.sample_kind == EwmaSampleKind::Ineligible || entry.recomputed_tokens == 0 {
                // Common normal traffic (short / concurrent / hot-cache / vision): count only, never spam stderr.
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                continue;
            }
            let elapsed_us = now.saturating_duration_since(entry.start).as_micros();
            if elapsed_us == 0 {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                let n = self.anomalous_rejections.saturating_add(1);
                self.anomalous_rejections = n;
                if n <= 8 || n.is_power_of_two() {
                    eprintln!(
                        "[ds41_ewma] rejected#{} req={} kind={:?} recomp={} reason=zero_elapsed",
                        n, t.request_id, entry.sample_kind, entry.recomputed_tokens
                    );
                }
                continue;
            }
            let sample = elapsed_us
                .saturating_mul(1_000)
                / (entry.recomputed_tokens as u128);
            let sample = sample.min(u64::MAX as u128) as u64;
            if sample < EWMA_MIN_PLAUSIBLE_US_PER_KTOK {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                let n = self.anomalous_rejections.saturating_add(1);
                self.anomalous_rejections = n;
                if n <= 8 || n.is_power_of_two() {
                    eprintln!(
                        "[ds41_ewma] rejected#{} req={} kind={:?} recomp={} elapsed_us={} sample_us_per_ktok={} reason=implausible_fast",
                        n, t.request_id, entry.sample_kind, entry.recomputed_tokens, elapsed_us, sample
                    );
                }
                continue;
            }
            // Check staleness at `now` BEFORE blending so a first token arriving past TTL
            // never blends with or renews an expired value.
            self.expire_if_stale(state, now);
            match entry.sample_kind {
                EwmaSampleKind::Solo => {
                    let sample_healthy = sample <= EWMA_ELEVATED_THRESHOLD_US_PER_KTOK;
                    let mut refresh_ttl_clocks = true;
                    if self.ewma == 0 {
                        self.ewma = sample;
                        self.elevated_healthy_streak = 0;
                    } else if self.ewma > EWMA_ELEVATED_THRESHOLD_US_PER_KTOK && sample_healthy {
                        if self.elevated_healthy_streak >= 1 {
                            // 2nd consecutive healthy Solo sample proves recovery: immediately
                            // re-anchor baseline instead of dragging an 11-sample decay tail.
                            self.ewma = sample;
                            self.elevated_healthy_streak = 0;
                        } else {
                            // 1st healthy Solo sample while elevated: apply 7/8 smoothing but DO
                            // NOT extend elevated TTL clocks if still elevated, guaranteeing <=180s
                            // worst-case recovery while guarding against an occasional fast sample
                            // during genuine slowdown.
                            let blended =
                                (((self.ewma as u128) * 7 + (sample as u128)) / 8) as u64;
                            self.ewma = blended;
                            if blended > EWMA_ELEVATED_THRESHOLD_US_PER_KTOK {
                                self.elevated_healthy_streak = 1;
                                refresh_ttl_clocks = false;
                            } else {
                                self.elevated_healthy_streak = 0;
                            }
                        }
                    } else {
                        self.ewma = (((self.ewma as u128) * 7 + (sample as u128)) / 8) as u64;
                        self.elevated_healthy_streak = 0;
                    }
                    if refresh_ttl_clocks {
                        self.last_sample_at = Some(now);
                        self.last_solo_sample_at = Some(now);
                    }
                    self.last_observed_at = Some(now);
                    self.accepted_samples = self.accepted_samples.saturating_add(1);
                    eprintln!(
                        "[ds41_ewma] accepted#{} req={} recomp={} elapsed_us={} sample_us_per_ktok={} ewma_us_per_ktok={}",
                        self.accepted_samples, t.request_id, entry.recomputed_tokens, elapsed_us, sample, self.ewma
                    );
                }
                EwmaSampleKind::DecodeContended => {
                    // DecodeContended never mutates `self.ewma` (keeping Solo baseline pure) and
                    // never 1-shot clears an elevated baseline; only severe slow confirmations
                    // (> 500 ms/ktok) while already elevated and within the 600s Solo cap renew TTL.
                    if self.ewma > EWMA_ELEVATED_THRESHOLD_US_PER_KTOK
                        && sample > EWMA_DEGRADED_CONFIRM_US_PER_KTOK
                    {
                        let within_renew_cap = self.last_solo_sample_at.is_some_and(|s| {
                            now.saturating_duration_since(s) < EWMA_MAX_DEGRADED_RENEW_TTL
                        });
                        if within_renew_cap {
                            // Do NOT clear `elevated_healthy_streak` on contended slow renewals:
                            // healthy Solo recovery counts consecutive Solo samples so a busy
                            // healthy ring with periodic contended 600k cannot stall recovery to 600s.
                            self.last_sample_at = Some(now);
                            self.last_observed_at = Some(now);
                            self.accepted_samples = self.accepted_samples.saturating_add(1);
                        } else {
                            self.rejected_samples = self.rejected_samples.saturating_add(1);
                        }
                    } else {
                        self.rejected_samples = self.rejected_samples.saturating_add(1);
                    }
                }
                EwmaSampleKind::Ineligible => unreachable!(),
            }
        }
        if changed {
            self.publish(state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{default_lib_path, EngineBackend, EngineDriver, FINISH_REASON_FAULT};
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn prefill_ewma_tracker_gates_short_warm_vision_contended_and_impossible_samples() {
        let mk_tok = |request_id: u64, is_finished: u8, finish_reason: u8| ffi::Ds41StepToken {
            request_id,
            token_id: 42,
            is_finished,
            finish_reason,
            from_sam: 0,
            reserved: 0,
        };
        let mk_pinfo = |kind: u32, reused_tokens: u32, prompt_tokens: u32| {
            Some(ffi::Ds41PrefixInfo {
                kind,
                reused_tokens,
                prompt_tokens,
                reserved: 0,
            })
        };

        let ewma = EwmaState::default();
        let mut tr = PrefillEwmaTracker::default();
        let t0 = Instant::now();

        // 1. Short cold probes (< 2048 tok) must NOT poison EWMA (stays 0).
        for (idx, len) in [20usize, 500, 2047].into_iter().enumerate() {
            let rid = 10 + idx as u64;
            tr.on_admit(rid, len, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, len as u32), false, false, false, t0);
            tr.observe_tokens_at(&ewma, &[mk_tok(rid, 0, 0)], t0 + Duration::from_millis(120));
            assert_eq!(ewma.ewma_us_per_ktok(), 0, "short prompt len={len} must not calibrate ewma");
            assert!(tr.pending.is_empty());
        }

        // 2. Vision requests (even >= 4096 tok) must NOT calibrate EWMA.
        tr.on_admit(20, 4_096, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_096), true, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(20, 0, 0)], t0 + Duration::from_millis(3_000));
        assert_eq!(ewma.ewma_us_per_ktok(), 0, "vision request must not poison ewma");

        // 3. Unknown prefix_info (None), EXACT, and RESUME (cone replay) must NOT calibrate EWMA.
        tr.on_admit(21, 16_384, None, false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(21, 0, 0)], t0 + Duration::from_millis(1_000));
        tr.on_admit(22, 160_000, mk_pinfo(ffi::DS41_PREFIX_KIND_EXACT, 160_000, 160_000), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(22, 0, 0)], t0 + Duration::from_millis(200));
        tr.on_admit(23, 40_000, mk_pinfo(ffi::DS41_PREFIX_KIND_RESUME, 35_000, 40_000), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(23, 0, 0)], t0 + Duration::from_millis(1_500));
        assert_eq!(ewma.ewma_us_per_ktok(), 0, "None/EXACT/RESUME must not calibrate ewma");

        // 4. Physically impossible sub-5ms/ktok sample (e.g., mock instant step / misattributed cache) is discarded.
        tr.on_admit(24, 16_384, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 16_384), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(24, 0, 0)], t0 + Duration::from_millis(10));
        let s4 = ewma.snapshot();
        assert_eq!(s4.ewma_us_per_ktok, 0, "sub-5ms/ktok impossible sample must be discarded");
        assert_eq!(s4.accepted_samples, 0);
        assert_eq!(s4.rejected_samples, 8);
        assert_eq!(s4.last_sample_at, None);

        // 5. Clean uncontended cold 2048-tok text prefill (122.88 ms -> 60,000 us/ktok) calibrates cleanly.
        tr.on_admit(30, 2_048, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 2_048), false, false, false, t0);
        let t_cal = t0 + Duration::from_micros(122_880);
        tr.observe_tokens_at(&ewma, &[mk_tok(30, 0, 0)], t_cal);
        let s5 = ewma.snapshot();
        assert_eq!(s5.ewma_us_per_ktok, 60_000);
        assert_eq!(s5.accepted_samples, 1);
        assert_eq!(s5.last_sample_at, Some(t_cal));

        // 6. Warm CKPT continuation with small recomputed delta (200K reused, 500 new) is IGNORED
        //    (neither drags EWMA down to 1,000 us/ktok nor inflates it to 400,000 us/ktok).
        tr.on_admit(31, 200_500, mk_pinfo(ffi::DS41_PREFIX_KIND_CKPT, 200_000, 200_500), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(31, 0, 0)], t0 + Duration::from_millis(200));
        assert_eq!(ewma.ewma_us_per_ktok(), 60_000);

        // 7. Warm CKPT continuation with >= 4096 newly-computed tokens updates using RECOMPUTED tokens
        //    (NOT full 204,096 prompt_len): 4096 new in 409.6 ms = 100,000 us/ktok -> (7*60000+100000)/8 = 65,000.
        tr.on_admit(32, 204_096, mk_pinfo(ffi::DS41_PREFIX_KIND_CKPT, 200_000, 204_096), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(32, 0, 0)], t0 + Duration::from_micros(409_600));
        assert_eq!(ewma.ewma_us_per_ktok(), 65_000);

        // 8. Overlapping prefills (queue stall or INFLIGHT_SHARE) invalidate BOTH A and B;
        //    once drained, subsequent solo prefill C works again.
        tr.on_admit(40, 16_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 16_000), false, false, false, t0);
        // Short or vision request 41 arrives while 40 is still prefilling -> both contended!
        tr.on_admit(41, 100, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 100), true, false, false, t0 + Duration::from_millis(50));
        tr.observe_tokens_at(&ewma, &[mk_tok(40, 0, 0)], t0 + Duration::from_millis(10_000));
        tr.observe_tokens_at(&ewma, &[mk_tok(41, 0, 0)], t0 + Duration::from_millis(10_050));
        assert_eq!(ewma.ewma_us_per_ktok(), 65_000, "overlapping prefills must not pollute ewma");
        assert!(tr.pending.is_empty());

        // 9. Active encode / draining cancel contention invalidates in-flight prefill.
        tr.on_admit(42, 8_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 8_000), false, false, false, t0);
        tr.mark_all_contended();
        tr.observe_tokens_at(&ewma, &[mk_tok(42, 0, 0)], t0 + Duration::from_millis(5_000));
        assert_eq!(ewma.ewma_us_per_ktok(), 65_000);

        // 10. Cancelled (finish_reason=3), faulted (finish_reason=4), or reaped requests do NOT update EWMA.
        //     Terminal error tokens increment `rejected_samples`; pre-token `remove()` and `clear()` do NOT.
        let rej_before_10 = tr.rejected_samples;
        let acc_before_10 = tr.accepted_samples;
        let rst_before_10 = tr.stale_resets;
        tr.on_admit(43, 8_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 8_000), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(43, 1, 3)], t0 + Duration::from_millis(5_000));
        tr.on_admit(44, 8_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 8_000), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(44, 1, FINISH_REASON_FAULT)], t0 + Duration::from_millis(5_000));
        assert_eq!(tr.rejected_samples, rej_before_10 + 2);
        assert_eq!(ewma.snapshot().rejected_samples, rej_before_10 + 2);
        tr.on_admit(45, 8_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 8_000), false, false, false, t0);
        tr.remove(45);
        assert_eq!(tr.rejected_samples, rej_before_10 + 2, "pre-token remove() must not increment tracker rejected_samples");
        assert_eq!(tr.accepted_samples, acc_before_10);
        assert_eq!(tr.stale_resets, rst_before_10);
        tr.on_admit(46, 8_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 8_000), false, false, false, t0);
        tr.clear();
        assert_eq!(tr.rejected_samples, rej_before_10 + 2, "pre-token clear() must not increment tracker rejected_samples");
        assert_eq!(tr.accepted_samples, acc_before_10);
        assert_eq!(tr.stale_resets, rst_before_10);
        assert_eq!(ewma.ewma_us_per_ktok(), 65_000);
        assert!(tr.pending.is_empty());

        // 11. Genuine degradation (uncontended 4K cold text taking 4.0s = 1,000,000 us/ktok) IS reflected
        //     so deepseek-router can still overflow genuinely degraded rings.
        tr.on_admit(50, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        tr.observe_tokens_at(&ewma, &[mk_tok(50, 1, 1)], t0 + Duration::from_millis(4_000));
        // (65_000 * 7 + 1_000_000) / 8 = 181_875
        assert_eq!(ewma.ewma_us_per_ktok(), 181_875);
        assert!(tr.pending.is_empty());

        // 12. Exact threshold boundaries:
        //     - Warm CKPT 4095 new -> rejected; 4096 new -> accepted.
        //     - Plausibility floor: 4999 us/ktok -> rejected; 5000 us/ktok -> accepted.
        //     - Abnormal reused_tokens > prompt_len saturates to 0 recomputed -> rejected.
        //     - Duplicate tokens for the same req_id only observe the first token.
        let ewma_b = EwmaState::default();
        let mut tb = PrefillEwmaTracker::default();
        tb.on_admit(60, 104_095, mk_pinfo(ffi::DS41_PREFIX_KIND_CKPT, 100_000, 104_095), false, false, false, t0);
        tb.observe_tokens_at(&ewma_b, &[mk_tok(60, 0, 0)], t0 + Duration::from_millis(400));
        assert_eq!(ewma_b.ewma_us_per_ktok(), 0, "warm 4095 must be rejected");
        tb.on_admit(61, 1_000, mk_pinfo(ffi::DS41_PREFIX_KIND_CKPT, 5_000, 1_000), false, false, false, t0);
        tb.observe_tokens_at(&ewma_b, &[mk_tok(61, 0, 0)], t0 + Duration::from_millis(400));
        assert_eq!(ewma_b.ewma_us_per_ktok(), 0, "reused > prompt_len must be rejected");
        // 4999 us/ktok on 4096 tok = 20_475 us -> 20_475 * 1000 / 4096 = 4998 < 5000 -> rejected
        tb.on_admit(62, 4_096, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_096), false, false, false, t0);
        tb.observe_tokens_at(&ewma_b, &[mk_tok(62, 0, 0)], t0 + Duration::from_micros(20_475));
        assert_eq!(ewma_b.ewma_us_per_ktok(), 0, "sample < 5000 us/ktok must be rejected");
        // 5000 us/ktok on 4096 tok = 20_480 us -> exactly 5000 -> accepted; 2nd token ignored
        tb.on_admit(63, 4_096, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_096), false, false, false, t0);
        tb.observe_tokens_at(
            &ewma_b,
            &[mk_tok(63, 0, 0), mk_tok(63, 0, 0)],
            t0 + Duration::from_micros(20_480),
        );
        assert_eq!(ewma_b.ewma_us_per_ktok(), 5_000);
        assert_eq!(tb.accepted_samples, 1);

        // 13. Concurrent active decode stream (`has_other_active_decode = true`) must NOT calibrate
        //     or pollute a healthy/uncalibrated EWMA.
        tb.on_admit(64, 16_384, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 16_384), false, true, false, t0);
        tb.observe_tokens_at(&ewma_b, &[mk_tok(64, 0, 0)], t0 + Duration::from_millis(2_000));
        assert_eq!(ewma_b.ewma_us_per_ktok(), 5_000, "decode-contended prefill must not pollute healthy ewma");

        // 14. Single slow outlier on first calibration (1,000,000 us/ktok) self-heals back to 0
        //     after EWMA_ELEVATED_STALE_TTL (180s); healthy EWMA (60,000) survives 180s and
        //     expires after EWMA_HEALTHY_STALE_TTL (1800s).
        let ewma_s = EwmaState::default();
        let mut ts = PrefillEwmaTracker::default();
        ts.on_admit(70, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_sample = t0 + Duration::from_millis(4_000);
        ts.observe_tokens_at(&ewma_s, &[mk_tok(70, 0, 0)], t_sample);
        assert_eq!(ewma_s.ewma_us_per_ktok(), 1_000_000);
        assert!(!ts.expire_if_stale(&ewma_s, t_sample + Duration::from_secs(179)));
        assert_eq!(ewma_s.ewma_us_per_ktok(), 1_000_000);
        assert!(ts.expire_if_stale(&ewma_s, t_sample + Duration::from_secs(180)));
        let s_exp = ewma_s.snapshot();
        assert_eq!(s_exp.ewma_us_per_ktok, 0, "stale elevated outlier must reset to 0");
        assert_eq!(s_exp.stale_resets, 1);
        assert_eq!(s_exp.last_sample_at, None);

        // 14b. First token crossing the 180s / 1800s TTL boundary WITHOUT an explicit prior
        //      expire_if_stale call must adopt the fresh sample directly instead of blending.
        let t_b1 = t_sample + Duration::from_secs(181);
        ts.on_admit(71, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_b1);
        let t_b1_done = t_b1 + Duration::from_millis(4_000);
        ts.observe_tokens_at(&ewma_s, &[mk_tok(71, 0, 0)], t_b1_done);
        assert_eq!(ewma_s.ewma_us_per_ktok(), 1_000_000);
        // Admitted at +179.9s, finishes at +180.14s (crossed 180s TTL mid-prefill!) -> must be 60,000!
        let t_cross = t_b1_done + Duration::from_millis(179_900);
        ts.on_admit(72, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_cross);
        let t_cross_done = t_cross + Duration::from_millis(240);
        ts.observe_tokens_at(&ewma_s, &[mk_tok(72, 0, 0)], t_cross_done);
        assert_eq!(ewma_s.ewma_us_per_ktok(), 60_000, "crossing 180s TTL must adopt fresh sample without blending");
        // Admitted at +1799.9s (healthy TTL), finishes at +1800.2s -> adopts 75,000 directly!
        let t_hcross = t_cross_done + Duration::from_millis(1_799_900);
        ts.on_admit(73, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_hcross);
        ts.observe_tokens_at(&ewma_s, &[mk_tok(73, 0, 0)], t_hcross + Duration::from_millis(300));
        assert_eq!(ewma_s.ewma_us_per_ktok(), 75_000, "crossing 1800s TTL must adopt fresh sample without blending");

        // 14c. Sustained genuine degradation under continuous decode concurrency (>180s)
        //      retains pure Solo slow-ring signal without mutating `ewma`, while fast
        //      DecodeContended never 1-shot wipes an elevated baseline (counts as rejected).
        let ewma_d = EwmaState::default();
        let mut td = PrefillEwmaTracker::default();
        td.on_admit(80, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_deg0 = t0 + Duration::from_millis(4_000);
        td.observe_tokens_at(&ewma_d, &[mk_tok(80, 0, 0)], t_deg0);
        assert_eq!(ewma_d.ewma_us_per_ktok(), 1_000_000);
        let t_deg1 = t_deg0 + Duration::from_secs(120);
        td.on_admit(81, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, t_deg1);
        let t_deg1_done = t_deg1 + Duration::from_millis(3_200);
        td.observe_tokens_at(&ewma_d, &[mk_tok(81, 0, 0)], t_deg1_done);
        assert_eq!(ewma_d.ewma_us_per_ktok(), 1_000_000);
        assert!(!td.expire_if_stale(&ewma_d, t_deg0 + Duration::from_secs(200)));
        assert_eq!(ewma_d.ewma_us_per_ktok(), 1_000_000, "sustained concurrent degradation must not lose slow signal");
        // Fast DecodeContended does NOT 1-shot wipe elevated EWMA (counts as rejected).
        let rej_before_fc = ewma_d.snapshot().rejected_samples;
        let t_rec = t_deg1_done + Duration::from_secs(30);
        td.on_admit(82, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, t_rec);
        td.observe_tokens_at(&ewma_d, &[mk_tok(82, 0, 0)], t_rec + Duration::from_millis(280));
        let sd_rec = ewma_d.snapshot();
        assert_eq!(sd_rec.ewma_us_per_ktok, 1_000_000, "fast DecodeContended must not 1-shot wipe elevated ewma");
        assert_eq!(sd_rec.rejected_samples, rej_before_fc + 1);

        // 14d. Pure Solo preservation + 600s renewal hard cap + exact 500ms boundary:
        //      DecodeContended > 500ms renews TTL without overwriting `ewma` upward, bounded by 600s!
        let ewma_m = EwmaState::default();
        let mut tm = PrefillEwmaTracker::default();
        tm.on_admit(85, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_m0 = t0 + Duration::from_millis(1_040); // 260,000 us/ktok
        tm.observe_tokens_at(&ewma_m, &[mk_tok(85, 0, 0)], t_m0);
        assert_eq!(ewma_m.ewma_us_per_ktok(), 260_000);
        let t_m500 = t_m0 + Duration::from_secs(100);
        tm.on_admit(86, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, t_m500);
        tm.observe_tokens_at(&ewma_m, &[mk_tok(86, 0, 0)], t_m500 + Duration::from_millis(2_000));
        assert_eq!(ewma_m.ewma_us_per_ktok(), 260_000);
        assert_eq!(tm.last_sample_at, Some(t_m0), "exact 500ms/ktok must not renew last_sample_at");
        let acc_before_ren = ewma_m.snapshot().accepted_samples;
        let t_m800 = t_m0 + Duration::from_secs(120);
        tm.on_admit(87, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, t_m800);
        let t_m800_done = t_m800 + Duration::from_millis(3_200);
        tm.observe_tokens_at(&ewma_m, &[mk_tok(87, 0, 0)], t_m800_done);
        let sm_ren = ewma_m.snapshot();
        assert_eq!(sm_ren.ewma_us_per_ktok, 260_000, "DecodeContended renewal must preserve pure Solo baseline");
        assert_eq!(sm_ren.accepted_samples, acc_before_ren + 1);
        assert_eq!(sm_ren.last_sample_at, Some(t_m800_done));
        for step_s in [240u64, 360, 480] {
            let ts_step = t_m0 + Duration::from_secs(step_s);
            tm.on_admit(90 + step_s, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, ts_step);
            tm.observe_tokens_at(&ewma_m, &[mk_tok(90 + step_s, 0, 0)], ts_step + Duration::from_millis(3_200));
            assert_eq!(ewma_m.ewma_us_per_ktok(), 260_000);
        }
        assert!(!tm.expire_if_stale(&ewma_m, t_m0 + Duration::from_secs(599)), "599s still within 600s hard cap");
        let t_m600_admit = t_m0 + Duration::from_secs(596);
        tm.on_admit(94, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, t_m600_admit);
        tm.observe_tokens_at(&ewma_m, &[mk_tok(94, 0, 0)], t_m0 + Duration::from_secs(600));
        assert_eq!(ewma_m.ewma_us_per_ktok(), 0, "concurrent slow sample at 600s cap must expire to 0 and reject");

        // 14e. H1 subtraction recovery:
        //      - 1st healthy Solo while elevated blends (885k), updates telemetry age, does NOT extend 180s TTL.
        //      - 2nd consecutive healthy Solo immediately re-anchors to 80k!
        //      - Without a 2nd healthy Solo, expires cleanly to 0 at exact 180s (read-side & driver-side,
        //        without double-counting stale_resets, and leaves ZERO retained internal baseline).
        let ewma_h1a = EwmaState::default();
        let mut th1a = PrefillEwmaTracker::default();
        th1a.on_admit(110, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_s0 = t0 + Duration::from_millis(4_000); // 1,000,000
        th1a.observe_tokens_at(&ewma_h1a, &[mk_tok(110, 0, 0)], t_s0);
        assert_eq!(ewma_h1a.ewma_us_per_ktok(), 1_000_000);
        // 1st healthy Solo @ +30s -> 885k, streak=1, TTL still anchored at t_s0
        let t_s1 = t_s0 + Duration::from_secs(30);
        th1a.on_admit(111, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_s1);
        let t_s1_done = t_s1 + Duration::from_millis(320); // 80k
        th1a.observe_tokens_at(&ewma_h1a, &[mk_tok(111, 0, 0)], t_s1_done);
        assert_eq!(ewma_h1a.ewma_us_per_ktok(), 885_000);
        assert_eq!(th1a.elevated_healthy_streak, 1);
        assert_eq!(th1a.last_sample_at, Some(t_s0));
        // 2nd consecutive healthy Solo @ +60s -> IMMEDIATELY re-anchors to 80k!
        let t_s2 = t_s0 + Duration::from_secs(60);
        th1a.on_admit(112, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_s2);
        let t_s2_done = t_s2 + Duration::from_millis(320);
        th1a.observe_tokens_at(&ewma_h1a, &[mk_tok(112, 0, 0)], t_s2_done);
        let sh1a = ewma_h1a.snapshot();
        assert_eq!(sh1a.ewma_us_per_ktok, 80_000, "2nd consecutive healthy Solo must immediately clear elevated");
        assert_eq!(th1a.elevated_healthy_streak, 0);
        assert_eq!(sh1a.last_sample_at, Some(t_s2_done));

        // 14e(b). S1000@0 -> S80@170 -> read@179 (885k, age=9, exp=180) -> read@180 (0, None, stale_resets unchanged)
        //         -> driver expire@180 increments stale_resets exactly once and clears completely.
        let ewma_h1b = EwmaState::default();
        let mut th1b = PrefillEwmaTracker::default();
        th1b.on_admit(113, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_b0 = t0 + Duration::from_millis(4_000);
        th1b.observe_tokens_at(&ewma_h1b, &[mk_tok(113, 0, 0)], t_b0);
        let t_b1 = t_b0 + Duration::from_secs(170);
        th1b.on_admit(114, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_b1);
        let t_b1_done = t_b1 + Duration::from_millis(320);
        th1b.observe_tokens_at(&ewma_h1b, &[mk_tok(114, 0, 0)], t_b1_done);
        let sb = ewma_h1b.snapshot();
        assert_eq!(sb.ewma_us_per_ktok, 885_000);
        assert_eq!(sb.expires_at, Some(t_b0 + Duration::from_secs(180)));
        assert_eq!(sb.effective_at(t_b0 + Duration::from_secs(179)), (885_000, Some(8)));
        assert_eq!(sb.effective_at(t_b0 + Duration::from_secs(180)), (0, None));
        assert_eq!(sb.effective_at(t_b0 + Duration::from_secs(185)), (0, None));
        assert_eq!(sb.stale_resets, 0, "read-side expiry must not mutate stale_resets");
        assert!(th1b.expire_if_stale(&ewma_h1b, t_b0 + Duration::from_secs(180)));
        assert_eq!(ewma_h1b.snapshot().stale_resets, 1);
        assert_eq!(th1b.ewma, 0, "expiry clears completely with zero retained ghost baseline");
        assert!(!th1b.expire_if_stale(&ewma_h1b, t_b0 + Duration::from_secs(181)));
        assert_eq!(ewma_h1b.snapshot().stale_resets, 1);

        // 14f. H2 regression (backup sglang 20261227-135202):
        //      S900@0 -> S80@30 -> S900@60 -> DecodeContended 900@120, 180, 240, ..., 600:
        //      MUST stay ~810k (NEVER false-recover to 182.5k!) up to the 600s cap (t_s900_2 + 600s),
        //      and at exact 600s cap expire cleanly to (0, None) and reject a late D900!
        let ewma_h2 = EwmaState::default();
        let mut th2 = PrefillEwmaTracker::default();
        th2.on_admit(120, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_h2_0 = t0 + Duration::from_millis(3_600); // 900k
        th2.observe_tokens_at(&ewma_h2, &[mk_tok(120, 0, 0)], t_h2_0);
        assert_eq!(ewma_h2.ewma_us_per_ktok(), 900_000);
        // Accidental fast Solo 80k @ +30s -> blends to 797,500 (still > 250k, streak=1)
        let t_h2_1 = t_h2_0 + Duration::from_secs(30);
        th2.on_admit(121, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_h2_1);
        let t_h2_1_done = t_h2_1 + Duration::from_millis(320); // 80k
        th2.observe_tokens_at(&ewma_h2, &[mk_tok(121, 0, 0)], t_h2_1_done);
        assert_eq!(ewma_h2.ewma_us_per_ktok(), 797_500);
        assert_eq!(th2.elevated_healthy_streak, 1);
        // Slow Solo 900k @ +60s -> blends to 810,312, resets streak=0, refreshes Solo 600s cap!
        let t_h2_2 = t_h2_0 + Duration::from_secs(60);
        th2.on_admit(122, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_h2_2);
        let t_h2_2_done = t_h2_2 + Duration::from_millis(3_600); // 900k
        th2.observe_tokens_at(&ewma_h2, &[mk_tok(122, 0, 0)], t_h2_2_done);
        assert_eq!(ewma_h2.ewma_us_per_ktok(), 810_312);
        assert_eq!(th2.elevated_healthy_streak, 0);
        // Continuous DecodeContended 900k (3,600ms / 4K tok) every 60s for 540s -> ALL accepted, EWMA stays 810,312!
        for step_s in (60u64..=540).step_by(60) {
            let td_done = t_h2_2_done + Duration::from_secs(step_s);
            let td_start = td_done - Duration::from_millis(3_600);
            let rid = 130 + step_s;
            th2.on_admit(rid, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, td_start);
            th2.observe_tokens_at(&ewma_h2, &[mk_tok(rid, 0, 0)], td_done);
            assert_eq!(ewma_h2.ewma_us_per_ktok(), 810_312, "H2: contended 900k at +{step_s}s must keep ring elevated");
        }
        // At +599s still elevated; at exact +600s read-side effective_at returns (0, None) and D900 expires+rejects!
        assert_eq!(ewma_h2.snapshot().effective_at(t_h2_2_done + Duration::from_secs(599)).0, 810_312);
        assert_eq!(ewma_h2.snapshot().effective_at(t_h2_2_done + Duration::from_secs(600)), (0, None));
        let snap_pre_cap = ewma_h2.snapshot();
        let td_cap_done = t_h2_2_done + Duration::from_secs(600);
        let td_cap_start = td_cap_done - Duration::from_millis(3_600);
        th2.on_admit(199, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, td_cap_start);
        th2.observe_tokens_at(&ewma_h2, &[mk_tok(199, 0, 0)], td_cap_done);
        let snap_post_cap = ewma_h2.snapshot();
        assert_eq!(snap_post_cap.ewma_us_per_ktok, 0, "D900 at exact 600s cap must expire baseline then reject");
        assert_eq!(snap_post_cap.stale_resets, snap_pre_cap.stale_resets + 1);
        assert_eq!(snap_post_cap.rejected_samples, snap_pre_cap.rejected_samples + 1);
        assert_eq!(snap_post_cap.accepted_samples, snap_pre_cap.accepted_samples);

        // 14g. M1 regression (backup sglang 20261227-135202):
        //      S750, S750 -> alternating S80 / S750 every 100s MUST NOT trap in 0 / 312.5k / 283.4k!
        //      Because expiry clears completely (no 250k ghost), each S750 after 180s expiry jumps straight to 750k!
        let ewma_m1 = EwmaState::default();
        let mut tm1 = PrefillEwmaTracker::default();
        tm1.on_admit(210, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_m1_0 = t0 + Duration::from_millis(3_000); // 750k
        tm1.observe_tokens_at(&ewma_m1, &[mk_tok(210, 0, 0)], t_m1_0);
        let t_m1_1 = t_m1_0 + Duration::from_secs(10);
        tm1.on_admit(211, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_m1_1);
        let t_m1_1_done = t_m1_1 + Duration::from_millis(3_000); // 750k
        tm1.observe_tokens_at(&ewma_m1, &[mk_tok(211, 0, 0)], t_m1_1_done);
        assert_eq!(ewma_m1.ewma_us_per_ktok(), 750_000);
        let mut t_alt = t_m1_1_done + Duration::from_secs(100);
        for cycle in 0u64..3 {
            // S80 @ +100s -> blends to 666,250, does NOT extend 180s deadline
            tm1.expire_if_stale(&ewma_m1, t_alt);
            tm1.on_admit(220 + cycle * 2, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_alt);
            tm1.observe_tokens_at(&ewma_m1, &[mk_tok(220 + cycle * 2, 0, 0)], t_alt + Duration::from_millis(320));
            assert_eq!(ewma_m1.ewma_us_per_ktok(), 666_250);
            t_alt += Duration::from_secs(100);
            // S750 @ +200s -> crosses 180s deadline, clears to 0 (no 250k ghost!), immediately initializes to 750,000 (>315k!)
            tm1.expire_if_stale(&ewma_m1, t_alt);
            assert_eq!(ewma_m1.ewma_us_per_ktok(), 0);
            tm1.on_admit(221 + cycle * 2, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_alt);
            tm1.observe_tokens_at(&ewma_m1, &[mk_tok(221 + cycle * 2, 0, 0)], t_alt + Duration::from_millis(3_000));
            assert_eq!(ewma_m1.ewma_us_per_ktok(), 750_000, "M1 cycle {cycle}: must reach 750k (>315k), never trap below 315k");
            t_alt += Duration::from_secs(100);
        }

        // 14h. Sequence-e regression (backup sglang frontend review 20261227-154856 H1):
        //      Isolated Solo 1000k @ 0s, then busy healthy ring produces DecodeContended 600k every 20s
        //      and healthy Solo 80k every 90s. Contended renewals MUST NOT reset `elevated_healthy_streak`,
        //      so the 2nd healthy Solo at +180s immediately recovers EWMA to 80,000 instead of dragging to 600s!
        let ewma_e = EwmaState::default();
        let mut te = PrefillEwmaTracker::default();
        te.on_admit(300, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t0);
        let t_e0 = t0 + Duration::from_millis(4_000); // 1000k
        te.observe_tokens_at(&ewma_e, &[mk_tok(300, 0, 0)], t_e0);
        assert_eq!(ewma_e.ewma_us_per_ktok(), 1_000_000);
        // Contended 600k @ +20s, +40s, +60s, +80s
        for (i, sec) in [20u64, 40, 60, 80].into_iter().enumerate() {
            let td = t_e0 + Duration::from_secs(sec);
            te.on_admit(310 + i as u64, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, td - Duration::from_millis(2_400));
            te.observe_tokens_at(&ewma_e, &[mk_tok(310 + i as u64, 0, 0)], td);
            assert_eq!(ewma_e.ewma_us_per_ktok(), 1_000_000);
        }
        // 1st healthy Solo 80k @ +90s -> blends to 885,000, sets streak=1
        let t_e90 = t_e0 + Duration::from_secs(90);
        te.on_admit(320, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_e90 - Duration::from_millis(320));
        te.observe_tokens_at(&ewma_e, &[mk_tok(320, 0, 0)], t_e90);
        assert_eq!(ewma_e.ewma_us_per_ktok(), 885_000);
        assert_eq!(te.elevated_healthy_streak, 1);
        // Contended 600k @ +100s, +120s, +140s, +160s -> MUST preserve streak=1!
        for (i, sec) in [100u64, 120, 140, 160].into_iter().enumerate() {
            let td = t_e0 + Duration::from_secs(sec);
            te.on_admit(330 + i as u64, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, true, false, td - Duration::from_millis(2_400));
            te.observe_tokens_at(&ewma_e, &[mk_tok(330 + i as u64, 0, 0)], td);
            assert_eq!(te.elevated_healthy_streak, 1, "contended renewal at +{sec}s must not clear Solo recovery streak");
        }
        // 2nd healthy Solo 80k @ +180s -> MUST recover immediately to 80,000!
        let t_e180 = t_e0 + Duration::from_secs(180);
        te.on_admit(340, 4_000, mk_pinfo(ffi::DS41_PREFIX_KIND_MISS, 0, 4_000), false, false, false, t_e180 - Duration::from_millis(320));
        te.observe_tokens_at(&ewma_e, &[mk_tok(340, 0, 0)], t_e180);
        assert_eq!(ewma_e.ewma_us_per_ktok(), 80_000, "2nd healthy Solo at +180s must recover immediately");
        assert_eq!(te.elevated_healthy_streak, 0);

        // 15. Driver-level integration: short prompts, cancellations, and instant mock steps
        //     through EngineDriver never poison ewma_prefill_us_per_ktok (stays 0) while
        //     publishing rejected_samples in EwmaTelemetry.
        let lib_path = default_lib_path();
        if Path::new(lib_path).exists() {
            let cfg = ffi::EngineLoadConfig { max_slots: 4, max_model_len: 8192, ..Default::default() };
            let eng = Arc::new(
                ffi::LoadedEngine::load_with_cfg(lib_path, &cfg).expect("mock engine create"),
            );
            let driver = EngineDriver::new(Arc::clone(&eng));
            let p1 = ffi::Ds41ReqParams {
                request_id: 901,
                seed: 1,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                max_tokens: 4,
                reasoning_effort: 50,
                thinking_mode: 0,
            };
            let rx1 = driver.submit(&p1, vec![1, 2, 3, 4, 5]).expect("short submit");
            for _ in rx1 {}
            let t1 = driver.ewma_prefill_telemetry();
            assert_eq!(t1.ewma_us_per_ktok, 0, "short mock prompt must keep ewma=0");
            assert_eq!(t1.accepted_samples, 0);
            assert!(t1.rejected_samples >= 1, "short mock prompt must increment rejected_samples");
            assert_eq!(t1.last_sample_at, None);

            // Drop receiver immediately (triggers reap_unreachable / cancel drain path).
            let p2 = ffi::Ds41ReqParams { request_id: 902, max_tokens: 16, ..p1 };
            let rx2 = driver.submit(&p2, vec![7; 4096]).expect("long mock submit");
            drop(rx2);
            let p3 = ffi::Ds41ReqParams { request_id: 903, max_tokens: 2, ..p1 };
            let rx3 = driver.submit(&p3, vec![9; 16]).expect("follow-up submit");
            for _ in rx3 {}
            let t3 = driver.ewma_prefill_telemetry();
            assert_eq!(t3.ewma_us_per_ktok, 0, "cancelled/instant mock must keep ewma=0");
            assert!(t3.rejected_samples >= 2, "follow-up short prompt must also count as rejected");
            driver.shutdown();
        }
    }
}
