//! Finds answers that repeat themselves. By default it only counts them (`/health/load`, `/metrics`), and they are written to
//! their end: the rules also match good answers, such as a file with a map of equal rows. `--loop-guard` or
//! `DS41_LOOP_GUARD=1` ends a matching answer, as the production frontend does by default. `--no-loop-guard` and
//! `DS41_NO_LOOP_GUARD=1` go first.
//!
//! An answer matches when:
//! - a single token repeats `identical` times in a row (default 64; 256 inside active tool calls),
//! - any n-gram of `ngram..=ngram_max` tokens (default 32..=256) repeats `repeats` times in a row
//!   (default 4; 12 inside active tool calls), or
//! - the last `line_repeats` non-empty lines (at least `line_min` chars) within the decoded tail
//!   window (default 512 tokens; 2048 inside active tool calls) are identical (default 8; 32 inside
//!   active tool calls).

use crate::dsml_parser::{MarkedText, StreamEvent, StreamingDsmlSseState};
use crate::ffi::Ds41StepToken;
use crate::tokenizer1214::BpeTokenizer1214;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const LINE_WINDOW_TOKENS: usize = 512;
pub const TOOL_CALL_LINE_WINDOW_TOKENS: usize = 2048;
pub const MAX_TRACKED_IDS: usize = 3072; // 256 max ngram * 12 max relaxed repeats

static CLI_ON: AtomicBool = AtomicBool::new(false);
static CLI_OFF: AtomicBool = AtomicBool::new(false);
static MATCHES: AtomicU64 = AtomicU64::new(0);
static TRIPS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopGuard {
    pub ngram: usize,
    pub ngram_max: usize,
    pub repeats: usize,
    pub identical: usize,
    pub line_repeats: usize,
    pub line_min: usize,
}

impl Default for LoopGuard {
    fn default() -> Self {
        Self {
            ngram: 32,
            ngram_max: 256,
            repeats: 4,
            identical: 64,
            line_repeats: 8,
            line_min: 16,
        }
    }
}

impl LoopGuard {
    /// Tail window (in tokens) needed for `tail_text` under the active context.
    pub fn tail_window_tokens(in_tool_call: bool) -> usize {
        if in_tool_call {
            TOOL_CALL_LINE_WINDOW_TOKENS
        } else {
            LINE_WINDOW_TOKENS
        }
    }

    /// Relaxed thresholds applied while the parser is actively inside a tool call: prevents false
    /// positives on legitimate repetitive JSON/code/table arguments while still cutting genuine
    /// degeneration loops. Disabled checks (`0`) stay disabled.
    pub fn for_tool_call(&self) -> Self {
        Self {
            ngram: self.ngram,
            ngram_max: self.ngram_max,
            repeats: if self.repeats > 0 { self.repeats.max(12) } else { 0 },
            identical: if self.identical > 0 { self.identical.max(256) } else { 0 },
            line_repeats: if self.line_repeats > 0 { self.line_repeats.max(32) } else { 0 },
            line_min: self.line_min,
        }
    }

    /// Context-aware loop check: exact defaults outside tool calls, relaxed thresholds inside.
    #[allow(dead_code)]
    pub fn check_in_context(&self, ids: &[u32], tail_text: &str, in_tool_call: bool) -> Option<usize> {
        if in_tool_call {
            self.for_tool_call().check(ids, tail_text)
        } else {
            self.check(ids, tail_text)
        }
    }

    /// Detect trailing single-token runs, periodic token cycles, or repeated non-empty lines.
    /// Returns the number of tokens to retain before truncation, or `None` if no loop is active.
    pub fn check(&self, ids: &[u32], tail_text: &str) -> Option<usize> {
        self.check_impl(ids, tail_text, false)
    }

    /// Streaming variant: ignores an unterminated trailing line so a line whose prefix matches
    /// earlier lines cannot falsely trigger before its distinguishing suffix arrives.
    pub fn check_streaming(&self, ids: &[u32], tail_text: &str) -> Option<usize> {
        self.check_impl(ids, tail_text, true)
    }

    fn check_impl(&self, ids: &[u32], tail_text: &str, streaming: bool) -> Option<usize> {
        let total = ids.len();
        if total == 0 {
            return None;
        }
        if let Some(keep) = self.detect_single_token_run(ids) {
            return Some(keep);
        }
        if let Some(keep) = self.detect_periodic_cycle(ids) {
            return Some(keep);
        }
        if self.detect_repeated_lines(tail_text, streaming) {
            return Some(total);
        }
        None
    }

    fn detect_single_token_run(&self, ids: &[u32]) -> Option<usize> {
        if self.identical == 0 || ids.len() < self.identical {
            return None;
        }
        let tail_tok = *ids.last()?;
        let mut run_len = 0usize;
        for &tok in ids.iter().rev() {
            if tok == tail_tok {
                run_len += 1;
            } else {
                break;
            }
        }
        (run_len >= self.identical).then(|| ids.len() - run_len + 1)
    }

    fn detect_periodic_cycle(&self, ids: &[u32]) -> Option<usize> {
        if self.ngram == 0 || self.repeats == 0 {
            return None;
        }
        let upper = self.ngram_max.max(self.ngram).min(ids.len() / self.repeats);
        for span in self.ngram..=upper {
            let tail_window = &ids[ids.len() - span * self.repeats..];
            let anchor = &tail_window[tail_window.len() - span..];
            if tail_window.chunks_exact(span).all(|chunk| chunk == anchor) {
                return Some(ids.len() - (self.repeats - 1) * span);
            }
        }
        None
    }

    fn detect_repeated_lines(&self, tail_text: &str, streaming: bool) -> bool {
        if self.line_repeats == 0 || self.line_min == 0 {
            return false;
        }
        // Rust's `str::lines()` treats `\n` and `\r\n` as line terminators (NOT bare `\r`).
        // Ignore an unterminated trailing line only while streaming (`!is_final`); once generation
        // finishes, evaluate the final line too so trailing-line loops without a final `\n` are caught.
        let completed_text = if streaming && !tail_text.ends_with('\n') {
            match tail_text.rfind('\n') {
                Some(pos) => &tail_text[..=pos],
                None => return false,
            }
        } else {
            tail_text
        };
        let mut lines = completed_text
            .lines()
            .rev()
            .map(str::trim_end)
            .filter(|line| !line.trim().is_empty());
        let Some(reference) = lines.next() else {
            return false;
        };
        if reference.chars().count() < self.line_min {
            return false;
        }
        let consecutive = 1 + lines.take_while(|&line| line == reference).count();
        consecutive >= self.line_repeats
    }
}

pub fn set_cli(on: bool, off: bool) {
    CLI_ON.store(on, Ordering::Relaxed);
    CLI_OFF.store(off, Ordering::Relaxed);
}

/// Does an answer that matches end there?
pub fn cuts() -> bool {
    #[cfg(test)]
    if CUTS_IN_THIS_TEST.get() {
        return true;
    }
    let env = |name| std::env::var(name).is_ok_and(|v: String| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
    let on = CLI_ON.load(Ordering::Relaxed) || env("DS41_LOOP_GUARD");
    on && !CLI_OFF.load(Ordering::Relaxed) && !env("DS41_NO_LOOP_GUARD")
}

#[cfg(test)]
thread_local! {
    pub static CUTS_IN_THIS_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Answers that matched, ended or not.
pub fn matches_total() -> u64 {
    MATCHES.load(Ordering::Relaxed)
}

/// Answers that were ended.
pub fn trips_total() -> u64 {
    TRIPS.load(Ordering::Relaxed)
}

/// Bounded-memory incremental per-request repetition tracker.
/// Retains bounded rolling buffers: at most `2 * max_ids` recent token IDs between amortized
/// compactions (`max_ids >= 3,072`) and at most `TOOL_CALL_LINE_WINDOW_TOKENS` (2,048) decoded
/// token pieces (memory proportional to decoded token byte length across that window), while
/// tracking `total_tokens` and `identical_run` independently across arbitrary stream lengths.
pub struct StreamLoopTracker {
    guard: Option<LoopGuard>,
    cuts: bool,
    max_ids: usize,
    total_tokens: usize,
    last_token_id: Option<u32>,
    identical_run: usize,
    ids: Vec<u32>,
    text_bytes: Vec<u8>,
    text_head: usize,
    text_lens: VecDeque<usize>,
}

impl StreamLoopTracker {
    pub fn new(guard: Option<LoopGuard>) -> Self {
        let max_ids = guard
            .as_ref()
            .map(|g| {
                let relaxed = g.for_tool_call();
                let ngram_need = relaxed.ngram_max.max(relaxed.ngram).saturating_mul(relaxed.repeats);
                MAX_TRACKED_IDS.max(ngram_need)
            })
            .unwrap_or(MAX_TRACKED_IDS);
        Self {
            guard,
            cuts: cuts(),
            max_ids,
            total_tokens: 0,
            last_token_id: None,
            identical_run: 0,
            ids: Vec::new(),
            text_bytes: Vec::new(),
            text_head: 0,
            text_lens: VecDeque::new(),
        }
    }

    pub fn active() -> Self {
        Self::new(Some(LoopGuard::default()))
    }

    /// `push_token` for an answer that is served: how much of it to keep, if it ends here. An answer counts once, and after
    /// that nothing looks at it any more.
    #[allow(dead_code)]
    pub fn watch(&mut self, token_id: i32, piece_text: &str, in_tool_call: bool) -> Option<usize> {
        self.watch_step(token_id, piece_text, in_tool_call, false)
    }

    pub fn watch_step(&mut self, token_id: i32, piece_text: &str, in_tool_call: bool, is_final: bool) -> Option<usize> {
        let keep = self.push_token_step(token_id, piece_text, in_tool_call, is_final)?;
        self.guard = None;
        MATCHES.fetch_add(1, Ordering::Relaxed);
        self.cuts.then(|| {
            TRIPS.fetch_add(1, Ordering::Relaxed);
            keep
        })
    }

    /// Evaluate any unterminated trailing line when a stream terminates on EOS without a trailing `\n`.
    pub fn finish_watch(&mut self, in_tool_call: bool) -> Option<usize> {
        let guard = self.guard.as_ref()?;
        let eff = if in_tool_call {
            guard.for_tool_call()
        } else {
            guard.clone()
        };
        let win_tokens = LoopGuard::tail_window_tokens(in_tool_call);
        let mut tail_len_bytes = 0usize;
        for &l in self.text_lens.iter().rev().take(win_tokens) {
            tail_len_bytes = tail_len_bytes.saturating_add(l);
        }
        let start = self.text_bytes.len().saturating_sub(tail_len_bytes).max(self.text_head);
        let tail = String::from_utf8_lossy(&self.text_bytes[start..]);
        let eff_no_ident = LoopGuard { identical: 0, ..eff };
        let keep_rel = eff_no_ident.check(&self.ids, &tail)?;
        let abs_base = self.total_tokens.saturating_sub(self.ids.len());
        let keep = abs_base.saturating_add(keep_rel);
        self.guard = None;
        MATCHES.fetch_add(1, Ordering::Relaxed);
        self.cuts.then(|| {
            TRIPS.fetch_add(1, Ordering::Relaxed);
            keep
        })
    }

    pub fn enabled(&self) -> bool {
        self.guard.is_some()
    }

    #[cfg(test)]
    pub fn approx_heap_bytes(&self) -> usize {
        self.ids.capacity() * std::mem::size_of::<u32>()
            + self.text_bytes.capacity()
            + self.text_lens.capacity() * std::mem::size_of::<usize>()
    }

    #[allow(dead_code)]
    pub fn push_token(&mut self, token_id: i32, piece_text: &str, in_tool_call: bool) -> Option<usize> {
        self.push_token_step(token_id, piece_text, in_tool_call, false)
    }

    pub fn push_token_step(&mut self, token_id: i32, piece_text: &str, in_tool_call: bool, is_final: bool) -> Option<usize> {
        let guard = self.guard.as_ref()?;
        let eff = if in_tool_call {
            guard.for_tool_call()
        } else {
            guard.clone()
        };
        let tid = token_id as u32;
        self.total_tokens = self.total_tokens.saturating_add(1);
        if self.last_token_id == Some(tid) {
            self.identical_run = self.identical_run.saturating_add(1);
        } else {
            self.last_token_id = Some(tid);
            self.identical_run = 1;
        }

        // Maintain bounded rolling ID window (max_ids <= 2 * max_ids before amortized compaction).
        self.ids.push(tid);
        if self.ids.len() >= self.max_ids.saturating_mul(2) {
            let drop_n = self.ids.len() - self.max_ids;
            self.ids.drain(..drop_n);
        }

        // Maintain bounded rolling decoded text window (<= TOOL_CALL_LINE_WINDOW_TOKENS tokens).
        let piece_bytes = piece_text.as_bytes();
        self.text_bytes.extend_from_slice(piece_bytes);
        self.text_lens.push_back(piece_bytes.len());
        while self.text_lens.len() > TOOL_CALL_LINE_WINDOW_TOKENS {
            if let Some(old_len) = self.text_lens.pop_front() {
                self.text_head = self.text_head.saturating_add(old_len);
            }
        }
        if self.text_head >= 16_384 && self.text_head >= self.text_bytes.len() / 2 {
            self.text_bytes.drain(..self.text_head);
            self.text_head = 0;
            if self.text_bytes.capacity() > 65_536 && self.text_bytes.len() <= 32_768 {
                self.text_bytes.shrink_to(65_536);
            }
        }

        // 1. Identical single-token run (exact absolute keep offset via independent counter).
        if eff.identical > 0 && self.identical_run >= eff.identical {
            return Some(self.total_tokens.saturating_sub(self.identical_run) + 1);
        }

        // 2. N-gram repetition over bounded rolling ID slice + 3. Line repetition over tail text.
        let win_tokens = LoopGuard::tail_window_tokens(in_tool_call);
        let mut tail_len_bytes = 0usize;
        for &l in self.text_lens.iter().rev().take(win_tokens) {
            tail_len_bytes = tail_len_bytes.saturating_add(l);
        }
        let start = self.text_bytes.len().saturating_sub(tail_len_bytes).max(self.text_head);
        let tail = String::from_utf8_lossy(&self.text_bytes[start..]);
        let eff_no_ident = LoopGuard { identical: 0, ..eff };
        let keep_rel = if is_final {
            eff_no_ident.check(&self.ids, &tail)?
        } else {
            eff_no_ident.check_streaming(&self.ids, &tail)?
        };
        let abs_base = self.total_tokens.saturating_sub(self.ids.len());
        Some(abs_base.saturating_add(keep_rel))
    }
}

/// The tracker for one answer, in front of the loops that serve it. They work a step at a time, and a step can have several
/// tokens: the step ends with the token that closes the loop, as if the engine had written no more.
pub struct AnswerGuard<'t> {
    tracker: StreamLoopTracker,
    tokenizer: &'t BpeTokenizer1214,
    /// Only to know whether the answer is inside of a tool call.
    parser: StreamingDsmlSseState,
    pending: Vec<u8>,
    text: MarkedText,
    events: Vec<StreamEvent>,
}

impl<'t> AnswerGuard<'t> {
    /// `pending` are the bytes of an unfinished character that the prompt ends with.
    pub fn new(tokenizer: &'t BpeTokenizer1214, thinking: bool, tools: bool, pending: &[u8]) -> Self {
        Self {
            tracker: StreamLoopTracker::active(),
            tokenizer,
            parser: StreamingDsmlSseState::new(thinking, tools),
            pending: pending.to_vec(),
            text: MarkedText::default(),
            events: Vec::new(),
        }
    }

    /// The part of the step to serve. If the answer loops and has to end (`cuts`): with how many of its tokens there are without the repetitions.
    pub fn cut<'s>(&mut self, step: &'s [Ds41StepToken]) -> (&'s [Ds41StepToken], Option<usize>) {
        if !self.tracker.enabled() {
            return (step, None);
        }
        for (i, t) in step.iter().enumerate() {
            let last = t.is_finished != 0;
            if t.token_id != crate::EOS_TOKEN_ID && !(last && t.finish_reason == 3) {
                self.text.clear();
                self.tokenizer.decode_marked_step(&[t.token_id], &mut self.pending, last, &mut self.text, &mut false);
                self.events.clear();
                self.parser.push(&self.text, false, &crate::format_non_string_param_json, &mut self.events);
                let keep = self.tracker.watch_step(t.token_id, self.text.as_str(), self.parser.in_tool_call(), last);
                if keep.is_some() {
                    return (&step[..=i], keep);
                }
            } else if last {
                let keep = self.tracker.finish_watch(self.parser.in_tool_call());
                if keep.is_some() {
                    return (&step[..=i], keep);
                }
            }
            if last {
                break;
            }
        }
        (step, None)
    }
}

/// Why an answer that loops ended: next to `"finish_reason":"length"`, and the `stop_reason` of the Messages API.
pub const REASON: &str = "repetition_guard";

/// What follows the finish reason in the answers of the OpenAI routes.
pub fn stop_reason_field(looped: bool) -> &'static str {
    if looped { ",\"stop_reason\":\"repetition_guard\"" } else { "" }
}

pub fn prometheus() -> String {
    format!(
        "# HELP ds41_loop_guard_matches_total Generations that matched the repetition rules, truncated or not.\n\
         # TYPE ds41_loop_guard_matches_total counter\nds41_loop_guard_matches_total {}\n\
         # HELP ds41_loop_guard_trips_total Total generations truncated by the repetition loop guard.\n\
         # TYPE ds41_loop_guard_trips_total counter\nds41_loop_guard_trips_total {}\n",
        matches_total(),
        trips_total()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_loop_guard_triggers_and_boundaries() {
        let g = LoopGuard::default();

        // 1. N-gram repetition (period 36 repeated 4 times)
        let cycle: Vec<u32> = (0..6).collect();
        let ids: Vec<u32> = cycle.iter().cycle().take(36 * 4).copied().collect();
        assert_eq!(g.check(&ids, ""), Some(36));
        assert_eq!(g.check(&ids[..36 * 4 - 1], ""), None);

        // 2. Identical single-token run (64 repeats vs 63)
        assert_eq!(g.check(&vec![7; 63], ""), None);
        assert_eq!(g.check(&vec![7; 64], ""), Some(1));

        // 3. Repeated non-empty lines (>= 16 chars, 8 repeats vs 7; short lines ignored)
        let line = "line that repeats itself\n";
        assert_eq!(g.check(&[1, 2, 3], &line.repeat(7)), None);
        assert_eq!(g.check(&[1, 2, 3], &line.repeat(8)), Some(3));
        assert_eq!(g.check(&[1, 2, 3], &"short\n".repeat(8)), None);

        // 4. Streaming check must NOT prematurely trip on an unterminated 8th line whose prefix
        // matches lines 1..7 before its distinguishing suffix arrives.
        let unterminated_8th = format!("{}line that repeats itself", line.repeat(7));
        assert_eq!(g.check_streaming(&[1, 2, 3], &unterminated_8th), None);
        let diverged_8th = format!("{unterminated_8th} — unique ending\n");
        assert_eq!(g.check_streaming(&[1, 2, 3], &diverged_8th), None);
        assert_eq!(g.check_streaming(&[1, 2, 3], &line.repeat(8)), Some(3));
        // Bare '\r' is NOT a Rust str::lines() terminator, so streaming must treat it as unterminated.
        let bare_cr_8th = format!("{}line that repeats itself\r", line.repeat(7));
        assert_eq!(g.check_streaming(&[1, 2, 3], &bare_cr_8th), None);
        // Final completion (`finish_watch` / `is_final=true`) DOES evaluate an unterminated 8th line.
        let mut fin_tracker = StreamLoopTracker::new(Some(LoopGuard::default()));
        for i in 0..7 {
            assert_eq!(fin_tracker.push_token_step(i + 10, line, false, false), None);
        }
        assert_eq!(fin_tracker.push_token_step(99, "line that repeats itself", false, false), None);
        assert_eq!(fin_tracker.push_token_step(100, "", false, true), Some(9));
    }

    #[test]
    fn tool_call_relaxed_thresholds_and_windows() {
        let g = LoopGuard::default();
        assert_eq!(LoopGuard::tail_window_tokens(false), 512);
        assert_eq!(LoopGuard::tail_window_tokens(true), 2048);

        let relaxed = g.for_tool_call();
        assert_eq!(relaxed.repeats, 12);
        assert_eq!(relaxed.identical, 256);
        assert_eq!(relaxed.line_repeats, 32);

        // 4 repeats of a 36-token JSON block trips outside tool calls, allowed inside tool calls;
        // 12 repeats still trips inside tool calls.
        let unit: Vec<u32> = (100..136).collect();
        let four: Vec<u32> = unit.iter().cycle().take(36 * 4).copied().collect();
        let eleven: Vec<u32> = unit.iter().cycle().take(36 * 11).copied().collect();
        let twelve: Vec<u32> = unit.iter().cycle().take(36 * 12).copied().collect();
        assert_eq!(g.check_in_context(&four, "", false), Some(36));
        assert_eq!(g.check_in_context(&four, "", true), None);
        assert_eq!(g.check_in_context(&eleven, "", true), None);
        assert_eq!(g.check_in_context(&twelve, "", true), Some(36));

        // 64 identical tokens allowed inside tool calls, 256 trips.
        assert_eq!(g.check_in_context(&vec![42; 64], "", true), None);
        assert_eq!(g.check_in_context(&vec![42; 256], "", true), Some(1));

        // 8 repeated JSON lines allowed inside tool calls, 32 trips.
        let row = "  {\"key\": \"repeated_value\"},\n";
        assert_eq!(g.check_in_context(&[1], &row.repeat(8), false), Some(1));
        assert_eq!(g.check_in_context(&[1], &row.repeat(8), true), None);
        assert_eq!(g.check_in_context(&[1], &row.repeat(31), true), None);
        assert_eq!(g.check_in_context(&[1], &row.repeat(32), true), Some(1));

        // Disabled check (`0`) remains disabled in tool calls.
        let disabled = LoopGuard { repeats: 0, identical: 0, line_repeats: 0, ..g };
        let relaxed_disabled = disabled.for_tool_call();
        assert_eq!((relaxed_disabled.repeats, relaxed_disabled.identical, relaxed_disabled.line_repeats), (0, 0, 0));
    }

    #[test]
    fn a_match_counts_once_and_ends_the_answer_only_if_asked_for() {
        for cuts in [false, true] {
            CUTS_IN_THIS_TEST.set(cuts);
            let before = (matches_total(), trips_total());
            let mut tracker = StreamLoopTracker::active();
            for i in 0..63 {
                assert_eq!(tracker.watch(99, "x", false), None, "step {i}");
            }
            assert_eq!(tracker.watch(99, "x", false), cuts.then_some(1));
            assert!(matches_total() > before.0 && trips_total() >= before.1 + u64::from(cuts));
            assert!(!tracker.enabled());
            for _ in 0..300 {
                assert_eq!(tracker.watch(99, "x", false), None);
            }
        }
    }

    #[test]
    fn r3_m15_bounded_rolling_memory_for_131k_tokens() {
        let mut tracker = StreamLoopTracker::new(Some(LoopGuard::default()));
        // Push 131,072 non-repetitive tokens (~8 B text each) and verify memory stays O(1) (< 128 KiB)!
        for i in 0..131_072u32 {
            let tid = (i.wrapping_mul(2654435761) >> 15) as i32;
            let piece = format!("t{:04x} ", i & 0xffff);
            assert_eq!(tracker.push_token(tid, &piece, false), None);
        }
        assert!(
            tracker.approx_heap_bytes() < 128 * 1024,
            "131K-token tracker must stay strictly bounded (< 128 KiB), got {} B",
            tracker.approx_heap_bytes()
        );
        // Identical run after 131,072 tokens still trips at exact absolute keep = 131,073!
        for _ in 0..63 {
            assert_eq!(tracker.push_token(777_777, "dup", false), None);
        }
        assert_eq!(tracker.push_token(777_777, "dup", false), Some(131_073));
    }
}
