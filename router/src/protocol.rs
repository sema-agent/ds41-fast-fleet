//! Protocol-aware request normalization, originating in `tools/deepseek-router/protocol.py`.
//!
//! - OpenAI (`/v1/chat/completions`): `custom_params.rdp_lambda` overrides the `:nsfw` suffix and must
//!   exactly match a canonical tier; thinking / effort resolution mirrors `protocol.py:162-209`.
//! - Anthropic (`/v1/messages*`, `/anthropic/v1/messages*`): strips a `[0-9A-Za-z]+` bracket suffix BEFORE the
//!   `:nsfw` check, ignores `custom_params`, thinking / `output_config.effort` mirror `protocol.py:212-229`.
//! - Prefix anchors: 4096-byte chained BLAKE2b-128 blocks over a deterministic, budgeted walk of tools /
//!   system / messages, consuming the compact typed AST produced by `stream_fold` (folded long image
//!   strings are streamed straight from the raw body: zero whole-string allocation).
//! - `ParseLimiter`: bounded blocking-parse scheduler; permit, `BodyLease`, inflight guard, cancel flag and
//!   deadline are ALL moved into the blocking closure so nothing is released before the closure exits.

use crate::budget::{BodyLease, ChunkedBody};
use crate::crypto::{blake2b_16, hex_encode, Blake2b16};
use crate::sse::WireProtocol;
use crate::stream_fold::{
    classify_number_from_arena, parse_chunked_body, stream_decoded_utf8, try_sample_raw_ascii_hmt, ArenaStr, ArrayHead,
    CompactArena, CompactVal, FoldError, HmtResult, HmtSampler, NumVal, ObjHead, ParsedDoc, CHECK_EVERY_BYTES,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

pub const OPENAI_CHAT_PATHS: &[&str] = &["/v1/chat/completions"];
pub const ANTHROPIC_MSG_PATHS: &[&str] = &["/v1/messages", "/anthropic/v1/messages"];
pub const ANTHROPIC_COUNT_PATHS: &[&str] = &["/v1/messages/count_tokens", "/anthropic/v1/messages/count_tokens"];
pub const ALL_POST_PATHS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/messages",
    "/anthropic/v1/messages",
    "/v1/messages/count_tokens",
    "/anthropic/v1/messages/count_tokens",
];
pub const GENERATION_PATHS: &[&str] = &["/v1/chat/completions", "/v1/messages", "/anthropic/v1/messages"];

pub const MAX_SESSION_KEY_BYTES: usize = 256;
pub const ANCHOR_BLOCK_BYTES: usize = 4096;
pub const MAX_ANCHORS_PER_REQ: usize = 64;
pub const EST_ROWS_PER_IMAGE: u32 = 1100;
pub const MAX_SPOOL_IMG_HASHES: usize = 128;
pub const INLINE_PARSE_MAX_BYTES: usize = 64 * 1024;
pub const MAX_DEPTH: usize = 64;
pub const MAX_KEY_BYTES: usize = 1024;
pub const PREAMBLE_NODES_LARGE: i64 = 65_536;
pub const PREAMBLE_BYTES_LARGE: i64 = 2_097_152;
pub const MAX_LIVE_SORT_ALLOC_BYTES: usize = 4 * 1024 * 1024;
pub const BODY_NODES_LARGE: i64 = 65536;
pub const BODY_BYTES_LARGE: i64 = 4_194_304;
pub const INLINE_NODES_LIMIT: i64 = 4096;
pub const INLINE_BYTES_LIMIT: i64 = 262_144;
pub const DEFAULT_ALLOWED_RDP_TIERS: &[f64] = &[0.0, 1.0];
pub const VISION_PROBE_MAX_BYTES: usize = 4096;

pub fn is_anthropic_path(path: &str) -> bool {
    ANTHROPIC_MSG_PATHS.contains(&path) || ANTHROPIC_COUNT_PATHS.contains(&path)
}

pub fn is_generation_path(path: &str) -> bool {
    GENERATION_PATHS.contains(&path)
}

pub fn protocol_for_path(path: &str) -> WireProtocol {
    if is_anthropic_path(path) {
        WireProtocol::Anthropic
    } else {
        WireProtocol::OpenAi
    }
}

// ---------------------------------------------------------------------------------------------
// orjson-compatible JSON text helpers
// ---------------------------------------------------------------------------------------------

/// `orjson` string escaping: `"` `\\` and C0 controls (`\b \t \n \f \r` short form, else `\u00xx` lowercase);
/// everything else (including `/`, DEL and non-ASCII) is emitted raw.
pub fn write_json_str(out: &mut Vec<u8>, s: &[u8]) {
    out.push(b'"');
    for &b in s {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x09 => out.extend_from_slice(b"\\t"),
            0x0a => out.extend_from_slice(b"\\n"),
            0x0c => out.extend_from_slice(b"\\f"),
            0x0d => out.extend_from_slice(b"\\r"),
            0x00..=0x1f => {
                out.extend_from_slice(b"\\u00");
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push(HEX[(b >> 4) as usize]);
                out.push(HEX[(b & 0xf) as usize]);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

/// `protocol.py:make_error_payload` byte-exact (orjson compact, insertion-ordered keys).
pub fn make_error_payload(protocol: WireProtocol, status: u16, err_type: &str, message: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(96 + message.len());
    match protocol {
        WireProtocol::Anthropic => {
            out.extend_from_slice(b"{\"type\":\"error\",\"error\":{\"type\":");
            write_json_str(&mut out, err_type.as_bytes());
            out.extend_from_slice(b",\"message\":");
            write_json_str(&mut out, message.as_bytes());
            out.extend_from_slice(b"}}");
        }
        WireProtocol::OpenAi => {
            out.extend_from_slice(b"{\"error\":{\"message\":");
            write_json_str(&mut out, message.as_bytes());
            out.extend_from_slice(b",\"type\":");
            write_json_str(&mut out, err_type.as_bytes());
            out.extend_from_slice(b",\"param\":null,\"code\":");
            out.extend_from_slice(status.to_string().as_bytes());
            out.extend_from_slice(b"}}");
        }
    }
    out
}

/// Split Rust's shortest `{:e}` rendering into (digits-without-dot, exponent10).
fn float_digits_exp(f: f64) -> (String, i32) {
    let s = format!("{:e}", f.abs());
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let digits: String = m.chars().filter(|c| *c != '.').collect();
    (digits, e.parse::<i32>().unwrap_or(0))
}

fn decimal_from_digits(digits: &str, exp: i32) -> String {
    // value = 0.d1d2.. * 10^(exp+1)  i.e. d1.d2d3.. * 10^exp
    if exp >= 0 {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            format!("{}{}.0", digits, "0".repeat(int_len - digits.len()))
        } else {
            format!("{}.{}", &digits[..int_len], &digits[int_len..])
        }
    } else {
        format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

fn sci_from_digits(digits: &str, exp: i32, pad2: bool) -> String {
    let mant = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.to_string() };
    let sign = if exp < 0 { '-' } else { '+' };
    let ea = exp.abs();
    if pad2 {
        format!("{mant}e{sign}{ea:02}")
    } else {
        format!("{mant}e{sign}{ea}")
    }
}

/// `orjson.dumps(float)` (3.13): decimal for exponents in `[-5, 16)`, else `d.ddde+XX` without exponent padding.
pub fn orjson_float(f: f64) -> String {
    if !f.is_finite() {
        return "null".to_string();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let (digits, exp) = float_digits_exp(f);
    let body = if (-5..16).contains(&exp) { decimal_from_digits(&digits, exp) } else { sci_from_digits(&digits, exp, false) };
    if f < 0.0 {
        format!("-{body}")
    } else {
        body
    }
}

/// CPython `repr(float)`.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let (digits, exp) = float_digits_exp(f);
    let body = if (-4..16).contains(&exp) { decimal_from_digits(&digits, exp) } else { sci_from_digits(&digits, exp, true) };
    if f < 0.0 {
        format!("-{body}")
    } else {
        body
    }
}

/// CPython `format(f, "g")` (6 significant digits).
pub fn py_format_g(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    if !f.is_finite() {
        return py_float_repr(f);
    }
    let s = format!("{:.5e}", f.abs());
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i32 = e.parse().unwrap_or(0);
    let neg = f < 0.0;
    let mut out = if (-4..6).contains(&exp) {
        let prec = (5 - exp).max(0) as usize;
        let mut t = format!("{:.*}", prec, f.abs());
        if t.contains('.') {
            while t.ends_with('0') {
                t.pop();
            }
            if t.ends_with('.') {
                t.pop();
            }
        }
        t
    } else {
        let mut mm = m.to_string();
        if mm.contains('.') {
            while mm.ends_with('0') {
                mm.pop();
            }
            if mm.ends_with('.') {
                mm.pop();
            }
        }
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mm}e{sign}{:02}", exp.abs())
    };
    if neg {
        out.insert(0, '-');
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Small Python-semantics helpers
// ---------------------------------------------------------------------------------------------

/// `str.isspace()` for a single char (CPython `Py_UNICODE_ISSPACE`).
pub fn py_isspace(c: char) -> bool {
    matches!(c, '\u{09}'..='\u{0d}' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// Mirror of dsfront `anthropic.rs:125-135` / `protocol.py:strip_bracket_suffix`.
pub fn strip_bracket_suffix(m: &str) -> &str {
    if let Some(body) = m.strip_suffix(']') {
        if let Some(open_idx) = body.rfind('[') {
            let inner = &body[open_idx + 1..];
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return &body[..open_idx];
            }
        }
    }
    m
}

fn first_chars(s: &str, k: usize) -> &str {
    match s.char_indices().nth(k) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

pub fn hash_session_key(model_family: &str, raw_key: &[u8]) -> Option<[u8; 16]> {
    if raw_key.is_empty() || raw_key.len() > MAX_SESSION_KEY_BYTES {
        return None;
    }
    let mut h = Blake2b16::new();
    h.update(model_family.as_bytes());
    h.update(&[0]);
    h.update(raw_key);
    Some(h.finalize())
}

// ---------------------------------------------------------------------------------------------
// Route metadata
// ---------------------------------------------------------------------------------------------

/// Reason why a generation-path request produced empty prefix anchors (`anchors.is_empty()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorSkipReason {
    /// Anchors were produced, or skip tracking does not apply (e.g. `auth_only` / `count_tokens`).
    None,
    /// Preamble (`tools` / raw `system`) reached `MAX_DEPTH`.
    PreambleDepth,
    /// Preamble object key exceeded `MAX_KEY_BYTES` and fell back to `KD` summary.
    PreambleKeyLen,
    /// Preamble exceeded the node or byte walk budget (`pre_truncated`).
    PreambleTruncated,
    /// Request lacked a `messages` array or had empty `messages: []` with no preamble anchors.
    NoMessages,
    /// Defensive fallback for any other empty-anchor outcome on a generation path.
    Other,
}

impl AnchorSkipReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PreambleDepth => "preamble_depth",
            Self::PreambleKeyLen => "preamble_key_len",
            Self::PreambleTruncated => "preamble_truncated",
            Self::NoMessages => "no_messages",
            Self::Other => "other",
        }
    }
}

/// Cumulative image coverage through an anchor. A partial summary counts bytes;
/// visual rows are cached only once the entire summary has been hashed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AnchorImageCoverage {
    pub rows: u32,
    pub bytes: usize,
}

/// Strict wire-order causal proof attached to an anchor for Wave 2 `PF_YIELD` `pf_yield_new` gating.
/// Emitted ONLY at closed, non-reordering boundaries when the entire prefix passed the positive
/// whitelist (exact wire JSON key order via `prep_dict` + known `dsfront` roles/fields/types).
/// Any reordered span or unhandled construct emits `None`, and unhandled constructs latch
/// `strict_broken = true` (`total_rendered_tokens_upper = Some(u64::MAX)` -> `suffix_bound_unproven`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorStrictProof {
    pub strict_hash: [u8; 16],
    pub render_upper: u64,
}

// Extra checkpoints are kept in descending order, with positions in the original write sample.
type LookupCheckpoint = (usize, ([u8; 16], usize), AnchorImageCoverage, Option<AnchorStrictProof>);

#[derive(Default)]
pub struct RoutingAnchors {
    pub record: Vec<([u8; 16], usize)>,
    /// Strict wire-order hash per recorded anchor (aligned 1:1 with `record`); written ONLY on
    /// `AffinityEvidence::Terminal` completion so Wave 2 `pf_yield_new` requires exact wire-order
    /// match between the cached request and the incoming request (Review Surface B R3 High #1).
    pub record_strict_hashes: Vec<Option<[u8; 16]>>,
    expanded_lookup: Option<Vec<([u8; 16], usize)>>,
    pub images: Vec<AnchorImageCoverage>,
    /// Strict wire-order causal proof `(strict_hash, render_upper)` per lookup anchor (aligned 1:1
    /// with `lookup()`). `None` inside reordered sections or whenever positive whitelist fails.
    pub strict_proofs: Vec<Option<AnchorStrictProof>>,
}

impl RoutingAnchors {
    pub fn lookup(&self) -> &[([u8; 16], usize)] {
        self.expanded_lookup.as_deref().unwrap_or(&self.record)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouteMeta {
    pub endpoint: String,
    pub protocol: WireProtocol,
    pub model: String,
    /// Canonical base model name (with `:nsfw` stripped when present) used for cache/leader keys.
    pub base_model: String,
    /// True iff the canonical wire model carried the `:nsfw` suffix (after Anthropic bracket strip).
    pub is_nsfw: bool,
    pub effective_lambda: f64,
    pub rdp_invalid: bool,
    pub rdp_error_msg: String,
    /// True whenever request interpretation depends on canonical RDP contract v2
    /// (explicit non-zero OpenAI override, OpenAI whitespace trimming, or Anthropic non-`[1m]` bracket suffix).
    pub requires_rdp_contract_v2: bool,
    pub model_family: String,
    pub thinking_mode: bool,
    pub effort_budget: String,
    pub is_stream: bool,
    pub session_hash: Option<[u8; 16]>,
    pub anchors: Vec<([u8; 16], usize)>,
    pub anchor_images: Vec<AnchorImageCoverage>,
    pub anchor_strict_proofs: Vec<Option<AnchorStrictProof>>,
    lookup_checkpoints: Vec<LookupCheckpoint>,
    /// Provable conservative upper bound on total `dsfront`-rendered prompt tokens (`<= 1 tok/UTF-8 byte`
    /// plus per-message/block/DSML/pyjson margins). `Some(u64::MAX)` when walk was lossy/truncated.
    pub total_rendered_tokens_upper: Option<u64>,
    /// Deduplicated BLAKE2b-128 digests (decoded binary bytes) of valid strict-base64 inline
    /// images collected during canonical walk (capped at [`MAX_SPOOL_IMG_HASHES`]).
    pub spool_img_hashes: Vec<[u8; 16]>,
    /// Portion of canonical_prompt_bytes occupied by compact image summaries.
    pub canonical_image_bytes: usize,
    /// Semantic bytes walked by the anchor builder (excluding NUL-escape inflation),
    /// including compact summaries for image payloads.
    pub canonical_prompt_bytes: usize,
    /// Exact semantic byte offset right after the system/tools/response_format preamble
    /// and before the first conversation message. Used to distinguish shared shallow
    /// system/tools preambles from deep conversation history.
    pub preamble_end_bytes: usize,
    /// True when the request encountered an unverified mutable remote image URL (`http(s)://`
    /// without `fingerprint`/`image_key`/`key`), truncating exact anchors & coalescing at that point.
    pub has_mutable_image_url: bool,
    /// True when the canonical prompt walk truncated, hit depth/key-length limits,
    /// summarized non-image payloads, skipped retained reasoning, or lacked `messages`.
    pub canonical_prompt_lossy: bool,
    /// True when the request carries non-empty enabled `tools` (not suppressed by `tool_choice="none"`)
    /// OR an active `response_format` / `output_config.format` schema injected into system preamble.
    pub has_enabled_tools: bool,
    pub anchor_skip_reason: AnchorSkipReason,
    pub parse_error: Option<String>,
    pub bad_request_code: Option<String>,
    pub folded_strings: u64,
    pub folded_bytes: u64,
    /// Upper-bound serialized byte size of top-level `tools` / `functions` / `response_format` / `output_config`.
    pub schema_decl_bytes: u64,
    /// Count of messages and content-array blocks across `system` and `messages`.
    pub msg_and_block_count: u64,
    /// Count of historical `tool_calls` / `function_call` / `tool_use` entries across `messages`.
    pub tool_call_count: u64,
    /// Upper bound on historical tool call DSML parameters (`count(':') + count('\u') + 1` per call).
    pub tool_param_bound: u64,
    /// Full raw HTTP body count of `<ascii_digit>('e'|'E')` occurrences (upper-bounds `pyjson::float_repr`).
    pub body_exp_bound: u64,
}

impl RouteMeta {
    pub fn take_routing_anchors(&mut self) -> RoutingAnchors {
        let record = std::mem::take(&mut self.anchors);
        let mut images = std::mem::take(&mut self.anchor_images);
        let mut strict_proofs = std::mem::take(&mut self.anchor_strict_proofs);
        let record_strict_hashes: Vec<Option<[u8; 16]>> =
            strict_proofs.iter().map(|p| p.map(|x| x.strict_hash)).collect();
        let extra = std::mem::take(&mut self.lookup_checkpoints);
        let expanded_lookup = if extra.is_empty() {
            None
        } else {
            let mut lookup = Vec::with_capacity(record.len() + extra.len());
            lookup.extend_from_slice(&record);
            images.reserve(extra.len());
            strict_proofs.reserve(extra.len());
            for (pos, anchor, coverage, proof) in extra {
                lookup.insert(pos, anchor);
                images.insert(pos, coverage);
                strict_proofs.insert(pos, proof);
            }
            Some(lookup)
        };
        RoutingAnchors { record, record_strict_hashes, expanded_lookup, images, strict_proofs }
    }

    pub fn new(endpoint: &str) -> Self {
        Self {
            endpoint: endpoint.to_string(),
            protocol: protocol_for_path(endpoint),
            model: String::new(),
            base_model: String::new(),
            is_nsfw: false,
            effective_lambda: 0.0,
            rdp_invalid: false,
            rdp_error_msg: String::new(),
            requires_rdp_contract_v2: false,
            model_family: "rdp:0".to_string(),
            thinking_mode: true,
            effort_budget: "default".to_string(),
            is_stream: false,
            session_hash: None,
            anchors: Vec::new(),
            anchor_images: Vec::new(),
            anchor_strict_proofs: Vec::new(),
            lookup_checkpoints: Vec::new(),
            total_rendered_tokens_upper: None,
            spool_img_hashes: Vec::new(),
            canonical_image_bytes: 0,
            canonical_prompt_bytes: 0,
            preamble_end_bytes: 0,
            has_mutable_image_url: false,
            canonical_prompt_lossy: false,
            has_enabled_tools: false,
            anchor_skip_reason: AnchorSkipReason::None,
            parse_error: None,
            bad_request_code: None,
            folded_strings: 0,
            folded_bytes: 0,
            schema_decl_bytes: 0,
            msg_and_block_count: 0,
            tool_call_count: 0,
            tool_param_bound: 0,
            body_exp_bound: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NormalizeOptions {
    pub default_thinking: bool,
    /// Verified upstream dsfront `--effort` numeric budget (`1..=100`). When `None` (default),
    /// omitted/null effort is never merged with named effort tiers like `"high"`.
    pub default_effort: Option<i64>,
    /// Stage-2 rollback proxy: full JSON parse + auth metadata only, no anchor construction.
    pub auth_only: bool,
    pub allowed_rdp_tiers: Vec<f64>,
    pub force_large_budget: bool,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            default_thinking: true,
            default_effort: None,
            auth_only: false,
            allowed_rdp_tiers: DEFAULT_ALLOWED_RDP_TIERS.to_vec(),
            force_large_budget: false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// AST access helpers (Python `dict.get` / `isinstance` semantics)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum StrSrc<'a> {
    Arena(ArenaStr),
    Folded(u32),
    Bytes(&'a [u8]),
}

#[derive(Clone, Copy)]
struct Ctx<'a> {
    arena: &'a CompactArena,
    body: &'a ChunkedBody,
}

impl<'a> Ctx<'a> {
    /// Python `dict.get(key)`: absent AND JSON `null` both read as `None`.
    fn get(&self, obj: &ObjHead, key: &str) -> Option<CompactVal> {
        match self.arena.obj_get(obj, key.as_bytes()) {
            Some(CompactVal::Null) | None => None,
            Some(v) => Some(v),
        }
    }

    fn get_obj(&self, v: Option<CompactVal>) -> Option<ObjHead> {
        match v {
            Some(CompactVal::Object(h)) => Some(h),
            _ => None,
        }
    }

    fn get_arr(&self, v: Option<CompactVal>) -> Option<ArrayHead> {
        match v {
            Some(CompactVal::Array(h)) => Some(h),
            _ => None,
        }
    }

    fn src(&self, v: CompactVal) -> Option<StrSrc<'a>> {
        match v {
            CompactVal::Str(s) => Some(StrSrc::Arena(s)),
            CompactVal::Folded(id) => Some(StrSrc::Folded(id)),
            _ => None,
        }
    }

    fn is_str(&self, v: Option<CompactVal>) -> bool {
        matches!(v, Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)))
    }

    /// `v == "literal"` (Python equality against a short str literal; a folded string is >32 KiB so never equal).
    fn eq_lit(&self, v: Option<CompactVal>, lit: &str) -> bool {
        match v {
            Some(CompactVal::Str(s)) => self.arena.str_eq_bytes(s, lit.as_bytes()),
            _ => false,
        }
    }

    fn type_in(&self, obj: &ObjHead, names: &[&str]) -> bool {
        names.iter().any(|n| self.eq_lit(self.get(obj, "type"), n))
    }

    fn char_len(&self, s: StrSrc<'_>) -> u64 {
        match s {
            StrSrc::Arena(a) => self.arena.str_char_len(a) as u64,
            StrSrc::Folded(id) => self.arena.folded(id).char_len,
            StrSrc::Bytes(b) => b.iter().filter(|&&x| (x & 0xC0) != 0x80).count() as u64,
        }
    }

    fn is_ascii(&self, s: StrSrc<'_>) -> bool {
        match s {
            StrSrc::Arena(a) => self.arena.str_is_ascii(a),
            StrSrc::Folded(id) => self.arena.folded(id).is_ascii,
            StrSrc::Bytes(b) => b.is_ascii(),
        }
    }

    /// Stream decoded UTF-8 pieces; returns `false` iff stopped early by the callback.
    fn stream(&self, s: StrSrc<'_>, f: &mut dyn FnMut(&[u8]) -> bool) -> bool {
        match s {
            StrSrc::Arena(a) => {
                for seg in self.arena.str_segments(a) {
                    if !f(seg) {
                        return false;
                    }
                }
                true
            }
            StrSrc::Folded(id) => stream_decoded_utf8(self.body, self.arena.folded(id), |p| f(p)),
            StrSrc::Bytes(b) => {
                if b.is_empty() {
                    true
                } else {
                    f(b)
                }
            }
        }
    }

    /// First `k` Unicode chars (Python `s[:k]`) as owned UTF-8 bytes.
    fn first_chars(&self, s: StrSrc<'_>, k: usize) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut chars = 0usize;
        self.stream(s, &mut |piece| {
            for &b in piece {
                if (b & 0xC0) != 0x80 {
                    if chars == k {
                        return false;
                    }
                    chars += 1;
                }
                out.push(b);
            }
            true
        });
        out
    }

    fn starts_with(&self, s: StrSrc<'_>, prefix: &[u8]) -> bool {
        match s {
            StrSrc::Arena(a) => {
                if a.len() < prefix.len() {
                    return false;
                }
                let mut got = Vec::with_capacity(prefix.len());
                for seg in self.arena.str_segments(a) {
                    let need = prefix.len() - got.len();
                    got.extend_from_slice(&seg[..seg.len().min(need)]);
                    if got.len() >= prefix.len() {
                        break;
                    }
                }
                got == prefix
            }
            StrSrc::Folded(id) => {
                let head = self.arena.str_to_vec(self.arena.folded(id).head);
                head.len() >= prefix.len() && &head[..prefix.len()] == prefix
            }
            StrSrc::Bytes(b) => b.starts_with(prefix),
        }
    }

    /// Full streaming BLAKE2b-128 digest over all decoded UTF-8 bytes after `ascii_prefix_len`
    /// (zero heap copy, cooperative cancel/deadline checks). Used for inline base64 images so two
    /// same-size images differing only outside head/mid/tail windows can never collide.
    /// In the same pass, strictly validates RFC 4648 base64 (no whitespace, exact padding) and
    /// computes a second BLAKE2b-128 digest over the decoded binary payload (`dsfront` `imgkey.rs`
    /// parity) for spool-affinity routing without altering the prefix `HmtResult` digest.
    fn full_hash_suffix_until(
        &self,
        s: StrSrc<'_>,
        mut ascii_prefix_len: usize,
        cancel: &AtomicBool,
        deadline: Instant,
    ) -> Result<(HmtResult, Option<[u8; 16]>), FoldError> {
        check_abort(cancel, deadline)?;
        let n = self.char_len(s).saturating_sub(ascii_prefix_len as u64);
        let enc = if self.is_ascii(s) { "a" } else { "u" };
        let mut hasher = Blake2b16::new();
        let mut spool_decoder = StreamingB64Blake2b16::new();
        let mut aborted: Option<FoldError> = None;
        let mut bytes_since_check = 0usize;
        let mut chunks_since_check = 0u32;
        self.stream(s, &mut |p| {
            for piece in p.chunks(CHECK_EVERY_BYTES) {
                chunks_since_check = chunks_since_check.wrapping_add(1);
                if bytes_since_check + piece.len() >= CHECK_EVERY_BYTES || (chunks_since_check & 0x3f) == 0 {
                    bytes_since_check = 0;
                    if let Err(e) = check_abort(cancel, deadline) {
                        aborted = Some(e);
                        return false;
                    }
                }
                bytes_since_check += piece.len();
                let skip = ascii_prefix_len.min(piece.len());
                ascii_prefix_len -= skip;
                if skip < piece.len() {
                    let payload = &piece[skip..];
                    hasher.update(payload);
                    spool_decoder.update(payload);
                }
            }
            true
        });
        if let Some(e) = aborted {
            return Err(e);
        }
        check_abort(cancel, deadline)?;
        Ok((HmtResult { enc, n, hash: hasher.finalize() }, spool_decoder.finalize()))
    }

    fn hmt_until(&self, s: StrSrc<'_>, cancel: &AtomicBool, deadline: Instant) -> Result<HmtResult, FoldError> {
        self.hmt_suffix_until(s, 0, cancel, deadline)
    }

    fn hmt_suffix_until(
        &self,
        s: StrSrc<'_>,
        mut ascii_prefix_len: usize,
        cancel: &AtomicBool,
        deadline: Instant,
    ) -> Result<HmtResult, FoldError> {
        check_abort(cancel, deadline)?;
        if let StrSrc::Folded(id) = s {
            let slot = self.arena.folded(id);
            if let Some(result) = try_sample_raw_ascii_hmt(self.body, slot, ascii_prefix_len, || check_abort(cancel, deadline))? {
                return Ok(result);
            }
        }
        let n = self.char_len(s) - ascii_prefix_len as u64;
        let mut sampler = HmtSampler::new(n, self.is_ascii(s));
        let mut aborted: Option<FoldError> = None;
        let mut bytes_since_check = 0usize;
        let mut chunks_since_check = 0u32;
        self.stream(s, &mut |p| {
            for piece in p.chunks(CHECK_EVERY_BYTES) {
                chunks_since_check = chunks_since_check.wrapping_add(1);
                if bytes_since_check + piece.len() >= CHECK_EVERY_BYTES || (chunks_since_check & 0x3f) == 0 {
                    bytes_since_check = 0;
                    if let Err(e) = check_abort(cancel, deadline) {
                        aborted = Some(e);
                        return false;
                    }
                }
                bytes_since_check += piece.len();
                let skip = ascii_prefix_len.min(piece.len());
                ascii_prefix_len -= skip;
                sampler.feed(&piece[skip..]);
            }
            true
        });
        if let Some(e) = aborted {
            return Err(e);
        }
        check_abort(cancel, deadline)?;
        Ok(sampler.finish())
    }

    /// Python truthiness of a JSON value.
    fn truthy(&self, v: Option<CompactVal>) -> bool {
        match v {
            None | Some(CompactVal::Null) => false,
            Some(CompactVal::Bool(b)) => b,
            Some(CompactVal::Num(n)) => !classify_number_from_arena(&self.arena, n).is_zero(),
            Some(CompactVal::Str(s)) => !s.is_empty(),
            Some(CompactVal::Folded(_)) => true,
            Some(CompactVal::Array(h)) => !h.is_empty(),
            Some(CompactVal::Object(h)) => !h.is_empty(),
        }
    }

    fn num(&self, n: ArenaStr) -> NumVal {
        classify_number_from_arena(&self.arena, n)
    }

    fn type_name(&self, v: Option<CompactVal>) -> &'static str {
        match v {
            None | Some(CompactVal::Null) => "NoneType",
            Some(CompactVal::Bool(_)) => "bool",
            Some(CompactVal::Num(n)) => self.num(n).type_name(),
            Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => "str",
            Some(CompactVal::Array(_)) => "list",
            Some(CompactVal::Object(_)) => "dict",
        }
    }
}

// ---- summary JSON (sorted keys, orjson style) ----

enum Jv {
    Str(Vec<u8>),
    Int(u64),
    Obj(Summary),
}

struct Summary(BTreeMap<&'static str, Jv>);

impl Summary {
    fn new() -> Self {
        Summary(BTreeMap::new())
    }
    fn with(mut self, k: &'static str, v: Jv) -> Self {
        self.0.insert(k, v);
        self
    }
    fn to_json(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        self.write(&mut out);
        out
    }
    fn write(&self, out: &mut Vec<u8>) {
        out.push(b'{');
        let mut first = true;
        for (k, v) in &self.0 {
            if !first {
                out.push(b',');
            }
            first = false;
            write_json_str(out, k.as_bytes());
            out.push(b':');
            match v {
                Jv::Str(s) => write_json_str(out, s),
                Jv::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
                Jv::Obj(o) => o.write(out),
            }
        }
        out.push(b'}');
    }
}

fn type_summary(tag: &str, t: &str) -> Summary {
    Summary::new().with("k", Jv::Str(tag.as_bytes().to_vec())).with("t", Jv::Str(t.as_bytes().to_vec()))
}

fn hmt_summary(tag: &str, r: HmtResult) -> Summary {
    Summary::new()
        .with("k", Jv::Str(tag.as_bytes().to_vec()))
        .with("e", Jv::Str(r.enc.as_bytes().to_vec()))
        .with("n", Jv::Int(r.n))
        .with("h", Jv::Str(r.hash_hex().into_bytes()))
}

fn hmt_summary_until(
    ctx: &Ctx<'_>,
    tag: &str,
    v: Option<CompactVal>,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<Summary, FoldError> {
    match v.and_then(|x| ctx.src(x)) {
        None => Ok(type_summary(tag, ctx.type_name(v))),
        Some(s) => Ok(hmt_summary(tag, ctx.hmt_until(s, cancel, deadline)?)),
    }
}

fn is_image_placeholder(ctx: &Ctx<'_>, block: &ObjHead) -> bool {
    ctx.type_in(block, &["image_omitted", "image_placeholder"])
}

fn is_image_block(ctx: &Ctx<'_>, block: &ObjHead, protocol: WireProtocol) -> bool {
    ctx.eq_lit(ctx.get(block, "type"), "image")
        || (protocol == WireProtocol::OpenAi && ctx.eq_lit(ctx.get(block, "type"), "image_url"))
        || is_image_placeholder(ctx, block)
}

fn image_data_url_prefix_len(ctx: &Ctx<'_>, url: StrSrc<'_>) -> Option<usize> {
    if !ctx.starts_with(url, b"data:") {
        return None;
    }
    // MIME and base64 parameters are short. Reading a bounded prefix also covers escaped JSON URLs.
    let head = ctx.first_chars(url, 256);
    let comma = head.iter().position(|&b| b == b',')?;
    let params = &head[5..comma];
    (params.is_ascii() && params.split(|&b| b == b';').any(|p| p.eq_ignore_ascii_case(b"base64")))
        .then_some(comma + 1)
}

/// Streaming strict standard base64 (RFC 4648, padded, no whitespace, no other characters)
/// validator & BLAKE2b-128 hasher over decoded bytes (`dsfront` `imgkey.rs:125` parity) with
/// zero heap allocation. Returns `None` on empty input, invalid characters, whitespace, or bad padding.
struct StreamingB64Blake2b16 {
    quad: [u8; 4],
    qlen: u8,
    pad_seen: bool,
    invalid: bool,
    total_chars: usize,
    hasher: Blake2b16,
    scratch: [u8; 3072],
    fill: usize,
}

impl StreamingB64Blake2b16 {
    fn new() -> Self {
        Self {
            quad: [0; 4],
            qlen: 0,
            pad_seen: false,
            invalid: false,
            total_chars: 0,
            hasher: Blake2b16::new(),
            scratch: [0; 3072],
            fill: 0,
        }
    }

    #[inline]
    fn b64_val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    #[inline]
    fn flush_if_needed(&mut self) {
        if self.fill + 3 > self.scratch.len() {
            self.hasher.update(&self.scratch[..self.fill]);
            self.fill = 0;
        }
    }

    #[inline]
    fn decode_quad(&mut self) {
        let q = self.quad;
        let (Some(a), Some(bb)) = (Self::b64_val(q[0]), Self::b64_val(q[1])) else {
            self.invalid = true;
            return;
        };
        self.flush_if_needed();
        if q[2] == b'=' {
            if q[3] != b'=' || (bb & 0x0f) != 0 {
                self.invalid = true;
                return;
            }
            self.pad_seen = true;
            let n = (a << 18) | (bb << 12);
            self.scratch[self.fill] = (n >> 16) as u8;
            self.fill += 1;
        } else if q[3] == b'=' {
            let Some(c) = Self::b64_val(q[2]) else {
                self.invalid = true;
                return;
            };
            if (c & 0x03) != 0 {
                self.invalid = true;
                return;
            }
            self.pad_seen = true;
            let n = (a << 18) | (bb << 12) | (c << 6);
            self.scratch[self.fill] = (n >> 16) as u8;
            self.scratch[self.fill + 1] = (n >> 8) as u8;
            self.fill += 2;
        } else {
            let (Some(c), Some(d)) = (Self::b64_val(q[2]), Self::b64_val(q[3])) else {
                self.invalid = true;
                return;
            };
            let n = (a << 18) | (bb << 12) | (c << 6) | d;
            self.scratch[self.fill] = (n >> 16) as u8;
            self.scratch[self.fill + 1] = (n >> 8) as u8;
            self.scratch[self.fill + 2] = n as u8;
            self.fill += 3;
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        if self.invalid || bytes.is_empty() {
            return;
        }
        if self.pad_seen {
            self.invalid = true;
            return;
        }
        self.total_chars = self.total_chars.saturating_add(bytes.len());
        let mut pos = 0usize;
        if self.qlen > 0 {
            while self.qlen < 4 && pos < bytes.len() {
                self.quad[self.qlen as usize] = bytes[pos];
                self.qlen += 1;
                pos += 1;
            }
            if self.qlen == 4 {
                self.qlen = 0;
                self.decode_quad();
                if self.invalid {
                    return;
                }
                if self.pad_seen && pos < bytes.len() {
                    self.invalid = true;
                    return;
                }
            }
        }
        while pos + 4 <= bytes.len() {
            self.quad.copy_from_slice(&bytes[pos..pos + 4]);
            pos += 4;
            self.decode_quad();
            if self.invalid {
                return;
            }
            if self.pad_seen && pos < bytes.len() {
                self.invalid = true;
                return;
            }
        }
        if pos < bytes.len() {
            let rem = &bytes[pos..];
            self.quad[..rem.len()].copy_from_slice(rem);
            self.qlen = rem.len() as u8;
        }
    }

    fn finalize(mut self) -> Option<[u8; 16]> {
        if self.invalid || self.total_chars == 0 || self.qlen != 0 {
            return None;
        }
        if self.fill > 0 {
            self.hasher.update(&self.scratch[..self.fill]);
        }
        Some(self.hasher.finalize())
    }
}

/// Anchor the image reference consumed by dsfront. Its base64 decoder uses the same payload
/// whether supplied in a data URL or a source block, and image URL detail is discarded.
fn hash_image_block_until(
    ctx: &Ctx<'_>,
    block: &ObjHead,
    protocol: WireProtocol,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<(Summary, bool, Option<[u8; 16]>), FoldError> {
    let btype = ctx.get(block, "type");
    let nonempty = |v: Option<CompactVal>| match v {
        Some(CompactVal::Str(s)) if !s.is_empty() => Some(StrSrc::Arena(s)),
        Some(CompactVal::Folded(id)) => Some(StrSrc::Folded(id)),
        _ => None,
    };
    let source = ctx.get_obj(ctx.get(block, "source"));
    let source_type = source.and_then(|s| ctx.get(&s, "type"));
    let source_url = nonempty(source.and_then(|s| ctx.get(&s, "url")));
    let source_data = nonempty(source.and_then(|s| ctx.get(&s, "data")));
    let key = ["image_key", "fingerprint", "key"].into_iter().find_map(|k| nonempty(ctx.get(block, k)));

    let explicit_placeholder = is_image_placeholder(ctx, block) || ctx.eq_lit(source_type, "omitted");
    let file_replaced_by_text = !explicit_placeholder && protocol == WireProtocol::Anthropic && ctx.eq_lit(source_type, "file");
    let reference = if explicit_placeholder {
        None
    } else if protocol == WireProtocol::Anthropic {
        if ctx.eq_lit(source_type, "base64") {
            source_data.map(|s| ("i_b64", s))
        } else if ctx.eq_lit(source_type, "url") {
            source_url.map(|s| ("i_url", s))
        } else {
            None
        }
    } else if ctx.eq_lit(btype, "image_url") {
        let image_url = ctx.get(block, "image_url");
        let url = match ctx.get_obj(image_url) {
            Some(obj) => ctx.get(&obj, "url"),
            None => image_url,
        };
        nonempty(url).map(|s| ("i_url", s))
    } else {
        let url = nonempty(ctx.get(block, "url"));
        let data = nonempty(ctx.get(block, "data"));
        url.filter(|&s| !ctx.starts_with(s, b"data:"))
            .or(source_url.filter(|_| source_data.is_none()))
            .map(|s| ("i_url", s))
            .or(data.or(source_data).map(|s| ("i_b64", s)))
            .or(source_url.or(url).map(|s| ("i_url", s)))
    };
    let mut unverified_mutable_url = false;
    let mut spool_hash: Option<[u8; 16]> = None;
    let mut out = if let Some((kind, src)) = reference {
        let url_prefix = (kind == "i_url").then(|| image_data_url_prefix_len(ctx, src)).flatten();
        match (kind, url_prefix) {
            (_, Some(prefix_len)) => {
                let (hmt, sh) = ctx.full_hash_suffix_until(src, prefix_len, cancel, deadline)?;
                spool_hash = sh;
                hmt_summary("i_b64", hmt)
            }
            ("i_b64", None) => {
                let (hmt, sh) = ctx.full_hash_suffix_until(src, 0, cancel, deadline)?;
                spool_hash = sh;
                hmt_summary("i_b64", hmt)
            }
            (_, None) => {
                // Non-data remote URL can mutate server-side without changing the URL string or
                // any caller-supplied untrusted `image_key`/`fingerprint`/`key`. Always truncate
                // exact anchors & image credit at the first remote URL (Review Code R1 M5).
                unverified_mutable_url = true;
                hmt_summary(kind, ctx.hmt_until(src, cancel, deadline)?)
            }
        }
    } else if file_replaced_by_text {
        Summary::new().with("k", Jv::Str(b"a_file_text".to_vec()))
    } else if explicit_placeholder || key.is_some() {
        Summary::new().with("k", Jv::Str(b"i_omitted".to_vec()))
    } else {
        type_summary("i_img", "bad")
    };
    if let Some(s) = key {
        out.0.insert("ck", Jv::Obj(hmt_summary("ck", ctx.hmt_until(s, cancel, deadline)?)));
    }
    Ok((out, unverified_mutable_url, spool_hash))
}

// ---------------------------------------------------------------------------------------------
// Walk budget + streaming anchor builder
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WalkBudget {
    pub nodes_left: i64,
    pub bytes_left: i64,
    pub nodes_used: i64,
    pub bytes_used: i64,
    pub truncated: bool,
    pub trunc_emitted: bool,
}

impl WalkBudget {
    pub fn new(nodes: i64, bytes: i64) -> Self {
        Self { nodes_left: nodes, bytes_left: bytes, nodes_used: 0, bytes_used: 0, truncated: false, trunc_emitted: false }
    }

    pub fn take_node(&mut self) -> bool {
        if self.truncated || self.nodes_left <= 0 {
            self.nodes_left = 0;
            self.truncated = true;
            return false;
        }
        self.nodes_left -= 1;
        self.nodes_used += 1;
        true
    }

    pub fn exhaust(&mut self) {
        self.nodes_left = 0;
        self.truncated = true;
    }
}

pub fn make_partition_budgets(raw_body_len: usize, force_large: bool) -> (WalkBudget, WalkBudget) {
    if !force_large && raw_body_len <= INLINE_PARSE_MAX_BYTES {
        (WalkBudget::new(INLINE_NODES_LIMIT, INLINE_BYTES_LIMIT), WalkBudget::new(INLINE_NODES_LIMIT, INLINE_BYTES_LIMIT))
    } else {
        (WalkBudget::new(PREAMBLE_NODES_LARGE, PREAMBLE_BYTES_LARGE), WalkBudget::new(BODY_NODES_LARGE, BODY_BYTES_LARGE))
    }
}

#[derive(Clone, Copy)]
struct WalkParams {
    strip_cc: bool,
    strip_cc_max_depth: Option<usize>,
    track_lossy: bool,
}

const KEY_TYPE_FRAMED: &[u8] = b"KR\x04\x00\x00\x00type";
const KEY_FUNCTION_FRAMED: &[u8] = b"KR\x08\x00\x00\x00function";
const KEY_NAME_FRAMED: &[u8] = b"KR\x04\x00\x00\x00name";
const KEY_STRICT_FRAMED: &[u8] = b"KR\x06\x00\x00\x00strict";
const KEY_PARAMETERS_FRAMED: &[u8] = b"KR\x0a\x00\x00\x00parameters";
const KEY_DESCRIPTION_FRAMED: &[u8] = b"KR\x0b\x00\x00\x00description";
const ANTHROPIC_ATTRIBUTION_PREFIX: &[u8] = b"x-anthropic-billing-header";

struct CanonicalTool<'a> {
    name: StrSrc<'a>,
    description: Option<StrSrc<'a>>,
    parameters: ObjHead,
    strict: Option<bool>,
}

fn obj_keys_subset(ctx: &Ctx<'_>, obj: &ObjHead, allowed: &[&str]) -> bool {
    for (k, _) in ctx.arena.obj_iter(obj) {
        if !allowed.iter().any(|a| ctx.arena.str_eq_bytes(k, a.as_bytes())) {
            return false;
        }
    }
    true
}

// Mirrors dsfront's normalized Messages input. Match exact versions so new provider tools
// require an explicit review before the router grants strict prefix credit.
const KNOWN_DROPPED_TOOL_TYPES: &[&str] = &[
    "bash_20250124", "text_editor_20250124", "text_editor_20250429", "text_editor_20250728",
    "computer_20250124", "computer_20251124", "code_execution_20250522", "tool_search_tool_regex_20251119",
];
const KNOWN_DROPPED_ASST_BLOCKS: &[&str] = &["server_tool_use", "web_search_tool_result", "compaction"];

fn dropped_tool(ctx: &Ctx<'_>, item: CompactVal) -> bool {
    matches!(item, CompactVal::Object(obj) if ctx.type_in(&obj, KNOWN_DROPPED_TOOL_TYPES))
}

fn extract_canonical_text_blocks<'a>(
    ctx: &Ctx<'a>,
    arr: &ArrayHead,
    allow_cache_control: bool,
    allow_null_text: bool,
    skip_dropped_asst: bool,
) -> Option<Vec<StrSrc<'a>>> {
    if arr.is_empty() {
        return None;
    }
    let allowed: &[&str] = if allow_cache_control {
        &["type", "text", "cache_control"]
    } else {
        &["type", "text"]
    };
    let mut out = Vec::with_capacity(arr.len());
    for bv in ctx.arena.arr_iter(arr) {
        let CompactVal::Object(bh) = bv else { return None };
        if skip_dropped_asst && ctx.type_in(&bh, KNOWN_DROPPED_ASST_BLOCKS) {
            continue;
        }
        if !ctx.eq_lit(ctx.get(&bh, "type"), "text") {
            return None;
        }
        if !obj_keys_subset(ctx, &bh, allowed) {
            return None;
        }
        match ctx.get(&bh, "text") {
            Some(tv) => out.push(ctx.src(tv)?),
            None if allow_null_text => out.push(StrSrc::Bytes(b"")),
            None => return None,
        }
    }
    (!out.is_empty()).then_some(out)
}

fn canonical_system_texts<'a>(ctx: &Ctx<'a>, sys: CompactVal) -> Option<Vec<StrSrc<'a>>> {
    match sys {
        CompactVal::Str(s) => {
            if s.is_empty() {
                Some(Vec::new())
            } else {
                Some(vec![StrSrc::Arena(s)])
            }
        }
        CompactVal::Folded(id) => Some(vec![StrSrc::Folded(id)]),
        CompactVal::Array(ah) => {
            if ah.is_empty() {
                return Some(Vec::new());
            }
            let parts = extract_canonical_text_blocks(ctx, &ah, true, true, false)?;
            // `dsfront` strips a leading attribution block from array `system` by default, whereas
            // scalar string `system` preserves it verbatim. Isolate attribution-bearing arrays.
            if parts
                .first()
                .is_some_and(|p| ctx.starts_with(*p, ANTHROPIC_ATTRIBUTION_PREFIX))
            {
                return None;
            }
            if parts.len() == 1 && ctx.char_len(parts[0]) == 0 {
                return Some(Vec::new());
            }
            Some(parts)
        }
        _ => None,
    }
}

fn extract_canonical_anthropic_tool<'a>(ctx: &Ctx<'a>, item: CompactVal) -> Option<CanonicalTool<'a>> {
    let CompactVal::Object(th) = item else { return None };
    if !obj_keys_subset(ctx, &th, &[
        "type", "name", "description", "input_schema", "strict", "cache_control",
        "defer_loading", "eager_input_streaming", "input_examples", "allowed_callers",
    ]) {
        return None;
    }
    if let Some(ty) = ctx.arena.obj_get(&th, b"type") {
        if !matches!(ty, CompactVal::Null) && !ctx.eq_lit(Some(ty), "custom") {
            return None;
        }
    }
    let name = ctx.get(&th, "name").and_then(|v| ctx.src(v))?;
    let parameters = ctx.get_obj(ctx.get(&th, "input_schema"))?;
    let description = match ctx.get(&th, "description") {
        None => None,
        Some(v) => Some(ctx.src(v)?),
    };
    let strict = match ctx.get(&th, "strict") {
        None => None,
        Some(CompactVal::Bool(b)) => Some(b),
        Some(_) => return None,
    };
    Some(CanonicalTool { name, description, parameters, strict })
}

fn is_tool_choice_none(ctx: &Ctx<'_>, req: &ObjHead, protocol: WireProtocol) -> bool {
    match protocol {
        WireProtocol::OpenAi => ctx.eq_lit(ctx.get(req, "tool_choice"), "none"),
        WireProtocol::Anthropic => ctx
            .get_obj(ctx.get(req, "tool_choice"))
            .is_some_and(|tc| ctx.eq_lit(ctx.get(&tc, "type"), "none")),
    }
}

struct AnchorBuilder<'a, 'b, 'c> {
    ctx: Ctx<'a>,
    h: [u8; 16],
    hasher: Blake2b16,
    block_fill: usize,
    /// Total bytes fed into the rolling BLAKE2b block stream (drives 4 KiB cuts and walk budgets).
    total_bytes: usize,
    /// Semantic content bytes (excludes NUL-escape inflation so embedded NUL bytes never skew
    /// canonical_prompt_bytes, preamble_end_bytes, or deep-prefix matching thresholds).
    content_bytes: usize,
    /// Set once an unverified mutable remote image URL (`http(s)://` without fingerprint/key) is seen;
    /// freezes exact anchor emission and image-row credit at the point strictly before that URL.
    mutable_url_truncated: bool,
    anchors: Vec<(([u8; 16], usize), AnchorImageCoverage, Option<AnchorStrictProof>)>,
    images: AnchorImageCoverage,
    spool_img_hashes: Vec<[u8; 16]>,
    /// Cumulative wire-order-preserving BLAKE2b-128 stream used strictly for Wave 2 `pf_yield_new`
    /// proof: receives all fed content PLUS unsorted wire-order object key sequences from `prep_dict`
    /// and `assistant` `keep_reasoning` state (Review Surface B R3 High #1/#3).
    strict_hasher: Blake2b16,
    /// Monotonically non-decreasing conservative rendered-token upper bound accumulated during the walk.
    rendered_upper: u64,
    /// True while walking any section whose internal field/message order can differ from `dsfront`
    /// (preamble, `assistant`, `tool`, non-text content blocks, or open merged `{user, tool}` tool
    /// segments); suppresses strict proof emission until the closed section `end_boundary()`.
    strict_barrier: bool,
    /// Monotonic fail-closed latch set on any wire construct outside the proven `dsfront` whitelist
    /// (unknown role, non-string `reasoning_content`, non-string exotic `content`, legacy `function_call`,
    /// empty Anthropic mid-conv system, etc.); forces `strict_proof = None` and `total_rendered_upper = u64::MAX`.
    strict_broken: bool,
    render_extra_budget: usize,
    preamble_trunc_count: u32,
    body_trunc_count: u32,
    preamble_depth: bool,
    preamble_key_len: bool,
    prompt_lossy: bool,
    live_sort_alloc_bytes: usize,
    live_anchors_alloc_bytes: usize,
    base_arena_bytes: usize,
    credit: Option<&'b mut (dyn FnMut(usize) -> bool + 'c)>,
    cancel: &'a AtomicBool,
    deadline: Instant,
    check_ticks: u32,
    aborted: Option<FoldError>,
}

enum SortKey {
    Raw { k: ArenaStr, hdr: [u8; 6] },
    Digested(Box<[u8]>),
}

struct PreparedDict {
    entries: Vec<(SortKey, CompactVal)>,
    alloc_bytes: usize,
}

fn cmp_arena_strs(arena: &CompactArena, a: ArenaStr, b: ArenaStr) -> std::cmp::Ordering {
    if a == b {
        return std::cmp::Ordering::Equal;
    }
    let mut ia = arena.str_segments(a);
    let mut ib = arena.str_segments(b);
    let mut sa: &[u8] = ia.next().unwrap_or(&[]);
    let mut sb: &[u8] = ib.next().unwrap_or(&[]);
    loop {
        while sa.is_empty() {
            match ia.next() {
                Some(next) => sa = next,
                None => break,
            }
        }
        while sb.is_empty() {
            match ib.next() {
                Some(next) => sb = next,
                None => break,
            }
        }
        if sa.is_empty() && sb.is_empty() {
            return std::cmp::Ordering::Equal;
        }
        if sa.is_empty() {
            return std::cmp::Ordering::Less;
        }
        if sb.is_empty() {
            return std::cmp::Ordering::Greater;
        }
        let take = sa.len().min(sb.len());
        match sa[..take].cmp(&sb[..take]) {
            std::cmp::Ordering::Equal => {
                sa = &sa[take..];
                sb = &sb[take..];
            }
            ord => return ord,
        }
    }
}

fn cmp_sort_key(ctx: &Ctx<'_>, a: &SortKey, b: &SortKey) -> std::cmp::Ordering {
    match (a, b) {
        (SortKey::Raw { k: ka, hdr: ha }, SortKey::Raw { k: kb, hdr: hb }) => {
            ha.cmp(hb).then_with(|| cmp_arena_strs(ctx.arena, *ka, *kb))
        }
        (SortKey::Digested(ba), SortKey::Digested(bb)) => ba.cmp(bb),
        (SortKey::Digested(ba), SortKey::Raw { hdr: hb, .. }) => ba.as_ref().cmp(hb.as_slice()),
        (SortKey::Raw { hdr: ha, .. }, SortKey::Digested(bb)) => ha.as_slice().cmp(bb.as_ref()),
    }
}

fn fresh_block_hasher(h: &[u8; 16]) -> Blake2b16 {
    let mut b = Blake2b16::new();
    b.update(h);
    b.update(b"B");
    b
}

#[inline]
fn check_abort(cancel: &AtomicBool, deadline: Instant) -> Result<(), FoldError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(FoldError::Cancelled);
    }
    if Instant::now() >= deadline {
        return Err(FoldError::TimedOut);
    }
    Ok(())
}

impl<'a, 'b, 'c> AnchorBuilder<'a, 'b, 'c> {
    fn new(
        ctx: Ctx<'a>,
        seed: &[u8],
        base_arena_bytes: usize,
        credit: Option<&'b mut (dyn FnMut(usize) -> bool + 'c)>,
        cancel: &'a AtomicBool,
        deadline: Instant,
    ) -> Self {
        let mut s = Vec::with_capacity(5 + seed.len());
        s.extend_from_slice(b"SEED:");
        s.extend_from_slice(seed);
        let h = blake2b_16(&s);
        let mut strict_hasher = Blake2b16::new();
        strict_hasher.update(b"STRICT:");
        strict_hasher.update(seed);
        Self {
            ctx,
            h,
            hasher: fresh_block_hasher(&h),
            block_fill: 0,
            total_bytes: 0,
            content_bytes: 0,
            mutable_url_truncated: false,
            anchors: Vec::new(),
            images: AnchorImageCoverage::default(),
            spool_img_hashes: Vec::new(),
            strict_hasher,
            rendered_upper: 0,
            strict_barrier: false,
            strict_broken: false,
            render_extra_budget: 65_536,
            preamble_trunc_count: 0,
            body_trunc_count: 0,
            preamble_depth: false,
            preamble_key_len: false,
            prompt_lossy: false,
            live_sort_alloc_bytes: 0,
            live_anchors_alloc_bytes: 0,
            base_arena_bytes,
            credit,
            cancel,
            deadline,
            check_ticks: 0,
            aborted: None,
        }
    }

    fn charge_sort_credit(&mut self, needed_live_bytes: usize, b: &mut WalkBudget) -> bool {
        if let Some(check) = self.credit.as_deref_mut() {
            let total_live = self
                .base_arena_bytes
                .saturating_add(self.live_anchors_alloc_bytes)
                .saturating_add(needed_live_bytes);
            if !check(total_live) {
                self.aborted = Some(FoldError::HostCreditUnavailable);
                b.truncated = true;
                return false;
            }
        }
        true
    }

    /// Push a checkpoint while charging `self.anchors` capacity + reallocation peak against the
    /// parse host-credit hook BEFORE growing the vector (Review Indep Medium #4).
    fn push_anchor_checkpoint(
        &mut self,
        entry: (([u8; 16], usize), AnchorImageCoverage, Option<AnchorStrictProof>),
    ) {
        if self.aborted.is_some() {
            return;
        }
        if self.anchors.len() == self.anchors.capacity() {
            let elem_sz = std::mem::size_of::<(
                ([u8; 16], usize),
                AnchorImageCoverage,
                Option<AnchorStrictProof>,
            )>();
            let old_cap = self.anchors.capacity();
            let new_cap = if old_cap == 0 { 16 } else { old_cap.saturating_mul(2) };
            let old_bytes = old_cap.saturating_mul(elem_sz);
            let new_bytes = new_cap.saturating_mul(elem_sz);
            if let Some(check) = self.credit.as_deref_mut() {
                let peak_bytes = self
                    .base_arena_bytes
                    .saturating_add(self.live_sort_alloc_bytes)
                    .saturating_add(old_bytes.saturating_add(new_bytes));
                if !check(peak_bytes) {
                    self.aborted = Some(FoldError::HostCreditUnavailable);
                    return;
                }
            }
            self.anchors.reserve_exact(new_cap - self.anchors.len());
            self.live_anchors_alloc_bytes = self.anchors.capacity().saturating_mul(elem_sz);
        }
        self.anchors.push(entry);
    }

    #[inline]
    fn poll_abort(&mut self, b: &mut WalkBudget) -> bool {
        if self.aborted.is_some() {
            b.truncated = true;
            return true;
        }
        self.check_ticks = self.check_ticks.wrapping_add(1);
        if (self.check_ticks & 0x3f) != 0 {
            return false;
        }
        self.force_poll_abort(b)
    }

    #[inline(never)]
    fn force_poll_abort(&mut self, b: &mut WalkBudget) -> bool {
        if let Err(e) = check_abort(self.cancel, self.deadline) {
            self.aborted = Some(e);
            b.truncated = true;
            return true;
        }
        false
    }

    /// Append to the anchored byte stream, cutting a block every `ANCHOR_BLOCK_BYTES`.
    /// When `count_content` is true, `content_bytes` advances 1:1 with `data`; when false
    /// (escape padding bytes), `content_bytes` stays unchanged so NUL escaping cannot inflate
    /// semantic byte offsets or canonical_prompt_bytes.
    fn current_strict_proof(&self) -> Option<AnchorStrictProof> {
        (!self.strict_broken && !self.strict_barrier).then(|| AnchorStrictProof {
            strict_hash: self.strict_hasher.clone().finalize(),
            render_upper: self.rendered_upper,
        })
    }

    fn feed_raw_opts(&mut self, data: &[u8], count_content: bool) {
        let mut pos = 0usize;
        while pos < data.len() {
            let take = (ANCHOR_BLOCK_BYTES - self.block_fill).min(data.len() - pos);
            let slice = &data[pos..pos + take];
            self.hasher.update(slice);
            self.strict_hasher.update(slice);
            self.block_fill += take;
            self.total_bytes += take;
            if count_content {
                self.content_bytes += take;
                self.rendered_upper = self.rendered_upper.saturating_add(take as u64);
            }
            pos += take;
            if self.block_fill == ANCHOR_BLOCK_BYTES {
                let done = std::mem::replace(&mut self.hasher, Blake2b16::new());
                self.h = done.finalize();
                if !self.mutable_url_truncated {
                    let proof = self.current_strict_proof();
                    self.push_anchor_checkpoint(((self.h, self.content_bytes), self.images, proof));
                    if self.aborted.is_some() {
                        return;
                    }
                }
                self.hasher = fresh_block_hasher(&self.h);
                self.block_fill = 0;
            }
        }
    }

    fn feed_raw(&mut self, data: &[u8]) {
        self.feed_raw_opts(data, true);
    }

    fn end_boundary(&mut self) {
        if self.block_fill > 0 {
            self.hasher.update(b"M");
            let done = std::mem::replace(&mut self.hasher, Blake2b16::new());
            self.h = done.finalize();
            self.hasher = fresh_block_hasher(&self.h);
            self.block_fill = 0;
        } else {
            let mut t = Vec::with_capacity(17);
            t.extend_from_slice(&self.h);
            t.push(b'E');
            self.h = blake2b_16(&t);
            self.hasher = fresh_block_hasher(&self.h);
        }
        self.strict_hasher.update(b"\x1dEND");
        if !self.mutable_url_truncated {
            let proof = self.current_strict_proof();
            self.push_anchor_checkpoint(((self.h, self.content_bytes), self.images, proof));
        }
    }

    fn finish(self) -> (Vec<([u8; 16], usize)>, Vec<AnchorImageCoverage>, Vec<Option<AnchorStrictProof>>, Vec<LookupCheckpoint>, Vec<[u8; 16]>) {
        let len = self.anchors.len();
        let spool_img_hashes = self.spool_img_hashes;
        if len <= MAX_ANCHORS_PER_REQ {
            let mut anchors = Vec::with_capacity(len);
            let mut images = Vec::with_capacity(len);
            let mut strict_proofs = Vec::with_capacity(len);
            for (a, img, proof) in self.anchors {
                anchors.push(a);
                images.push(img);
                strict_proofs.push(proof);
            }
            return (anchors, images, strict_proofs, Vec::new(), spool_img_hashes);
        }
        const HEAD: usize = 16;
        const TAIL: usize = 32;
        const MIDDLE: usize = MAX_ANCHORS_PER_REQ - HEAD - TAIL;

        // Absolute, nested grids retain shared checkpoints across appends and unequal forks.
        let hi = len - TAIL;
        let mut stride = 1;
        while (hi - 1) / stride - (HEAD - 1) / stride > MIDDLE {
            stride *= 2;
        }
        let first = HEAD.div_ceil(stride) * stride;
        let mut middle: Vec<_> = (first..hi).step_by(stride).collect();
        // At most 16 extra reads retain the finer grid even when a newly added coarse
        // checkpoint displaces one of the write sample's half-stride checkpoints.
        let half = stride / 2; // len > 64 implies stride >= 2
        let mut finer = (HEAD.div_ceil(half) * half..hi).step_by(half).rev().filter(|i| i % stride != 0);
        middle.extend(finer.by_ref().take(MIDDLE - middle.len()));
        middle.sort_unstable();
        let extra = finer.take(MIDDLE).map(|i| {
            let pos = HEAD + middle.partition_point(|stored| *stored < i);
            let (anchor, coverage, proof) = self.anchors[i];
            (pos, anchor, coverage, proof)
        }).collect();
        let mut anchors = Vec::with_capacity(MAX_ANCHORS_PER_REQ);
        let mut images = Vec::with_capacity(MAX_ANCHORS_PER_REQ);
        let mut strict_proofs = Vec::with_capacity(MAX_ANCHORS_PER_REQ);
        for i in (0..HEAD).chain(middle).chain(hi..len) {
            let (a, img, proof) = self.anchors[i];
            anchors.push(a);
            images.push(img);
            strict_proofs.push(proof);
        }
        (anchors, images, strict_proofs, extra, spool_img_hashes)
    }

    fn push_spool_img_hash(&mut self, hash: [u8; 16]) {
        if self.spool_img_hashes.len() < MAX_SPOOL_IMG_HASHES && !self.spool_img_hashes.contains(&hash) {
            self.spool_img_hashes.push(hash);
        }
    }

    /// Credit an image only once its entire summary is included, even at a 4096-byte boundary.
    /// If `unverified_mutable_url` is true, freeze exact anchor emission & row credit immediately
    /// before this image so mutable remote URLs and any post-URL text can never receive exact credit.
    fn feed_image_summary(&mut self, data: &[u8], unverified_mutable_url: bool, b: &mut WalkBudget) -> bool {
        if unverified_mutable_url {
            self.mutable_url_truncated = true;
            return self.feed_budgeted(data, b);
        }
        let start = self.content_bytes;
        let first_anchor = self.anchors.len();
        let complete = self.feed_budgeted(data, b);
        if self.mutable_url_truncated {
            return complete;
        }
        // feed_budgeted can cut a block inside this summary or truncate the summary itself.
        for ((_, end), coverage, _) in &mut self.anchors[first_anchor..] {
            coverage.bytes += end.saturating_sub(start);
        }
        self.images.bytes += self.content_bytes.saturating_sub(start);
        if complete {
            self.images.rows = self.images.rows.saturating_add(EST_ROWS_PER_IMAGE);
            if self.block_fill == 0 {
                if let Some((_, coverage, _)) = self.anchors.last_mut() {
                    coverage.rows = self.images.rows;
                }
            }
        }
        complete
    }

    /// `_feed_budgeted_bytes`
    fn feed_budgeted_opts(&mut self, data: &[u8], count_content: bool, b: &mut WalkBudget) -> bool {
        if self.poll_abort(b) {
            return false;
        }
        let n = data.len() as i64;
        if n == 0 {
            return !b.truncated;
        }
        if b.truncated || b.bytes_left <= 0 {
            b.bytes_left = 0;
            b.truncated = true;
            return false;
        }
        if n > b.bytes_left {
            let take = b.bytes_left;
            b.bytes_used += take;
            b.bytes_left = 0;
            b.truncated = true;
            self.feed_raw_opts(&data[..take as usize], count_content);
            return false;
        }
        b.bytes_left -= n;
        b.bytes_used += n;
        self.feed_raw_opts(data, count_content);
        true
    }

    fn feed_budgeted(&mut self, data: &[u8], b: &mut WalkBudget) -> bool {
        self.feed_budgeted_opts(data, true, b)
    }

    /// Stream string payload bytes with NUL escaping (`\x00` -> `\x00\x00`), charging escape padding
    /// against hash/walk budget without inflating `content_bytes`.
    fn feed_escaped_str_bytes(&mut self, mut piece: &[u8], b: &mut WalkBudget) -> bool {
        while !piece.is_empty() {
            if let Some(nul_pos) = piece.iter().position(|&c| c == 0) {
                if nul_pos > 0 && !self.feed_budgeted_opts(&piece[..nul_pos], true, b) {
                    return false;
                }
                if !self.feed_budgeted_opts(&[0], true, b) {
                    return false;
                }
                if !self.feed_budgeted_opts(&[0], false, b) {
                    return false;
                }
                piece = &piece[nul_pos + 1..];
            } else {
                return self.feed_budgeted_opts(piece, true, b);
            }
        }
        true
    }

    /// Prefix-invariant string framing: `b'S'` + NUL-escaped UTF-8 bytes + `b'\x00\x01'` + `len_le`.
    /// Placing total character length AFTER the content bytes keeps every interior 4 KiB checkpoint
    /// byte-identical when text is appended to the same message (fixing S13 in-message append).
    fn feed_str(&mut self, src: StrSrc<'_>, b: &mut WalkBudget) -> bool {
        if b.truncated || self.poll_abort(b) {
            return false;
        }
        let ctx = self.ctx;
        let n = ctx.char_len(src);
        if n > 65_536 && self.force_poll_abort(b) {
            return false;
        }
        if !self.feed_budgeted(b"S", b) {
            return false;
        }
        let mut ok = true;
        let completed = ctx.stream(src, &mut |piece| {
            if b.truncated || !self.feed_escaped_str_bytes(piece, b) {
                ok = false;
                return false;
            }
            true
        });
        if !completed || !ok {
            return false;
        }
        let mut trailer = [0u8; 10];
        trailer[0] = 0;
        trailer[1] = 1;
        trailer[2..].copy_from_slice(&n.to_le_bytes());
        self.feed_budgeted(&trailer, b)
    }

    /// Stream `parts` joined by ASCII `sep` using the exact same prefix-invariant framing as [`Self::feed_str`].
    fn feed_joined_strs(&mut self, parts: &[StrSrc<'_>], sep: &[u8], b: &mut WalkBudget) -> bool {
        if b.truncated || self.poll_abort(b) {
            return false;
        }
        if parts.len() == 1 {
            return self.feed_str(parts[0], b);
        }
        let ctx = self.ctx;
        let mut n: u64 = (parts.len().saturating_sub(1) as u64) * (sep.len() as u64);
        for &p in parts {
            n += ctx.char_len(p);
        }
        if n > 65_536 && self.force_poll_abort(b) {
            return false;
        }
        if !self.feed_budgeted(b"S", b) {
            return false;
        }
        for (i, &src) in parts.iter().enumerate() {
            if i > 0 && !self.feed_escaped_str_bytes(sep, b) {
                return false;
            }
            let mut ok = true;
            let completed = ctx.stream(src, &mut |piece| {
                if b.truncated || !self.feed_escaped_str_bytes(piece, b) {
                    ok = false;
                    return false;
                }
                true
            });
            if !completed || !ok {
                return false;
            }
        }
        let mut trailer = [0u8; 10];
        trailer[0] = 0;
        trailer[1] = 1;
        trailer[2..].copy_from_slice(&n.to_le_bytes());
        self.feed_budgeted(&trailer, b)
    }

    fn feed_canonical_system_msg(&mut self, parts: &[StrSrc<'_>], b: &mut WalkBudget) {
        if b.truncated || !b.take_node() {
            return;
        }
        if !self.feed_budgeted(b"U\x00", b) {
            return;
        }
        if !self.feed_budgeted(b"R:", b) {
            return;
        }
        if !self.feed_str(StrSrc::Bytes(b"system"), b) {
            return;
        }
        if !self.feed_budgeted(b"\x00C:", b) {
            return;
        }
        let _ = self.feed_joined_strs(parts, b"\n\n", b);
    }

    /// Emit a canonical custom Anthropic tool in the exact OpenAI `{type:"function",function:{...}}` encoding
    /// (sorted keys by `encode_key`: `type` < `function`; inside `function`: `name` < `strict` < `parameters` < `description`).
    fn feed_canonical_tool(&mut self, ct: &CanonicalTool<'_>, b: &mut WalkBudget) {
        if b.truncated || !b.take_node() {
            return;
        }
        if b.nodes_left < 2 {
            b.nodes_left = 0;
            b.truncated = true;
            return;
        }
        b.nodes_left -= 2;
        b.nodes_used += 2;
        let outer_est = 1 + KEY_TYPE_FRAMED.len() as i64 + KEY_FUNCTION_FRAMED.len() as i64;
        if b.bytes_left <= 0 || outer_est > b.bytes_left {
            b.bytes_left = 0;
            b.truncated = true;
            return;
        }
        if !self.feed_budgeted(b"{", b)
            || !self.feed_budgeted(KEY_TYPE_FRAMED, b)
            || !self.feed_str(StrSrc::Bytes(b"function"), b)
            || !self.feed_budgeted(b",", b)
            || !self.feed_budgeted(KEY_FUNCTION_FRAMED, b)
        {
            return;
        }

        let fn_lv = 2 + ct.strict.is_some() as i64 + ct.description.is_some() as i64;
        if b.truncated || fn_lv > b.nodes_left {
            b.nodes_left = 0;
            b.truncated = true;
            return;
        }
        b.nodes_left -= fn_lv;
        b.nodes_used += fn_lv;
        let fn_est = 1
            + KEY_NAME_FRAMED.len() as i64
            + KEY_PARAMETERS_FRAMED.len() as i64
            + if ct.strict.is_some() { KEY_STRICT_FRAMED.len() as i64 } else { 0 }
            + if ct.description.is_some() { KEY_DESCRIPTION_FRAMED.len() as i64 } else { 0 };
        if b.bytes_left <= 0 || fn_est > b.bytes_left {
            b.bytes_left = 0;
            b.truncated = true;
            return;
        }

        if !self.feed_budgeted(b"{", b)
            || !self.feed_budgeted(KEY_NAME_FRAMED, b)
            || !self.feed_str(ct.name, b)
            || !self.feed_budgeted(b",", b)
        {
            return;
        }
        if let Some(strict) = ct.strict {
            if !self.feed_budgeted(KEY_STRICT_FRAMED, b)
                || !self.feed_budgeted(if strict { b"T" } else { b"F" }, b)
                || !self.feed_budgeted(b",", b)
            {
                return;
            }
        }
        if !self.feed_budgeted(KEY_PARAMETERS_FRAMED, b) {
            return;
        }
        self.walk(
            CompactVal::Object(ct.parameters),
            3,
            false,
            WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: true },
            b,
        );
        if b.truncated || !self.feed_budgeted(b",", b) {
            return;
        }
        if let Some(desc) = ct.description {
            if !self.feed_budgeted(KEY_DESCRIPTION_FRAMED, b)
                || !self.feed_str(desc, b)
                || !self.feed_budgeted(b",", b)
            {
                return;
            }
        }
        if !self.feed_budgeted(b"}", b) || !self.feed_budgeted(b",", b) {
            return;
        }
        self.feed_budgeted(b"}", b);
    }

    fn encode_key(&mut self, k: ArenaStr, b: &mut WalkBudget) -> Option<(SortKey, i64, bool)> {
        let ctx = self.ctx;
        let src = StrSrc::Arena(k);
        let n = ctx.char_len(src);
        let ascii = ctx.is_ascii(src);
        if n as usize <= MAX_KEY_BYTES {
            let blen = k.len();
            if ascii || blen <= MAX_KEY_BYTES {
                let l = if ascii { n as u32 } else { blen as u32 };
                let lb = l.to_le_bytes();
                let hdr = [b'K', b'R', lb[0], lb[1], lb[2], lb[3]];
                return Some((SortKey::Raw { k, hdr }, (6 + blen) as i64, false));
            }
        }
        let kd = match hmt_summary_until(&ctx, "key", Some(CompactVal::Str(k)), self.cancel, self.deadline) {
            Ok(s) => s.to_json(),
            Err(e) => {
                self.aborted = Some(e);
                b.truncated = true;
                return None;
            }
        };
        let mut out = Vec::with_capacity(6 + kd.len());
        out.extend_from_slice(b"KD");
        out.extend_from_slice(&(kd.len() as u32).to_le_bytes());
        out.extend_from_slice(&kd);
        let boxed = out.into_boxed_slice();
        let len = boxed.len() as i64;
        Some((SortKey::Digested(boxed), len, true))
    }

    fn feed_sort_key(&mut self, key: &SortKey, b: &mut WalkBudget) -> bool {
        match key {
            SortKey::Raw { k, hdr } => {
                if !self.feed_budgeted(hdr, b) {
                    return false;
                }
                let ctx = self.ctx;
                for seg in ctx.arena.str_segments(*k) {
                    if !self.feed_budgeted(seg, b) {
                        return false;
                    }
                }
                true
            }
            SortKey::Digested(bytes) => self.feed_budgeted(bytes, b),
        }
    }

    /// `_prepare_sorted_dict_entries`
    fn prep_dict(
        &mut self,
        h: ObjHead,
        strip_cc: bool,
        b: &mut WalkBudget,
        track_lossy: bool,
    ) -> Option<PreparedDict> {
        let ctx = self.ctx;
        let has_cc = strip_cc && ctx.arena.obj_contains(&h, b"cache_control");
        let lv = h.len() as i64 - if has_cc { 1 } else { 0 };
        if lv > 0 {
            if b.truncated || lv > b.nodes_left {
                b.nodes_left = 0;
                b.truncated = true;
                return None;
            }
            b.nodes_left -= lv;
            b.nodes_used += lv;
        } else if b.truncated {
            return None;
        }
        let rem = b.bytes_left;
        if rem <= 0 {
            b.bytes_left = 0;
            b.truncated = true;
            return None;
        }
        let cap = lv.max(0) as usize;
        let tuple_bytes = cap.saturating_mul(std::mem::size_of::<(SortKey, CompactVal)>());
        let next_live = self.live_sort_alloc_bytes.saturating_add(tuple_bytes);
        if next_live > MAX_LIVE_SORT_ALLOC_BYTES {
            b.bytes_left = 0;
            b.truncated = true;
            return None;
        }
        if !self.charge_sort_credit(next_live, b) {
            return None;
        }
        let mut alloc_bytes = tuple_bytes;
        self.live_sort_alloc_bytes = next_live;

        let mut est: i64 = 1;
        let mut has_kd = false;
        let mut failed = false;
        let mut entries: Vec<(SortKey, CompactVal)> = Vec::with_capacity(cap);
        for (k, v) in ctx.arena.obj_iter(&h) {
            if self.poll_abort(b) {
                failed = true;
                break;
            }
            if strip_cc && ctx.arena.str_eq_bytes(k, b"cache_control") {
                continue;
            }
            let Some((kf, klen, is_kd)) = self.encode_key(k, b) else {
                failed = true;
                break;
            };
            if is_kd {
                has_kd = true;
                self.prompt_lossy = true;
                if track_lossy {
                    self.preamble_key_len = true;
                }
                let kd_alloc = klen as usize;
                let next_live = self.live_sort_alloc_bytes.saturating_add(kd_alloc);
                if next_live > MAX_LIVE_SORT_ALLOC_BYTES {
                    b.bytes_left = 0;
                    b.truncated = true;
                    failed = true;
                    break;
                }
                if !self.charge_sort_credit(next_live, b) {
                    failed = true;
                    break;
                }
                self.live_sort_alloc_bytes = next_live;
                alloc_bytes += kd_alloc;
            }
            est += klen;
            // Wire budget is charged in emission order (`est > rem` checks this object only), while
            // `live_sort_alloc_bytes` independently caps total retained tuple + digest + sort scratch.
            if est > rem {
                b.bytes_left = 0;
                b.truncated = true;
                failed = true;
                break;
            }
            entries.push((kf, v));
        }
        if !failed && !entries.is_empty() {
            // Feed exact wire-order key sequence into `strict_hasher` BEFORE sorting `entries`:
            // sorted `(key, value)` pairs + unsorted wire key sequence uniquely determine the
            // ordered JSON map, so swapping object keys in `tools`, `response_format`, `tool_calls`,
            // or Anthropic `tool_use.input` always diverges `strict_hash` (Review Surface B R3 High #1).
            self.strict_hasher.update(b"\x1dWK:");
            for (kf, _) in &entries {
                match kf {
                    SortKey::Raw { k, hdr } => {
                        self.strict_hasher.update(hdr);
                        for seg in ctx.arena.str_segments(*k) {
                            self.strict_hasher.update(seg);
                        }
                    }
                    SortKey::Digested(bytes) => {
                        self.strict_hasher.update(bytes);
                    }
                }
            }
            self.strict_hasher.update(b"\x1e");
        }
        if !failed && entries.len() > 1 {
            if self.force_poll_abort(b) {
                failed = true;
            } else if !has_kd {
                // Object keys are deduplicated in `ObjHead`, so `sort_unstable_by` matches `sort_by` with zero scratch alloc.
                entries.sort_unstable_by(|a, c| cmp_sort_key(&ctx, &a.0, &c.0));
            } else {
                let sort_scratch = entries.len().saturating_mul(std::mem::size_of::<(SortKey, CompactVal)>());
                let peak_live = self.live_sort_alloc_bytes.saturating_add(sort_scratch);
                if peak_live > MAX_LIVE_SORT_ALLOC_BYTES {
                    b.bytes_left = 0;
                    b.truncated = true;
                    failed = true;
                } else if !self.charge_sort_credit(peak_live, b) {
                    failed = true;
                } else {
                    entries.sort_by(|a, c| cmp_sort_key(&ctx, &a.0, &c.0));
                }
            }
        }
        if failed {
            drop(entries);
            self.live_sort_alloc_bytes -= alloc_bytes;
            return None;
        }
        Some(PreparedDict { entries, alloc_bytes })
    }

    /// `feed_value` / inner `_walk`.
    fn walk(&mut self, v: CompactVal, d: usize, take_root: bool, p: WalkParams, b: &mut WalkBudget) {
        if b.truncated || self.poll_abort(b) {
            return;
        }
        if take_root {
            if b.nodes_left <= 0 {
                b.nodes_left = 0;
                b.truncated = true;
                return;
            }
            b.nodes_left -= 1;
            b.nodes_used += 1;
        }
        let ctx = self.ctx;
        match v {
            CompactVal::Str(s) => {
                self.feed_str(StrSrc::Arena(s), b);
            }
            CompactVal::Folded(id) => {
                self.feed_str(StrSrc::Folded(id), b);
            }
            CompactVal::Object(h) => {
                if d >= MAX_DEPTH {
                    self.prompt_lossy = true;
                    if p.track_lossy {
                        self.preamble_depth = true;
                    }
                    self.feed_budgeted(b"\x1eMAXD", b);
                    return;
                }
                let strip_this = p.strip_cc && p.strip_cc_max_depth.map_or(true, |m| d <= m);
                let Some(prep) = self.prep_dict(h, strip_this, b, p.track_lossy) else { return };
                let alloc_bytes = prep.alloc_bytes;
                let entries = prep.entries;
                if self.feed_budgeted(b"{", b) {
                    for (kf, mv) in entries {
                        if b.truncated || self.poll_abort(b) {
                            break;
                        }
                        let fed = self.feed_sort_key(&kf, b);
                        drop(kf);
                        if !fed {
                            break;
                        }
                        self.walk(mv, d + 1, false, p, b);
                        if b.truncated || !self.feed_budgeted(b",", b) {
                            break;
                        }
                    }
                    if !b.truncated {
                        self.feed_budgeted(b"}", b);
                    }
                }
                self.live_sort_alloc_bytes -= alloc_bytes;
            }
            CompactVal::Array(h) => {
                if d >= MAX_DEPTH {
                    self.prompt_lossy = true;
                    if p.track_lossy {
                        self.preamble_depth = true;
                    }
                    self.feed_budgeted(b"\x1eMAXD", b);
                    return;
                }
                if !self.feed_budgeted(b"[", b) {
                    return;
                }
                for item in ctx.arena.arr_iter(&h) {
                    if b.truncated || self.poll_abort(b) {
                        return;
                    }
                    self.walk(item, d + 1, true, p, b);
                    if b.truncated {
                        return;
                    }
                    if !self.feed_budgeted(b",", b) {
                        return;
                    }
                }
                self.feed_budgeted(b"]", b);
            }
            CompactVal::Null => {
                self.feed_budgeted(b"Z", b);
            }
            CompactVal::Bool(x) => {
                self.feed_budgeted(if x { b"T" } else { b"F" }, b);
            }
            CompactVal::Num(n) => {
                // Feed exact raw JSON number bytes into `strict_hasher` BEFORE Wave 1 f64
                // canonicalization so arbitrary-precision integers (e.g. `18446744073709551616` vs
                // `18446744073709551617`) never collapse in Wave 2 strict proofs (Review R5 H3).
                self.strict_hasher.update(b"\x1dRN:");
                for seg in ctx.arena.str_segments(n) {
                    self.strict_hasher.update(seg);
                }
                self.strict_hasher.update(b"\x1e");
                let mut t = Vec::with_capacity(24);
                t.push(b'N');
                match ctx.num(n) {
                    NumVal::Int(i) => t.extend_from_slice(i.to_string().as_bytes()),
                    NumVal::UInt(u) => t.extend_from_slice(u.to_string().as_bytes()),
                    NumVal::Float(f) => t.extend_from_slice(orjson_float(f).as_bytes()),
                }
                t.push(b';');
                self.feed_budgeted(&t, b);
            }
        }
    }

    fn feed_tool_result_block(&mut self, block: ObjHead, protocol: WireProtocol, collect_spool_hash: bool, b: &mut WalkBudget) {
        let ctx = self.ctx;
        let anthropic = protocol == WireProtocol::Anthropic;
        let Some(prep) = self.prep_dict(block, anthropic, b, false) else { return };
        let alloc_bytes = prep.alloc_bytes;
        let entries = prep.entries;
        if self.feed_budgeted(b"{", b) {
            for (kf, v) in entries {
                if b.truncated || self.poll_abort(b) {
                    break;
                }
                let is_content = matches!(&kf, SortKey::Raw { k, .. } if ctx.arena.str_eq_bytes(*k, b"content"));
                let fed = self.feed_sort_key(&kf, b);
                drop(kf);
                if !fed {
                    break;
                }
                if is_content && matches!(v, CompactVal::Array(_)) {
                    let CompactVal::Array(ah) = v else { unreachable!() };
                    if !self.feed_budgeted(b"[", b) {
                        break;
                    }
                    for item in ctx.arena.arr_iter(&ah) {
                        if b.truncated || self.poll_abort(b) {
                            break;
                        }
                        if !b.take_node() {
                            break;
                        }
                        let img_obj = match item {
                            CompactVal::Object(ih) if is_image_block(&ctx, &ih, protocol) => Some(ih),
                            _ => None,
                        };
                        if let Some(ih) = img_obj {
                            let (ib, mutable_url, spool_hash) = match hash_image_block_until(&ctx, &ih, protocol, self.cancel, self.deadline) {
                                Ok((s, m, sh)) => (s.to_json(), m, sh),
                                Err(e) => {
                                    self.aborted = Some(e);
                                    b.truncated = true;
                                    break;
                                }
                            };
                            let mut t = Vec::with_capacity(5 + ib.len());
                            t.push(b'I');
                            t.extend_from_slice(&(ib.len() as u32).to_le_bytes());
                            t.extend_from_slice(&ib);
                            if !self.feed_image_summary(&t, mutable_url, b) {
                                break;
                            }
                            if collect_spool_hash {
                                if let Some(sh) = spool_hash {
                                    self.push_spool_img_hash(sh);
                                }
                            }
                        } else {
                            self.walk(
                                item,
                                2,
                                false,
                                WalkParams { strip_cc: anthropic, strip_cc_max_depth: if anthropic { Some(2) } else { None }, track_lossy: false },
                                b,
                            );
                        }
                        if b.truncated || !self.feed_budgeted(b",", b) {
                            break;
                        }
                    }
                    if b.truncated || !self.feed_budgeted(b"]", b) {
                        break;
                    }
                } else {
                    self.walk(v, 2, false, WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: false }, b);
                }
                if b.truncated || !self.feed_budgeted(b",", b) {
                    break;
                }
            }
            if !b.truncated {
                self.feed_budgeted(b"}", b);
            }
        }
        self.live_sort_alloc_bytes -= alloc_bytes;
    }

    fn feed_message(
        &mut self,
        msg: ObjHead,
        protocol: WireProtocol,
        keep_reasoning: bool,
        strict_after_v41: bool,
        strict_after_1017: bool,
        b: &mut WalkBudget,
    ) {
        let ctx = self.ctx;
        let anthropic = protocol == WireProtocol::Anthropic;
        let raw_role = ctx.get(&msg, "role");
        let role_is = |lit: &str| ctx.eq_lit(raw_role, lit);

        // Positive whitelist for strict Wave 2 `pf_yield_new` proof: any exotic role, non-string
        // `reasoning_content`, non-string/unrecognized `content`, legacy `function_call`, or
        // non-string tool metadata fails closed (`strict_broken = true` -> `suffix_bound_unproven`)
        // instead of attempting ad-hoc patches (Review Surface B R3 High #1/#3).
        let role_ok = if anthropic {
            role_is("user") || role_is("assistant") || role_is("system")
        } else {
            role_is("system") || role_is("developer") || role_is("user") || role_is("assistant") || role_is("tool")
        };
        if !role_ok {
            self.strict_broken = true;
        }
        let is_str_or_null = |v: Option<CompactVal>| {
            matches!(v, None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)))
        };
        if !is_str_or_null(ctx.get(&msg, "reasoning_content")) {
            self.strict_broken = true;
        }
        if ctx.get(&msg, "function_call").is_some_and(|v| !matches!(v, CompactVal::Null)) {
            self.strict_broken = true;
        }
        if role_is("tool")
            && (!is_str_or_null(ctx.get(&msg, "tool_call_id")) || !is_str_or_null(ctx.get(&msg, "name")))
        {
            self.strict_broken = true;
        }
        if anthropic && is_dropped_anthropic_system_msg(&ctx, &msg) {
            // `dsfront` (`frontend/src/anthropic.rs:618-688, 920-931`) drops empty mid-conversation
            // Anthropic system messages (null, `""`, `[]`, `[{"type":"text","text":""|null}]`),
            // which can bridge adjacent `user`/`tool_result` segments (Review Surface B R4 High #2).
            self.strict_broken = true;
        }
        match ctx.get(&msg, "content") {
            None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => {}
            Some(CompactVal::Array(blocks)) => {
                if !anthropic && role_is("user") && blocks.is_empty() {
                    // OpenAI `user` with `content: []` behaves differently depending on whether
                    // `merge_tool_messages` merges it onto a preceding `tool` message (`encoding.rs:459`);
                    // fail closed for Wave 2 strict proof.
                    self.strict_broken = true;
                }
                let sys_text_only = anthropic && role_is("system");
                let anth_asst = anthropic && role_is("assistant");
                let mut seen_text = false;
                let mut seen_call = false;
                for bv in ctx.arena.arr_iter(&blocks) {
                    let CompactVal::Object(bh) = bv else {
                        self.strict_broken = true;
                        break;
                    };
                    let bt = ctx.get(&bh, "type");
                    if anth_asst {
                        if ctx.type_in(&bh, KNOWN_DROPPED_ASST_BLOCKS) {
                            continue;
                        }
                        // dsfront moves reasoning ahead of text and places calls last.
                        if ctx.eq_lit(bt, "thinking") && (seen_text || seen_call)
                            || ctx.eq_lit(bt, "text") && seen_call
                            || ctx.eq_lit(bt, "redacted_thinking")
                        {
                            self.strict_broken = true;
                        }
                        seen_text |= ctx.eq_lit(bt, "text");
                        seen_call |= ctx.eq_lit(bt, "tool_use");
                    }
                    if anthropic && role_is("user") && ctx.type_in(&bh, &[
                        "search_result", "thinking", "redacted_thinking", "tool_use",
                        "server_tool_use", "web_search_tool_result", "compaction",
                    ]) {
                        // The worker substitutes a placeholder for these user blocks.
                        self.strict_broken = true;
                    }
                    if anth_asst && !ctx.type_in(&bh, &["thinking", "redacted_thinking", "text", "tool_use"]) {
                        self.strict_broken = true;
                    }
                    let known = if ctx.eq_lit(bt, "text") {
                        is_str_or_null(ctx.get(&bh, "text"))
                    } else if sys_text_only {
                        false
                    } else if anthropic && ctx.eq_lit(bt, "thinking") {
                        is_str_or_null(ctx.get(&bh, "thinking"))
                    } else if anthropic && ctx.eq_lit(bt, "redacted_thinking") {
                        true
                    } else if anthropic && ctx.eq_lit(bt, "tool_use") {
                        matches!(ctx.get(&bh, "input"), Some(CompactVal::Object(_)))
                    } else if ctx.eq_lit(bt, "tool_result") {
                        match ctx.get(&bh, "content") {
                            None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => true,
                            Some(CompactVal::Array(sub)) => ctx.arena.arr_iter(&sub).all(|sv| {
                                matches!(sv, CompactVal::Object(sh) if (ctx.eq_lit(ctx.get(&sh, "type"), "text") && is_str_or_null(ctx.get(&sh, "text"))) || is_image_block(&ctx, &sh, protocol))
                            }),
                            _ => false,
                        }
                    } else if anthropic && ctx.eq_lit(bt, "document") {
                        true
                    } else {
                        is_image_block(&ctx, &bh, protocol)
                    };
                    if !known {
                        self.strict_broken = true;
                        break;
                    }
                }
            }
            Some(_) => {
                self.strict_broken = true;
            }
        }
        if role_is("assistant") {
            // Bind Wave 1 `keep_reasoning` AND both `dsfront` encoding rules (`Encoding::V41` and
            // `Encoding::V41_1017`, `frontend/src/encoding.rs:1664-1690, 1927-1935`) into `strict_hasher`:
            // guarantees Anthropic `content: []` vs pure `tool_result` (Review R5 H2) and `has_tools`
            // `drop_thinking` transitions can never alias an assistant turn's `<think>` prefix!
            self.strict_hasher.update(&[
                0x1d,
                b'K',
                b'R',
                keep_reasoning as u8,
                strict_after_v41 as u8,
                strict_after_1017 as u8,
            ]);
            if (strict_after_v41 || strict_after_1017) && !keep_reasoning {
                self.strict_broken = true;
            }
        }

        // Hold strict proof barrier on ANY message whose internal field order can diverge from
        // `dsfront` (`assistant`, `tool`, or messages with non-text blocks); released only before
        // the closed message / merged-segment `end_boundary()`.
        let msg_reorders = role_is("assistant")
            || role_is("tool")
            || ctx.get_arr(ctx.get(&msg, "content")).is_some_and(|blocks| {
                ctx.arena.arr_iter(&blocks).any(|bv| {
                    matches!(bv, CompactVal::Object(bh) if !ctx.eq_lit(ctx.get(&bh, "type"), "text"))
                })
            });
        let saved_barrier = self.strict_barrier;
        if msg_reorders {
            self.strict_barrier = true;
        }
        self.feed_message_inner(msg, protocol, keep_reasoning, b);
        self.strict_barrier = saved_barrier;
    }

    fn feed_message_inner(&mut self, msg: ObjHead, protocol: WireProtocol, keep_reasoning: bool, b: &mut WalkBudget) {
        let ctx = self.ctx;
        if b.truncated || !b.take_node() {
            return;
        }
        self.feed_budgeted(b"U\x00", b);
        if b.truncated {
            return;
        }
        let anthropic = protocol == WireProtocol::Anthropic;
        let raw_role = ctx.get(&msg, "role");
        let role_is = |lit: &str| ctx.eq_lit(raw_role, lit);
        // `dsfront` normalizes OpenAI `developer` -> `system` before prompt rendering.
        let is_dev_as_sys = !anthropic && role_is("developer");
        let role_src: StrSrc<'_> = if is_dev_as_sys {
            StrSrc::Bytes(b"system")
        } else {
            match raw_role.and_then(|x| ctx.src(x)) {
                Some(s) => s,
                None => StrSrc::Bytes(b""),
            }
        };
        if !self.feed_budgeted(b"R:", b) {
            return;
        }
        if !self.feed_str(role_src, b) {
            return;
        }
        if !self.feed_budgeted(b"\x00C:", b) {
            return;
        }

        let active_img_msg = if anthropic {
            role_is("user")
        } else {
            role_is("user") || role_is("system") || role_is("developer") || role_is("assistant") || role_is("tool")
        };
        let active_tool_result_imgs = role_is("user");
        let content = ctx.get(&msg, "content");
        let strip_cc = anthropic;
        let is_basic_text_role = role_is("user") || role_is("assistant") || role_is("system") || is_dev_as_sys;
        // dsfront reads only the wire content field in OpenAI messages.
        let eff_blocks = ctx.get_arr(content);
        let collapsed_text = if is_basic_text_role {
            ctx.get_arr(content)
                .and_then(|blocks| extract_canonical_text_blocks(&ctx, &blocks, anthropic, false, anthropic && role_is("assistant")))
        } else {
            None
        };
        if let Some(parts) = collapsed_text {
            // `dsfront` joins Anthropic assistant blocks with "" and OpenAI assistant/all other roles with "\n\n".
            let sep: &[u8] = if anthropic && role_is("assistant") { b"" } else { b"\n\n" };
            self.feed_joined_strs(&parts, sep, b);
        } else if let Some(blocks) = eff_blocks {
            for bv in ctx.arena.arr_iter(&blocks) {
                if b.truncated || !b.take_node() {
                    return;
                }
                let CompactVal::Object(bh) = bv else {
                    if !self.feed_budgeted(b"\x1f", b) {
                        return;
                    }
                    self.walk(
                        bv,
                        1,
                        false,
                        WalkParams { strip_cc, strip_cc_max_depth: if strip_cc { Some(1) } else { None }, track_lossy: false },
                        b,
                    );
                    continue;
                };
                let btype = ctx.get(&bh, "type");
                if anthropic && (ctx.eq_lit(btype, "redacted_thinking")
                    || role_is("assistant") && ctx.type_in(&bh, KNOWN_DROPPED_ASST_BLOCKS))
                {
                    continue;
                }
                if !self.feed_budgeted(b"\x1f", b) {
                    return;
                }
                if is_image_block(&ctx, &bh, protocol) {
                    let (js, mutable_url, spool_hash) = match hash_image_block_until(&ctx, &bh, protocol, self.cancel, self.deadline) {
                        Ok((s, m, sh)) => (s.to_json(), m, sh),
                        Err(e) => {
                            self.aborted = Some(e);
                            b.truncated = true;
                            return;
                        }
                    };
                    let complete = self.feed_image_summary(&js, mutable_url, b);
                    if complete && active_img_msg {
                        if let Some(sh) = spool_hash {
                            self.push_spool_img_hash(sh);
                        }
                    }
                    continue;
                }
                if anthropic {
                    // Mirror `dsfront` (`anthropic.rs:769-781`): discard `redacted_thinking` (handled
                    // before `\x1f` above), and for `thinking` blocks hash only `"thinking"` text.
                    if ctx.eq_lit(btype, "thinking") {
                        if keep_reasoning {
                            if let Some(t) = ctx.get(&bh, "thinking").and_then(|v| ctx.src(v)) {
                                if !self.feed_budgeted(b"TH:", b) {
                                    return;
                                }
                                self.feed_str(t, b);
                            }
                        }
                        continue;
                    }
                    if ctx.eq_lit(btype, "document") {
                        // Mirror `dsfront` (`anthropic.rs:416-469`): `source.type == "text"` renders
                        // `[title + "\n\n"] + data`; non-text (e.g. Base64 PDF) is replaced by a fixed
                        // short placeholder without setting `prompt_lossy` (avoids fake multi-MB cost).
                        let src_obj = ctx.get_obj(ctx.get(&bh, "source"));
                        let src_type = src_obj.as_ref().and_then(|sh| ctx.get(sh, "type"));
                        if ctx.eq_lit(src_type, "text") {
                            let title = ctx.get(&bh, "title").and_then(|v| ctx.src(v));
                            let data = src_obj.as_ref().and_then(|sh| ctx.get(sh, "data")).and_then(|v| ctx.src(v));
                            if !self.feed_budgeted(b"DOC_TXT:", b) {
                                return;
                            }
                            if let Some(t) = title {
                                if !self.feed_str(t, b) || !self.feed_budgeted(b"\n\n", b) {
                                    return;
                                }
                            }
                            if let Some(d) = data {
                                self.feed_str(d, b);
                            }
                        } else {
                            self.feed_budgeted(b"DOC_REPLACED", b);
                        }
                        continue;
                    }
                    if ctx.eq_lit(btype, "text") && ctx.is_str(ctx.get(&bh, "text")) {
                        if !self.feed_budgeted(b"T:", b) {
                            return;
                        }
                        let t = ctx.src(ctx.get(&bh, "text").unwrap()).unwrap();
                        self.feed_str(t, b);
                        continue;
                    }
                    if ctx.eq_lit(btype, "tool_result") && ctx.get_arr(ctx.get(&bh, "content")).is_some() {
                        self.feed_tool_result_block(bh, protocol, active_tool_result_imgs, b);
                        continue;
                    }
                    self.walk(bv, 1, false, WalkParams { strip_cc: true, strip_cc_max_depth: Some(1), track_lossy: false }, b);
                } else if ctx.eq_lit(btype, "text") && ctx.is_str(ctx.get(&bh, "text")) {
                    if !self.feed_budgeted(b"T:", b) {
                        return;
                    }
                    let t = ctx.src(ctx.get(&bh, "text").unwrap()).unwrap();
                    self.feed_str(t, b);
                } else if ctx.eq_lit(btype, "tool_result") && ctx.get_arr(ctx.get(&bh, "content")).is_some() {
                    self.feed_tool_result_block(bh, protocol, active_tool_result_imgs, b);
                } else {
                    self.walk(bv, 1, false, WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: false }, b);
                }
            }
        } else if let Some(cs) = content.and_then(|c| ctx.src(c)) {
            self.feed_str(cs, b);
        } else if let Some(c) = content {
            self.walk(
                c,
                1,
                true,
                WalkParams { strip_cc, strip_cc_max_depth: if strip_cc { Some(1) } else { None }, track_lossy: false },
                b,
            );
        }

        if b.truncated {
            return;
        }

        if role_is("assistant") {
            if let Some(tc) = ctx.get(&msg, "tool_calls") {
                if !self.feed_budgeted(b"\x00TC:", b) {
                    return;
                }
                self.walk(tc, 1, true, WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: false }, b);
            }
            if !b.truncated && keep_reasoning {
                match ctx.get(&msg, "reasoning_content") {
                    Some(CompactVal::Str(rc)) if !rc.is_empty() => {
                        if !self.feed_budgeted(b"\x00RC:", b) {
                            return;
                        }
                        self.feed_str(StrSrc::Arena(rc), b);
                    }
                    Some(CompactVal::Folded(id)) => {
                        if !self.feed_budgeted(b"\x00RC:", b) {
                            return;
                        }
                        self.feed_str(StrSrc::Folded(id), b);
                    }
                    None | Some(CompactVal::Null) => {
                        // Match dsfront precedence: OpenAI assistant `reasoning` is only
                        // used as an alias when `reasoning_content` is absent or null
                        // (an explicit empty string `""` does NOT fall back to `reasoning`).
                        if !anthropic {
                            match ctx.get(&msg, "reasoning") {
                                Some(CompactVal::Str(r)) if !r.is_empty() => {
                                    if !self.feed_budgeted(b"\x00RC:", b) {
                                        return;
                                    }
                                    self.feed_str(StrSrc::Arena(r), b);
                                }
                                Some(CompactVal::Folded(id)) => {
                                    if !self.feed_budgeted(b"\x00RC:", b) {
                                        return;
                                    }
                                    self.feed_str(StrSrc::Folded(id), b);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        } else if role_is("tool") {
            if let Some(tid) = ctx.arena.obj_get(&msg, b"tool_call_id") {
                if !self.feed_budgeted(b"\x00TID:", b) {
                    return;
                }
                match ctx.src(tid) {
                    Some(s) => {
                        self.feed_str(s, b);
                    }
                    None => self.walk(tid, 1, true, WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: false }, b),
                }
            }
            if !b.truncated {
                if let Some(tn) = ctx.arena.obj_get(&msg, b"name") {
                    if !self.feed_budgeted(b"\x00TN:", b) {
                        return;
                    }
                    match ctx.src(tn) {
                        Some(s) => {
                            self.feed_str(s, b);
                        }
                        None => self.walk(tn, 1, true, WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: false }, b),
                    }
                }
            }
        }
        // Charge per-message framing, block tags, DSML tool-call wrappers, and pyjson escaping/float
        // expansion right BEFORE the caller's `end_boundary()`, so any mid-message 4 KiB anchor
        // conservatively includes the full message overhead in its uncached suffix, while a completed
        // message's end-of-message anchor already includes it in the matched prefix (Review Surface B R1 High #2).
        let (extra, exhausted) = message_render_extra_upper(ctx.arena, ctx.body, &msg, &mut self.render_extra_budget);
        self.rendered_upper = self.rendered_upper.saturating_add(extra);
        if exhausted {
            // Decouple Wave 2 render-proof budget exhaustion from Wave 1 `canonical_prompt_lossy`
            // so a large native tool-argument array fails Wave 2 strict proofs closed without
            // degrading Wave 1 prefill estimation or deep-prefix affinity (Review Redesign-R2 M1).
            self.strict_broken = true;
        }
    }
}

/// `_find_last_user_index`
fn find_last_user_index(
    ctx: &Ctx<'_>,
    messages: &ArrayHead,
    protocol: WireProtocol,
    b: &mut WalkBudget,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<Option<usize>, FoldError> {
    let ids = ctx.arena.arr_chunk_ids(messages);
    let n = messages.len();
    let mut i = n;
    let mut ticks = 0u32;
    while i > 0 {
        i -= 1;
        ticks = ticks.wrapping_add(1);
        if (ticks & 0x3f) == 0 {
            check_abort(cancel, deadline)?;
        }
        if !b.take_node() {
            return Ok(None);
        }
        let CompactVal::Object(mh) = ctx.arena.arr_get(&ids, i) else { continue };
        let r = ctx.get(&mh, "role");
        let is_user = ctx.eq_lit(r, "user");
        let is_sys_norm = ctx.eq_lit(r, "system") || (protocol == WireProtocol::OpenAi && ctx.eq_lit(r, "developer"));
        if !(is_user || (is_sys_norm && i > 0)) {
            continue;
        }
        if protocol == WireProtocol::Anthropic {
            if let Some(content) = ctx.get_arr(ctx.get(&mh, "content")) {
                let mut starts = false;
                for bv in ctx.arena.arr_iter(&content) {
                    ticks = ticks.wrapping_add(1);
                    if (ticks & 0x3f) == 0 {
                        check_abort(cancel, deadline)?;
                    }
                    if !b.take_node() {
                        return Ok(None);
                    }
                    if let CompactVal::Object(bh) = bv {
                        if ctx.type_in(&bh, &["text", "image", "document"]) || is_image_placeholder(ctx, &bh) {
                            starts = true;
                            break;
                        }
                    }
                }
                if !starts {
                    continue;
                }
            }
        } else if let Some(blocks) = ctx.get_arr(ctx.get(&mh, "content")) {
            if !blocks.is_empty() {
                let mut starts = false;
                for bv in ctx.arena.arr_iter(&blocks) {
                    ticks = ticks.wrapping_add(1);
                    if (ticks & 0x3f) == 0 {
                        check_abort(cancel, deadline)?;
                    }
                    if !b.take_node() {
                        return Ok(None);
                    }
                    if let CompactVal::Object(bh) = bv {
                        if ctx.type_in(&bh, &["text", "image", "image_url"]) || is_image_placeholder(ctx, &bh) {
                            starts = true;
                            break;
                        }
                    }
                }
                if !starts {
                    continue;
                }
            }
        }
        return Ok(Some(i));
    }
    Ok(None)
}

/// Mirror `dsfront` (`frontend/src/encoding.rs:1664-1690`, `frontend/src/anthropic.rs:866-932`):
/// returns `(last_user_v41, last_user_1017, ambiguous)` over the raw wire `messages` array.
/// Unlike Wave 1's `find_last_user_index`, an Anthropic `user` message with `content: []` becomes
/// `{"role":"user","content":""}` in `dsfront` (`anthropic.rs:908-911`), so it DOES start a turn
/// in BOTH `V41` and `V41_1017` (Review Surface B R5 High #2), whereas a pure `tool`/`tool_result`
/// message starts a turn in `V41` only and is skipped in `V41_1017`.
/// If any trailing message that could determine `last_user` has malformed/ambiguous shape (e.g.
/// OpenAI `user` with `content: []`, which `merge_tool_messages` merges differently after `tool`,
/// or unknown content block types / budget exhaustion), returns `ambiguous = true` so the caller
/// fails closed BEFORE emitting any earlier assistant anchor.
fn find_strict_last_user_indices(
    ctx: &Ctx<'_>,
    messages: &ArrayHead,
    protocol: WireProtocol,
    b: &mut WalkBudget,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<(Option<usize>, Option<usize>, bool), FoldError> {
    let n = messages.len();
    if n == 0 {
        return Ok((None, None, false));
    }
    let ids = ctx.arena.arr_chunk_ids(messages);
    let mut last_v41: Option<usize> = None;
    let mut last_1017: Option<usize> = None;
    let mut ticks = 0u32;
    let mut i = n;
    while i > 0 {
        i -= 1;
        ticks = ticks.wrapping_add(1);
        if (ticks & 0x3f) == 0 {
            check_abort(cancel, deadline)?;
        }
        if !b.take_node() {
            return Ok((None, None, true));
        }
        let CompactVal::Object(mh) = ctx.arena.arr_get(&ids, i) else {
            return Ok((None, None, true));
        };
        let r = ctx.get(&mh, "role");
        let is_user = ctx.eq_lit(r, "user");
        let is_tool = protocol == WireProtocol::OpenAi && ctx.eq_lit(r, "tool");
        let is_sys_norm = (ctx.eq_lit(r, "system")
            && !(protocol == WireProtocol::Anthropic && is_dropped_anthropic_system_msg(ctx, &mh)))
            || (protocol == WireProtocol::OpenAi && ctx.eq_lit(r, "developer"));
        if !(is_user || is_tool || (is_sys_norm && i > 0)) {
            continue;
        }
        if last_v41.is_none() {
            last_v41 = Some(i);
        }
        if last_1017.is_none() && !is_tool {
            let mut starts_1017 = true;
            match ctx.get(&mh, "content") {
                None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => {}
                Some(CompactVal::Array(content)) => {
                    if content.is_empty() {
                        if protocol == WireProtocol::OpenAi && is_user {
                            return Ok((None, None, true));
                        }
                    } else {
                        starts_1017 = false;
                        for bv in ctx.arena.arr_iter(&content) {
                            ticks = ticks.wrapping_add(1);
                            if (ticks & 0x3f) == 0 {
                                check_abort(cancel, deadline)?;
                            }
                            if !b.take_node() {
                                return Ok((None, None, true));
                            }
                            let CompactVal::Object(bh) = bv else {
                                return Ok((None, None, true));
                            };
                            let ok = if protocol == WireProtocol::Anthropic {
                                ctx.type_in(&bh, &["text", "image", "document"])
                                    || is_image_placeholder(ctx, &bh)
                            } else {
                                ctx.type_in(&bh, &["text", "image", "image_url"])
                                    || is_image_placeholder(ctx, &bh)
                            };
                            if ok {
                                starts_1017 = true;
                            } else if !ctx.eq_lit(ctx.get(&bh, "type"), "tool_result") {
                                return Ok((None, None, true));
                            }
                        }
                    }
                }
                Some(_) => {
                    return Ok((None, None, true));
                }
            }
            if starts_1017 {
                last_1017 = Some(i);
            }
        }
        if last_v41.is_some() && last_1017.is_some() {
            break;
        }
    }
    Ok((last_v41, last_1017, false))
}

struct AnchorOutcome {
    lookup_checkpoints: Vec<LookupCheckpoint>,
    anchors: Vec<([u8; 16], usize)>,
    anchor_images: Vec<AnchorImageCoverage>,
    anchor_strict_proofs: Vec<Option<AnchorStrictProof>>,
    total_rendered_upper: u64,
    spool_img_hashes: Vec<[u8; 16]>,
    canonical_image_bytes: usize,
    canonical_prompt_bytes: usize,
    preamble_end_bytes: usize,
    has_mutable_image_url: bool,
    canonical_prompt_lossy: bool,
    has_enabled_tools: bool,
    /// Preamble (tools / system) partition budget exhausted.
    pre_truncated: bool,
    /// Message partition budget exhausted.
    body_truncated: bool,
    preamble_depth: bool,
    preamble_key_len: bool,
    no_messages: bool,
}

/// Extract active response-format schema object that `dsfront` injects into the system preamble
/// (`frontend/src/server.rs:2832-2851`, `frontend/src/anthropic.rs:1482-1507`).
fn extract_active_response_format(ctx: &Ctx<'_>, req: &ObjHead, protocol: WireProtocol) -> Option<CompactVal> {
    match protocol {
        WireProtocol::OpenAi => {
            let rf = ctx.get(req, "response_format")?;
            let obj = ctx.get_obj(Some(rf))?;
            if ctx.eq_lit(ctx.get(&obj, "type"), "text") {
                None
            } else {
                Some(rf)
            }
        }
        WireProtocol::Anthropic => {
            let oc = ctx.get_obj(ctx.get(req, "output_config"))?;
            let fmt = ctx.get(&oc, "format")?;
            ctx.get_obj(Some(fmt)).map(|_| fmt)
        }
    }
}

/// Preserve JSON type in the effort anchor seed (so numeric `1` and string `"1"` never collide),
/// while folding verified named default tiers and unambiguous absent/null onto `"default"`.
fn typed_openai_effort_seed(ctx: &Ctx<'_>, req: &ObjHead, default_effort: Option<i64>) -> String {
    let ctk = ctx.get_obj(ctx.get(req, "chat_template_kwargs"));
    let reasoning = ctx.get_obj(ctx.get(req, "reasoning"));
    let non_null = |v: Option<CompactVal>| v.filter(|x| !matches!(x, CompactVal::Null));
    let src = non_null(ctk.as_ref().and_then(|c| ctx.get(c, "reasoning_effort")))
        .or_else(|| non_null(ctx.get(req, "reasoning_effort")))
        .or_else(|| non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "effort"))))
        .or_else(|| non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "reasoning_effort"))));
    let Some(v) = src else {
        return "default".to_string();
    };
    match v {
        CompactVal::Str(_) | CompactVal::Folded(_) => {
            let s = py_str_value(ctx, v, 64);
            if matches_default_effort_tier(&s, default_effort) {
                "default".to_string()
            } else {
                format!("s:{s}")
            }
        }
        CompactVal::Num(_) => format!("n:{}", py_str_value(ctx, v, 64)),
        CompactVal::Bool(b) => format!("b:{b}"),
        _ => format!("o:{}", py_str_value(ctx, v, 64)),
    }
}

/// Mirrors `dsfront` named tiers in `effort_budget()` (`frontend/src/server.rs`):
/// returns true iff a named effort tier maps unambiguously to the verified upstream `--effort`
/// numeric budget. Numeric strings/literals (e.g. `"1"` vs `1`) are deliberately NOT folded here
/// because string and numeric inputs have distinct parsing rules in `dsfront`.
fn matches_default_effort_tier(effort: &str, default_effort: Option<i64>) -> bool {
    let Some(def) = default_effort.filter(|d| (1..=100).contains(d)) else {
        return false;
    };
    match effort.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => def == 50,
        "medium" | "high" | "xhigh" => def == 75,
        "max" | "ultra" => def == 100,
        _ => false,
    }
}

/// Mirrors `dsfront` (`frontend/src/anthropic.rs:618-688, 920-931`): returns true iff an Anthropic
/// mid-conversation `role == "system"` message renders to empty text and is dropped before
/// `merge_tool_messages` (which can bridge adjacent `user`/`tool_result` segments).
fn is_dropped_anthropic_system_msg(ctx: &Ctx<'_>, msg: &ObjHead) -> bool {
    if !ctx.eq_lit(ctx.get(msg, "role"), "system") {
        return false;
    }
    match ctx.get(msg, "content") {
        None | Some(CompactVal::Null) => true,
        Some(CompactVal::Str(s)) => s.is_empty(),
        Some(CompactVal::Array(blocks)) => {
            if blocks.is_empty() {
                return true;
            }
            if blocks.len() == 1 {
                if let CompactVal::Object(bh) = ctx.arena.arr_get(&ctx.arena.arr_chunk_ids(&blocks), 0) {
                    if ctx.eq_lit(ctx.get(&bh, "type"), "text") {
                        return match ctx.get(&bh, "text") {
                            None | Some(CompactVal::Null) => true,
                            Some(CompactVal::Str(s)) => s.is_empty(),
                            _ => false,
                        };
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Resolves the exact `(explicit_thinking, strict_effort_tag)` that `dsfront` renders into the
/// prompt prefix (`frontend/src/server.rs:3211-3244`, `frontend/src/anthropic.rs:1438-1481`),
/// WITHOUT folding omitted thinking/effort onto router-configured defaults (Review Surface B R6
/// High #1). Keeps Wave 1 canonical `anchors` untouched while ensuring Wave 2 strict proofs never
/// alias omitted options with explicit options even if router and `dsfront` defaults drift.
/// Returns `None` on malformed/ambiguous options (fail closed).
fn resolve_strict_dsfront_mode(
    ctx: &Ctx<'_>,
    req: &ObjHead,
    protocol: WireProtocol,
) -> Option<(Option<bool>, String)> {
    let non_null = |v: Option<CompactVal>| v.filter(|x| !matches!(x, CompactVal::Null));
    match protocol {
        WireProtocol::OpenAi => {
            let ctk = non_null(ctx.get(req, "chat_template_kwargs")).and_then(|v| ctx.get_obj(Some(v)));
            let reasoning = non_null(ctx.get(req, "reasoning")).and_then(|v| ctx.get_obj(Some(v)));
            let top_effort = non_null(ctx.get(req, "reasoning_effort"));
            let top_thinking = match non_null(ctx.get(req, "thinking")) {
                None => None,
                Some(CompactVal::Object(o)) => {
                    let ty = ctx.get(&o, "type");
                    if ctx.eq_lit(ty, "enabled") {
                        Some(true)
                    } else if ctx.eq_lit(ty, "disabled") {
                        Some(false)
                    } else {
                        return None;
                    }
                }
                Some(_) => return None,
            };
            let explicit_thinking = if let Some(v) = non_null(ctk.as_ref().and_then(|c| ctx.get(c, "thinking"))) {
                Some(ctx.truthy(Some(v)))
            } else if let Some(v) = non_null(ctk.as_ref().and_then(|c| ctx.get(c, "enable_thinking"))) {
                Some(ctx.truthy(Some(v)))
            } else if let Some(t) = top_thinking {
                Some(t)
            } else if let Some(e) = top_effort
                .or_else(|| non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "effort"))))
            {
                Some(!ctx.eq_lit(Some(e), "none"))
            } else if let Some(v) = non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "enabled"))) {
                Some(ctx.truthy(Some(v)))
            } else {
                None
            };
            // Exact `server.rs:3237-3241` precedence: `.filter(!is_null)` runs AFTER
            // `reasoning.get("effort").or_else(|| reasoning.get("reasoning_effort"))` on raw JSON
            // keys (`arena.obj_get`, NOT `ctx.get`, so `"effort": null` shadows `"reasoning_effort"`).
            let effort_src = non_null(ctk.as_ref().and_then(|c| ctx.arena.obj_get(c, b"reasoning_effort")))
                .or(top_effort)
                .or_else(|| {
                    non_null(reasoning.as_ref().and_then(|r| {
                        ctx.arena
                            .obj_get(r, b"effort")
                            .or_else(|| ctx.arena.obj_get(r, b"reasoning_effort"))
                    }))
                });
            // Never fold explicit effort values onto `"omitted"` using router's `default_effort`
            // (Review R6 High #1): omitted effort only matches omitted effort on the same frontend.
            let effort_tag = if explicit_thinking == Some(false) {
                "off".to_string()
            } else {
                match effort_src {
                    None => "omitted".to_string(),
                    Some(CompactVal::Str(s)) => {
                        if s.len() > 64 {
                            return None;
                        }
                        let raw = String::from_utf8(ctx.arena.str_to_vec(s)).ok()?;
                        format!("s:{raw}")
                    }
                    Some(CompactVal::Num(n)) => {
                        if n.len() > 64 {
                            return None;
                        }
                        let raw = String::from_utf8(ctx.arena.str_to_vec(n)).ok()?;
                        format!("n:{raw}")
                    }
                    Some(CompactVal::Bool(_)) | Some(CompactVal::Array(_)) | Some(CompactVal::Object(_)) => {
                        "omitted".to_string()
                    }
                    Some(CompactVal::Folded(_)) | Some(CompactVal::Null) => return None,
                }
            };
            Some((explicit_thinking, effort_tag))
        }
        WireProtocol::Anthropic => {
            let top_thinking = match non_null(ctx.get(req, "thinking")) {
                None => None,
                Some(CompactVal::Object(o)) => {
                    let ty = ctx.get(&o, "type");
                    if ctx.eq_lit(ty, "enabled") || ctx.eq_lit(ty, "adaptive") {
                        Some(true)
                    } else if ctx.eq_lit(ty, "disabled") || ctx.eq_lit(ty, "between_tools") {
                        Some(false)
                    } else {
                        return None;
                    }
                }
                Some(_) => return None,
            };
            let mut eff: Option<&'static str> = None;
            match non_null(ctx.get(req, "output_config")) {
                None => {}
                Some(CompactVal::Object(oc)) => match non_null(ctx.get(&oc, "effort")) {
                    None => {}
                    Some(CompactVal::Str(s)) => {
                        let matched = VALID_ANTHROPIC_EFFORTS
                            .iter()
                            .copied()
                            .find(|e| ctx.arena.str_eq_bytes(s, e.as_bytes()));
                        eff = Some(matched?);
                    }
                    Some(_) => return None,
                },
                Some(_) => return None,
            }
            // `anthropic.rs:1478` inserts `internal["reasoning_effort"] = eff`, which in
            // `server.rs:3230` enables thinking explicitly when `thinking` was omitted!
            let explicit_thinking = match top_thinking {
                Some(t) => Some(t),
                None if eff.is_some() => Some(true),
                None => None,
            };
            let effort_tag = if explicit_thinking == Some(false) {
                "off".to_string()
            } else {
                match eff {
                    None => "omitted".to_string(),
                    Some(e) => format!("s:{e}"),
                }
            };
            Some((explicit_thinking, effort_tag))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_request_anchors<'a, 'b, 'c>(
    ctx: Ctx<'a>,
    req: &ObjHead,
    meta: &RouteMeta,
    schema_decl_bytes: u64,
    _default_thinking: bool,
    default_effort: Option<i64>,
    raw_body_len: usize,
    force_large: bool,
    credit: Option<&'b mut (dyn FnMut(usize) -> bool + 'c)>,
    cancel: &'a AtomicBool,
    deadline: Instant,
) -> Result<AnchorOutcome, FoldError> {
    check_abort(cancel, deadline)?;
    let (mut pre_b, mut body_b) = make_partition_budgets(raw_body_len, force_large);
    // Mirror `dsfront` (`encoding.rs:1086-1092`): ONLY when thinking is EXPLICITLY disabled
    // (`false` / `"disabled"` / `"between_tools"` / `reasoning_effort="none"`, never ambiguous
    // `chat_template_kwargs.thinking: null` where `dsfront` falls back to `reasoning_effort`),
    // fix `seed_effort = "off"`. Otherwise preserve JSON type distinction (`1` vs `"1"`) and skip
    // higher-precedence `null` so lower-precedence effort values resolve identically to `dsfront`.
    let ctk_thinking_is_null = meta.protocol == WireProtocol::OpenAi
        && ctx.get_obj(ctx.get(req, "chat_template_kwargs"))
            .is_some_and(|c| matches!(ctx.get(&c, "thinking"), Some(CompactVal::Null))
                || matches!(ctx.get(&c, "enable_thinking"), Some(CompactVal::Null)));
    let seed_effort: String = if !meta.thinking_mode && !ctk_thinking_is_null {
        "off".to_string()
    } else if meta.protocol == WireProtocol::OpenAi {
        typed_openai_effort_seed(&ctx, req, default_effort)
    } else if default_effort.is_some() {
        match meta.effort_budget.as_str() {
            "default" => "default".to_string(),
            other if matches_default_effort_tier(other, default_effort) => "default".to_string(),
            other => format!("s:{other}"),
        }
    } else if meta.effort_budget == "default" {
        "default".to_string()
    } else {
        format!("s:{}", meta.effort_budget)
    };
    let seed = format!("{}|t={}|e={}", meta.model_family, meta.thinking_mode as i32, seed_effort);
    let base_arena_bytes = ctx.arena.allocated_bytes();
    let mut builder = AnchorBuilder::new(ctx, seed.as_bytes(), base_arena_bytes, credit, cancel, deadline);

    let Some(messages) = ctx.get_arr(ctx.get(req, "messages")) else {
        return Ok(AnchorOutcome {
            anchors: Vec::new(),
            anchor_images: Vec::new(),
            anchor_strict_proofs: Vec::new(),
            total_rendered_upper: u64::MAX,
            spool_img_hashes: Vec::new(),
            lookup_checkpoints: Vec::new(),
            canonical_image_bytes: 0,
            canonical_prompt_bytes: 0,
            preamble_end_bytes: 0,
            has_mutable_image_url: false,
            canonical_prompt_lossy: true,
            has_enabled_tools: false,
            pre_truncated: false,
            body_truncated: false,
            preamble_depth: false,
            preamble_key_len: false,
            no_messages: true,
        });
    };
    let protocol = meta.protocol;
    let anthropic = protocol == WireProtocol::Anthropic;
    let tool_choice_none = is_tool_choice_none(&ctx, req, protocol);
    let tools = ctx.get(req, "tools");
    let has_tools = match tools {
        Some(CompactVal::Array(arr)) if !tool_choice_none && !arr.is_empty() => {
            if anthropic && arr.len() > 512 {
                // dsfront rejects this shape. Bound the classification scan and retain the
                // budgeted Wave 1 walk for legacy affinity.
                builder.strict_broken = true;
                true
            } else {
                !anthropic || ctx.arena.arr_iter(&arr).any(|item| !dropped_tool(&ctx, item))
            }
        }
        _ => false,
    };
    let response_format = extract_active_response_format(&ctx, req, protocol);
    let has_rf = response_format.is_some();
    builder.strict_hasher.update(&[
        0x1d,
        b'M',
        anthropic as u8,
        has_tools as u8,
        has_tools as u8, // preserve existing strict hash domain layout
        has_rf as u8,
    ]);
    // Bind Wave 2 strict proof to `dsfront`'s exact mode provenance (`explicit_thinking` + non-folded
    // `effort_tag`, Review R4 High #1 + R6 High #1): omitted thinking/effort NEVER aliases explicit
    // thinking/effort even if router and `dsfront` defaults diverge; when omitted, treat thinking as
    // potentially enabled on `dsfront` (`strict_thinking_may_be_on = explicit_t != Some(false)`) so
    // any assistant turn whose `<think>` depends on `default_thinking` while router has `keep_reasoning=false`
    // fails closed cleanly.
    let strict_thinking_may_be_on =
        match resolve_strict_dsfront_mode(&ctx, req, meta.protocol) {
            Some((explicit_t, strict_effort_tag)) => {
                let tag_byte = match explicit_t {
                    Some(true) => b'1',
                    Some(false) => b'0',
                    None => b'D',
                };
                builder.strict_hasher.update(b"\x1dST:");
                builder.strict_hasher.update(&[tag_byte, b':']);
                builder.strict_hasher.update(strict_effort_tag.as_bytes());
                builder.strict_hasher.update(b"\x1e");
                if let Some(t) = explicit_t {
                    if t != meta.thinking_mode {
                        builder.strict_broken = true;
                    }
                }
                explicit_t != Some(false)
            }
            None => {
                builder.strict_broken = true;
                false
            }
        };
    let system = ctx.get(req, "system");
    let (canonical_sys, raw_sys): (Option<Vec<StrSrc<'_>>>, Option<CompactVal>) = if anthropic {
        match system {
            None => (None, None),
            Some(sv) => match canonical_system_texts(&ctx, sv) {
                Some(parts) if parts.is_empty() => (None, None),
                Some(parts) => (Some(parts), None),
                None => (None, Some(sv)),
            },
        }
    } else {
        (None, None)
    };

    let last_user = find_last_user_index(&ctx, &messages, protocol, &mut body_b, cancel, deadline)?;
    // Give Wave 2's strict last-user scan an independent budget so it can NEVER consume nodes
    // from Wave 1's `body_b` or flip `body_b.truncated` / `canonical_prompt_lossy` near the
    // parser node limit (Review Indep Medium #3).
    let (_, mut strict_lu_b) = make_partition_budgets(raw_body_len, force_large);
    let (strict_lu_v41, strict_lu_1017, strict_lu_ambiguous) =
        find_strict_last_user_indices(&ctx, &messages, protocol, &mut strict_lu_b, cancel, deadline)?;
    if strict_lu_ambiguous || strict_lu_b.truncated {
        builder.strict_broken = true;
    }
    let ids = ctx.arena.arr_chunk_ids(&messages);
    let mut start_idx = 0usize;

    // `dsfront` renders leading system text BEFORE tool definitions (`encoding.rs:1837-1841`).
    // Hash canonical leading system before `TOOLS:` on both protocols so identical tool lists with
    // differing system prompts never share tool-only anchors.
    // On Anthropic requests with tools/response_format that place a `role="system"` message inside
    // `messages[]` (especially when top-level `system` is omitted/empty), `dsfront` attaches tools
    // to that leading system message and renders its text BEFORE tools, whereas the Wave 1 anchor
    // stream hashes `TOOLS:` first. Suppress Wave 2 strict proofs for this layout while preserving
    // Wave 1 affinity verbatim (Review Indep High #1).
    if anthropic && (has_tools || has_rf) && !messages.is_empty() {
        for idx in 0..messages.len() {
            if let CompactVal::Object(mh) = ctx.arena.arr_get(&ids, idx) {
                if ctx.eq_lit(ctx.get(&mh, "role"), "system") {
                    builder.strict_broken = true;
                    break;
                }
            }
        }
    }
    if let Some(parts) = canonical_sys {
        let n_parts = parts.len() as u64;
        builder.feed_canonical_system_msg(&parts, &mut body_b);
        if let Some(err) = builder.aborted {
            return Err(err);
        }
        builder.rendered_upper = builder
            .rendered_upper
            .saturating_add(128u64.saturating_add(n_parts.saturating_mul(128)));
        if !body_b.truncated {
            builder.end_boundary();
            if let Some(err) = builder.aborted {
                return Err(err);
            }
        }
    } else if !anthropic && !messages.is_empty() {
        if let CompactVal::Object(mh) = ctx.arena.arr_get(&ids, 0) {
            let first_role = ctx.get(&mh, "role");
            if ctx.eq_lit(first_role, "system") || ctx.eq_lit(first_role, "developer") {
                let keep_reasoning = meta.thinking_mode && (has_tools || last_user.is_none());
                let sa_v41 = strict_thinking_may_be_on && (has_tools || strict_lu_v41.is_none());
                let sa_1017 = strict_thinking_may_be_on && (has_tools || strict_lu_1017.is_none());
                builder.feed_message(mh, protocol, keep_reasoning, sa_v41, sa_1017, &mut body_b);
                if let Some(err) = builder.aborted {
                    return Err(err);
                }
                if !body_b.truncated {
                    builder.end_boundary();
                    if let Some(err) = builder.aborted {
                        return Err(err);
                    }
                }
                start_idx = 1;
            }
        }
    }

    if !body_b.truncated && (has_tools || raw_sys.is_some() || has_rf) {
        // Preamble sections (`raw_sys`, `tools`, `response_format`) can reorder/expand vs `dsfront`;
        // suppress strict proof emission until the complete preamble is hashed!
        builder.strict_barrier = true;
        builder.feed_budgeted(b"P\x00", &mut pre_b);
        // Hash fallback `raw_sys` BEFORE `TOOLS:` so attribution-bearing or special Anthropic system
        // prompts with differing trailing text never share a tool-only anchor.
        if let Some(sv) = raw_sys {
            if !pre_b.truncated && builder.feed_budgeted(b"\x00SYS:", &mut pre_b) {
                match ctx.src(sv) {
                    Some(s) => {
                        builder.feed_str(s, &mut pre_b);
                    }
                    None => builder.walk(
                        sv,
                        0,
                        true,
                        WalkParams { strip_cc: true, strip_cc_max_depth: Some(1), track_lossy: true },
                        &mut pre_b,
                    ),
                }
            }
        }
        if has_tools && !pre_b.truncated && builder.feed_budgeted(b"TOOLS:", &mut pre_b) {
            if anthropic {
                let CompactVal::Array(ah) = tools.unwrap() else { unreachable!() };
                if pre_b.take_node() && builder.feed_budgeted(b"[", &mut pre_b) {
                    for item in ctx.arena.arr_iter(&ah) {
                        if pre_b.truncated || builder.poll_abort(&mut pre_b) {
                            break;
                        }
                        if dropped_tool(&ctx, item) {
                            if !pre_b.take_node() {
                                break;
                            }
                            continue;
                        }
                        if let Some(ct) = extract_canonical_anthropic_tool(&ctx, item) {
                            builder.feed_canonical_tool(&ct, &mut pre_b);
                        } else {
                            builder.strict_broken = true;
                            if !builder.feed_budgeted(b"ANT_RAW:", &mut pre_b) {
                                break;
                            }
                            builder.walk(
                                item,
                                1,
                                true,
                                WalkParams { strip_cc: true, strip_cc_max_depth: Some(1), track_lossy: true },
                                &mut pre_b,
                            );
                        }
                        if pre_b.truncated {
                            break;
                        }
                        if !builder.feed_budgeted(b",", &mut pre_b) {
                            break;
                        }
                    }
                    if !pre_b.truncated {
                        builder.feed_budgeted(b"]", &mut pre_b);
                    }
                }
            } else {
                builder.walk(
                    tools.unwrap(),
                    0,
                    true,
                    WalkParams { strip_cc: false, strip_cc_max_depth: None, track_lossy: true },
                    &mut pre_b,
                );
            }
        }
        if let Some(rf) = response_format {
            if !pre_b.truncated && builder.feed_budgeted(b"\x00RF:", &mut pre_b) {
                builder.walk(
                    rf,
                    0,
                    true,
                    WalkParams { strip_cc: anthropic, strip_cc_max_depth: if anthropic { Some(1) } else { None }, track_lossy: true },
                    &mut pre_b,
                );
            }
        }
        if let Some(err) = builder.aborted {
            return Err(err);
        }
        if pre_b.truncated && !pre_b.trunc_emitted {
            builder.feed_raw(b"\x1eTRUNC");
            pre_b.trunc_emitted = true;
            builder.preamble_trunc_count += 1;
        }
        // Charge full preamble schema/template expansion BEFORE the preamble end boundary so any
        // anchor inside the preamble still conservatively pays schema cost in its uncached suffix,
        // while anchors past the preamble do not re-charge already-matched tool schemas.
        builder.rendered_upper = builder
            .rendered_upper
            .saturating_add(schema_decl_bytes.saturating_mul(6))
            .saturating_add(2048);
        builder.strict_barrier = false;
        builder.end_boundary();
        if let Some(err) = builder.aborted {
            return Err(err);
        }
    }
    let preamble_end_bytes = builder.content_bytes;

    // Mirror `dsfront`'s `convert_messages_mut` + `merge_tool_messages` + `sort_tool_results_by_call_order`:
    // OpenAI & Anthropic conversion strips wire `task`, so ALL consecutive `role == "user"` and
    // `role == "tool"` messages merge into one segment where `tool_result` blocks sort by call order
    // (Review Surface B R3 High #2). From the first `tool` message or `tool_result` block through the
    // end of the merged `{user, tool}` run, suppress strict proof emission until the final `end_boundary()`.
    let is_mergeable_ut = |val: CompactVal| -> bool {
        let CompactVal::Object(h) = val else {
            return false;
        };
        let r = ctx.get(&h, "role");
        ctx.eq_lit(r, "tool")
            || ctx.eq_lit(r, "user")
            || (anthropic && is_dropped_anthropic_system_msg(&ctx, &h))
    };
    let msg_has_tool_result = |h: &ObjHead| -> bool {
        if ctx.eq_lit(ctx.get(h, "role"), "tool") {
            return true;
        }
        ctx.get_arr(ctx.get(h, "content")).is_some_and(|blocks| {
            ctx.arena.arr_iter(&blocks).any(|bv| {
                matches!(bv, CompactVal::Object(bh) if ctx.eq_lit(ctx.get(&bh, "type"), "tool_result"))
            })
        })
    };

    let mut in_tool_seg = false;
    for idx in start_idx..messages.len() {
        if body_b.truncated || builder.poll_abort(&mut body_b) {
            break;
        }
        let m = ctx.arena.arr_get(&ids, idx);
        let CompactVal::Object(mh) = m else {
            in_tool_seg = false;
            builder.strict_barrier = false;
            builder.strict_broken = true;
            builder.prompt_lossy = true;
            builder.feed_budgeted(b"U\x00", &mut body_b);
            if !body_b.truncated {
                builder.walk(
                    m,
                    0,
                    true,
                    WalkParams { strip_cc: anthropic, strip_cc_max_depth: None, track_lossy: false },
                    &mut body_b,
                );
            }
            if let Some(err) = builder.aborted {
                return Err(err);
            }
            if body_b.truncated {
                break;
            }
            builder.end_boundary();
            if let Some(err) = builder.aborted {
                return Err(err);
            }
            continue;
        };
        let cur_mergeable = is_mergeable_ut(m);
        let next_mergeable = idx + 1 < messages.len() && is_mergeable_ut(ctx.arena.arr_get(&ids, idx + 1));
        if !cur_mergeable && in_tool_seg {
            in_tool_seg = false;
            builder.strict_barrier = false;
        }
        if cur_mergeable && !in_tool_seg && msg_has_tool_result(&mh) {
            in_tool_seg = true;
            builder.strict_barrier = true;
        }
        let after_last_user = match last_user {
            None => true,
            Some(lu) => idx > lu,
        };
        let keep_reasoning = meta.thinking_mode && (has_tools || after_last_user);
        let sa_v41 = strict_thinking_may_be_on && (has_tools || strict_lu_v41.is_none_or(|lu| idx > lu));
        let sa_1017 = strict_thinking_may_be_on && (has_tools || strict_lu_1017.is_none_or(|lu| idx > lu));
        builder.feed_message(mh, protocol, keep_reasoning, sa_v41, sa_1017, &mut body_b);
        if let Some(err) = builder.aborted {
            return Err(err);
        }
        if body_b.truncated {
            break;
        }
        if in_tool_seg && !next_mergeable {
            in_tool_seg = false;
            builder.strict_barrier = false;
        }
        builder.end_boundary();
        if let Some(err) = builder.aborted {
            return Err(err);
        }
    }
    builder.strict_barrier = false;

    if let Some(err) = builder.aborted {
        return Err(err);
    }
    if body_b.truncated && !body_b.trunc_emitted {
        builder.feed_raw(b"\x1eTRUNC");
        builder.body_trunc_count += 1;
        builder.end_boundary();
    }
    // Propagate any host-credit rejection (or cancel/deadline abort) triggered by the final
    // truncation marker / `end_boundary()` BEFORE `builder.finish()` consumes `builder`
    // (Review Indep3 Medium #1).
    if let Some(err) = builder.aborted {
        return Err(err);
    }

    let pre_truncated = pre_b.truncated;
    let body_truncated = body_b.truncated;
    let preamble_depth = builder.preamble_depth;
    let preamble_key_len = builder.preamble_key_len;
    let canonical_prompt_bytes = builder.content_bytes;
    let canonical_image_bytes = builder.images.bytes;
    let has_mutable_image_url = builder.mutable_url_truncated;
    let prompt_lossy = builder.prompt_lossy;
    let strict_broken = builder.strict_broken;
    // Add trailing assistant generation prompt + BPE anchor-cut slack AFTER the final anchor.
    let total_rendered_upper = builder.rendered_upper.saturating_add(128);
    let (anchors, anchor_images, mut anchor_strict_proofs, mut lookup_checkpoints, spool_img_hashes) = builder.finish();
    let no_messages = messages.is_empty() && anchors.is_empty();
    let canonical_prompt_lossy = pre_truncated || body_truncated || prompt_lossy || no_messages;
    let strict_unproven = canonical_prompt_lossy || has_mutable_image_url || strict_broken;
    if strict_unproven {
        anchor_strict_proofs.fill(None);
        for (_, _, _, proof) in &mut lookup_checkpoints {
            *proof = None;
        }
    }
    Ok(AnchorOutcome {
        anchors,
        anchor_images,
        anchor_strict_proofs,
        total_rendered_upper: if strict_unproven {
            u64::MAX
        } else {
            total_rendered_upper
        },
        spool_img_hashes,
        lookup_checkpoints,
        canonical_image_bytes,
        canonical_prompt_bytes,
        preamble_end_bytes,
        has_mutable_image_url,
        canonical_prompt_lossy,
        has_enabled_tools: has_tools || has_rf,
        pre_truncated,
        body_truncated,
        preamble_depth,
        preamble_key_len,
        no_messages,
    })
}

// ---------------------------------------------------------------------------------------------
// RDP tier / thinking / effort resolution
// ---------------------------------------------------------------------------------------------

fn tiers_repr(tiers: &[f64]) -> String {
    let parts: Vec<String> = tiers.iter().map(|t| py_float_repr(*t)).collect();
    format!("[{}]", parts.join(", "))
}

fn resolve_openai_rdp(ctx: &Ctx<'_>, req: &ObjHead, model_nsfw: bool, tiers: &[f64]) -> (f64, bool, String, bool) {
    match ctx.get(req, "custom_params") {
        None | Some(CompactVal::Null) => {}
        Some(CompactVal::Object(cp)) => {
            if let Some(v) = ctx.arena.obj_get(&cp, b"rdp_lambda") {
                if !matches!(v, CompactVal::Null) {
                    let fv = match v {
                        CompactVal::Num(n) => ctx.num(n).as_f64(),
                        _ => return (0.0, true, "custom_params.rdp_lambda must be a finite number".into(), false),
                    };
                    if !fv.is_finite() {
                        return (0.0, true, "custom_params.rdp_lambda must be a finite number".into(), false);
                    }
                    for &t in tiers {
                        if fv == t {
                            if model_nsfw && t == 0.0 {
                                return (
                                    0.0,
                                    true,
                                    "model ':nsfw' conflicts with custom_params.rdp_lambda=0.0".into(),
                                    false,
                                );
                            }
                            return (t, false, String::new(), true);
                        }
                    }
                    return (
                        fv,
                        true,
                        format!(
                            "custom_params.rdp_lambda {} must exactly match canonical tier {}",
                            py_float_repr(fv),
                            tiers_repr(tiers)
                        ),
                        false,
                    );
                }
            }
        }
        Some(_) => {
            return (0.0, true, "custom_params must be a JSON object".into(), false);
        }
    }
    (if model_nsfw { 1.0 } else { 0.0 }, false, String::new(), false)
}

fn py_truthy_value(ctx: &Ctx<'_>, v: CompactVal) -> bool {
    match v {
        CompactVal::Str(s) => py_str_truthy(ctx, StrSrc::Arena(s)),
        other => ctx.truthy(Some(other)),
    }
}

/// Incremental UTF-8 decoder over arbitrarily split byte pieces (a char may straddle two arena slabs / decoder
/// pieces). Holds at most 3 pending bytes; never allocates.
struct Utf8Chars {
    pend: [u8; 4],
    plen: usize,
    bad: bool,
}

impl Utf8Chars {
    fn new() -> Self {
        Self { pend: [0; 4], plen: 0, bad: false }
    }

    fn feed(&mut self, mut seg: &[u8], f: &mut impl FnMut(char)) {
        if self.bad {
            return;
        }
        while self.plen > 0 && !seg.is_empty() {
            self.pend[self.plen] = seg[0];
            self.plen += 1;
            seg = &seg[1..];
            match std::str::from_utf8(&self.pend[..self.plen]) {
                Ok(t) => {
                    t.chars().for_each(&mut *f);
                    self.plen = 0;
                }
                Err(e) => {
                    if e.error_len().is_some() || self.plen >= 4 {
                        self.bad = true;
                        return;
                    }
                }
            }
        }
        if self.plen > 0 || seg.is_empty() {
            return;
        }
        match std::str::from_utf8(seg) {
            Ok(t) => t.chars().for_each(&mut *f),
            Err(e) => {
                let (valid, rest) = seg.split_at(e.valid_up_to());
                std::str::from_utf8(valid).unwrap_or("").chars().for_each(&mut *f);
                if e.error_len().is_some() {
                    self.bad = true;
                } else {
                    self.pend[..rest.len()].copy_from_slice(rest);
                    self.plen = rest.len();
                }
            }
        }
    }

    /// `true` iff every byte fed so far formed valid UTF-8 (no dangling partial char).
    fn finish(&self) -> bool {
        !self.bad && self.plen == 0
    }
}

/// Python `py_strip(text).lower() not in ("", "0", "false", "no", "off")` for a string value, streamed with ZERO
/// heap allocation: after the leading whitespace at most 5 chars are retained; a 6th non-space char, an internal
/// space or any non-ASCII char already proves the value is none of the falsy keywords. The whole string is still
/// scanned for UTF-8 validity so an invalid string keeps the original `unwrap_or_default()` semantics (= empty =
/// falsy).
fn py_str_truthy(ctx: &Ctx<'_>, src: StrSrc<'_>) -> bool {
    let mut dec = Utf8Chars::new();
    let mut word = [0u8; 5];
    let mut wlen = 0usize;
    let mut started = false;
    let mut gap = false;
    let mut surely_true = false;
    ctx.stream(src, &mut |seg| {
        dec.feed(seg, &mut |c| {
            if surely_true {
                return;
            }
            let ws = py_isspace(c);
            if !started {
                if ws {
                    return;
                }
                started = true;
            }
            if ws {
                gap = true;
                return;
            }
            if gap || !c.is_ascii() || wlen == word.len() {
                surely_true = true;
                return;
            }
            word[wlen] = c.to_ascii_lowercase() as u8;
            wlen += 1;
        });
        true
    });
    if !dec.finish() {
        return false;
    }
    if surely_true {
        return true;
    }
    !matches!(&word[..wlen], b"" | b"0" | b"false" | b"no" | b"off")
}

/// Result of the streaming model-name scan (see [`extract_model_info`]).
#[derive(Debug, Default, PartialEq, Eq)]
struct ModelInfo {
    /// `first_chars(py_strip(full), 256)` (OpenAI `meta.model`).
    oai_model: String,
    /// `py_strip(full).ends_with(":nsfw")`.
    oai_nsfw: bool,
    /// Exact UTF-8 byte length of `py_strip(full)`.
    oai_bytes: u64,
    /// `first_chars(strip_bracket_suffix(py_strip(full)), 256)` (Anthropic `meta.model`).
    anth_model: String,
    /// `strip_bracket_suffix(py_strip(full)).ends_with(":nsfw")`.
    anth_nsfw: bool,
    /// Exact UTF-8 byte length of `strip_bracket_suffix(py_strip(full))`.
    anth_bytes: u64,
    /// True if leading or trailing whitespace was trimmed from raw `model`.
    had_ws_trimmed: bool,
    /// True if Anthropic `strip_bracket_suffix` stripped a bracket suffix other than `[1m]`.
    anth_non_1m_bracket_stripped: bool,
}

const NSFW_TAIL: [char; 5] = [':', 'n', 's', 'f', 'w'];

#[derive(Clone, Copy)]
struct OpenBracket {
    /// char index (inside the stripped string) of the LAST `[` seen so far
    idx: u64,
    /// UTF-8 byte offset (inside the stripped string) of the LAST `[` seen so far
    byte_idx: u64,
    /// the 5 chars right before it are exactly `:nsfw`
    nsfw_before: bool,
}

pub const MAX_MODEL_BASE_BYTES: usize = 256;
pub const NSFW_SUFFIX: &str = ":nsfw";
pub const MAX_MODEL_WIRE_BYTES: usize = MAX_MODEL_BASE_BYTES + NSFW_SUFFIX.len();

/// Fixed-size state machine equivalent to `py_strip` + `first_chars(.., MAX_MODEL_WIRE_BYTES)` +
/// `strip_bracket_suffix` + `ends_with(":nsfw")` over a char stream; retains full `261` bytes
/// (256-byte base + 5-byte `:nsfw` suffix) so valid 252–256-byte base names with `:nsfw` are
/// never truncated before `strip_suffix(":nsfw")` and ACL evaluation.
#[derive(Default)]
struct ModelScan {
    started: bool,
    saw_leading_ws: bool,
    head: String,
    head_chars: usize,
    /// chars consumed since the first non-space char
    idx: u64,
    /// `idx` right after the last non-space char (= char length of the stripped string)
    stripped_len: u64,
    /// UTF-8 bytes consumed since the first non-space char
    bytes_total: u64,
    /// UTF-8 byte length of the stripped string
    stripped_bytes: u64,
    /// last 5 non-space chars (only consecutive ones count; `ring_n` = how many are consecutive)
    ring: [char; 5],
    ring_n: usize,
    ws_pending: bool,
    open: Option<OpenBracket>,
    inner_len: u64,
    inner_ok: bool,
    inner_head: [u8; 2],
    last_is_close: bool,
    /// (open bracket, inner_len, inner_ok, inner_head) as they were right BEFORE the most recent `]`
    close_snap: Option<(Option<OpenBracket>, u64, bool, [u8; 2])>,
}

impl ModelScan {
    fn push(&mut self, c: char) {
        let ws = py_isspace(c);
        if !self.started {
            if ws {
                self.saw_leading_ws = true;
                return;
            }
            self.started = true;
        }
        if self.head_chars < MAX_MODEL_WIRE_BYTES {
            self.head.push(c);
            self.head_chars += 1;
        }
        let clen = c.len_utf8() as u64;
        if ws {
            self.ws_pending = true;
            if self.open.is_some() {
                self.inner_ok = false;
                self.inner_len = self.inner_len.saturating_add(1);
            }
            self.idx += 1;
            self.bytes_total += clen;
            return;
        }
        if c == ']' {
            self.close_snap = Some((self.open, self.inner_len, self.inner_ok, self.inner_head));
            self.last_is_close = true;
        } else {
            self.last_is_close = false;
        }
        if c == '[' {
            let nsfw_before = !self.ws_pending && self.ring_n >= 5 && self.ring == NSFW_TAIL;
            self.open = Some(OpenBracket { idx: self.idx, byte_idx: self.bytes_total, nsfw_before });
            self.inner_len = 0;
            self.inner_ok = true;
            self.inner_head = [0u8; 2];
        } else if self.open.is_some() {
            if self.inner_len < 2 && c.is_ascii() {
                self.inner_head[self.inner_len as usize] = c as u8;
            }
            self.inner_len = self.inner_len.saturating_add(1);
            if !c.is_ascii_alphanumeric() {
                self.inner_ok = false;
            }
        }
        if self.ws_pending {
            self.ring_n = 0;
            self.ws_pending = false;
        }
        self.ring.rotate_left(1);
        self.ring[4] = c;
        self.ring_n = (self.ring_n + 1).min(5);
        self.idx += 1;
        self.bytes_total += clen;
        self.stripped_len = self.idx;
        self.stripped_bytes = self.bytes_total;
    }

    fn head_prefix(&self, chars: u64) -> String {
        self.head
            .chars()
            .take(chars.min(MAX_MODEL_WIRE_BYTES as u64) as usize)
            .collect()
    }

    fn finish(self) -> ModelInfo {
        let had_ws_trimmed = self.saw_leading_ws || self.ws_pending;
        if !self.started || self.stripped_len == 0 {
            return ModelInfo { had_ws_trimmed, ..ModelInfo::default() };
        }
        let oai_nsfw = self.ring_n >= 5 && self.ring == NSFW_TAIL;
        let (a_len, a_bytes, anth_nsfw, anth_non_1m_bracket_stripped) = match self.close_snap {
            Some((Some(open), inner_len, inner_ok, inner_head))
                if self.last_is_close && inner_len > 0 && inner_ok =>
            {
                let is_1m = inner_len == 2 && inner_head == *b"1m";
                (open.idx, open.byte_idx, open.nsfw_before, !is_1m)
            }
            _ => (self.stripped_len, self.stripped_bytes, oai_nsfw, false),
        };
        ModelInfo {
            oai_model: self.head_prefix(self.stripped_len),
            oai_nsfw,
            oai_bytes: self.stripped_bytes,
            anth_model: self.head_prefix(a_len),
            anth_nsfw,
            anth_bytes: a_bytes,
            had_ws_trimmed,
            anth_non_1m_bracket_stripped,
        }
    }
}

/// Streaming extraction of everything `normalize_request_meta` needs from the (possibly ~16 MiB) `model` string
/// WITHOUT materialising it: the scan runs over the arena slabs / folded decoder pieces and keeps a fixed-size state
/// plus the first <= 256 chars. Strictly equivalent to the former
/// `py_strip(full)` / `first_chars(.., 256)` / `strip_bracket_suffix(..)` / `ends_with(":nsfw")` pipeline,
/// including the "invalid UTF-8 = empty string" rule.
fn extract_model_info(ctx: &Ctx<'_>, v: Option<CompactVal>) -> ModelInfo {
    let src = match v {
        Some(CompactVal::Str(s)) => StrSrc::Arena(s),
        Some(CompactVal::Folded(id)) => StrSrc::Folded(id),
        _ => return ModelInfo::default(),
    };
    let mut dec = Utf8Chars::new();
    let mut scan = ModelScan::default();
    ctx.stream(src, &mut |seg| {
        dec.feed(seg, &mut |c| scan.push(c));
        true
    });
    if !dec.finish() {
        return ModelInfo::default();
    }
    scan.finish()
}

fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control()
                || (c.is_whitespace() && c != ' ')
                || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{feff}' | '\u{ad}') =>
            {
                let cp = c as u32;
                if cp < 0x100 {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp < 0x10000 {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr` of a JSON value, stopping once `out` has at least `limit` chars (callers truncate to 64).
fn py_repr_value(ctx: &Ctx<'_>, v: CompactVal, out: &mut String, limit: usize) {
    if out.chars().count() >= limit {
        return;
    }
    match v {
        CompactVal::Null => out.push_str("None"),
        CompactVal::Bool(b) => out.push_str(if b { "True" } else { "False" }),
        CompactVal::Num(n) => match ctx.num(n) {
            NumVal::Int(i) => out.push_str(&i.to_string()),
            NumVal::UInt(u) => out.push_str(&u.to_string()),
            NumVal::Float(f) => out.push_str(&py_float_repr(f)),
        },
        CompactVal::Str(s) => {
            let src = StrSrc::Arena(s);
            let head = String::from_utf8(ctx.first_chars(src, limit + 1)).unwrap_or_default();
            if ctx.char_len(src) as usize > limit + 1 {
                out.push_str(&py_repr_str(&head));
            } else {
                out.push_str(&py_repr_str(&head));
            }
        }
        CompactVal::Folded(_) => out.push_str("''"),
        CompactVal::Array(h) => {
            out.push('[');
            for (i, item) in ctx.arena.arr_iter(&h).enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr_value(ctx, item, out, limit);
                if out.chars().count() >= limit {
                    return;
                }
            }
            out.push(']');
        }
        CompactVal::Object(h) => {
            out.push('{');
            for (i, (k, item)) in ctx.arena.obj_iter(&h).enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr_value(ctx, CompactVal::Str(k), out, limit);
                out.push_str(": ");
                py_repr_value(ctx, item, out, limit);
                if out.chars().count() >= limit {
                    return;
                }
            }
            out.push('}');
        }
    }
}

/// Python `str(value)` truncated to the first `limit` chars.
fn py_str_value(ctx: &Ctx<'_>, v: CompactVal, limit: usize) -> String {
    match v {
        CompactVal::Str(s) => String::from_utf8(ctx.first_chars(StrSrc::Arena(s), limit)).unwrap_or_default(),
        CompactVal::Folded(id) => String::from_utf8(ctx.first_chars(StrSrc::Folded(id), limit)).unwrap_or_default(),
        other => {
            let mut out = String::new();
            py_repr_value(ctx, other, &mut out, limit);
            first_chars(&out, limit).to_string()
        }
    }
}

fn resolve_openai_thinking(ctx: &Ctx<'_>, req: &ObjHead, default_thinking: bool) -> (bool, String) {
    let ctk = ctx.get_obj(ctx.get(req, "chat_template_kwargs"));
    let reasoning = ctx.get_obj(ctx.get(req, "reasoning"));
    let top_effort = ctx.get(req, "reasoning_effort");

    let mut top_thinking: Option<bool> = None;
    if let Some(th) = ctx.get_obj(ctx.get(req, "thinking")) {
        let ty = ctx.get(&th, "type");
        if ctx.eq_lit(ty, "enabled") {
            top_thinking = Some(true);
        } else if ctx.eq_lit(ty, "disabled") {
            top_thinking = Some(false);
        }
    }

    let thinking = if let Some(v) = ctk.as_ref().and_then(|c| ctx.get(c, "thinking")) {
        py_truthy_value(ctx, v)
    } else if let Some(v) = ctk.as_ref().and_then(|c| ctx.get(c, "enable_thinking")) {
        py_truthy_value(ctx, v)
    } else if let Some(t) = top_thinking {
        t
    } else {
        let mut eff_cand = top_effort;
        if eff_cand.is_none() {
            if let Some(r) = reasoning.as_ref() {
                eff_cand = ctx.get(r, "effort");
            }
        }
        if let Some(e) = eff_cand {
            !ctx.eq_lit(Some(e), "none")
        } else if let Some(v) = reasoning.as_ref().and_then(|r| ctx.get(r, "enabled")) {
            py_truthy_value(ctx, v)
        } else {
            default_thinking
        }
    };

    let non_null = |v: Option<CompactVal>| v.filter(|x| !matches!(x, CompactVal::Null));
    let effort_src = non_null(ctk.as_ref().and_then(|c| ctx.get(c, "reasoning_effort")))
        .or_else(|| non_null(top_effort))
        .or_else(|| non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "effort"))))
        .or_else(|| non_null(reasoning.as_ref().and_then(|r| ctx.get(r, "reasoning_effort"))));
    let effort = match effort_src {
        None => "default".to_string(),
        Some(v) => py_str_value(ctx, v, 64),
    };
    (thinking, effort)
}

const VALID_ANTHROPIC_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

fn resolve_anthropic_thinking(ctx: &Ctx<'_>, req: &ObjHead, default_thinking: bool) -> (bool, String) {
    let mut thinking = default_thinking;
    if let Some(th) = ctx.get_obj(ctx.get(req, "thinking")) {
        let ty = ctx.get(&th, "type");
        if ctx.eq_lit(ty, "enabled") || ctx.eq_lit(ty, "adaptive") {
            thinking = true;
        } else if ctx.eq_lit(ty, "disabled") || ctx.eq_lit(ty, "between_tools") {
            thinking = false;
        }
    }
    let mut effort = "default".to_string();
    if let Some(oc) = ctx.get_obj(ctx.get(req, "output_config")) {
        if let Some(CompactVal::Str(s)) = ctx.get(&oc, "effort") {
            for e in VALID_ANTHROPIC_EFFORTS {
                if ctx.arena.str_eq_bytes(s, e.as_bytes()) {
                    effort = (*e).to_string();
                }
            }
        }
    }
    (thinking, effort)
}

// ---------------------------------------------------------------------------------------------
// normalize_request_meta
// ---------------------------------------------------------------------------------------------

/// Mirror of `protocol.py:normalize_request_meta` over a parsed compact document. `body` is the same
/// `ChunkedBody` the document was parsed from (needed to stream folded strings).
pub fn normalize_request_meta(
    endpoint: &str,
    doc: &ParsedDoc,
    body: &ChunkedBody,
    header_session_key: Option<&str>,
    opts: &NormalizeOptions,
) -> RouteMeta {
    normalize_request_meta_until(
        endpoint,
        doc,
        body,
        header_session_key,
        opts,
        &AtomicBool::new(false),
        Instant::now() + Duration::from_secs(3600),
    )
    .expect("unbounded normalize_request_meta cannot abort")
}

/// Cooperative deadline/cancel-aware variant of [`normalize_request_meta`].
pub fn normalize_request_meta_until(
    endpoint: &str,
    doc: &ParsedDoc,
    body: &ChunkedBody,
    header_session_key: Option<&str>,
    opts: &NormalizeOptions,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<RouteMeta, FoldError> {
    normalize_request_meta_inner(endpoint, doc, body, header_session_key, opts, None, cancel, deadline)
}

/// Same as [`normalize_request_meta_until`], charging concurrent arena + normalization sort
/// workspace peak bytes against `credit` before allocating variable-size workspaces.
#[allow(clippy::too_many_arguments)]
pub fn normalize_request_meta_until_with_credit<'c>(
    endpoint: &str,
    doc: &ParsedDoc,
    body: &ChunkedBody,
    header_session_key: Option<&str>,
    opts: &NormalizeOptions,
    credit: &mut (dyn FnMut(usize) -> bool + 'c),
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<RouteMeta, FoldError> {
    normalize_request_meta_inner(endpoint, doc, body, header_session_key, opts, Some(credit), cancel, deadline)
}

#[allow(clippy::too_many_arguments)]
fn normalize_request_meta_inner<'c>(
    endpoint: &str,
    doc: &ParsedDoc,
    body: &ChunkedBody,
    header_session_key: Option<&str>,
    opts: &NormalizeOptions,
    mut credit: Option<&mut (dyn FnMut(usize) -> bool + 'c)>,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<RouteMeta, FoldError> {
    check_abort(cancel, deadline)?;
    let mut meta = RouteMeta::new(endpoint);
    meta.folded_strings = doc.folded_strings;
    meta.folded_bytes = doc.folded_bytes;
    let ctx = Ctx { arena: &doc.arena, body };

    let CompactVal::Object(req) = doc.root else {
        meta.parse_error = Some("request body must be a JSON object".into());
        meta.bad_request_code = Some("invalid_json_object".into());
        return Ok(meta);
    };

    // Model name: ONE streaming pass over the arena string (no full-size copy); RDP is still decided on the FULL
    // stripped string, only the stored `meta.model` is cut to 256 chars.
    let mi = extract_model_info(&ctx, ctx.get(&req, "model"));
    check_abort(cancel, deadline)?;

    meta.is_stream = matches!(ctx.arena.obj_get(&req, b"stream"), Some(CompactVal::Bool(true)));

    let (lam, mut rdp_bad, mut rdp_msg, thinking, effort, base_bytes, nsfw_flag, requires_v2);
    match meta.protocol {
        WireProtocol::OpenAi => {
            let r = resolve_openai_rdp(&ctx, &req, mi.oai_nsfw, &opts.allowed_rdp_tiers);
            lam = r.0;
            rdp_bad = r.1;
            rdp_msg = r.2;
            let _explicit_override = r.3;
            meta.model = mi.oai_model;
            nsfw_flag = mi.oai_nsfw;
            base_bytes = if mi.oai_nsfw {
                mi.oai_bytes.saturating_sub(NSFW_SUFFIX.len() as u64)
            } else {
                mi.oai_bytes
            };
            requires_v2 = (!mi.oai_nsfw && lam != 0.0) || mi.had_ws_trimmed;
            let t = resolve_openai_thinking(&ctx, &req, opts.default_thinking);
            thinking = t.0;
            effort = t.1;
        }
        WireProtocol::Anthropic => {
            lam = if mi.anth_nsfw { 1.0 } else { 0.0 };
            rdp_bad = false;
            rdp_msg = String::new();
            meta.model = mi.anth_model;
            nsfw_flag = mi.anth_nsfw;
            base_bytes = if mi.anth_nsfw {
                mi.anth_bytes.saturating_sub(NSFW_SUFFIX.len() as u64)
            } else {
                mi.anth_bytes
            };
            requires_v2 = mi.anth_non_1m_bracket_stripped;
            let t = resolve_anthropic_thinking(&ctx, &req, opts.default_thinking);
            thinking = t.0;
            effort = t.1;
        }
    }
    if !rdp_bad {
        if base_bytes == 0 {
            rdp_bad = true;
            rdp_msg = "model must be a non-empty string (<= 256 UTF-8 bytes)".into();
        } else if base_bytes > MAX_MODEL_BASE_BYTES as u64 {
            rdp_bad = true;
            rdp_msg = "model base name exceeds 256 UTF-8 bytes".into();
        }
    }
    meta.is_nsfw = nsfw_flag;
    meta.base_model = if nsfw_flag {
        meta.model
            .strip_suffix(NSFW_SUFFIX)
            .unwrap_or(&meta.model)
            .to_string()
    } else {
        meta.model.clone()
    };
    meta.effective_lambda = if lam == 0.0 { 0.0 } else { lam };
    meta.rdp_invalid = rdp_bad;
    meta.rdp_error_msg = rdp_msg;
    meta.requires_rdp_contract_v2 = requires_v2;
    meta.model_family = format!("rdp:{}", py_format_g(meta.effective_lambda));
    meta.thinking_mode = thinking;
    meta.effort_budget = first_chars(&effort, 64).to_string();

    if opts.auth_only || ANTHROPIC_COUNT_PATHS.contains(&endpoint) {
        return Ok(meta);
    }

    // Explicit header and cache-key hints take priority over the protocol's user identity hint.
    let body_hint = |v| match v {
        Some(CompactVal::Str(s)) if !s.is_empty() && s.len() <= MAX_SESSION_KEY_BYTES => Some(ctx.arena.str_to_vec(s)),
        _ => None,
    };
    let sk_bytes: Option<Vec<u8>> = match header_session_key {
        Some(h) if !h.is_empty() => Some(h.as_bytes().to_vec()),
        _ => body_hint(ctx.get(&req, "prompt_cache_key")).or_else(|| {
            let user = match meta.protocol {
                WireProtocol::OpenAi => ctx.get(&req, "user"),
                WireProtocol::Anthropic => ctx.get_obj(ctx.get(&req, "metadata")).and_then(|m| ctx.get(&m, "user_id")),
            };
            body_hint(user)
        }),
    };
    if let Some(k) = sk_bytes {
        meta.session_hash = hash_session_key(&meta.model_family, &k);
    }

    let render_stats = compute_render_bound_stats(ctx.arena, body, &req, cancel, deadline)?;
    meta.schema_decl_bytes = render_stats.schema_decl_bytes;
    meta.msg_and_block_count = render_stats.msg_and_block_count;
    meta.tool_call_count = render_stats.tool_call_count;
    meta.tool_param_bound = render_stats.tool_param_bound;
    meta.body_exp_bound = render_stats.body_exp_bound;

    let mut out = build_request_anchors(
        ctx, &req, &meta, render_stats.schema_decl_bytes, opts.default_thinking, opts.default_effort, body.len(), opts.force_large_budget, credit.as_deref_mut(), cancel, deadline,
    )?;
    // Python production parity (`parse_pool.parse`): a body <= 64 KiB is first walked with the small inline
    // budget (4096 nodes / 256 KiB per partition); if EITHER partition is exhausted the request is recomputed with
    // the large budgets (`force_large_budget=True`) so crossing the 64 KiB boundary never changes the anchors.
    // Rust already holds the parsed AST, so the recompute reuses the very same `ParsedDoc` (no re-parse).
    if !opts.force_large_budget && body.len() <= INLINE_PARSE_MAX_BYTES && (out.pre_truncated || out.body_truncated) {
        check_abort(cancel, deadline)?;
        out = build_request_anchors(
            ctx, &req, &meta, render_stats.schema_decl_bytes, opts.default_thinking, opts.default_effort, body.len(), true, credit.as_deref_mut(), cancel, deadline,
        )?;
    }
    meta.canonical_prompt_bytes = out.canonical_prompt_bytes;
    meta.canonical_image_bytes = out.canonical_image_bytes;
    meta.preamble_end_bytes = out.preamble_end_bytes;
    meta.has_mutable_image_url = out.has_mutable_image_url;
    meta.canonical_prompt_lossy = out.canonical_prompt_lossy;
    meta.has_enabled_tools = out.has_enabled_tools;
    meta.total_rendered_tokens_upper = Some(out.total_rendered_upper);
    meta.spool_img_hashes = out.spool_img_hashes;
    // Precedence when multiple skip causes trigger on the same request:
    //   1. `PreambleTruncated` (`pre_truncated`) >
    //   2. `PreambleDepth` (`preamble_depth`) >
    //   3. `PreambleKeyLen` (`preamble_key_len`) >
    //   4. `NoMessages` (missing/non-array `messages`, or empty `messages: []` with no preamble anchors) >
    //   5. `Other` (defensive fallback if `anchors` is empty for any other reason).
    // Note: missing/non-array `messages` returns early before walking preamble, so preamble flags are false there.
    if out.pre_truncated {
        meta.anchors = Vec::new();
        meta.anchor_skip_reason = AnchorSkipReason::PreambleTruncated;
    } else if out.preamble_depth {
        meta.anchors = Vec::new();
        meta.anchor_skip_reason = AnchorSkipReason::PreambleDepth;
    } else if out.preamble_key_len {
        meta.anchors = Vec::new();
        meta.anchor_skip_reason = AnchorSkipReason::PreambleKeyLen;
    } else if out.no_messages {
        meta.anchors = Vec::new();
        meta.anchor_skip_reason = AnchorSkipReason::NoMessages;
    } else if out.anchors.is_empty() {
        meta.anchors = Vec::new();
        meta.anchor_skip_reason = AnchorSkipReason::Other;
    } else {
        meta.anchors = out.anchors;
        meta.anchor_images = out.anchor_images;
        meta.anchor_strict_proofs = out.anchor_strict_proofs;
        meta.lookup_checkpoints = out.lookup_checkpoints;
        meta.anchor_skip_reason = AnchorSkipReason::None;
    }
    Ok(meta)
}

#[derive(Debug, Default, Clone, Copy)]
struct RenderBoundStats {
    schema_decl_bytes: u64,
    msg_and_block_count: u64,
    tool_call_count: u64,
    tool_param_bound: u64,
    body_exp_bound: u64,
}

fn json_escaped_arena_str_bytes(arena: &CompactArena, s: ArenaStr) -> u64 {
    let mut n = 2u64; // surrounding quotes
    for seg in arena.str_segments(s) {
        for &b in seg {
            n = n.saturating_add(match b {
                b'"' | b'\\' => 2,
                0x00..=0x1f => 6,
                _ => 1,
            });
        }
    }
    n
}

enum RenderWalkFrame<'a> {
    Single(CompactVal),
    Arr(crate::stream_fold::ArrIter<'a>),
    Obj(crate::stream_fold::ObjIter<'a>),
}

fn compact_val_json_bytes_upper(
    arena: &CompactArena,
    val: CompactVal,
    body_fallback: u64,
    node_budget: &mut usize,
) -> u64 {
    // Depth-bounded iterator stack (O(depth <= 128), ~4 KiB max) so wide arrays/objects NEVER
    // allocate unreserved scratch memory before enforcing `node_budget` (Review Redesign-R3 M3).
    let mut frames = Vec::with_capacity(16);
    frames.push(RenderWalkFrame::Single(val));
    let mut total = 0u64;
    while let Some(top) = frames.last_mut() {
        let next_val = match top {
            RenderWalkFrame::Single(v) => {
                let v = *v;
                frames.pop();
                Some(v)
            }
            RenderWalkFrame::Arr(it) => match it.next() {
                Some(item) => Some(item),
                None => {
                    frames.pop();
                    None
                }
            },
            RenderWalkFrame::Obj(it) => match it.next() {
                Some((k, child)) => {
                    total = total.saturating_add(json_escaped_arena_str_bytes(arena, k));
                    Some(child)
                }
                None => {
                    frames.pop();
                    None
                }
            },
        };
        let Some(v) = next_val else { continue };
        if *node_budget == 0 {
            return body_fallback;
        }
        *node_budget -= 1;
        match v {
            CompactVal::Null => total = total.saturating_add(4),
            CompactVal::Bool(b) => total = total.saturating_add(if b { 4 } else { 5 }),
            CompactVal::Num(s) => total = total.saturating_add(s.len() as u64),
            CompactVal::Str(s) => total = total.saturating_add(json_escaped_arena_str_bytes(arena, s)),
            CompactVal::Folded(id) => {
                let slot = arena.folded(id);
                let raw_len = slot.byte_end.saturating_sub(slot.byte_start).saturating_add(2);
                total = total.saturating_add(raw_len);
            }
            CompactVal::Array(a) => {
                total = total.saturating_add(2u64.saturating_add(a.len() as u64));
                frames.push(RenderWalkFrame::Arr(arena.arr_iter(&a)));
            }
            CompactVal::Object(o) => {
                total = total.saturating_add(2u64.saturating_add((o.len() as u64).saturating_mul(2)));
                frames.push(RenderWalkFrame::Obj(arena.obj_iter(&o)));
            }
        }
    }
    total
}

fn count_str_param_markers(arena: &CompactArena, s: ArenaStr) -> u64 {
    let mut count = 0u64;
    let mut prev_bs = false;
    for seg in arena.str_segments(s) {
        for &b in seg {
            if b == b':' {
                count = count.saturating_add(1);
                prev_bs = false;
            } else if prev_bs && (b == b'u' || b == b'U') {
                count = count.saturating_add(1);
                prev_bs = false;
            } else {
                prev_bs = b == b'\\';
            }
        }
    }
    count
}

fn count_val_param_bound(
    arena: &CompactArena,
    body: &ChunkedBody,
    val: CompactVal,
    node_budget: &mut usize,
) -> u64 {
    let body_fb = (body.len() as u64).saturating_add(1);
    match val {
        CompactVal::Str(s) => count_str_param_markers(arena, s).saturating_add(1),
        CompactVal::Folded(id) => {
            let slot = arena.folded(id);
            let start = slot.byte_start.min(body.len() as u64) as usize;
            let end = slot.byte_end.min(body.len() as u64) as usize;
            let mut count = 0u64;
            if start < end {
                for seg in body.iter_range(start, end) {
                    for &b in seg {
                        if b == b':' || b == b'\\' {
                            count = count.saturating_add(1);
                        }
                    }
                }
            }
            count.saturating_add(1)
        }
        CompactVal::Object(_) | CompactVal::Array(_) => {
            // Depth-bounded iterator stack (O(depth <= 128); Review Redesign-R3 M3).
            let mut frames = Vec::with_capacity(16);
            frames.push(RenderWalkFrame::Single(val));
            let mut count = 1u64;
            while let Some(top) = frames.last_mut() {
                let next_val = match top {
                    RenderWalkFrame::Single(v) => {
                        let v = *v;
                        frames.pop();
                        Some(v)
                    }
                    RenderWalkFrame::Arr(it) => match it.next() {
                        Some(item) => Some(item),
                        None => {
                            frames.pop();
                            None
                        }
                    },
                    RenderWalkFrame::Obj(it) => match it.next() {
                        Some((_, child)) => Some(child),
                        None => {
                            frames.pop();
                            None
                        }
                    },
                };
                let Some(v) = next_val else { continue };
                if *node_budget == 0 {
                    return body_fb;
                }
                *node_budget -= 1;
                match v {
                    CompactVal::Object(o) => {
                        count = count.saturating_add(o.len() as u64);
                        frames.push(RenderWalkFrame::Obj(arena.obj_iter(&o)));
                    }
                    CompactVal::Array(a) => {
                        frames.push(RenderWalkFrame::Arr(arena.arr_iter(&a)));
                    }
                    CompactVal::Str(s) => {
                        count = count.saturating_add(count_str_param_markers(arena, s));
                    }
                    CompactVal::Folded(id) => {
                        let slot = arena.folded(id);
                        let start = slot.byte_start.min(body.len() as u64) as usize;
                        let end = slot.byte_end.min(body.len() as u64) as usize;
                        if start < end {
                            for seg in body.iter_range(start, end) {
                                for &b in seg {
                                    if b == b':' || b == b'\\' {
                                        count = count.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            count
        }
        _ => 1,
    }
}

fn compute_render_bound_stats(
    arena: &CompactArena,
    body: &ChunkedBody,
    root: &ObjHead,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<RenderBoundStats, FoldError> {
    let mut stats = RenderBoundStats::default();
    let body_len_u64 = body.len() as u64;

    // 1. Full raw HTTP body scan for `<ascii_digit>('e'|'E')` (bounds pyjson float_repr everywhere).
    let mut prev_digit = false;
    let mut scanned = 0usize;
    for chunk in body.chunks() {
        for &b in chunk.iter() {
            if prev_digit && (b == b'e' || b == b'E') {
                stats.body_exp_bound = stats.body_exp_bound.saturating_add(1);
            }
            prev_digit = b.is_ascii_digit();
        }
        scanned += chunk.len();
        if scanned >= CHECK_EVERY_BYTES {
            scanned = 0;
            check_abort(cancel, deadline)?;
        }
    }

    // 2. Top-level schema declarations (`tools`, `functions`, `response_format`, `output_config`).
    let mut schema_budget: usize = 65_536;
    for &key in &[
        b"tools".as_slice(),
        b"functions".as_slice(),
        b"response_format".as_slice(),
        b"output_config".as_slice(),
    ] {
        if let Some(val) = arena.obj_get(root, key) {
            if !matches!(val, CompactVal::Null) {
                let sz = compact_val_json_bytes_upper(arena, val, body_len_u64, &mut schema_budget);
                stats.schema_decl_bytes = stats.schema_decl_bytes.saturating_add(sz);
            }
        }
    }

    // 3. `system` & `messages` message/block counts + historical tool call counts & parameter bounds.
    match arena.obj_get(root, b"system") {
        Some(CompactVal::Array(a)) => {
            stats.msg_and_block_count = stats.msg_and_block_count.saturating_add(a.len() as u64);
        }
        Some(v) if !matches!(v, CompactVal::Null) => {
            stats.msg_and_block_count = stats.msg_and_block_count.saturating_add(1);
        }
        _ => {}
    }

    let mut param_budget: usize = 65_536;
    if let Some(CompactVal::Array(msgs)) = arena.obj_get(root, b"messages") {
        let mut visited = 0usize;
        for msg in arena.arr_iter(&msgs) {
            visited += 1;
            if visited % 1024 == 0 {
                check_abort(cancel, deadline)?;
            }
            stats.msg_and_block_count = stats.msg_and_block_count.saturating_add(1);
            let CompactVal::Object(mobj) = msg else { continue };

            if let Some(CompactVal::Array(blocks)) = arena.obj_get(&mobj, b"content") {
                stats.msg_and_block_count = stats.msg_and_block_count.saturating_add(blocks.len() as u64);
                for block in arena.arr_iter(&blocks) {
                    let CompactVal::Object(bobj) = block else { continue };
                    let is_tool_use = matches!(
                        arena.obj_get(&bobj, b"type"),
                        Some(CompactVal::Str(t)) if arena.str_eq_bytes(t, b"tool_use")
                    );
                    if is_tool_use {
                        stats.tool_call_count = stats.tool_call_count.saturating_add(1);
                        let pb = arena
                            .obj_get(&bobj, b"input")
                            .map_or(1, |iv| count_val_param_bound(arena, body, iv, &mut param_budget));
                        stats.tool_param_bound = stats.tool_param_bound.saturating_add(pb);
                    }
                    if let Some(CompactVal::Array(sub)) = arena.obj_get(&bobj, b"content") {
                        stats.msg_and_block_count = stats.msg_and_block_count.saturating_add(sub.len() as u64);
                    }
                }
            }

            if let Some(CompactVal::Array(calls)) = arena.obj_get(&mobj, b"tool_calls") {
                for call in arena.arr_iter(&calls) {
                    stats.tool_call_count = stats.tool_call_count.saturating_add(1);
                    let args_val = match call {
                        CompactVal::Object(cobj) => arena
                            .obj_get(&cobj, b"function")
                            .and_then(|f| match f {
                                CompactVal::Object(fobj) => arena.obj_get(&fobj, b"arguments"),
                                _ => None,
                            })
                            .or_else(|| arena.obj_get(&cobj, b"arguments")),
                        _ => None,
                    };
                    let pb = args_val
                        .map_or(1, |av| count_val_param_bound(arena, body, av, &mut param_budget));
                    stats.tool_param_bound = stats.tool_param_bound.saturating_add(pb);
                }
            }

            if let Some(CompactVal::Object(fc)) = arena.obj_get(&mobj, b"function_call") {
                stats.tool_call_count = stats.tool_call_count.saturating_add(1);
                let pb = arena
                    .obj_get(&fc, b"arguments")
                    .map_or(1, |av| count_val_param_bound(arena, body, av, &mut param_budget));
                stats.tool_param_bound = stats.tool_param_bound.saturating_add(pb);
            }
        }
    }

    Ok(stats)
}

fn count_bytes_exp_markers(bytes: &[u8], prev_digit: &mut bool) -> u64 {
    let mut count = 0u64;
    for &b in bytes {
        if *prev_digit && (b == b'e' || b == b'E') {
            count = count.saturating_add(1);
        }
        *prev_digit = b.is_ascii_digit();
    }
    count
}

fn count_val_exp_bound(
    arena: &CompactArena,
    body: &ChunkedBody,
    val: CompactVal,
    node_budget: &mut usize,
) -> u64 {
    let body_fb = body.len() as u64;
    // Depth-bounded iterator stack (O(depth <= 128); Review Redesign-R3 M3).
    let mut frames = Vec::with_capacity(16);
    frames.push(RenderWalkFrame::Single(val));
    let mut total = 0u64;
    while let Some(top) = frames.last_mut() {
        let next_val = match top {
            RenderWalkFrame::Single(v) => {
                let v = *v;
                frames.pop();
                Some(v)
            }
            RenderWalkFrame::Arr(it) => match it.next() {
                Some(item) => Some(item),
                None => {
                    frames.pop();
                    None
                }
            },
            RenderWalkFrame::Obj(it) => match it.next() {
                Some((_, child)) => Some(child),
                None => {
                    frames.pop();
                    None
                }
            },
        };
        let Some(v) = next_val else { continue };
        if *node_budget == 0 {
            return body_fb;
        }
        *node_budget -= 1;
        match v {
            CompactVal::Num(s) | CompactVal::Str(s) => {
                let mut prev_digit = false;
                for seg in arena.str_segments(s) {
                    total = total.saturating_add(count_bytes_exp_markers(seg, &mut prev_digit));
                }
            }
            CompactVal::Folded(id) => {
                let slot = arena.folded(id);
                let start = slot.byte_start.min(body.len() as u64) as usize;
                let end = slot.byte_end.min(body.len() as u64) as usize;
                if start < end {
                    let mut prev_digit = false;
                    for seg in body.iter_range(start, end) {
                        total = total.saturating_add(count_bytes_exp_markers(seg, &mut prev_digit));
                    }
                }
            }
            CompactVal::Array(a) => {
                frames.push(RenderWalkFrame::Arr(arena.arr_iter(&a)));
            }
            CompactVal::Object(o) => {
                frames.push(RenderWalkFrame::Obj(arena.obj_iter(&o)));
            }
            CompactVal::Null | CompactVal::Bool(_) => {}
        }
    }
    total
}

/// Conservative per-message overhead above the raw UTF-8 content bytes already fed into
/// `AnchorBuilder::feed_raw_opts` (`1 tok / UTF-8 byte`), covering role/template tags, content block
/// delimiters, DSML `tool_calls`/`tool_use`/`function_call` wrappers, and `pyjson` escape/float
/// expansion for any JSON-rendered values inside `msg`. Returns `(extra_tokens, budget_exhausted)`.
fn message_render_extra_upper(
    arena: &CompactArena,
    body: &ChunkedBody,
    mobj: &ObjHead,
    budget: &mut usize,
) -> (u64, bool) {
    let body_fb = body.len() as u64;
    let mut extra = 128u64; // per-message role/template/transition markers
    let add_json_val = |v: CompactVal, budget: &mut usize, extra: &mut u64| {
        let jbytes = compact_val_json_bytes_upper(arena, v, body_fb, budget);
        let exps = count_val_exp_bound(arena, body, v, budget);
        *extra = extra
            .saturating_add(jbytes)
            .saturating_add(exps.saturating_mul(16));
    };

    match arena.obj_get(mobj, b"content") {
        Some(CompactVal::Array(blocks)) => {
            extra = extra.saturating_add((blocks.len() as u64).saturating_mul(128));
            for block in arena.arr_iter(&blocks) {
                if *budget == 0 {
                    return (u64::MAX, true);
                }
                let CompactVal::Object(bobj) = block else {
                    add_json_val(block, budget, &mut extra);
                    continue;
                };
                let btype = arena.obj_get(&bobj, b"type");
                let is_text = matches!(btype, Some(CompactVal::Str(t)) if arena.str_eq_bytes(t, b"text"))
                    && matches!(arena.obj_get(&bobj, b"text"), None | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)));
                let is_tool_use = matches!(btype, Some(CompactVal::Str(t)) if arena.str_eq_bytes(t, b"tool_use"));
                let is_tool_result = matches!(btype, Some(CompactVal::Str(t)) if arena.str_eq_bytes(t, b"tool_result"));
                if is_text {
                    // Plain text UTF-8 bytes are already counted 1:1 in `feed_raw_opts`.
                } else if is_tool_use {
                    extra = extra.saturating_add(256);
                    let input_val = arena.obj_get(&bobj, b"input");
                    let pb = input_val.map_or(1, |iv| count_val_param_bound(arena, body, iv, budget));
                    extra = extra.saturating_add(pb.saturating_mul(80));
                    if let Some(iv) = input_val {
                        add_json_val(iv, budget, &mut extra);
                    }
                } else if is_tool_result {
                    match arena.obj_get(&bobj, b"content") {
                        Some(CompactVal::Array(sub)) => {
                            extra = extra.saturating_add((sub.len() as u64).saturating_mul(128));
                            for item in arena.arr_iter(&sub) {
                                if *budget == 0 {
                                    return (u64::MAX, true);
                                }
                                let sub_plain_text = matches!(
                                    item,
                                    CompactVal::Object(so)
                                        if matches!(arena.obj_get(&so, b"type"), Some(CompactVal::Str(t)) if arena.str_eq_bytes(t, b"text"))
                                        && matches!(arena.obj_get(&so, b"text"), None | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)))
                                );
                                if !sub_plain_text {
                                    add_json_val(item, budget, &mut extra);
                                }
                            }
                        }
                        None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => {}
                        Some(other) => add_json_val(other, budget, &mut extra),
                    }
                } else {
                    add_json_val(block, budget, &mut extra);
                }
            }
        }
        None | Some(CompactVal::Null) | Some(CompactVal::Str(_)) | Some(CompactVal::Folded(_)) => {}
        Some(other) => add_json_val(other, budget, &mut extra),
    }

    if let Some(CompactVal::Array(calls)) = arena.obj_get(mobj, b"tool_calls") {
        for call in arena.arr_iter(&calls) {
            if *budget == 0 {
                return (u64::MAX, true);
            }
            extra = extra.saturating_add(256);
            let args_val = match call {
                CompactVal::Object(cobj) => arena
                    .obj_get(&cobj, b"function")
                    .and_then(|f| match f {
                        CompactVal::Object(fobj) => arena.obj_get(&fobj, b"arguments"),
                        _ => None,
                    })
                    .or_else(|| arena.obj_get(&cobj, b"arguments")),
                _ => None,
            };
            let pb = args_val.map_or(1, |av| count_val_param_bound(arena, body, av, budget));
            extra = extra.saturating_add(pb.saturating_mul(80));
            add_json_val(call, budget, &mut extra);
        }
    }

    if let Some(fc_val @ CompactVal::Object(fc)) = arena.obj_get(mobj, b"function_call") {
        extra = extra.saturating_add(256);
        let pb = arena
            .obj_get(&fc, b"arguments")
            .map_or(1, |av| count_val_param_bound(arena, body, av, budget));
        extra = extra.saturating_add(pb.saturating_mul(80));
        add_json_val(fc_val, budget, &mut extra);
    }

    if let Some(rc_val) = arena.obj_get(mobj, b"reasoning_content") {
        if !matches!(rc_val, CompactVal::Null | CompactVal::Str(_) | CompactVal::Folded(_)) {
            add_json_val(rc_val, budget, &mut extra);
        }
    }

    (extra, *budget == 0)
}

/// Parse `body` (single pass, folded) and normalize it. Syntax errors become a `RouteMeta` carrying
/// `parse_error` / `bad_request_code` exactly like `protocol.py`; arena/limit/cancel/deadline outcomes
/// are returned as `Err(FoldError)`.
pub fn parse_and_normalize(
    body: &ChunkedBody,
    endpoint: &str,
    header_session_key: Option<&str>,
    opts: &NormalizeOptions,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<RouteMeta, FoldError> {
    match parse_chunked_body(body, cancel, deadline) {
        Ok(doc) => normalize_request_meta_until(endpoint, &doc, body, header_session_key, opts, cancel, deadline),
        Err(FoldError::InvalidJson) => {
            let mut meta = RouteMeta::new(endpoint);
            meta.parse_error = Some("invalid JSON body".into());
            meta.bad_request_code = Some("invalid_json".into());
            Ok(meta)
        }
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------------------------
// ParseLimiter: bounded blocking-parse scheduler
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// Queue timeout or execution timeout -> `503 overloaded_error` + `Retry-After: 2`.
    Overloaded,
    /// Token / depth cap -> `422 invalid_request_error`.
    TooComplex,
    /// 16 MiB compact parser arena exhausted -> `422 invalid_request_error`.
    ArenaLimit,
    /// Host memory credit exhausted before allocating parser arena slabs -> `503 server_error`.
    HostCreditUnavailable,
    Cancelled,
    /// Panic in the blocking task or unexpected syntax error from a custom job.
    Internal,
}

/// Sets the shared cancel flag when the handler future is dropped (client disconnect) or finishes.
pub struct CancelOnDrop(pub Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// RAII `parse_tasks_inflight` counter.
pub struct ParseInflightGuard(Arc<AtomicUsize>);

impl ParseInflightGuard {
    pub fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for ParseInflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub struct ParseLimiter {
    sem: Arc<Semaphore>,
    large_sem: Option<Arc<Semaphore>>,
    acquire_timeout: Duration,
    exec_timeout: Duration,
    pub parse_tasks_inflight: Arc<AtomicUsize>,
}

impl ParseLimiter {
    pub fn new(slots: usize, acquire_timeout: Duration, exec_timeout: Duration) -> Self {
        let slots = slots.max(1);
        Self {
            sem: Arc::new(Semaphore::new(slots)),
            large_sem: (slots > 1).then(|| Arc::new(Semaphore::new(slots - 1))),
            acquire_timeout,
            exec_timeout,
            parse_tasks_inflight: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Defaults: 4 slots, 0.5 s queue wait, 60 s execution.
    pub fn with_defaults() -> Self {
        Self::new(4, Duration::from_millis(500), Duration::from_secs(60))
    }

    pub fn inflight(&self) -> usize {
        self.parse_tasks_inflight.load(Ordering::Acquire)
    }

    pub fn available_slots(&self) -> usize {
        self.sem.available_permits()
    }

    /// Run `job` on the blocking pool. The permit, `Arc<BodyLease>`, inflight guard, cancel flag and deadline
    /// are ALL moved into the closure: dropping the returned future (client cancel) only raises the cancel
    /// flag; no resource is released until the closure really exits.
    pub async fn run<T, F>(&self, lease: Arc<BodyLease>, job: F) -> Result<T, ParseError>
    where
        T: Send + 'static,
        F: FnOnce(&BodyLease, &AtomicBool, Instant) -> Result<T, FoldError> + Send + 'static,
    {
        self.run_until(lease, job, None).await
    }

    /// [`ParseLimiter::run`] additionally bounded by an absolute whole-request deadline: the queue wait and the
    /// execution timeout (and therefore the job's own cooperative deadline) never extend past it.
    pub async fn run_until<T, F>(&self, lease: Arc<BodyLease>, job: F, hard_deadline: Option<Instant>) -> Result<T, ParseError>
    where
        T: Send + 'static,
        F: FnOnce(&BodyLease, &AtomicBool, Instant) -> Result<T, FoldError> + Send + 'static,
    {
        let remaining = |d: Option<Instant>| d.map(|d| d.saturating_duration_since(Instant::now()));
        let (acquire_timeout, exec_timeout) = match remaining(hard_deadline) {
            Some(rem) if rem.is_zero() => return Err(ParseError::Overloaded),
            Some(rem) => (self.acquire_timeout.min(rem), self.exec_timeout.min(rem)),
            None => (self.acquire_timeout, self.exec_timeout),
        };
        // Reserve the final general slot for small jobs when there is more than one slot.
        let acquire = async {
            let large_permit = match &self.large_sem {
                Some(sem) if lease.body.len() > INLINE_PARSE_MAX_BYTES => Some(sem.clone().acquire_owned().await?),
                _ => None,
            };
            let general = self.sem.clone().acquire_owned().await?;
            Ok::<_, tokio::sync::AcquireError>((large_permit, general))
        };
        let permit = match tokio::time::timeout(acquire_timeout, acquire).await {
            Ok(Ok(p)) => p,
            _ => return Err(ParseError::Overloaded),
        };
        // the permit wait may have used part of the budget: re-clamp the execution budget
        let exec_timeout = match remaining(hard_deadline) {
            Some(rem) => exec_timeout.min(rem),
            None => exec_timeout,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_on_drop = CancelOnDrop(cancel.clone());
        let inflight = ParseInflightGuard::new(self.parse_tasks_inflight.clone());
        let deadline = Instant::now() + exec_timeout;
        let cancel_for_job = cancel.clone();
        let handle = tokio::task::spawn_blocking(move || {
            // Drop order (reverse of declaration): lease, permit, inflight.
            let _inflight = inflight;
            let _permit = permit;
            let lease = lease;
            job(&lease, &cancel_for_job, deadline)
        });
        match tokio::time::timeout(exec_timeout, handle).await {
            Err(_) => Err(ParseError::Overloaded),
            Ok(Err(_join)) => Err(ParseError::Internal),
            Ok(Ok(Ok(v))) => Ok(v),
            Ok(Ok(Err(FoldError::TooComplex))) => Err(ParseError::TooComplex),
            Ok(Ok(Err(FoldError::ArenaLimit))) => Err(ParseError::ArenaLimit),
            Ok(Ok(Err(FoldError::HostCreditUnavailable))) => Err(ParseError::HostCreditUnavailable),
            Ok(Ok(Err(FoldError::TimedOut))) => Err(ParseError::Overloaded),
            Ok(Ok(Err(FoldError::Cancelled))) => Err(ParseError::Cancelled),
            Ok(Ok(Err(FoldError::InvalidJson))) => Err(ParseError::Internal),
        }
    }

    /// Parse + normalize one request body on the blocking pool.
    pub async fn parse_route(
        &self,
        lease: Arc<BodyLease>,
        endpoint: String,
        header_session_key: Option<String>,
        opts: NormalizeOptions,
    ) -> Result<RouteMeta, ParseError> {
        self.parse_route_until(lease, endpoint, header_session_key, opts, None).await
    }

    /// [`ParseLimiter::parse_route`] bounded by the whole-request hard deadline.
    pub async fn parse_route_until(
        &self,
        lease: Arc<BodyLease>,
        endpoint: String,
        header_session_key: Option<String>,
        opts: NormalizeOptions,
        hard_deadline: impl Into<Option<Instant>>,
    ) -> Result<RouteMeta, ParseError> {
        self.run_until(
            lease,
            move |lease, cancel, deadline| {
                parse_and_normalize(&lease.body, &endpoint, header_session_key.as_deref(), &opts, cancel, deadline)
            },
            hard_deadline.into(),
        )
        .await
    }
}

pub fn anchors_hex(anchors: &[([u8; 16], usize)]) -> Vec<(String, usize)> {
    anchors.iter().map(|(h, n)| (hex_encode(h), *n)).collect()
}

// ---------------------------------------------------------------------------------------------
// `/health/vision` protocol (Item 4 Slim · Surface B)
// ---------------------------------------------------------------------------------------------

/// Hard cap on rendered prompt text bytes enforced by `dsfront` (`frontend/src/server.rs:MAX_PROMPT_TEXT_BYTES`).
pub const FRONTEND_MAX_PROMPT_TEXT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionPolicy {
    pub max_body_bytes: usize,
    pub max_inflight_body_bytes: usize,
    pub max_context: u64,
    pub tokenize_threads: usize,
    pub max_tok_cache_bytes: usize,
    pub encoding: String,
    pub max_images: usize,
    pub pin_head: usize,
    pub batch: usize,
    pub put_batch: usize,
    pub encoder_max_images: Option<usize>,
    pub encoder_max_bytes: Option<usize>,
    pub permits_total: usize,
    pub permits_available: usize,
    pub permits_rows_only: bool,
    pub release_at_end: bool,
    pub release_delay_ms: u64,
    pub queue_timeout_ms: u64,
    pub effective_tool_choice_mode: String,
    pub effective_response_format_mode: String,
    pub default_thinking: bool,
    pub anthropic_enabled: bool,
    pub anthropic_map_claude: bool,
    pub anthropic_keep_attribution: bool,
    pub model_set_hash: u64,
}

impl VisionPolicy {
    /// Validate admission-policy invariants required before enabling vision queue diversion
    /// (`DESIGN.md §2.2 (C) #4.5`).
    pub fn is_valid(&self) -> bool {
        matches!(self.encoding.as_str(), "v41_1017" | "v41")
            && matches!(
                self.effective_tool_choice_mode.as_str(),
                "refuse" | "ignore" | "enforce"
            )
            && matches!(
                self.effective_response_format_mode.as_str(),
                "refuse" | "ignore" | "enforce"
            )
            && self.max_images > 0
            && self.put_batch > 0
            && self.batch > 0
            && matches!(self.encoder_max_images, Some(m) if m >= self.put_batch)
            && matches!(self.encoder_max_bytes, Some(b) if b > 0)
    }

    /// Compare all 23 static admission-signature fields (excluding live permit counters
    /// `permits_total` and `permits_available`; `DESIGN.md §2.2 (C) #4.6`).
    pub fn same_admission_signature(&self, other: &Self) -> bool {
        self.max_body_bytes == other.max_body_bytes
            && self.max_inflight_body_bytes == other.max_inflight_body_bytes
            && self.max_context == other.max_context
            && self.tokenize_threads == other.tokenize_threads
            && self.max_tok_cache_bytes == other.max_tok_cache_bytes
            && self.encoding == other.encoding
            && self.max_images == other.max_images
            && self.pin_head == other.pin_head
            && self.batch == other.batch
            && self.put_batch == other.put_batch
            && self.encoder_max_images == other.encoder_max_images
            && self.encoder_max_bytes == other.encoder_max_bytes
            && self.permits_rows_only == other.permits_rows_only
            && self.release_at_end == other.release_at_end
            && self.release_delay_ms == other.release_delay_ms
            && self.queue_timeout_ms == other.queue_timeout_ms
            && self.effective_tool_choice_mode == other.effective_tool_choice_mode
            && self.effective_response_format_mode == other.effective_response_format_mode
            && self.default_thinking == other.default_thinking
            && self.anthropic_enabled == other.anthropic_enabled
            && self.anthropic_map_claude == other.anthropic_map_claude
            && self.anthropic_keep_attribution == other.anthropic_keep_attribution
            && self.model_set_hash == other.model_set_hash
    }

    /// Zero-budget-safe permit requirement (`DESIGN.md §2.2 (C) #5`): returns `0` when
    /// `permits_total == 0` or `imgs == 0` so `clamp(1, 0)` can never panic.
    pub fn need_permits(&self, imgs: usize) -> usize {
        if self.permits_total == 0 || imgs == 0 {
            return 0;
        }
        if self.permits_rows_only {
            imgs.min(self.put_batch).min(self.permits_total)
        } else {
            imgs.clamp(1, self.permits_total)
        }
    }

    /// Closed-form provable upper bound on `dsfront` mandatory `BodyBudget` peak
    /// (`DESIGN.md §2.2 (C) #5` + `Review Router Pre-Freeze M1`).
    ///
    /// Covers concurrent `Prepared` live lease (`images`/`stops`/`ignored <= 2*B` plus
    /// `prompt`/`chat_prompt` capacities `<= 4 * prompt_upper`) AND `tok_workspace_bytes`
    /// (`frontend/src/server.rs:672-728`):
    /// - `table_peak + box_bytes <= max_tok_cache_bytes`
    /// - `sum_top_k * 72 <= 72 * prompt_upper` (disjoint pretokenizer slices of `prompt`)
    /// - `out_bytes <= prompt_upper * (12 if tokenize_threads > 1 && prompt_upper >= 131_072 else 8)`
    /// - `extra_image_rows * 8 = req_vision_imgs * 8800`
    /// where `prompt_upper = (8 * B + 4096).min(FRONTEND_MAX_PROMPT_TEXT_BYTES)` bounds
    /// template expansion up to `dsfront`'s 4 MiB rendered-prompt hard cap.
    pub fn body_est(&self, body_bytes: usize, req_vision_imgs: usize) -> u64 {
        let prompt_upper = (body_bytes as u64)
            .saturating_mul(8)
            .saturating_add(4096)
            .min(FRONTEND_MAX_PROMPT_TEXT_BYTES);
        let tok_out_mult = if self.tokenize_threads > 1 && prompt_upper >= 131_072 {
            12u64
        } else {
            8u64
        };
        let prompt_linear_mult = 4u64 + 72u64 + tok_out_mult;
        (body_bytes as u64)
            .saturating_mul(2)
            .saturating_add(self.max_tok_cache_bytes as u64)
            .saturating_add(prompt_upper.saturating_mul(prompt_linear_mult))
            .saturating_add((req_vision_imgs as u64).saturating_mul(8800))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionHealthPayload {
    pub vision_cost_v1: bool,
    pub frontend_instance_id: u64,
    pub chunked_vision: bool,
    pub vision_active_imgs: u32,
    pub vision_queued_imgs: u32,
    pub vision_pre_permit_imgs: u32,
    pub http_body_prep_reqs: u32,
    pub vision_all_idle: bool,
    pub body_mandatory_inflight_bytes: u64,
    pub ewma_vision_encode_us_per_img: Option<u64>,
    pub encoder_timeout_degraded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "encoder_identity")]
    pub encoder_id: Option<String>,
    pub vision_policy: VisionPolicy,
}

/// Parse a bounded `GET /health/vision` response body (`<= VISION_PROBE_MAX_BYTES`).
pub fn parse_vision_health_payload(body: &[u8]) -> Option<VisionHealthPayload> {
    if body.len() > VISION_PROBE_MAX_BYTES {
        return None;
    }
    serde_json::from_slice(body).ok()
}

/// Readiness-only `GET /health/vision` schema emitted by `ds41-serve` (`front/src/xs_contract.rs`
/// and `front/src/external_vision.rs`) when full `vision_cost_v1` queue telemetry is absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionReadinessPayload {
    pub status: String,
    pub ready: bool,
    pub vision_enabled: bool,
    #[serde(default)]
    pub external_vision: bool,
    pub mode: String,
    #[serde(default)]
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl VisionReadinessPayload {
    /// True iff the frontend reports vision enabled, ready, and not in an error state.
    pub fn is_available(&self) -> bool {
        self.ready && self.vision_enabled && self.status != "error"
    }
}

/// Versioned `GET /health/vision` probe response supporting both full `vision_cost_v1`
/// queue-aware telemetry and `ds41-serve`'s readiness-only schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionHealthResponse {
    Detailed(VisionHealthPayload),
    ReadinessOnly(VisionReadinessPayload),
}

/// Parse a bounded `GET /health/vision` response body (`<= VISION_PROBE_MAX_BYTES`) into either
/// [`VisionHealthResponse::Detailed`] (full `vision_cost_v1` telemetry) or
/// [`VisionHealthResponse::ReadinessOnly`] (`ds41-serve` native / external / off / degraded schema).
pub fn parse_vision_health_response(body: &[u8]) -> Option<VisionHealthResponse> {
    if body.len() > VISION_PROBE_MAX_BYTES {
        return None;
    }
    if let Ok(detailed) = serde_json::from_slice::<VisionHealthPayload>(body) {
        return Some(VisionHealthResponse::Detailed(detailed));
    }
    let readiness: VisionReadinessPayload = serde_json::from_slice(body).ok()?;
    if readiness.status.is_empty() || readiness.mode.is_empty() {
        return None;
    }
    Some(VisionHealthResponse::ReadinessOnly(readiness))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::ByteBudget;
    use crate::stream_fold::{parse_chunked_body_opts, MAX_COMPACT_BYTES};
    use bytes::Bytes;
    use serde_json::Value;

    const GOLDEN: &str = include_str!("../testdata/protocol_golden.json");

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(120)
    }

    fn expand(v: &Value) -> Value {
        match v {
            Value::Object(m) => {
                if m.len() == 1 {
                    if let Some(Value::Array(a)) = m.get("$rep") {
                        let unit = a[0].as_str().unwrap();
                        let n = a[1].as_u64().unwrap() as usize;
                        return Value::String(unit.repeat(n));
                    }
                }
                let mut out = serde_json::Map::new();
                for (k, x) in m {
                    out.insert(k.clone(), expand(x));
                }
                Value::Object(out)
            }
            Value::Array(a) => Value::Array(a.iter().map(expand).collect()),
            other => other.clone(),
        }
    }

    fn body_of(case: &Value) -> Vec<u8> {
        if let Some(raw) = case["raw"].as_str() {
            raw.as_bytes().to_vec()
        } else {
            serde_json::to_vec(&expand(&case["body"])).unwrap()
        }
    }

    fn chunked(bytes: &[u8], mode: usize) -> ChunkedBody {
        match mode {
            0 => ChunkedBody::from_bytes(Bytes::copy_from_slice(bytes)),
            1 => ChunkedBody::from_chunks(bytes.chunks(64 * 1024).map(Bytes::copy_from_slice).collect()),
            _ => ChunkedBody::from_chunks(bytes.chunks(997).map(Bytes::copy_from_slice).collect()),
        }
    }

    fn opts_of(case: &Value) -> NormalizeOptions {
        let mut o = NormalizeOptions::default();
        o.default_thinking = case["default_thinking"].as_bool().unwrap();
        o.auth_only = case["auth_only"].as_bool().unwrap();
        o.force_large_budget = case["force_large"].as_bool().unwrap();
        if let Some(t) = case["tiers"].as_array() {
            o.allowed_rdp_tiers = t.iter().map(|x| x.as_f64().unwrap()).collect();
        }
        o
    }

    fn turn_messages(count: usize) -> Vec<Value> {
        (0..count).map(|i| serde_json::json!({
            "role": if i % 2 == 0 {"user"} else {"assistant"},
            "content": format!("turn {i}"),
        })).collect()
    }

    fn parse_turns(messages: &[Value], mode: usize) -> RouteMeta {
        let bytes = serde_json::to_vec(&serde_json::json!({"messages": messages})).unwrap();
        parse_and_normalize(
            &chunked(&bytes, mode), OPENAI_CHAT_PATHS[0], None, &NormalizeOptions::default(),
            &AtomicBool::new(false), far(),
        ).unwrap()
    }

    #[test]
    fn anthropic_ignored_metadata_and_server_blocks_preserve_anchors() {
        use serde_json::json;
        let mut request = json!({
            "tools":[{"name":"clock","input_schema":{"type":"object"}}],
            "thinking":{"type":"enabled"},
            "messages":[{"role":"user","content":"x".repeat(8192)},
                        {"role":"assistant","content":[{"type":"text","text":"result"}]}]
        });
        let parse = |req: &Value| parse_and_normalize(
            &chunked(&serde_json::to_vec(req).unwrap(), 2), "/v1/messages", None,
            &NormalizeOptions::default(), &AtomicBool::new(false), far(),
        ).unwrap();
        let expected = parse(&request);
        assert!(!expected.anchors.is_empty());
        for (key, value) in [
            ("type", Value::Null), ("eager_input_streaming", json!(true)),
            ("defer_loading", json!(false)), ("input_examples", json!([{}])),
            ("allowed_callers", json!(["direct"])), ("cache_control", json!({"type":"ephemeral"})),
        ] {
            request["tools"][0][key] = value;
        }
        for ty in KNOWN_DROPPED_TOOL_TYPES {
            request["tools"].as_array_mut().unwrap().push(json!({"type":ty}));
        }
        for ty in KNOWN_DROPPED_ASST_BLOCKS {
            request["messages"][1]["content"].as_array_mut().unwrap().insert(0, json!({"type":ty}));
        }
        let actual = parse(&request);
        assert_eq!(actual.anchors, expected.anchors);
        request["tools"].as_array_mut().unwrap().remove(0);
        let only_dropped = parse(&request);
        request["tools"] = json!([]);
        assert_eq!(only_dropped.anchors, parse(&request).anchors);
        assert!(!only_dropped.has_enabled_tools);

        for blocks in [
            json!([{"type":"text","text":"first"},{"type":"thinking","thinking":"second"}]),
            json!([{"type":"tool_use","id":"i","name":"clock","input":{}},{"type":"text","text":"after"}]),
            json!([{"type":"redacted_thinking","data":"omitted"}]),
        ] {
            request["messages"][1]["content"] = blocks;
            let mut meta = parse(&request);
            assert_eq!(meta.total_rendered_tokens_upper, Some(u64::MAX));
            assert!(meta.take_routing_anchors().strict_proofs.iter().all(Option::is_none));
        }
    }

    #[tokio::test]
    async fn native_tool_roundtrips_preserve_wire_bytes_at_worker_on_replay() {
        use tokio::io::AsyncReadExt;
        // Exercise the same immutable BodyLease through normalization and the real upload writer
        // twice. Short reads in the fake worker cover fragmented request and replay writes.
        for (path, wire) in [
            ("/v1/messages", r#"{ "tools":[{"type":null,"defer_loading":true,"name":"clock","input_schema":{}}],"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"tool_use","id":"a","name":"clock","input":{"k":1}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"v"}]}] }"#),
            ("/v1/chat/completions", r#"{ "messages":[{"role":"assistant","content":null,"reasoning_content":"t","tool_calls":[{"id":"a","type":"function","function":{"name":"clock","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"v"}] }"#),
        ] {
            let bytes = wire.as_bytes();
            let body = ChunkedBody::from_chunks(bytes.chunks(13).map(Bytes::copy_from_slice).collect());
            let budget = ByteBudget::new(bytes.len(), bytes.len());
            let guard = budget.try_acquire(bytes.len(), "test").unwrap();
            let lease = Arc::new(BodyLease::new(body, guard));
            let meta = parse_and_normalize(
                &lease.body, path, None, &NormalizeOptions::default(), &AtomicBool::new(false), far(),
            ).unwrap();
            assert!(meta.parse_error.is_none());
            for _ in 0..2 {
                let (mut writer, mut worker) = tokio::io::duplex(17);
                let upload = crate::pool::upload_rest(&mut writer, b"", lease.clone(), Duration::from_secs(2), far(), far(), None);
                let mut captured = vec![0u8; bytes.len()];
                tokio::time::timeout(Duration::from_secs(3), async {
                    let (sent, read) = tokio::join!(upload, worker.read_exact(&mut captured));
                    sent.unwrap();
                    read.unwrap();
                }).await.unwrap();
                assert_eq!(captured, bytes);
            }
        }
    }

    fn matched_prefix_bytes(first: &RouteMeta, second: &RouteMeta) -> usize {
        let mut index = crate::engine::MultiWorkerPrefixIndex::new(1024, 600.0);
        index.record(&first.anchors, "w1", Some(10.0));
        let candidates = std::collections::HashSet::from(["w1".to_string()]);
        let query = second.clone().take_routing_anchors();
        let (workers, matched_bytes) = index.lookup_longest(query.lookup(), &candidates, Some(11.0));
        assert_eq!(workers, candidates);
        matched_bytes
    }

    #[test]
    fn samples_head_middle_and_tail_and_finds_long_conversation_fork() {
        let messages = turn_messages(120);
        // An isolated prefix always keeps its last boundary, yielding every unsampled boundary.
        let all: Vec<_> = (1..=messages.len()).map(|end| *parse_turns(&messages[..end], 0).anchors.last().unwrap()).collect();
        assert_eq!(parse_turns(&messages[..64], 0).anchors.as_slice(), &all[..64]);
        let mid_indices = [16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        let wanted: Vec<_> = (0..16).chain(mid_indices).chain(88..120).map(|i| all[i]).collect();
        let original = parse_turns(&messages, 0);
        assert_eq!(original.anchors.len(), MAX_ANCHORS_PER_REQ);
        assert_eq!(original.anchors, wanted);
        assert_eq!(original.anchors, parse_turns(&messages, 2).anchors);
        assert_eq!(original.canonical_prompt_bytes, all[119].1);

        let mut fork = messages;
        fork[57]["content"] = serde_json::json!("different assistant response");
        assert_eq!(matched_prefix_bytes(&original, &parse_turns(&fork, 2)), all[56].1);
    }

    #[test]
    fn redteam_anchor_pure_append_1000_to_1033_preserves_near_tail_hit() {
        let turns = turn_messages(1033);
        let first = parse_turns(&turns[..1000], 0);
        let extended = parse_turns(&turns, 2);
        let minimum = parse_turns(&turns[..897], 0).anchors.last().unwrap().1;
        assert!(matched_prefix_bytes(&first, &extended) >= minimum);
    }

    #[test]
    fn redteam_anchor_1000_to_1056_and_1057_retains_half_stride_checkpoint() {
        let mut turns = turn_messages(1057);
        let original = parse_turns(&turns[..1000], 0);
        let checkpoint = *parse_turns(&turns[..993], 0).anchors.last().unwrap(); // index 992
        assert!(original.anchors.contains(&checkpoint));
        for fork in [false, true] {
            if fork {
                turns[995]["content"] = serde_json::json!("alternate response");
            }
            for len in [1056, 1057] {
                let extended = parse_turns(&turns[..len], 2);
                assert_eq!(extended.anchors.len(), MAX_ANCHORS_PER_REQ);
                assert_eq!(matched_prefix_bytes(&original, &extended), checkpoint.1, "len={len}, fork={fork}");
                if len == 1057 {
                    assert!(!extended.anchors.contains(&checkpoint));
                }
            }
        }
    }

    #[test]
    fn redteam_anchor_unequal_length_fork_150_vs_154_hits_mid_conversation() {
        let mut turns = turn_messages(154);
        let original = parse_turns(&turns[..150], 0);
        let lower = parse_turns(&turns[..97], 0).anchors.last().unwrap().1;
        let upper = parse_turns(&turns[..111], 0).anchors.last().unwrap().1;
        turns[111]["content"] = serde_json::json!("alternate turn");
        let matched = matched_prefix_bytes(&original, &parse_turns(&turns, 2));
        assert!((lower..=upper).contains(&matched));
    }

    #[test]
    fn anthropic_image_placeholder_starts_a_user_turn() {
        let parse = |kind: &str, reasoning: &str| {
            let bytes = serde_json::to_vec(&serde_json::json!({"messages":[
                {"role":"user","content":"question"},
                {"role":"assistant","content":"response","reasoning_content":reasoning},
                {"role":"user","content":[{"type":kind,"image_key":"cached-image"}]},
            ]})).unwrap();
            parse_and_normalize(&chunked(&bytes, 0), ANTHROPIC_MSG_PATHS[0], None,
                &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap()
        };
        let expected = parse("image", "first reasoning");
        for kind in ["image_omitted", "image_placeholder"] {
            let actual = parse(kind, "changed reasoning");
            assert_eq!(actual.anchors, expected.anchors);
            assert_eq!(actual.anchor_images, expected.anchor_images);
            assert_eq!(actual.anchor_images.iter().map(|image| image.rows).collect::<Vec<_>>(), [0, 0, EST_ROWS_PER_IMAGE]);
        }
    }

    #[test]
    fn canonical_image_references_match_across_protocols_and_chunkings() {
        use serde_json::json;

        let parse = |endpoint, block: Value, mode, nested| {
            let content = if nested {
                json!([{"type":"tool_result", "tool_use_id":"call", "content":[block]}])
            } else {
                json!([block])
            };
            let bytes = serde_json::to_vec(&json!({"messages":[{"role":"user", "content":content}]})).unwrap();
            parse_and_normalize(
                &chunked(&bytes, mode), endpoint, None, &NormalizeOptions::default(), &AtomicBool::new(false), far(),
            ).unwrap()
        };
        for (data, folds) in [("QUJD".to_owned(), 0), ("Q0FCREVG".repeat(11_000), 1)] {
            for nested in [false, true] {
                for mode in [0, 2] {
                    let openai = parse(OPENAI_CHAT_PATHS[0], json!({"type":"image_url", "image_url":{
                        "url": format!("data:image/png;base64,{data}"), "detail":"high",
                    }}), mode, nested);
                    let anthropic = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "source":{
                        "type":"base64", "media_type":"image/png", "data":data,
                    }}), mode, nested);
                    assert_eq!(openai.folded_strings, folds);
                    assert_eq!(anthropic.folded_strings, folds);
                    assert!(!openai.anchors.is_empty());
                    assert_eq!(openai.anchors, anthropic.anchors);
                    assert_eq!(openai.anchor_images, [AnchorImageCoverage { rows: EST_ROWS_PER_IMAGE, bytes: openai.canonical_image_bytes }]);
                    assert_eq!(anthropic.anchor_images, openai.anchor_images);
                    assert_eq!(openai.canonical_prompt_bytes, anthropic.canonical_prompt_bytes);
                }
            }
        }
        let url = "https://example.com/img.png";
        let openai = parse(OPENAI_CHAT_PATHS[0], json!({"type":"image_url", "image_url":url}), 0, false);
        let anthropic = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "source":{"type":"url", "url":url}}), 0, false);
        assert_eq!(openai.anchors, anthropic.anchors);
        assert!(openai.has_mutable_image_url && anthropic.has_mutable_image_url);
        // Remote URLs ALWAYS truncate exact anchors even when the caller supplies image_key/fingerprint/key (Review Code R1 M5).
        let fingerprinted = parse(OPENAI_CHAT_PATHS[0], json!({"type":"image_url", "image_url":url, "fingerprint":"v1"}), 0, false);
        let equivalent = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "source":{"type":"url", "url":url}, "image_key":"v1"}), 0, false);
        let updated = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "source":{"type":"url", "url":url}, "key":"v2"}), 0, false);
        assert!(fingerprinted.has_mutable_image_url && equivalent.has_mutable_image_url && updated.has_mutable_image_url);
        assert!(fingerprinted.anchors.is_empty() && equivalent.anchors.is_empty() && updated.anchors.is_empty());

        let parse_block = |block: &str, protocol| {
            let body = chunked(block.as_bytes(), 0);
            let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
            let CompactVal::Object(root) = doc.root else { panic!() };
            let ctx = Ctx { arena: &doc.arena, body: &body };
            hash_image_block_until(&ctx, &root, protocol, &AtomicBool::new(false), far()).unwrap().0.to_json()
        };
        assert_eq!(
            parse_block(r#"{"type":"image_url","image_url":"data:image/png;base64,QUJD"}"#, WireProtocol::OpenAi).as_slice(),
            br#"{"e":"a","h":"7589495e8295086eae1b258317e05158","k":"i_b64","n":4}"#,
        );
        assert_eq!(parse_block(r#"{"type":"image_placeholder"}"#, WireProtocol::Anthropic).as_slice(), br#"{"k":"i_omitted"}"#);
        assert_eq!(parse_block(r#"{"type":"image"}"#, WireProtocol::Anthropic).as_slice(), br#"{"k":"i_img","t":"bad"}"#);
        let placeholder = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image_placeholder"}), 0, false);
        assert_eq!(placeholder.canonical_image_bytes, br#"{"k":"i_omitted"}"#.len());
        assert_eq!(placeholder.anchor_images[0].bytes, placeholder.canonical_image_bytes);
        // Place the fixed-size block boundary five bytes into the final image summary.
        let with_text = |length| parse_turns(&[json!({"role":"user", "content":[
            {"type":"text", "text":"x".repeat(length)}, {"type":"image_placeholder"}
        ]})], 0);
        let empty_text = with_text(0);
        let framing = empty_text.canonical_prompt_bytes - empty_text.canonical_image_bytes;
        let crossing = with_text(ANCHOR_BLOCK_BYTES - framing - 5);
        assert_eq!(crossing.anchor_images, [
            AnchorImageCoverage { rows: 0, bytes: 5 },
            AnchorImageCoverage { rows: EST_ROWS_PER_IMAGE, bytes: placeholder.canonical_image_bytes },
        ]);
        let omitted = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "image_key":"old-image"}), 0, false);
        let explicit = parse(OPENAI_CHAT_PATHS[0], json!({"type":"image_omitted", "image_key":"old-image"}), 0, false);
        assert_eq!(omitted.anchors, explicit.anchors);
        let omitted_source = parse(ANTHROPIC_MSG_PATHS[0], json!({"type":"image", "source":{"type":"omitted"}, "image_key":"old-image"}), 0, false);
        assert_eq!(omitted_source.anchors, explicit.anchors);
        for block in [json!({"type":"image"}), json!({"type":"image", "image_key":"other-image"})] {
            assert_ne!(omitted.anchors, parse(ANTHROPIC_MSG_PATHS[0], block, 0, false).anchors);
        }
    }

    #[test]
    fn session_header_cache_key_and_protocol_user_hint_precedence() {
        let session = |endpoint, fields, header| {
            let raw = format!(r#"{{"messages":[{{"role":"user","content":"hello"}}],{fields}}}"#);
            parse_and_normalize(
                &chunked(raw.as_bytes(), 0), endpoint, header, &NormalizeOptions::default(), &AtomicBool::new(false), far(),
            ).unwrap().session_hash.map(|hash| hex_encode(&hash))
        };
        let user = r#""metadata":{"user_id":"anon-user"}"#;
        let openai = OPENAI_CHAT_PATHS[0];
        let anthropic = ANTHROPIC_MSG_PATHS[0];
        assert_eq!(session(anthropic, user, None).as_deref(), Some("295403b5775d5375d1396218a3043d9e"));
        assert_eq!(session(anthropic, user, Some("")), session(openai, r#""user":"anon-user""#, None));
        let cached = r#""metadata":{"user_id":"anon-user"},"prompt_cache_key":"cache-key""#;
        assert_eq!(session(anthropic, cached, None).as_deref(), Some("92b80078bf5bc8b45d8d348cc9d71d0f"));
        assert_eq!(session(anthropic, cached, Some("explicit-session")).as_deref(), Some("1b1f9a1b22bd4a9f4dbde02be62f8b3a"));
        for invalid in [r#""metadata":{"user_id":42}"#, r#""metadata":{"user_id":""}"#, r#""metadata":"anon-user""#] {
            assert_eq!(session(anthropic, invalid, None), None);
        }
        let overlong = format!(r#""metadata":{{"user_id":"{}"}}"#, "é".repeat(129));
        assert_eq!(session(anthropic, &overlong, None), None);
    }

    fn assert_meta_eq(name: &str, tag: &str, meta: &RouteMeta, e: &Value) {
        if name == "oai_long_model" {
            assert_eq!(meta.model.len(), MAX_MODEL_WIRE_BYTES, "{name}/{tag} model");
        } else {
            assert_eq!(meta.model, e["model"].as_str().unwrap(), "{name}/{tag} model");
        }
        // Rev 66 §1.2 canonical RDP contract upgrades:
        // - `custom_params.rdp_lambda: null` means absent (no override -> preserves `:nsfw` tier 1.0).
        // - `:nsfw` + `rdp_lambda == 0.0` is an explicit HTTP 400 conflict.
        // - Non-object `custom_params` is an explicit HTTP 400 error.
        // - Empty/missing `model` or `base_model.len() > 256` UTF-8 bytes is an explicit HTTP 400 error.
        if name == "oai_rdp_null" {
            assert_eq!(meta.effective_lambda, 1.0, "{name}/{tag} lambda");
            assert!(!meta.rdp_invalid, "{name}/{tag} rdp_invalid");
            assert_eq!(meta.model_family, "rdp:1", "{name}/{tag} family");
        } else if matches!(name, "oai_rdp_int0" | "oai_rdp_float0" | "oai_rdp_neg0") {
            assert_eq!(meta.effective_lambda, 0.0, "{name}/{tag} lambda");
            assert!(meta.rdp_invalid, "{name}/{tag} rdp_invalid conflict");
            assert_eq!(meta.model_family, "rdp:0", "{name}/{tag} family");
        } else if matches!(name, "oai_custom_params_not_dict" | "oai_long_model") {
            assert!(meta.rdp_invalid, "{name}/{tag} rdp_invalid");
        } else {
            assert_eq!(meta.effective_lambda, e["effective_lambda"].as_f64().unwrap(), "{name}/{tag} lambda");
            assert_eq!(meta.model_family, e["model_family"].as_str().unwrap(), "{name}/{tag} family");
            let base_m = meta.model.strip_suffix(":nsfw").unwrap_or(&meta.model);
            if e["parse_error"].is_null() && !e["rdp_invalid"].as_bool().unwrap() && (base_m.is_empty() || base_m.len() > 256) {
                assert!(meta.rdp_invalid, "{name}/{tag} empty/long base model must set rdp_invalid");
            } else {
                assert_eq!(meta.rdp_invalid, e["rdp_invalid"].as_bool().unwrap(), "{name}/{tag} rdp_invalid");
                assert_eq!(meta.rdp_error_msg, e["rdp_error_msg"].as_str().unwrap(), "{name}/{tag} rdp msg");
            }
        }
        assert_eq!(meta.thinking_mode, e["thinking_mode"].as_bool().unwrap(), "{name}/{tag} thinking");
        assert_eq!(meta.effort_budget, e["effort_budget"].as_str().unwrap(), "{name}/{tag} effort");
        assert_eq!(meta.is_stream, e["is_stream"].as_bool().unwrap(), "{name}/{tag} stream");
        assert_eq!(meta.session_hash.map(|h| hex_encode(&h)), e["session_hash"].as_str().map(|s| s.to_string()), "{name}/{tag} session");
        assert_eq!(meta.parse_error.as_deref(), e["parse_error"].as_str(), "{name}/{tag} parse_error");
        assert_eq!(meta.bad_request_code.as_deref(), e["bad_request_code"].as_str(), "{name}/{tag} code");
        let want: Vec<(String, usize)> = if name == "oai_rdp_null" {
            // Rev 66 §1.2: null rdp_lambda preserves `:nsfw` tier 1.0 (`rdp:1`), matching `oai_rdp_int1`.
            vec![("9b665c671b008e7fbc4f2746c3ac8ac5".to_string(), 34)]
        } else {
            e["anchors"].as_array().unwrap().iter().map(|a| (a[0].as_str().unwrap().to_string(), a[1].as_u64().unwrap() as usize)).collect()
        };
        let got = anchors_hex(&meta.anchors);
        assert_eq!(got.len(), want.len(), "{name}/{tag} anchor count");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g, w, "{name}/{tag} anchor #{i}");
        }
    }

    /// Compare the Python-derived vectors in `protocol_golden.json`, with Rust canonicalization, budget,
    /// and Stage 5 anchor changes applied. Check three chunkings with folding enabled and a direct
    /// parse with folding disabled.
    #[test]
    fn golden_protocol_parity_folded_and_unfolded() {
        let g: Value = serde_json::from_str(GOLDEN).unwrap();
        let cases = g["cases"].as_array().unwrap();
        assert!(cases.len() >= 140, "golden coverage shrank: {}", cases.len());
        let mut folded_cases = 0;
        let mut total_folded = 0u64;
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let bytes = body_of(case);
            assert_eq!(bytes.len() as u64, case["body_len"].as_u64().unwrap(), "{name}: body len drift");
            assert_eq!(hex_encode(&blake2b_16(&bytes)), case["body_sha16"].as_str().unwrap(), "{name}: body bytes drift");
            let opts = opts_of(case);
            let sk = case["sk"].as_str();
            let endpoint = case["endpoint"].as_str().unwrap();
            for mode in 0..3 {
                // skip the slow 997-byte chunking for multi-MB bodies
                if mode == 2 && bytes.len() > 1_000_000 {
                    continue;
                }
                let body = chunked(&bytes, mode);
                let meta = parse_and_normalize(&body, endpoint, sk, &opts, &AtomicBool::new(false), far()).unwrap();
                assert_meta_eq(name, &format!("fold/m{mode}"), &meta, &case["expect"]);
                if mode == 0 {
                    if meta.folded_strings > 0 {
                        folded_cases += 1;
                        total_folded += meta.folded_strings;
                    }
                    // unfolded direct parse (same bytes) must give the identical RouteMeta (anchors / truncation)
                    if let Ok(doc) = parse_chunked_body_opts(&body, &AtomicBool::new(false), far(), false) {
                        assert_eq!(doc.folded_strings, 0);
                        let m2 = normalize_request_meta(endpoint, &doc, &body, sk, &opts);
                        assert_meta_eq(name, "unfolded", &m2, &case["expect"]);
                        let mut a = meta.clone();
                        a.folded_strings = 0;
                        a.folded_bytes = 0;
                        assert_eq!(a, m2, "{name}: folded vs unfolded RouteMeta differ");
                    }
                }
            }
        }
        assert!(folded_cases >= 20, "too few folded cases exercised: {folded_cases}");
        assert!(total_folded >= 40, "{total_folded}");
    }

    /// M1: a dense <= 64 KiB request that exhausts the 4096-node INLINE budget (preamble OR message partition)
    /// must be recomputed with the large budgets on the same parsed AST, exactly like Python `parse_pool.parse`
    /// (inline walk -> `inline_budget_exceeded` -> worker with `force_large_budget=True`).
    #[test]
    fn dense_small_body_recomputes_anchors_with_large_budget_like_python_production() {
        let g: Value = serde_json::from_str(GOLDEN).unwrap();
        let cases = g["cases"].as_array().unwrap();
        for (name, want_len, want_anchors) in [
            ("dense_small_tools_enum_inline_exhausted_recompute", 31_903usize, 18usize),
            ("dense_small_messages_nodes_inline_exhausted_recompute", 31_838, 19),
            ("inline_budget_trunc_nodes", 0, 9),
        ] {
            let case = cases.iter().find(|c| c["name"] == name).unwrap_or_else(|| panic!("golden case {name} missing"));
            let bytes = body_of(case);
            assert!(bytes.len() <= INLINE_PARSE_MAX_BYTES, "{name} must stay on the inline (<= 64 KiB) path");
            if want_len != 0 {
                assert_eq!(bytes.len(), want_len, "{name}: body size drifted");
            }
            let body = ChunkedBody::from_bytes(Bytes::copy_from_slice(&bytes));
            let endpoint = case["endpoint"].as_str().unwrap();
            let opts = opts_of(case);
            assert!(!opts.force_large_budget, "{name}: this test is about the AUTOMATIC recompute");
            // sanity: the plain inline walk really is exhausted (otherwise this test would prove nothing)
            let doc = parse_chunked_body_opts(&body, &AtomicBool::new(false), far(), true).unwrap();
            let ctx = Ctx { arena: &doc.arena, body: &body };
            let CompactVal::Object(req) = doc.root else { panic!() };
            let probe = RouteMeta::new(endpoint);
            let inline = build_request_anchors(ctx, &req, &probe, 0, true, None, bytes.len(), false, None, &AtomicBool::new(false), far()).unwrap();
            assert!(inline.pre_truncated || inline.body_truncated, "{name}: inline budget must be exhausted");
            // production result: same AST, large-budget recompute => the Python anchors, byte for byte
            let meta = normalize_request_meta(endpoint, &doc, &body, None, &opts);
            assert_eq!(meta.anchors.len(), want_anchors, "{name}");
            assert_meta_eq(name, "recompute", &meta, &case["expect"]);
            // identical to an explicit force_large run
            let mut forced = opts_of(case);
            forced.force_large_budget = true;
            let m_forced = normalize_request_meta(endpoint, &doc, &body, None, &forced);
            assert_eq!(meta.anchors, m_forced.anchors, "{name}: recompute != force_large");
        }
    }

    /// M2: the parse stage never outlives the whole-request deadline (queue wait + execution are clamped to it).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parse_limiter_is_bounded_by_the_whole_request_deadline() {
        let lim = ParseLimiter::new(1, Duration::from_secs(5), Duration::from_secs(60));
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let mk = || {
            let body = ChunkedBody::from_bytes(Bytes::from_static(b"{}"));
            let g = budget.try_acquire(body.len(), "c").unwrap();
            Arc::new(BodyLease::new(body, g))
        };
        // already expired: refused without running anything
        let r = lim.run_until(mk(), |_, _, _| -> Result<(), FoldError> { panic!("must not run") }, Some(Instant::now())).await;
        assert_eq!(r, Err(ParseError::Overloaded));
        // job that outlives the deadline: the call returns at the deadline (not after the 60 s exec timeout) and
        // the cooperative job deadline handed to the closure is clamped as well
        let t0 = Instant::now();
        let r = lim
            .run_until(
                mk(),
                |_, _cancel, dl| {
                    assert!(dl <= Instant::now() + Duration::from_millis(300), "job deadline not clamped");
                    std::thread::sleep(Duration::from_millis(600));
                    Ok::<_, FoldError>(())
                },
                Some(Instant::now() + Duration::from_millis(250)),
            )
            .await;
        assert_eq!(r, Err(ParseError::Overloaded));
        assert!(t0.elapsed() < Duration::from_millis(550), "returned at the deadline, took {:?}", t0.elapsed());
        // queue wait is clamped too: the single slot is busy until ~600 ms, the second caller's deadline is 150 ms
        let t1 = Instant::now();
        let r2 = lim.run_until(mk(), |_, _, _| Ok::<_, FoldError>(()), Some(Instant::now() + Duration::from_millis(150))).await;
        assert_eq!(r2, Err(ParseError::Overloaded));
        assert!(t1.elapsed() < Duration::from_millis(450), "{:?}", t1.elapsed());
        // no deadline: unchanged behaviour
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert_eq!(lim.run_until(mk(), |_, _, _| Ok::<_, FoldError>(7), None).await, Ok(7));
    }

    #[test]
    fn golden_hmt_text_and_folded_slots_match_python() {
        let g: Value = serde_json::from_str(GOLDEN).unwrap();
        for t in g["hmt_text"].as_array().unwrap() {
            let name = t["name"].as_str().unwrap();
            let s = t["text"].as_str().unwrap();
            let n = s.chars().count() as u64;
            let mut h = HmtSampler::new(n, s.is_ascii());
            for c in s.as_bytes().chunks(13) {
                h.feed(c);
            }
            let r = h.finish();
            assert_eq!(r.n, t["n"].as_u64().unwrap(), "{name}");
            assert_eq!(r.enc, t["e"].as_str().unwrap(), "{name}");
            assert_eq!(r.hash_hex(), t["h"].as_str().unwrap(), "{name}");
        }
        for t in g["hmt_folded"].as_array().unwrap() {
            let name = t["name"].as_str().unwrap();
            let raw = t["unit"].as_str().unwrap().repeat(t["n_rep"].as_u64().unwrap() as usize);
            assert!(raw.len() > 32 * 1024, "{name} must fold");
            let doc = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{raw}\"}}}}]}}]}}");
            for sz in [usize::MAX, 4096, 333] {
                let chunks: Vec<Bytes> = if sz == usize::MAX {
                    vec![Bytes::from(doc.clone().into_bytes())]
                } else {
                    doc.as_bytes().chunks(sz).map(Bytes::copy_from_slice).collect()
                };
                let body = ChunkedBody::from_chunks(chunks);
                let parsed = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
                assert_eq!(parsed.folded_strings, 1, "{name}");
                let ctx = Ctx { arena: &parsed.arena, body: &body };
                let CompactVal::Object(root) = parsed.root else { panic!() };
                let msgs = ctx.get_arr(ctx.get(&root, "messages")).unwrap();
                let m0 = ctx.arena.arr_iter(&msgs).next().unwrap();
                let CompactVal::Object(m0h) = m0 else { panic!() };
                let blk = ctx.arena.arr_iter(&ctx.get_arr(ctx.get(&m0h, "content")).unwrap()).next().unwrap();
                let CompactVal::Object(bh) = blk else { panic!() };
                let iu = ctx.get_obj(ctx.get(&bh, "image_url")).unwrap();
                let Some(CompactVal::Folded(id)) = ctx.get(&iu, "url") else { panic!("not folded") };
                let r = crate::stream_fold::compute_hmt(&body, parsed.slot(id));
                assert_eq!(r.n, t["n"].as_u64().unwrap(), "{name} n");
                assert_eq!(r.enc, t["e"].as_str().unwrap(), "{name} enc");
                assert_eq!(r.hash_hex(), t["h"].as_str().unwrap(), "{name} hash split={sz}");
            }
        }
    }

    #[test]
    fn error_payload_byte_exact() {
        assert_eq!(
            make_error_payload(WireProtocol::OpenAi, 400, "invalid_request_error", "bad \"x\"\n é"),
            b"{\"error\":{\"message\":\"bad \\\"x\\\"\\n \xc3\xa9\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":400}}".to_vec()
        );
        assert_eq!(
            make_error_payload(WireProtocol::Anthropic, 503, "overloaded_error", "busy\u{1}"),
            b"{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\\u0001\"}}".to_vec()
        );
    }

    #[test]
    fn path_sets_and_helpers() {
        assert!(is_anthropic_path("/v1/messages"));
        assert!(is_anthropic_path("/anthropic/v1/messages/count_tokens"));
        assert!(!is_anthropic_path("/v1/chat/completions"));
        assert!(GENERATION_PATHS.iter().all(|p| ALL_POST_PATHS.contains(p)));
        assert_eq!(ALL_POST_PATHS.len(), 5);
        assert!(!is_generation_path("/v1/messages/count_tokens"));
        assert_eq!(strip_bracket_suffix("a[1m]"), "a");
        assert_eq!(strip_bracket_suffix("a[1 m]"), "a[1 m]");
        assert_eq!(strip_bracket_suffix("a[]"), "a[]");
        assert_eq!(strip_bracket_suffix("a[é]"), "a[é]");
        assert_eq!(strip_bracket_suffix("a[x][y]"), "a[x]");
        assert_eq!(py_strip("\u{1c} a\u{a0}\n"), "a");
    }

    #[test]
    fn float_formatting_matches_python_and_orjson() {
        // orjson 3.13 (captured from the reference interpreter)
        for (f, want) in [
            (1.0, "1.0"), (100.0, "100.0"), (1e15, "1000000000000000.0"), (1e16, "1e+16"), (1e20, "1e+20"), (1.5e-7, "1.5e-7"),
            (1e-5, "0.00001"), (1e-6, "1e-6"), (0.0000123, "0.0000123"), (0.00000123, "1.23e-6"), (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"), (-0.0, "-0.0"), (0.1, "0.1"), (123456789.123456789, "123456789.12345679"),
            (1.2345678901234568e16, "1.2345678901234568e+16"), (9999999999999998.0, "9999999999999998.0"), (-2.5, "-2.5"),
        ] {
            assert_eq!(orjson_float(f), want, "orjson {f:e}");
        }
        // CPython repr
        for (f, want) in [(1.0, "1.0"), (1e-5, "1e-05"), (0.0001, "0.0001"), (1e16, "1e+16"), (1e15, "1000000000000000.0"), (1.5e-7, "1.5e-07"),
            (2.0, "2.0"), (0.5, "0.5"), (1e20, "1e+20"), (-3.25e-10, "-3.25e-10")] {
            assert_eq!(py_float_repr(f), want, "repr {f:e}");
        }
        // CPython format(x, "g")
        for (f, want) in [(0.0, "0"), (1.0, "1"), (0.5, "0.5"), (2.0, "2"), (0.1, "0.1"), (1e-5, "1e-05"), (123456.0, "123456"), (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"), (100.0, "100")] {
            assert_eq!(py_format_g(f), want, "g {f:e}");
        }
    }

    // ------------------------------------------------------------------------------------------
    // ParseLimiter
    // ------------------------------------------------------------------------------------------

    fn tiny_lease(budget: &ByteBudget, n: usize) -> Arc<BodyLease> {
        Arc::new(BodyLease::new(ChunkedBody::from_bytes(Bytes::from_static(b"{}")), budget.try_acquire(n, "c").unwrap()))
    }

    async fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(10), "timeout waiting for {what}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_parse_slot_bounds_both_body_sizes() {
        for slots in [0, 1] {
            let limiter = ParseLimiter::new(slots, Duration::from_millis(50), Duration::from_secs(5));
            assert_eq!(limiter.available_slots(), 1);
            let budget = ByteBudget::new(1 << 20, 1 << 20);
            let bytes = Bytes::from(vec![0; INLINE_PARSE_MAX_BYTES + 1]);
            let permit = budget.try_acquire(bytes.len(), "c").unwrap();
            let lease = Arc::new(BodyLease::new(ChunkedBody::from_bytes(bytes), permit));
            let large_limiter = limiter.clone();
            let (entered, running) = tokio::sync::oneshot::channel();
            let (release, hold) = std::sync::mpsc::channel::<()>();
            let large = tokio::spawn(async move {
                large_limiter.run(lease, move |_, _, _| {
                    entered.send(()).unwrap();
                    hold.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(())
                }).await
            });
            running.await.unwrap();
            assert_eq!(limiter.available_slots(), 0);
            assert_eq!(limiter.run(tiny_lease(&budget, 2), |_, _, _| Ok(())).await, Err(ParseError::Overloaded));
            release.send(()).unwrap();
            assert_eq!(large.await.unwrap(), Ok(()));
            assert_eq!(limiter.available_slots(), 1);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parse_limiter_four_cancelled_plus_fifth_queued() {
        let limiter = ParseLimiter::new(4, Duration::from_millis(150), Duration::from_secs(30));
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let running = Arc::new(AtomicUsize::new(0));
        let max_running = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..4 {
            let l = limiter.clone();
            let lease = tiny_lease(&budget, 1000);
            let (run, mx) = (running.clone(), max_running.clone());
            tasks.push(tokio::spawn(async move {
                l.run(lease, move |_lease, cancel, _dl| {
                    let now = run.fetch_add(1, Ordering::SeqCst) + 1;
                    mx.fetch_max(now, Ordering::SeqCst);
                    while !cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    // linger after cancel: resources must stay held until the closure really exits
                    std::thread::sleep(Duration::from_millis(120));
                    run.fetch_sub(1, Ordering::SeqCst);
                    Err::<(), _>(FoldError::Cancelled)
                })
                .await
            }));
        }
        wait_until("4 running", || running.load(Ordering::SeqCst) == 4).await;
        assert_eq!(limiter.inflight(), 4);
        assert_eq!(limiter.available_slots(), 0);
        // 5th request: queued behind 4 busy slots -> Overloaded after acquire_timeout
        let t0 = Instant::now();
        let r5 = limiter.run(tiny_lease(&budget, 500), |_l, _c, _d| Ok(())).await;
        assert_eq!(r5, Err(ParseError::Overloaded));
        assert!(t0.elapsed() >= Duration::from_millis(100));
        assert_eq!(budget.used_bytes(), 4000, "queued request's lease is released immediately; 4 running keep theirs");
        // client cancels all 4 (drop futures): closures still own permit + lease + inflight guard
        for t in &tasks {
            t.abort();
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(limiter.inflight(), 4, "abort must not release anything before the closure exits");
        assert_eq!(budget.used_bytes(), 4000);
        assert_eq!(limiter.available_slots(), 0);
        wait_until("all released", || limiter.inflight() == 0 && budget.used_bytes() == 0 && limiter.available_slots() == 4).await;
        assert_eq!(max_running.load(Ordering::SeqCst), 4, "concurrency never exceeded 4");
        assert_eq!(running.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parse_limiter_exec_timeout_panic_and_error_mapping() {
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        // job honours the deadline -> TimedOut -> Overloaded
        let lim = ParseLimiter::new(2, Duration::from_millis(100), Duration::from_millis(150));
        let r = lim
            .run(tiny_lease(&budget, 10), |_l, cancel, dl| {
                while Instant::now() < dl + Duration::from_millis(50) {
                    if Instant::now() >= dl {
                        return Err::<(), _>(FoldError::TimedOut);
                    }
                    if cancel.load(Ordering::Acquire) {
                        return Err(FoldError::Cancelled);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(())
            })
            .await;
        assert_eq!(r, Err(ParseError::Overloaded));
        wait_until("zero", || lim.inflight() == 0 && budget.used_bytes() == 0).await;
        // job ignores the deadline: handler times out, sets cancel, resources are held until the job exits
        let lim = ParseLimiter::new(1, Duration::from_millis(100), Duration::from_millis(80));
        let r = lim
            .run(tiny_lease(&budget, 10), |_l, cancel, _dl| {
                std::thread::sleep(Duration::from_millis(250));
                assert!(cancel.load(Ordering::Acquire), "handler timeout must raise the cancel flag");
                Ok(())
            })
            .await;
        assert_eq!(r, Err(ParseError::Overloaded));
        assert_eq!(lim.inflight(), 1);
        assert_eq!(budget.used_bytes(), 10);
        wait_until("zero2", || lim.inflight() == 0 && budget.used_bytes() == 0 && lim.available_slots() == 1).await;
        // panic -> Internal, guards still released
        let lim = ParseLimiter::new(1, Duration::from_millis(100), Duration::from_secs(5));
        let r = lim.run(tiny_lease(&budget, 10), |_l, _c, _d| -> Result<(), FoldError> { panic!("boom") }).await;
        assert_eq!(r, Err(ParseError::Internal));
        wait_until("zero3", || lim.inflight() == 0 && budget.used_bytes() == 0 && lim.available_slots() == 1).await;
        // error mapping
        let r = lim.run(tiny_lease(&budget, 10), |_l, _c, _d| Err::<(), _>(FoldError::TooComplex)).await;
        assert_eq!(r, Err(ParseError::TooComplex));
        let r = lim.run(tiny_lease(&budget, 10), |_l, _c, _d| Ok(7u32)).await;
        assert_eq!(r, Ok(7));
        assert_eq!(budget.used_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parse_route_end_to_end_and_too_complex() {
        let lim = ParseLimiter::with_defaults();
        let budget = ByteBudget::new(64 << 20, 64 << 20);
        let body = br#"{"model":"claude:nsfw[1m]","messages":[{"role":"user","content":"hi"}]}"#;
        let lease = Arc::new(BodyLease::new(ChunkedBody::from_bytes(Bytes::from_static(body)), budget.try_acquire(body.len(), "c").unwrap()));
        let meta = lim.parse_route(lease, "/v1/messages".into(), Some("sk".into()), NormalizeOptions::default()).await.unwrap();
        assert_eq!(meta.model, "claude:nsfw");
        assert_eq!(meta.effective_lambda, 1.0);
        assert_eq!(meta.model_family, "rdp:1");
        assert_eq!(meta.anchors.len(), 1);
        assert!(meta.session_hash.is_some());
        // arena overflow => ArenaLimit (not a panic, not an HTTP-400 meta)
        let mut s = String::from("{\"messages\":[");
        for i in 0..120_000 {
            if i > 0 {
                s.push(',');
            }
            s.push_str("[1]");
        }
        s.push_str("]}");
        let lease = Arc::new(BodyLease::new(ChunkedBody::from_bytes(Bytes::from(s.into_bytes())), budget.try_acquire(10, "c").unwrap()));
        let r = lim.parse_route(lease, "/v1/chat/completions".into(), None, NormalizeOptions::default()).await;
        assert_eq!(r, Err(ParseError::ArenaLimit));
        wait_until("zero", || lim.inflight() == 0 && budget.used_bytes() == 0).await;
        assert!(MAX_COMPACT_BYTES == 16 * 1024 * 1024);
    }

    /// Throughput smoke (run: `cargo test --release --lib bench_big_folded_body -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn bench_big_folded_body() {
        let unit = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVphYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkrLw";
        let one = unit.repeat(16 * 1024 * 1024 / unit.len() + 1);
        let n_img = 16usize; // ~256 MiB of base64
        let mut chunks: Vec<Bytes> = Vec::new();
        let mut cur: Vec<u8> = b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[".to_vec();
        for i in 0..n_img {
            if i > 0 {
                cur.push(b',');
            }
            cur.extend_from_slice(b"{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,");
            for piece in one.as_bytes().chunks(64 * 1024) {
                cur.extend_from_slice(piece);
                chunks.push(Bytes::from(std::mem::take(&mut cur)));
            }
            cur.extend_from_slice(b"\"}}");
        }
        cur.extend_from_slice(b"]}]}");
        chunks.push(Bytes::from(cur));
        let body = ChunkedBody::from_chunks(chunks);
        let t0 = Instant::now();
        let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
        let t_parse = t0.elapsed();
        assert_eq!(doc.folded_strings as usize, n_img);
        let t1 = Instant::now();
        let meta = normalize_request_meta("/v1/chat/completions", &doc, &body, None, &NormalizeOptions::default());
        eprintln!(
            "body {} MiB: parse {:?} ({:.0} MiB/s), normalize+hmt {:?}, arena {} KiB, anchors {}",
            body.len() >> 20,
            t_parse,
            (body.len() >> 20) as f64 / t_parse.as_secs_f64(),
            t1.elapsed(),
            doc.arena.allocated_bytes() >> 10,
            meta.anchors.len()
        );
    }

    // ---------------------------------------------------------------------------------------
    // R2b-M3: streaming model scan / truthiness, zero whole-string copies
    // ---------------------------------------------------------------------------------------

    /// The pre-streaming pipeline, kept as the executable reference (it is what was verified against protocol.py).
    fn reference_model(full: &str) -> ModelInfo {
        let s = py_strip(full);
        let a = strip_bracket_suffix(s);
        let had_ws_trimmed = s.len() != full.len();
        let stripped = a.len() < s.len();
        let anth_non_1m_bracket_stripped = stripped && &s[a.len()..] != "[1m]";
        ModelInfo {
            oai_model: first_chars(s, MAX_MODEL_WIRE_BYTES).to_string(),
            oai_nsfw: s.ends_with(NSFW_SUFFIX),
            oai_bytes: s.len() as u64,
            anth_model: first_chars(a, MAX_MODEL_WIRE_BYTES).to_string(),
            anth_nsfw: a.ends_with(NSFW_SUFFIX),
            anth_bytes: a.len() as u64,
            had_ws_trimmed,
            anth_non_1m_bracket_stripped,
        }
    }

    #[test]
    fn canonical_rdp_contract_v2_rules_and_triggers() {
        // Explicit non-zero OpenAI override requires v2
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash""#, r#","custom_params":{"rdp_lambda":1.0}"#);
        assert!(!m.rdp_invalid && m.effective_lambda == 1.0 && m.requires_rdp_contract_v2);
        assert_eq!(m.base_model, "deepseek-flash");

        // OpenAI whitespace trimming requires v2
        let m = meta_of("/v1/chat/completions", r#"" deepseek-flash ""#, "");
        assert!(!m.rdp_invalid && m.effective_lambda == 0.0 && m.requires_rdp_contract_v2);

        // Ordinary OpenAI :nsfw without whitespace does NOT require v2
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash:nsfw""#, "");
        assert!(!m.rdp_invalid && m.effective_lambda == 1.0 && !m.requires_rdp_contract_v2);
        assert_eq!(m.base_model, "deepseek-flash");

        // :nsfw + rdp_lambda == 0.0 -> conflict 400
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash:nsfw""#, r#","custom_params":{"rdp_lambda":0.0}"#);
        assert!(m.rdp_invalid);

        // custom_params: null or rdp_lambda: null -> none (valid)
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash:nsfw""#, r#","custom_params":null"#);
        assert!(!m.rdp_invalid && m.effective_lambda == 1.0);
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash:nsfw""#, r#","custom_params":{"rdp_lambda":null}"#);
        assert!(!m.rdp_invalid && m.effective_lambda == 1.0);

        // Non-object custom_params -> 400
        let m = meta_of("/v1/chat/completions", r#""deepseek-flash""#, r#","custom_params":"bad""#);
        assert!(m.rdp_invalid);

        // Anthropic [1m] does NOT require v2; non-[1m] bracket suffix DOES require v2
        let m1 = meta_of("/v1/messages", r#""deepseek-flash:nsfw[1m]""#, "");
        assert!(!m1.rdp_invalid && m1.effective_lambda == 1.0 && !m1.requires_rdp_contract_v2);
        let m2 = meta_of("/v1/messages", r#""deepseek-flash:nsfw[2m]""#, "");
        assert!(!m2.rdp_invalid && m2.effective_lambda == 1.0 && m2.requires_rdp_contract_v2);

        // Empty or >256 UTF-8 byte base_model -> 400
        let m_empty = meta_of("/v1/chat/completions", r#""   ""#, "");
        assert!(m_empty.rdp_invalid);
        let m_only_nsfw = meta_of("/v1/chat/completions", r#"":nsfw""#, "");
        assert!(m_only_nsfw.rdp_invalid);
        let ok256 = format!(r#""{}:nsfw""#, "a".repeat(256));
        let m_256 = meta_of("/v1/chat/completions", &ok256, "");
        assert!(!m_256.rdp_invalid && m_256.base_model.len() == 256);
        let bad257 = format!(r#""{}""#, "a".repeat(257));
        let m_257 = meta_of("/v1/chat/completions", &bad257, "");
        assert!(m_257.rdp_invalid);
    }

    fn reference_truthy(text: &str) -> bool {
        let t = py_strip(text).to_lowercase();
        !matches!(t.as_str(), "" | "0" | "false" | "no" | "off")
    }

    fn meta_of(endpoint: &str, model_json: &str, extra: &str) -> RouteMeta {
        let body = format!(r#"{{"model":{model_json}{extra},"messages":[{{"role":"user","content":"hi"}}]}}"#);
        let cb = chunked(body.as_bytes(), 2);
        parse_and_normalize(&cb, endpoint, None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap()
    }

    /// Deterministic string generator biased towards the interesting characters (all py_isspace classes, brackets,
    /// `:nsfw` fragments, ASCII alnum, non-ASCII).
    fn gen_model_strings(n: usize) -> Vec<String> {
        const ATOMS: &[&str] = &[
            " ", "  ", "\t", "\n", "\u{a0}", "\u{3000}", "\u{2003}", "\u{85}", "\u{1c}", ":nsfw", ":nsf", "nsfw", ":", "[", "]", "[1m]",
            "[x]", "[]", "[a b]", "[é]", "a", "Z", "9", "claude", "é", "中", "😀", "-", "_", ":NSFW",
        ];
        let mut st = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mut out = vec![
            String::new(),
            " ".into(),
            ":nsfw".into(),
            " :nsfw ".into(),
            "claude:nsfw[1m]".into(),
            "claude:nsfw [1m]".into(),
            "claude:nsfw[1m] ".into(),
            "[1m]".into(),
            "x[1m][2m]".into(),
            "x[1m]]".into(),
            "x[[1m]".into(),
            "x[1 m]".into(),
            "x[1m] y".into(),
            "a:nsfw[é]".into(),
        ];
        for _ in 0..n {
            let parts = 1 + (next() % 9) as usize;
            let mut s = String::new();
            for _ in 0..parts {
                s.push_str(ATOMS[(next() % ATOMS.len() as u64) as usize]);
            }
            if next() % 7 == 0 {
                // cross the 256-char cut-off
                s.push_str(&"k".repeat(250 + (next() % 20) as usize));
                s.push_str(ATOMS[(next() % ATOMS.len() as u64) as usize]);
            }
            out.push(s);
        }
        out
    }

    #[test]
    fn model_scan_matches_the_reference_pipeline_on_a_differential_corpus() {
        for s in gen_model_strings(6000) {
            let want = reference_model(&s);
            let json = serde_json::to_string(&s).unwrap();
            // direct state machine, fed in 1-byte pieces (every multi-byte char straddles a piece boundary)
            let mut dec = Utf8Chars::new();
            let mut scan = ModelScan::default();
            for b in s.as_bytes() {
                dec.feed(std::slice::from_ref(b), &mut |c| scan.push(c));
            }
            assert!(dec.finish());
            assert_eq!(scan.finish(), want, "scan {s:?}");
            // production path, both protocols
            let oa = meta_of("/v1/chat/completions", &json, "");
            assert_eq!(oa.model, want.oai_model, "oai model {s:?}");
            assert_eq!(oa.effective_lambda, if want.oai_nsfw { 1.0 } else { 0.0 }, "oai lambda {s:?}");
            let an = meta_of("/v1/messages", &json, "");
            assert_eq!(an.model, want.anth_model, "anth model {s:?}");
            assert_eq!(an.effective_lambda, if want.anth_nsfw { 1.0 } else { 0.0 }, "anth lambda {s:?}");
        }
    }

    #[test]
    fn py_str_truthy_matches_python_semantics_including_invalid_utf8_and_straddled_chars() {
        let cases = [
            "", " ", "0", " 0 ", "false", "FALSE", " False\t", "no", "No", "off", "OFF", "ofF  ", "on", "yes", "1", "00", "falsey", "fals", "n o",
            "o ff", "\u{a0}no\u{3000}", "\u{212a}", "é", "no\u{e9}", "true", "  true  ", "of f", "\u{0130}",
        ];
        for t in cases {
            let json = serde_json::to_string(t).unwrap();
            let body = format!(r#"{{"model":"m","chat_template_kwargs":{{"thinking":{json}}},"messages":[]}}"#);
            for mode in 0..3 {
                let cb = chunked(body.as_bytes(), mode);
                let m = parse_and_normalize(&cb, "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
                assert_eq!(m.thinking_mode, reference_truthy(t), "truthy {t:?} mode {mode}");
            }
        }
        // invalid UTF-8 (lone surrogate escape / raw bytes) keeps `unwrap_or_default()` = "" = falsy
        let body = br#"{"model":"m","chat_template_kwargs":{"thinking":"x\ud800y"},"messages":[]}"#;
        let cb = chunked(body, 0);
        let m = parse_and_normalize(&cb, "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far());
        if let Ok(m) = m {
            if m.parse_error.is_none() {
                let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
                let CompactVal::Object(req) = doc.root else { panic!() };
                let ctx = Ctx { arena: &doc.arena, body: &cb };
                let ctk = ctx.get_obj(ctx.get(&req, "chat_template_kwargs")).unwrap();
                let v = ctx.get(&ctk, "thinking").unwrap();
                let mut bytes = Vec::new();
                if let CompactVal::Str(s) = v {
                    bytes = ctx.arena.str_to_vec(s);
                }
                assert_eq!(py_truthy_value(&ctx, v), std::str::from_utf8(&bytes).map(reference_truthy).unwrap_or(false));
            }
        }
        // raw-slice level: invalid / truncated sequences
        for (bytes, ok) in [(&b"abc"[..], true), (&[0xff][..], false), (&[0xe4, 0xb8][..], false), (&[0xe4, 0xb8, 0xad][..], true)] {
            let mut d = Utf8Chars::new();
            d.feed(bytes, &mut |_| {});
            assert_eq!(d.finish(), ok, "{bytes:?}");
        }
    }

    fn big_model(len: usize, prefix: &str, suffix: &str) -> String {
        format!("{prefix}{}{suffix}", "m".repeat(len - prefix.len() - suffix.len()))
    }

    #[test]
    fn production_parse_of_a_12_mib_model_and_thinking_string_stays_inside_the_16_mib_parse_budget() {
        use crate::stream_fold::tests::probe::peak_delta;
        const LEN: usize = 12 * 1024 * 1024;
        let cases: Vec<(String, bool, bool)> = vec![
            // (model, openai nsfw, anthropic nsfw)
            (big_model(LEN, "  \t", "  "), false, false),
            (big_model(LEN, " \u{3000}pre-", ":nsfw \n"), true, true),
            (big_model(LEN, "x", ":nsfw[1m]"), false, true),
            (big_model(LEN, "x", ":nsfw [1m] "), false, false),
            (big_model(LEN, "\u{4e2d}\u{6587}", "z"), false, false),
        ];
        for (model, oai_nsfw, anth_nsfw) in cases {
            let want = reference_model(&model);
            assert_eq!((want.oai_nsfw, want.anth_nsfw), (oai_nsfw, anth_nsfw), "fixture sanity");
            let json = serde_json::to_string(&model).unwrap();
            for ep in ["/v1/chat/completions", "/v1/messages"] {
                let body = format!(r#"{{"model":{json},"messages":[]}}"#);
                let cb = ChunkedBody::from_chunks(body.as_bytes().chunks(64 * 1024).map(Bytes::copy_from_slice).collect());
                let (r, peak) = peak_delta(|| {
                    parse_and_normalize(&cb, ep, None, &NormalizeOptions::default(), &AtomicBool::new(false), far())
                });
                let meta = r.unwrap();
                assert!(meta.parse_error.is_none(), "{:?}", meta.parse_error);
                // the arena holds the string once (<= 16 MiB cap); the normaliser must not add a whole-string copy
                assert!(peak <= 16 * 1024 * 1024, "{ep}: peak extra heap {} KiB", peak >> 10);
                if ep == "/v1/chat/completions" {
                    assert_eq!(meta.model, want.oai_model);
                    assert_eq!(meta.effective_lambda, if oai_nsfw { 1.0 } else { 0.0 });
                } else {
                    assert_eq!(meta.model, want.anth_model);
                    assert_eq!(meta.effective_lambda, if anth_nsfw { 1.0 } else { 0.0 });
                }
            }
        }
        // a 12 MiB `thinking` flag string (truthy and, separately, falsy-after-strip)
        for (text, truthy) in [(big_model(LEN, " ", "  "), true), (format!("{}false{}", " ".repeat(LEN / 2), " ".repeat(LEN / 2)), false)] {
            let t = serde_json::to_string(&text).unwrap();
            let body = format!(r#"{{"model":"m","chat_template_kwargs":{{"thinking":{t}}},"messages":[]}}"#);
            let cb = ChunkedBody::from_chunks(body.as_bytes().chunks(64 * 1024).map(Bytes::copy_from_slice).collect());
            let (r, peak) = peak_delta(|| {
                parse_and_normalize(&cb, "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far())
            });
            let meta = r.unwrap();
            assert!(peak <= 16 * 1024 * 1024, "thinking: peak extra heap {} KiB", peak >> 10);
            assert_eq!(meta.thinking_mode, truthy);
            assert_eq!(truthy, reference_truthy(&text));
        }
    }

    #[test]
    fn model_extraction_itself_allocates_only_the_256_char_head_for_a_12_mib_model() {
        use crate::stream_fold::tests::probe::peak_delta;
        let model = big_model(12 * 1024 * 1024, "  ", ":nsfw[1m]  ");
        let body = format!(r#"{{"model":{}}}"#, serde_json::to_string(&model).unwrap());
        let cb = chunked(body.as_bytes(), 1);
        let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let CompactVal::Object(req) = doc.root else { panic!() };
        let ctx = Ctx { arena: &doc.arena, body: &cb };
        let v = ctx.get(&req, "model");
        let (mi, peak) = peak_delta(|| extract_model_info(&ctx, v));
        assert!(peak < 2048, "extract_model_info heap peak {peak} B");
        assert_eq!(mi, reference_model(&model));
        let thinking = format!(r#"{{"t":{}}}"#, serde_json::to_string(&big_model(12 * 1024 * 1024, " ", "  ")).unwrap());
        let cb = chunked(thinking.as_bytes(), 1);
        let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let CompactVal::Object(req) = doc.root else { panic!() };
        let ctx = Ctx { arena: &doc.arena, body: &cb };
        let v = ctx.get(&req, "t").unwrap();
        let (t, peak) = peak_delta(|| py_truthy_value(&ctx, v));
        assert!(t && peak == 0, "py_truthy_value must not touch the heap (peak {peak} B)");
    }

    #[test]
    fn cross_protocol_openai_and_anthropic_produce_identical_anchors() {
        let tools_oai: Vec<Value> = (0..8)
            .map(|i| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "description": format!("Execute action {i}"),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "limit": {"type": "integer", "minimum": 1}
                            },
                            "required": ["query"]
                        }
                    }
                })
            })
            .collect();
        let tools_ant: Vec<Value> = (0..8)
            .map(|i| {
                serde_json::json!({
                    "name": format!("tool_{i}"),
                    "description": format!("Execute action {i}"),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1}
                        },
                        "required": ["query"]
                    },
                    "cache_control": {"type": "ephemeral"}
                })
            })
            .collect();

        let oai_body = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": tools_oai,
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": [{"type": "text", "text": "next turn"}]}
            ]
        }))
        .unwrap();

        let ant_str_body = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet[1m]",
            "system": "You are a precise assistant.",
            "tools": tools_ant,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
                {"role": "user", "content": "next turn"}
            ]
        }))
        .unwrap();

        let ant_blk_body = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet[1m]",
            "system": [{"type": "text", "text": "You are a precise assistant.", "cache_control": {"type": "ephemeral"}}],
            "tools": tools_ant,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": [{"type": "text", "text": "next turn"}]}
            ]
        }))
        .unwrap();

        for mode in 0..3 {
            let m_oai = parse_and_normalize(
                &chunked(&oai_body, mode),
                "/v1/chat/completions",
                None,
                &NormalizeOptions::default(),
                &AtomicBool::new(false),
                far(),
            )
            .unwrap();
            let m_ant_s = parse_and_normalize(
                &chunked(&ant_str_body, mode),
                "/v1/messages",
                None,
                &NormalizeOptions::default(),
                &AtomicBool::new(false),
                far(),
            )
            .unwrap();
            let m_ant_b = parse_and_normalize(
                &chunked(&ant_blk_body, mode),
                "/anthropic/v1/messages",
                None,
                &NormalizeOptions::default(),
                &AtomicBool::new(false),
                far(),
            )
            .unwrap();
            assert!(!m_oai.anchors.is_empty());
            assert_eq!(m_oai.anchors.len(), 5);
            assert_eq!(m_oai.anchors, m_ant_s.anchors, "mode {mode} oai != ant_str");
            assert_eq!(m_oai.anchors, m_ant_b.anchors, "mode {mode} oai != ant_blk");
        }

        // Special / non-equivalent Anthropic fields stay isolated.
        let ant_special = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": [{"type": "text", "text": "You are a precise assistant.", "extra": 1}],
            "tools": tools_ant,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let m_spec = parse_and_normalize(
            &chunked(&ant_special, 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_oai = parse_and_normalize(
            &chunked(&oai_body, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert_ne!(m_spec.anchors[0], m_oai.anchors[0]);

        // OpenAI-shaped function tool sent on Anthropic (dropped by dsfront) must not alias active OpenAI tools.
        let ant_oai_shaped_tools = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": "You are a precise assistant.",
            "tools": tools_oai,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let m_ant_oai_tools = parse_and_normalize(
            &chunked(&ant_oai_shaped_tools, 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        // Leading system prompt matches (anchors[0]), while tools anchor diverges (anchors[1] & full list).
        assert_eq!(m_ant_oai_tools.anchors[0], m_oai.anchors[0]);
        assert_ne!(m_ant_oai_tools.anchors[1], m_oai.anchors[1]);
        assert_ne!(m_ant_oai_tools.anchors, m_oai.anchors);

        // Anthropic attribution block array (stripped by dsfront) must not alias literal string system prompt.
        let ant_attr_arr = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": [{"type": "text", "text": "x-anthropic-billing-header: foo"}],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let oai_attr_str = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [
                {"role": "system", "content": "x-anthropic-billing-header: foo"},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap();
        let m_attr_arr = parse_and_normalize(
            &chunked(&ant_attr_arr, 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_attr_str = parse_and_normalize(
            &chunked(&oai_attr_str, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert_ne!(m_attr_arr.anchors, m_attr_str.anchors);

        // Multi-block assistant separator parity: OpenAI joins with "\n\n", Anthropic joins with "".
        let oai_asst_blocks = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
            ]
        }))
        .unwrap();
        let oai_asst_joined = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "a\n\nb"}
            ]
        }))
        .unwrap();
        let ant_asst_blocks = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
            ]
        }))
        .unwrap();
        let ant_asst_joined = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ab"}
            ]
        }))
        .unwrap();
        let m_oai_ab = parse_and_normalize(&chunked(&oai_asst_blocks, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_oai_aj = parse_and_normalize(&chunked(&oai_asst_joined, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ant_ab = parse_and_normalize(&chunked(&ant_asst_blocks, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ant_aj = parse_and_normalize(&chunked(&ant_asst_joined, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert_eq!(m_oai_ab.anchors, m_oai_aj.anchors);
        assert_eq!(m_ant_ab.anchors, m_ant_aj.anchors);
        assert_ne!(m_oai_ab.anchors, m_ant_ab.anchors);

        // Conflicting OpenAI wire `content_blocks` vs `content` must not alias Anthropic `content_blocks` text.
        let oai_conflict = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "rendered", "content_blocks": [{"type": "text", "text": "discarded"}]}]
        }))
        .unwrap();
        let ant_discarded = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "discarded"}]
        }))
        .unwrap();
        let m_oai_conf = parse_and_normalize(&chunked(&oai_conflict, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ant_disc = parse_and_normalize(&chunked(&ant_discarded, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert_ne!(m_oai_conf.anchors, m_ant_disc.anchors);

        // Identical large (>4 KiB) tool lists with different leading system prompts must share ZERO anchors.
        let big_tools_oai: Vec<Value> = (0..16)
            .map(|i| serde_json::json!({"type": "function", "function": {"name": format!("t_{i}"), "description": "d".repeat(512), "parameters": {"type": "object"}}}))
            .collect();
        let big_tools_ant: Vec<Value> = (0..16)
            .map(|i| serde_json::json!({"name": format!("t_{i}"), "description": "d".repeat(512), "input_schema": {"type": "object"}}))
            .collect();
        let oai_sa = serde_json::to_vec(&serde_json::json!({"model": "deepseek-flash", "tools": big_tools_oai, "messages": [{"role": "system", "content": "system A"}, {"role": "user", "content": "hi"}]})).unwrap();
        let oai_sb = serde_json::to_vec(&serde_json::json!({"model": "deepseek-flash", "tools": big_tools_oai, "messages": [{"role": "system", "content": "system B"}, {"role": "user", "content": "hi"}]})).unwrap();
        let ant_sa = serde_json::to_vec(&serde_json::json!({"model": "claude-sonnet", "system": "system A", "tools": big_tools_ant, "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let ant_sb = serde_json::to_vec(&serde_json::json!({"model": "claude-sonnet", "system": "system B", "tools": big_tools_ant, "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let m_osa = parse_and_normalize(&chunked(&oai_sa, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_osb = parse_and_normalize(&chunked(&oai_sb, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_asa = parse_and_normalize(&chunked(&ant_sa, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_asb = parse_and_normalize(&chunked(&ant_sb, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert_eq!(m_osa.anchors, m_asa.anchors);
        assert_eq!(m_osb.anchors, m_asb.anchors);
        assert!(m_osa.anchors.len() >= 3);
        for a in &m_osa.anchors {
            assert!(!m_osb.anchors.contains(a), "different leading system must not share any tool anchor");
        }

        // OpenAI `developer` is lowered by `dsfront` to `system` before tools: must match OpenAI/Anthropic `system`
        // and share ZERO anchors with a systemless Anthropic request.
        let oai_dev_a = serde_json::to_vec(&serde_json::json!({"model": "deepseek-flash", "tools": big_tools_oai, "messages": [{"role": "developer", "content": "system A"}, {"role": "user", "content": "hi"}]})).unwrap();
        let ant_no_sys = serde_json::to_vec(&serde_json::json!({"model": "claude-sonnet", "tools": big_tools_ant, "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let m_odeva = parse_and_normalize(&chunked(&oai_dev_a, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ans = parse_and_normalize(&chunked(&ant_no_sys, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert_eq!(m_odeva.anchors, m_osa.anchors);
        assert_eq!(m_odeva.anchors, m_asa.anchors);
        assert!(m_ans.anchors.len() >= 3);
        for a in &m_odeva.anchors {
            assert!(!m_ans.anchors.contains(a), "leading developer must not share tool anchors with systemless Anthropic");
        }

        // Attribution-bearing Anthropic system fallback with differing remaining text + >4 KiB tools
        // must also share ZERO anchors across each other or with systemless OpenAI requests.
        let ant_attr_a = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: foo"},
                {"type": "text", "text": "prompt A"}
            ],
            "tools": big_tools_ant,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let ant_attr_b = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: foo"},
                {"type": "text", "text": "prompt B"}
            ],
            "tools": big_tools_ant,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let oai_no_sys = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": big_tools_oai,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let m_aa = parse_and_normalize(&chunked(&ant_attr_a, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ab = parse_and_normalize(&chunked(&ant_attr_b, 0), "/v1/messages", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_ons = parse_and_normalize(&chunked(&oai_no_sys, 0), "/v1/chat/completions", None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert!(m_aa.anchors.len() >= 3 && m_ab.anchors.len() >= 3 && m_ons.anchors.len() >= 3);
        for a in &m_aa.anchors {
            assert!(!m_ab.anchors.contains(a), "attribution fallback with differing text must not share tool anchors");
            assert!(!m_ons.anchors.contains(a), "attribution fallback must not share anchors with systemless OpenAI");
        }
    }

    #[test]
    fn disabled_tool_choice_none_skips_oversized_tools_and_keeps_anchors() {
        let big_desc = "d".repeat(40 * 1024);
        let tools_oai: Vec<Value> = (0..56)
            .map(|i| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": format!("big_tool_{i}"),
                        "description": big_desc,
                        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}
                    }
                })
            })
            .collect();
        let tools_ant: Vec<Value> = (0..56)
            .map(|i| {
                serde_json::json!({
                    "name": format!("big_tool_{i}"),
                    "description": big_desc,
                    "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}
                })
            })
            .collect();

        let oai_enabled = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": tools_oai,
            "tool_choice": "auto",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(oai_enabled.len() > 2_150_000, "fixture must exceed 2 MiB preamble budget");
        let m_oai_enabled = parse_and_normalize(
            &chunked(&oai_enabled, 1),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(m_oai_enabled.anchors.is_empty(), "active >2 MiB tools still truncate preamble");
        assert_eq!(m_oai_enabled.anchor_skip_reason, AnchorSkipReason::PreambleTruncated);

        let oai_none = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": tools_oai,
            "tool_choice": "none",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let ant_none = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet",
            "system": "sys",
            "tools": tools_ant,
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let oai_bare = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(oai_none.len() > 2_150_000 && ant_none.len() > 2_150_000);

        let m_oai_none = parse_and_normalize(
            &chunked(&oai_none, 1),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_ant_none = parse_and_normalize(
            &chunked(&ant_none, 1),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_bare = parse_and_normalize(
            &chunked(&oai_bare, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();

        assert!(!m_oai_none.anchors.is_empty());
        assert_eq!(m_oai_none.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(m_ant_none.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(m_bare.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(m_oai_none.anchors, m_bare.anchors);
        assert_eq!(m_ant_none.anchors, m_bare.anchors);
    }

    fn nested_schema_to_walk_depth(target_container_depth: usize, leaf: Value) -> Value {
        assert!(target_container_depth >= 3, "parameters/input_schema starts at walk depth d=3");
        let mut cur = leaf;
        for _ in 3..target_container_depth {
            cur = serde_json::json!({"p": cur});
        }
        cur
    }

    fn pair_with_schema(schema: Value, sys: &str, extra_pad: Option<&str>) -> (RouteMeta, RouteMeta) {
        let mut oai_obj = serde_json::json!({
            "model": "deepseek-flash",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "agent_tool",
                    "description": "Run structured action",
                    "parameters": schema
                }
            }],
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "hello"}
            ]
        });
        let mut ant_obj = serde_json::json!({
            "model": "claude-sonnet",
            "system": sys,
            "tools": [{
                "name": "agent_tool",
                "description": "Run structured action",
                "input_schema": schema,
                "cache_control": {"type": "ephemeral"}
            }],
            "messages": [{"role": "user", "content": "hello"}]
        });
        if let Some(pad) = extra_pad {
            oai_obj["ignored_pad"] = Value::String(pad.to_string());
            ant_obj["ignored_pad"] = Value::String(pad.to_string());
        }
        let oai_bytes = serde_json::to_vec(&oai_obj).unwrap();
        let ant_bytes = serde_json::to_vec(&ant_obj).unwrap();
        let m_oai = parse_and_normalize(
            &chunked(&oai_bytes, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_ant = parse_and_normalize(
            &chunked(&ant_bytes, 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        (m_oai, m_ant)
    }

    #[test]
    fn deep_nested_tool_schemas_produce_cross_protocol_anchors_and_boundary_at_64() {
        // Depth 8: realistic array<object> tool parameter (previously hit MAX_DEPTH = 8).
        let todos_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "content": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
                        },
                        "required": ["id", "content", "status"]
                    }
                }
            },
            "required": ["todos"]
        });
        let (o8, a8) = pair_with_schema(todos_schema, "sys", None);
        assert!(!o8.anchors.is_empty());
        assert_eq!(o8.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(a8.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(o8.anchors, a8.anchors);

        // Depth 16: multi-layer anyOf + nested objects schema.
        let anyof_d16 = serde_json::json!({
            "type": "object",
            "properties": {
                "payload": {
                    "anyOf": [{
                        "type": "object",
                        "properties": {
                            "meta": {
                                "type": "object",
                                "properties": {
                                    "tags": {
                                        "type": "array",
                                        "items": {
                                            "anyOf": [{
                                                "type": "object",
                                                "properties": {
                                                    "key": {"type": "string"}
                                                }
                                            }]
                                        }
                                    }
                                }
                            }
                        }
                    }]
                }
            }
        });
        let (o16, a16) = pair_with_schema(anyof_d16, "sys", None);
        assert!(!o16.anchors.is_empty());
        assert_eq!(o16.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(o16.anchors, a16.anchors);

        // Depth 63 container (64 container levels from `tools` d=0, scalar leaf at d=64): still valid & identical.
        let schema_d63 = nested_schema_to_walk_depth(63, serde_json::json!({"type": "string"}));
        let (o63, a63) = pair_with_schema(schema_d63, "sys", None);
        assert!(!o63.anchors.is_empty(), "container at d=63 (< MAX_DEPTH=64) must keep anchors");
        assert_eq!(o63.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(a63.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(o63.anchors, a63.anchors);

        // Depth 65 level (container at walk d=64 == MAX_DEPTH): must clear anchors and report PreambleDepth.
        for leaf in [serde_json::json!({"type": "string"}), serde_json::json!(["a"])] {
            let schema_d64 = nested_schema_to_walk_depth(64, leaf);
            let (o64, a64) = pair_with_schema(schema_d64, "sys", None);
            assert!(o64.anchors.is_empty(), "container at d=64 (>= MAX_DEPTH) must clear OpenAI anchors");
            assert!(a64.anchors.is_empty(), "container at d=64 (>= MAX_DEPTH) must clear Anthropic anchors");
            assert_eq!(o64.anchor_skip_reason, AnchorSkipReason::PreambleDepth);
            assert_eq!(a64.anchor_skip_reason, AnchorSkipReason::PreambleDepth);
        }

        // <= 64 KiB inline-recompute vs > 64 KiB large-budget parity on deep + >4096-node schema.
        let dense_enum: Vec<String> = (0..4500).map(|i| format!("v{i}")).collect();
        let dense_deep = nested_schema_to_walk_depth(20, serde_json::json!({"type": "string", "enum": dense_enum}));
        let (o_small, a_small) = pair_with_schema(dense_deep.clone(), "sys", None);
        let pad = "z".repeat(66 * 1024);
        let (o_large, a_large) = pair_with_schema(dense_deep, "sys", Some(&pad));
        assert!(!o_small.anchors.is_empty());
        assert_eq!(o_small.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(o_small.anchors, o_large.anchors, "<=64 KiB and >64 KiB must produce identical anchors");
        assert_eq!(a_small.anchors, a_large.anchors);
        assert_eq!(o_small.anchors, a_small.anchors);
    }

    #[test]
    fn large_toolset_20k_nodes_under_2mib_produces_anchors_and_above_2mib_skips() {
        // 20,000 enum items (> old 16,384 PREAMBLE_NODES_LARGE, < new 65,536 and < 2 MiB): succeeds cleanly.
        let items_20k: Vec<Value> = (0..20_000).map(|i| Value::Number(i.into())).collect();
        let schema_20k = serde_json::json!({
            "type": "object",
            "properties": {"id": {"type": "integer", "enum": items_20k}}
        });
        let (o20k, a20k) = pair_with_schema(schema_20k, "sys", None);
        assert!(!o20k.anchors.is_empty(), "20k-node preamble under 2 MiB must produce anchors");
        assert_eq!(o20k.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(a20k.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(o20k.anchors, a20k.anchors);

        // > 65,536 nodes in preamble (< 2 MiB): triggers PreambleTruncated.
        let items_70k: Vec<Value> = (0..70_000).map(|i| Value::Number(i.into())).collect();
        let schema_70k = serde_json::json!({
            "type": "object",
            "properties": {"id": {"type": "integer", "enum": items_70k}}
        });
        let (o70k, a70k) = pair_with_schema(schema_70k, "sys", None);
        assert!(o70k.anchors.is_empty());
        assert!(a70k.anchors.is_empty());
        assert_eq!(o70k.anchor_skip_reason, AnchorSkipReason::PreambleTruncated);
        assert_eq!(a70k.anchor_skip_reason, AnchorSkipReason::PreambleTruncated);
    }

    #[test]
    fn anchor_skip_reason_covers_key_len_no_messages_and_priority_order() {
        // 1. Preamble key > MAX_KEY_BYTES -> PreambleKeyLen.
        let long_key = "k".repeat(MAX_KEY_BYTES + 16);
        let mut long_props = serde_json::Map::new();
        long_props.insert(long_key.clone(), serde_json::json!({"type": "string"}));
        let schema_long_key = serde_json::json!({"type": "object", "properties": long_props});
        let (o_kl, a_kl) = pair_with_schema(schema_long_key, "sys", None);
        assert!(o_kl.anchors.is_empty());
        assert!(a_kl.anchors.is_empty());
        assert_eq!(o_kl.anchor_skip_reason, AnchorSkipReason::PreambleKeyLen);
        assert_eq!(a_kl.anchor_skip_reason, AnchorSkipReason::PreambleKeyLen);

        // 2. Missing, non-array, and empty messages (with no preamble) -> NoMessages.
        for body in [
            br#"{"model":"deepseek-flash"}"#.as_slice(),
            br#"{"model":"deepseek-flash","messages":{"role":"user","content":"hi"}}"#.as_slice(),
            br#"{"model":"deepseek-flash","messages":[]}"#.as_slice(),
        ] {
            let m = parse_and_normalize(
                &chunked(body, 0),
                "/v1/chat/completions",
                None,
                &NormalizeOptions::default(),
                &AtomicBool::new(false),
                far(),
            )
            .unwrap();
            assert!(m.anchors.is_empty());
            assert_eq!(m.anchor_skip_reason, AnchorSkipReason::NoMessages);
        }

        // 3. Priority order: PreambleDepth > PreambleKeyLen.
        let mut both_depth_and_key = serde_json::Map::new();
        both_depth_and_key.insert(long_key.clone(), serde_json::json!({"type": "string"}));
        both_depth_and_key.insert("deep".to_string(), nested_schema_to_walk_depth(64, serde_json::json!({"type": "string"})));
        let (o_dk, a_dk) = pair_with_schema(
            serde_json::json!({"type": "object", "properties": both_depth_and_key}),
            "sys",
            None,
        );
        assert!(o_dk.anchors.is_empty() && a_dk.anchors.is_empty());
        assert_eq!(o_dk.anchor_skip_reason, AnchorSkipReason::PreambleDepth);
        assert_eq!(a_dk.anchor_skip_reason, AnchorSkipReason::PreambleDepth);

        // 4. Priority order: PreambleTruncated > PreambleDepth > PreambleKeyLen.
        let huge_desc = "x".repeat(PREAMBLE_BYTES_LARGE as usize + 64 * 1024);
        let all_three_body = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "t_bad",
                        "description": "d",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                long_key: {"type": "string"},
                                "deep": nested_schema_to_walk_depth(64, serde_json::json!({"type": "string"}))
                            }
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "t_huge",
                        "description": huge_desc,
                        "parameters": {"type": "object"}
                    }
                }
            ],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let m_all = parse_and_normalize(
            &chunked(&all_three_body, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(m_all.anchors.is_empty());
        assert_eq!(m_all.anchor_skip_reason, AnchorSkipReason::PreambleTruncated);

        // 5. Non-generation path (/v1/messages/count_tokens) and auth_only never report a skip reason.
        let count_m = parse_and_normalize(
            &chunked(br#"{"model":"claude-sonnet"}"#, 0),
            "/v1/messages/count_tokens",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert_eq!(count_m.anchor_skip_reason, AnchorSkipReason::None);

        let mut auth_opts = NormalizeOptions::default();
        auth_opts.auth_only = true;
        let auth_m = parse_and_normalize(
            &chunked(br#"{"model":"deepseek-flash"}"#, 0),
            "/v1/chat/completions",
            None,
            &auth_opts,
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert_eq!(auth_m.anchor_skip_reason, AnchorSkipReason::None);
    }

    #[test]
    fn nested_wide_schema_caps_live_sort_scratch_within_budget() {
        use crate::stream_fold::tests::probe::peak_delta;

        let pad = "x".repeat(894);
        let child_key = format!("0_next_{pad}");
        let mut cur = serde_json::json!({"leaf": 1});
        for level in 0..16 {
            let mut obj = serde_json::Map::new();
            obj.insert(child_key.clone(), cur);
            for i in 0..499 {
                obj.insert(format!("k_{i:03}_x{pad}"), Value::Number((level as u64).into()));
            }
            cur = Value::Object(obj);
        }
        let body_bytes = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": [{"type": "function", "function": {"name": "wide", "parameters": cur}}],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let body = chunked(&body_bytes, 1);
        let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
        let (meta, peak) = peak_delta(|| {
            normalize_request_meta("/v1/chat/completions", &doc, &body, None, &NormalizeOptions::default())
        });
        assert!(meta.anchors.is_empty());
        assert_eq!(meta.anchor_skip_reason, AnchorSkipReason::PreambleTruncated);
        assert!(
            peak <= 4 * 1024 * 1024,
            "live sort scratch across 16 nested wide frames exceeded bound: peak {} KiB",
            peak >> 10
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn normalize_request_meta_until_honors_cancel_and_deadline() {
        let body_bytes = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": [{"type": "function", "function": {
                "name": "t",
                "parameters": {"type": "object", "properties": {"x": {"type": "string", "enum": (0..500).map(|i| format!("v{i}")).collect::<Vec<_>>()}}}
            }}],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let body = chunked(&body_bytes, 0);
        let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();

        let cancelled = AtomicBool::new(true);
        let r_cancel = normalize_request_meta_until(
            "/v1/chat/completions",
            &doc,
            &body,
            None,
            &NormalizeOptions::default(),
            &cancelled,
            far(),
        );
        assert_eq!(r_cancel, Err(FoldError::Cancelled));

        let expired = Instant::now() - Duration::from_secs(1);
        let r_timeout = normalize_request_meta_until(
            "/v1/chat/completions",
            &doc,
            &body,
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            expired,
        );
        assert_eq!(r_timeout, Err(FoldError::TimedOut));

        // ParseLimiter releases permit + BodyLease cleanly when normalization returns Cancelled / TimedOut.
        let lim = ParseLimiter::new(1, Duration::from_secs(1), Duration::from_secs(5));
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let lease = Arc::new(BodyLease::new(
            ChunkedBody::from_bytes(Bytes::from(body_bytes)),
            budget.try_acquire(128, "c").unwrap(),
        ));
        let r_lim = lim
            .run_until(
                lease,
                |lease, _cancel, _dl| {
                    let doc_inner = parse_chunked_body(&lease.body, &AtomicBool::new(false), Instant::now() + Duration::from_secs(30))?;
                    normalize_request_meta_until(
                        "/v1/chat/completions",
                        &doc_inner,
                        &lease.body,
                        None,
                        &NormalizeOptions::default(),
                        &AtomicBool::new(false),
                        Instant::now() - Duration::from_secs(1),
                    )
                },
                Some(far()),
            )
            .await;
        assert_eq!(r_lim, Err(ParseError::Overloaded));
        wait_until("limiter drained", || lim.inflight() == 0 && budget.used_bytes() == 0 && lim.available_slots() == 1).await;
    }

    #[test]
    fn nested_short_keys_cap_live_sort_allocations_within_budget() {
        use crate::stream_fold::tests::probe::peak_delta;

        // 50,000 short 26-byte keys (32-byte framed KR keys, ~1.6 MiB wire bytes < 2 MiB) across nested
        // frames: zero per-key Vec<u8> allocations + in-place unstable sort keep allocator peak <= 4 MiB.
        let mut inner = serde_json::Map::new();
        for i in 0..25_000 {
            inner.insert(format!("k_{i:024}"), Value::Number(1.into()));
        }
        let mut outer = serde_json::Map::new();
        outer.insert(format!("0_{:024}", 0), Value::Object(inner));
        for i in 0..25_000 {
            outer.insert(format!("m_{i:024}"), Value::Number(2.into()));
        }
        let body_bytes = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": [{"type": "function", "function": {"name": "many_short", "parameters": Value::Object(outer)}}],
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let body = chunked(&body_bytes, 1);
        let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
        let (meta, peak) = peak_delta(|| {
            normalize_request_meta("/v1/chat/completions", &doc, &body, None, &NormalizeOptions::default())
        });
        assert!(!meta.anchors.is_empty());
        assert_eq!(meta.anchor_skip_reason, AnchorSkipReason::None);
        assert!(
            peak <= MAX_LIVE_SORT_ALLOC_BYTES,
            "nested short-key sort allocations exceeded 4 MiB bound: peak {} KiB",
            peak >> 10
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn folded_attachment_scan_honors_cancel_and_deadline() {
        let mut chunks: Vec<Bytes> = Vec::with_capacity(2050);
        chunks.push(Bytes::from_static(
            br#"{"model":"deepseek-flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":""#,
        ));
        let piece = Bytes::from(vec![b'A'; 64 * 1024]);
        for _ in 0..2048 {
            // 128 MiB logical attachment sharing one 64 KiB buffer
            chunks.push(piece.clone());
        }
        chunks.push(Bytes::from_static(br#""}},{"type":"text","text":"hi"}]}]}"#));
        let body = ChunkedBody::from_chunks(chunks);
        let doc = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
        assert_eq!(doc.folded_strings, 1);

        let ctx = Ctx { arena: &doc.arena, body: &body };
        let CompactVal::Object(root) = doc.root else { panic!() };
        let msgs = ctx.get_arr(ctx.get(&root, "messages")).unwrap();
        let CompactVal::Object(m0) = ctx.arena.arr_iter(&msgs).next().unwrap() else { panic!() };
        let blk = ctx.arena.arr_iter(&ctx.get_arr(ctx.get(&m0, "content")).unwrap()).next().unwrap();
        let CompactVal::Object(bh) = blk else { panic!() };
        let iu = ctx.get_obj(ctx.get(&bh, "image_url")).unwrap();
        let url_src = ctx.src(ctx.get(&iu, "url").unwrap()).unwrap();

        assert_eq!(
            ctx.hmt_until(url_src, &AtomicBool::new(true), far()).err(),
            Some(FoldError::Cancelled)
        );
        assert_eq!(
            ctx.hmt_until(url_src, &AtomicBool::new(false), Instant::now() - Duration::from_millis(1))
                .err(),
            Some(FoldError::TimedOut)
        );

        let lim = ParseLimiter::new(1, Duration::from_secs(1), Duration::from_secs(10));
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let lease = Arc::new(BodyLease::new(body, budget.try_acquire(1024, "c").unwrap()));
        let j = tokio::spawn({
            let lim = lim.clone();
            async move {
                lim.run_until(
                    lease,
                    move |lease, cancel, dl| {
                        normalize_request_meta_until(
                            "/v1/chat/completions",
                            &doc,
                            &lease.body,
                            None,
                            &NormalizeOptions::default(),
                            cancel,
                            dl,
                        )
                    },
                    Some(far()),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(2)).await;
        j.abort();
        let _ = j.await;
        wait_until(
            "folded attachment cancel releases permit and lease",
            || lim.inflight() == 0 && budget.used_bytes() == 0 && lim.available_slots() == 1,
        )
        .await;
    }

    #[test]
    fn nested_tool_use_preserves_distinct_child_prefix_anchors_before_sibling_truncation() {
        use crate::engine::MultiWorkerPrefixIndex;
        use std::collections::HashSet;

        let pad = "p".repeat(96);
        let mk_req = |tag: &str| {
            let mut child = serde_json::Map::new();
            for i in 0..20_000 {
                child.insert(format!("{tag}_{i:05}_{pad}"), Value::Number(1.into()));
            }
            let mut input = serde_json::Map::new();
            input.insert("0_child".to_string(), Value::Object(child));
            for i in 0..20_000 {
                input.insert(format!("z_{i:05}_{pad}"), Value::Number(2.into()));
            }
            serde_json::to_vec(&serde_json::json!({
                "model": "claude-sonnet",
                "messages": [{
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "edit",
                        "input": Value::Object(input)
                    }]
                }]
            }))
            .unwrap()
        };

        let body_a = mk_req("alpha");
        let body_b = mk_req("beta");
        let m_a = parse_and_normalize(
            &chunked(&body_a, 1),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let m_b = parse_and_normalize(
            &chunked(&body_b, 1),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();

        assert_eq!(m_a.anchor_skip_reason, AnchorSkipReason::None);
        assert_eq!(m_b.anchor_skip_reason, AnchorSkipReason::None);
        assert!(m_a.anchors.len() >= 16 && m_b.anchors.len() >= 16);
        assert_ne!(m_a.anchors[0], m_b.anchors[0], "distinct child payloads must produce distinct prefix anchors");

        let mut idx = MultiWorkerPrefixIndex::new(1024, 600.0);
        idx.record(&m_a.anchors, "w1", Some(10.0));
        let cands: HashSet<String> = ["w1".to_string(), "w2".to_string()].into_iter().collect();
        let (hit_a, bytes_a) = idx.lookup_longest(&m_a.anchors, &cands, Some(11.0));
        let (hit_b, bytes_b) = idx.lookup_longest(&m_b.anchors, &cands, Some(11.0));
        assert_eq!(hit_a, ["w1".to_string()].into_iter().collect::<HashSet<String>>());
        assert!(bytes_a >= 4096);
        assert!(hit_b.is_empty() && bytes_b == 0, "distinct child payload must not collide on TRUNC anchor");
    }

    #[test]
    fn normalize_sort_workspace_charges_credit_above_arena_bytes() {
        let mut props = serde_json::Map::new();
        for i in 0..500 {
            props.insert(format!("k_{i:04}"), serde_json::json!({"type": "string"}));
        }
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": props}}}],
            "messages": [{"role": "user", "content": "hi"}]
        })).unwrap();
        let cb = chunked(&body, 4096);
        let doc = crate::stream_fold::parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let base_arena = doc.arena.allocated_bytes();
        let mut max_seen = 0usize;
        let mut deny_above_arena = |peak: usize| -> bool {
            max_seen = max_seen.max(peak);
            peak <= base_arena
        };
        let err = normalize_request_meta_until_with_credit(
            "/v1/chat/completions",
            &doc,
            &cb,
            None,
            &NormalizeOptions::default(),
            &mut deny_above_arena,
            &AtomicBool::new(false),
            far(),
        ).unwrap_err();
        assert_eq!(err, FoldError::HostCreditUnavailable);
        assert!(max_seen > base_arena, "sort workspace peak {max_seen} must exceed base arena {base_arena}");

        // Also exercise the <=64 KiB automatic large-budget second pass (`credit.as_deref_mut()` twice).
        let mut calls = 0usize;
        let mut allow_all = |peak: usize| -> bool {
            assert!(peak >= base_arena);
            calls += 1;
            true
        };
        assert!(body.len() <= INLINE_PARSE_MAX_BYTES);
        let ok_meta = normalize_request_meta_until_with_credit(
            "/v1/chat/completions",
            &doc,
            &cb,
            None,
            &NormalizeOptions::default(),
            &mut allow_all,
            &AtomicBool::new(false),
            far(),
        ).unwrap();
        assert!(calls > 0);
        assert!(ok_meta.parse_error.is_none());
    }

    #[test]
    fn effort_normalization_honors_verified_default_effort_and_preserves_null_overrides() {
        let mk = |extra: &str, default_effort: Option<i64>| {
            let body = format!(
                r#"{{"model":"deepseek-flash","messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"{}"}}]{}}}"#,
                "s".repeat(5000),
                "u".repeat(5000),
                extra
            );
            let cb = chunked(body.as_bytes(), 0);
            let opts = NormalizeOptions { default_effort, ..NormalizeOptions::default() };
            parse_and_normalize(&cb, "/v1/chat/completions", None, &opts, &AtomicBool::new(false), far()).unwrap()
        };

        // 1. Unverified default_effort=None preserves all legacy seeds verbatim (zero false merges).
        let unv_omitted = mk("", None);
        let unv_high = mk(r#","reasoning_effort":"high""#, None);
        assert!(!unv_omitted.anchors.is_empty());
        assert_ne!(unv_omitted.anchors, unv_high.anchors, "unverified default_effort must not merge omitted with high");

        // 2. Verified default_effort=Some(75) merges omitted / pure null / high / medium / xhigh,
        //    while keeping low / max / numeric "75" vs 75 and null-override cases distinct.
        let m_omitted = mk("", Some(75));
        let m_null = mk(r#","reasoning_effort":null"#, Some(75));
        let m_high = mk(r#","reasoning_effort":"high""#, Some(75));
        let m_med = mk(r#","reasoning_effort":"medium""#, Some(75));
        let m_xhigh = mk(r#","reasoning_effort":"xhigh""#, Some(75));
        let m_low = mk(r#","reasoning_effort":"low""#, Some(75));
        let m_max = mk(r#","reasoning_effort":"max""#, Some(75));
        let m_ctk_null_top_low = mk(r#","chat_template_kwargs":{"reasoning_effort":null},"reasoning_effort":"low""#, Some(75));
        assert_eq!(m_omitted.anchors, m_null.anchors);
        assert_eq!(m_omitted.anchors, m_high.anchors);
        assert_eq!(m_omitted.anchors, m_med.anchors);
        assert_eq!(m_omitted.anchors, m_xhigh.anchors);
        assert_ne!(m_omitted.anchors, m_low.anchors);
        assert_ne!(m_omitted.anchors, m_max.anchors);
        assert_ne!(m_omitted.anchors, m_ctk_null_top_low.anchors, "ctk null with top-level low must not fold into default");

        // 3. Verified default_effort=Some(50) merges omitted/low/minimal and keeps "high" separate.
        let m50_omitted = mk("", Some(50));
        let m50_low = mk(r#","reasoning_effort":"low""#, Some(50));
        let m50_min = mk(r#","reasoning_effort":"minimal""#, Some(50));
        let m50_high = mk(r#","reasoning_effort":"high""#, Some(50));
        assert_eq!(m50_omitted.anchors, m50_low.anchors);
        assert_eq!(m50_omitted.anchors, m50_min.anchors);
        assert_ne!(m50_omitted.anchors, m50_high.anchors);

        // 4. Review R2-H1 regression: chat_template_kwargs.thinking=null with low vs max must
        //    remain distinct (never merged by a blanket !thinking_mode rule), and numeric 1 vs "1"
        //    must stay distinct even under default_effort=Some(1) or Some(100).
        let null_th_low = mk(r#","chat_template_kwargs":{"thinking":null},"reasoning_effort":"low""#, Some(75));
        let null_th_max = mk(r#","chat_template_kwargs":{"thinking":null},"reasoning_effort":"max""#, Some(75));
        assert_ne!(null_th_low.anchors, null_th_max.anchors);
        let num_1 = mk(r#","reasoning_effort":1"#, Some(100));
        let str_1 = mk(r#","reasoning_effort":"1""#, Some(100));
        assert_ne!(num_1.anchors, mk("", Some(100)).anchors);
        assert_ne!(str_1.anchors, mk("", Some(100)).anchors);
        assert_ne!(num_1.anchors, str_1.anchors, "numeric 1 and string \"1\" must have distinct seeds");
        let m_ctk_null_top_max = mk(r#","chat_template_kwargs":{"reasoning_effort":null},"reasoning_effort":"max""#, Some(75));
        assert_eq!(m_ctk_null_top_low.anchors, m_low.anchors);
        assert_ne!(m_ctk_null_top_low.anchors, m_ctk_null_top_max.anchors);
        // Explicit thinking=false collapses effort to "off" (dsfront renders no effort line).
        let th_false_low = mk(r#","chat_template_kwargs":{"thinking":false},"reasoning_effort":"low""#, Some(75));
        let th_false_max = mk(r#","chat_template_kwargs":{"thinking":false},"reasoning_effort":"max""#, Some(75));
        assert_eq!(th_false_low.anchors, th_false_max.anchors);
    }

    #[test]
    fn in_message_text_append_and_embedded_nul_preserve_prefix_checkpoints() {
        let base = format!("prefix_doc_{}\0middle_{}", "a".repeat(20_000), "b".repeat(20_000));
        let m1 = parse_turns(&[serde_json::json!({"role": "user", "content": base})], 0);
        let m2 = parse_turns(&[serde_json::json!({"role": "user", "content": format!("{base}\nAppended question 2")})], 0);
        let matched = matched_prefix_bytes(&m1, &m2);
        assert!(matched >= 36_000, "in-message append must preserve interior 4 KiB checkpoints (got {matched})");
        // Embedded NUL escaping must not inflate canonical_prompt_bytes.
        let no_nul = "x".repeat(10_000);
        let many_nul = "\0".repeat(10_000);
        let m_plain = parse_turns(&[serde_json::json!({"role": "user", "content": no_nul})], 0);
        let m_nul = parse_turns(&[serde_json::json!({"role": "user", "content": many_nul})], 0);
        assert_eq!(m_plain.canonical_prompt_bytes, m_nul.canonical_prompt_bytes);
    }

    #[test]
    fn inline_image_full_hash_detects_non_sampled_middle_mutation_and_mutable_url_truncates() {
        // Two 20 KiB inline base64 images identical at head (2K), center (2K), and tail (2K),
        // differing ONLY at byte offset 4096 (outside legacy HMT sample windows).
        let a = vec![b'A'; 20_000];
        let mut b = a.clone();
        b[4096] = b'B';
        let sa = String::from_utf8(a).unwrap();
        let sb = String::from_utf8(b).unwrap();
        let mk_img = |d: &str| parse_turns(&[serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{d}")}},
                {"type": "text", "text": "t".repeat(10_000)}
            ]
        })], 0);
        let ma = mk_img(&sa);
        let mb = mk_img(&sb);
        assert_ne!(ma.anchors, mb.anchors, "full inline image hash must detect differences outside HMT sample windows");

        // Unverified mutable remote http(s) URL must truncate exact anchors and image rows right there,
        // keeping only exact anchors strictly BEFORE the mutable URL.
        let mut_url_req = parse_turns(&[
            serde_json::json!({"role": "system", "content": "S".repeat(10_000)}),
            serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/live.png"}},
                    {"type": "text", "text": "U".repeat(20_000)}
                ]
            }),
        ], 0);
        assert!(mut_url_req.has_mutable_image_url);
        let max_anchor_bytes = mut_url_req.anchors.iter().map(|&(_, b)| b).max().unwrap_or(0);
        assert!(max_anchor_bytes <= mut_url_req.preamble_end_bytes + 64, "mutable URL must freeze anchors before post-URL text");
        assert!(mut_url_req.anchor_images.iter().all(|c| c.rows == 0), "mutable URL must credit 0 exact image rows");

        // Review Code R1 M5: caller-supplied `image_key`/`fingerprint`/`key` on a remote URL does NOT
        // prove immutability of fetched bytes and MUST still truncate exact anchors & row credit!
        for caller_field in ["image_key", "fingerprint", "key"] {
            let keyed_url = parse_turns(&[
                serde_json::json!({"role": "system", "content": "S".repeat(10_000)}),
                serde_json::json!({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/live.png"}, caller_field: "caller-v1"},
                        {"type": "text", "text": "U".repeat(20_000)}
                    ]
                }),
            ], 0);
            assert!(keyed_url.has_mutable_image_url, "{caller_field} must not disable mutable-URL truncation");
            let max_b = keyed_url.anchors.iter().map(|&(_, b)| b).max().unwrap_or(0);
            assert!(max_b <= keyed_url.preamble_end_bytes + 64, "{caller_field} leaked post-URL anchor ({max_b})");
            assert!(keyed_url.anchor_images.iter().all(|c| c.rows == 0), "{caller_field} leaked exact image rows");
        }
    }

    #[test]
    fn protocol_parity_response_format_anthropic_thinking_document_and_folded_reasoning() {
        // 1. response_format changes anchors and marks has_enabled_tools=true.
        let base_oai = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "u".repeat(5000)}]
        })).unwrap();
        let rf_oai = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "u".repeat(5000)}]
        })).unwrap();
        let m_base = parse_and_normalize(&chunked(&base_oai, 0), OPENAI_CHAT_PATHS[0], None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        let m_rf = parse_and_normalize(&chunked(&rf_oai, 0), OPENAI_CHAT_PATHS[0], None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap();
        assert_ne!(m_base.anchors, m_rf.anchors);
        assert!(m_rf.has_enabled_tools);

        // 2. Anthropic thinking.signature & redacted_thinking ignored; Base64 PDF document NOT prompt_lossy.
        let mk_anth = |sig: &str, with_redacted: bool| {
            let mut content = vec![serde_json::json!({"type": "thinking", "thinking": "step 1", "signature": sig})];
            if with_redacted {
                content.push(serde_json::json!({"type": "redacted_thinking", "data": "secret"}));
            }
            content.push(serde_json::json!({"type": "text", "text": "ans"}));
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "deepseek-flash",
                "tools": [{"name": "f", "input_schema": {"type": "object"}}],
                "messages": [
                    {"role": "user", "content": [
                        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "A".repeat(40_000)}},
                        {"type": "text", "text": "u".repeat(5000)}
                    ]},
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "next"}
                ]
            })).unwrap();
            parse_and_normalize(&chunked(&body, 0), ANTHROPIC_MSG_PATHS[0], None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap()
        };
        let a1 = mk_anth("sig_v1", false);
        let a2 = mk_anth("sig_v2", true);
        assert_eq!(a1.anchors, a2.anchors, "thinking signature and redacted_thinking must not split anchors");
        assert!(!a1.canonical_prompt_lossy, "Base64 PDF document must not mark canonical_prompt_lossy");

        // 3. OpenAI `reasoning_content` and `reasoning` alias are both hashed cleanly (not skipped as lossy).
        let mk_rc = |field: &str, tail: &str| {
            let rc = format!("{}{}", "r".repeat(40_000), tail);
            let mut asst = serde_json::Map::new();
            asst.insert("role".into(), serde_json::json!("assistant"));
            asst.insert("content".into(), serde_json::json!(""));
            asst.insert(field.into(), serde_json::json!(rc));
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "deepseek-flash",
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "user", "content": "q"},
                    Value::Object(asst),
                    {"role": "user", "content": "next"}
                ]
            })).unwrap();
            parse_and_normalize(&chunked(&body, 0), OPENAI_CHAT_PATHS[0], None, &NormalizeOptions::default(), &AtomicBool::new(false), far()).unwrap()
        };
        let r1 = mk_rc("reasoning_content", "AAA");
        let r2 = mk_rc("reasoning_content", "BBB");
        let r_alias = mk_rc("reasoning", "AAA");
        assert!(!r1.canonical_prompt_lossy);
        assert!(!r_alias.canonical_prompt_lossy);
        assert_eq!(r1.anchors, r_alias.anchors, "OpenAI reasoning alias must match reasoning_content anchors");
        assert_ne!(r1.anchors, r2.anchors, "distinct reasoning_content must not collide");
    }

    #[test]
    fn vision_policy_validation_signature_need_permits_and_body_est() {
        let base_pol = || VisionPolicy {
            max_body_bytes: 256 * 1024 * 1024,
            max_inflight_body_bytes: 512 * 1024 * 1024,
            max_context: 131_072,
            tokenize_threads: 4,
            max_tok_cache_bytes: 4 * 1024 * 1024,
            encoding: "v41_1017".to_string(),
            max_images: 64,
            pin_head: 2,
            batch: 16,
            put_batch: 8,
            encoder_max_images: Some(16),
            encoder_max_bytes: Some(128 * 1024 * 1024),
            permits_total: 32,
            permits_available: 32,
            permits_rows_only: false,
            release_at_end: false,
            release_delay_ms: 0,
            queue_timeout_ms: 30_000,
            effective_tool_choice_mode: "enforce".to_string(),
            effective_response_format_mode: "enforce".to_string(),
            default_thinking: true,
            anthropic_enabled: true,
            anthropic_map_claude: true,
            anthropic_keep_attribution: true,
            model_set_hash: 0xdead_beef_cafe_babe,
        };

        let p = base_pol();
        assert!(p.is_valid());
        let mut p_v41 = base_pol();
        p_v41.encoding = "v41".to_string();
        assert!(p_v41.is_valid());
        assert!(!p.same_admission_signature(&p_v41));

        // Invalid policy checks (`DESIGN.md §2.2 (C) #4.5`)
        for mutate in [
            Box::new(|x: &mut VisionPolicy| x.encoding = "v40".into()) as Box<dyn Fn(&mut VisionPolicy)>,
            Box::new(|x| x.effective_tool_choice_mode = "bogus".into()),
            Box::new(|x| x.effective_response_format_mode = "bogus".into()),
            Box::new(|x| x.max_images = 0),
            Box::new(|x| x.put_batch = 0),
            Box::new(|x| x.batch = 0),
            Box::new(|x| x.encoder_max_images = None),
            Box::new(|x| x.encoder_max_images = Some(7)), // < put_batch (8)
            Box::new(|x| x.encoder_max_bytes = None),
            Box::new(|x| x.encoder_max_bytes = Some(0)),
        ] {
            let mut bad = base_pol();
            mutate(&mut bad);
            assert!(!bad.is_valid(), "expected invalid policy: {bad:?}");
        }

        // Live permit counters MUST NOT break admission signature equality.
        let mut p_perm = base_pol();
        p_perm.permits_total = 64;
        p_perm.permits_available = 3;
        assert!(p.same_admission_signature(&p_perm));

        // Zero-budget-safe `need_permits`: never panics on `permits_total == 0 && !permits_rows_only`!
        let mut zero_p = base_pol();
        zero_p.permits_total = 0;
        zero_p.permits_rows_only = false;
        assert_eq!(zero_p.need_permits(17), 0);
        assert_eq!(zero_p.need_permits(0), 0);

        let mut rows_only_p = base_pol();
        rows_only_p.permits_rows_only = true;
        rows_only_p.put_batch = 8;
        rows_only_p.permits_total = 32;
        assert_eq!(rows_only_p.need_permits(17), 8);
        assert_eq!(rows_only_p.need_permits(5), 5);
        assert_eq!(p.need_permits(17), 17);
        assert_eq!(p.need_permits(99), 32);

        // `body_est` provable upper bound: 2*B + max_tok_cache_bytes + prompt_upper*(4+72+out_mult) + 8800*I
        assert_eq!(
            p.body_est(1_000_000, 17),
            2_000_000 + 4 * 1024 * 1024 + FRONTEND_MAX_PROMPT_TEXT_BYTES * (4 + 72 + 12) + 17 * 8800
        );
        // Single-threaded 2 MiB prompt + 1 small image (`Review Router Pre-Freeze M1`):
        // must strictly exceed frontend's `out_bytes` (`2 MiB * 8 = 16 MiB`) and worst-case `tok_workspace_bytes`!
        let mut p_st = base_pol();
        p_st.tokenize_threads = 1;
        assert_eq!(
            p_st.body_est(2 * 1024 * 1024, 1),
            4 * 1024 * 1024 + 4 * 1024 * 1024 + FRONTEND_MAX_PROMPT_TEXT_BYTES * (4 + 72 + 8) + 8800
        );
        assert!(p_st.body_est(2 * 1024 * 1024, 1) > 16 * 1024 * 1024);

        // Bounded JSON parsing (`<= VISION_PROBE_MAX_BYTES`)
        let payload = VisionHealthPayload {
            vision_cost_v1: true,
            frontend_instance_id: 0x1234_5678_9abc_def0,
            chunked_vision: true,
            vision_active_imgs: 8,
            vision_queued_imgs: 9,
            vision_pre_permit_imgs: 0,
            http_body_prep_reqs: 1,
            vision_all_idle: false,
            body_mandatory_inflight_bytes: 12_345,
            ewma_vision_encode_us_per_img: Some(420_000),
            encoder_timeout_degraded: false,
            encoder_id: None,
            vision_policy: p,
        };
        let bytes = serde_json::to_vec(&payload).unwrap();
        assert!(bytes.len() <= 1536, "compact payload len {}", bytes.len());
        assert_eq!(parse_vision_health_payload(&bytes), Some(payload));
        let oversized = vec![b' '; VISION_PROBE_MAX_BYTES + 1];
        assert!(parse_vision_health_payload(&oversized).is_none());
    }

    #[test]
    fn render_proof_budget_exhaustion_keeps_wave1_non_lossy() {
        // Review Surface B Redesign-R2 M1: exhausting `render_extra_budget` (65_536) inside a
        // historical tool call's native arguments MUST invalidate ONLY Wave 2 strict proofs
        // (`anchor_strict_proofs` all `None`, `total_rendered_tokens_upper == Some(u64::MAX)`),
        // leaving Wave 1 `canonical_prompt_lossy == false` intact.
        let mut arr = String::from("[");
        for i in 0..24_000 {
            if i > 0 {
                arr.push(',');
            }
            arr.push('1');
        }
        arr.push(']');
        let body = format!(
            r#"{{"model":"deepseek-flash","messages":[{{"role":"user","content":"{}"}},{{"role":"assistant","content":null,"tool_calls":[{{"id":"tc1","type":"function","function":{{"name":"fn1","arguments":{{"nums":{arr}}}}}}}]}},{{"role":"user","content":"done"}}]}}"#,
            "u".repeat(5_000)
        );
        let parsed = parse_and_normalize(
            &chunked(body.as_bytes(), 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(
            !parsed.canonical_prompt_lossy,
            "Wave 2 render-proof budget exhaustion MUST NOT flip Wave 1 canonical_prompt_lossy"
        );
        assert!(
            !parsed.anchors.is_empty(),
            "Wave 1 anchors must still be produced normally"
        );
        assert_eq!(parsed.total_rendered_tokens_upper, Some(u64::MAX));
        assert!(
            parsed.anchor_strict_proofs.iter().all(Option::is_none),
            "Wave 2 strict proofs must fail closed when render_extra_budget is exhausted"
        );
    }

    #[test]
    fn wide_render_walker_enforces_budget_without_child_vec_explosion() {
        // Review Surface B Redesign-R3 M3: a wide 120_000-element top-level `tools` array and
        // tool-call argument array MUST be walked with O(depth) iterator frames (never pushing
        // all 120_000 children into a scratch Vec before checking the node budget), stopping
        // immediately on budget exhaustion in all three render walkers.
        let mut wide = String::from("[");
        for i in 0..120_000 {
            if i > 0 {
                wide.push(',');
            }
            wide.push('0');
        }
        wide.push(']');
        let body = format!(
            r#"{{"model":"deepseek-flash","tools":[{{"type":"function","function":{{"name":"f","parameters":{{"enum":{wide}}}}}}}],"messages":[{{"role":"user","content":"{}"}},{{"role":"assistant","content":null,"tool_calls":[{{"id":"t1","type":"function","function":{{"name":"f","arguments":{{"xs":{wide}}}}}}}]}},{{"role":"user","content":"hi"}}]}}"#,
            "p".repeat(5_000)
        );
        let cb = chunked(body.as_bytes(), 0);
        let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let CompactVal::Object(root) = doc.root else {
            panic!("expected object root");
        };
        let tools_val = doc.arena.obj_get(&root, b"tools").unwrap();
        let fb = cb.len() as u64;
        let t0 = Instant::now();
        let mut b1 = 16usize;
        assert_eq!(compact_val_json_bytes_upper(&doc.arena, tools_val, fb, &mut b1), fb);
        assert_eq!(b1, 0);
        let mut b2 = 16usize;
        assert_eq!(count_val_param_bound(&doc.arena, &cb, tools_val, &mut b2), fb + 1);
        assert_eq!(b2, 0);
        let mut b3 = 16usize;
        assert_eq!(count_val_exp_bound(&doc.arena, &cb, tools_val, &mut b3), fb);
        assert_eq!(b3, 0);
        assert!(t0.elapsed() < Duration::from_millis(50), "tiny-budget O(depth) walks took {:?}", t0.elapsed());

        let parsed = parse_and_normalize(
            &cb,
            "/v1/chat/completions",
            None,
            &NormalizeOptions {
                force_large_budget: true,
                ..NormalizeOptions::default()
            },
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(parsed.parse_error.is_none());
        assert_eq!(parsed.total_rendered_tokens_upper, Some(u64::MAX));
        assert!(parsed.anchor_strict_proofs.iter().all(Option::is_none));
    }

    #[test]
    fn anthropic_in_messages_system_with_tools_suppresses_strict_proofs_preserving_wave1() {
        // Review Indep High #1: when Anthropic omits top-level `system` and puts a leading
        // `role="system"` message inside `messages` alongside large `tools`, `dsfront` renders
        // that leading system text BEFORE tools whereas Wave 1 hashes `TOOLS:` first. Wave 2
        // strict proofs MUST be suppressed (`None`, `total_rendered_tokens_upper == Some(u64::MAX)`)
        // so differing leading system prompts can NEVER credit uncached tool bytes!
        let big_desc = "d".repeat(8_000);
        let mk = |sys_txt: &str| {
            format!(
                r#"{{"model":"deepseek-flash","max_tokens":128,"tools":[{{"name":"t1","description":"{big_desc}","input_schema":{{"type":"object","properties":{{"a":{{"type":"string"}}}}}}}}],"messages":[{{"role":"system","content":"{sys_txt}"}},{{"role":"user","content":"hello"}}]}}"#
            )
        };
        let a = parse_and_normalize(
            &chunked(mk("SYSTEM ALPHA").as_bytes(), 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        let b = parse_and_normalize(
            &chunked(mk("SYSTEM BETA").as_bytes(), 0),
            "/v1/messages",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(!a.canonical_prompt_lossy && !b.canonical_prompt_lossy);
        assert!(!a.anchors.is_empty() && !b.anchors.is_empty(), "Wave 1 anchors preserved");
        assert_eq!(a.total_rendered_tokens_upper, Some(u64::MAX));
        assert_eq!(b.total_rendered_tokens_upper, Some(u64::MAX));
        assert!(a.anchor_strict_proofs.iter().all(Option::is_none));
        assert!(b.anchor_strict_proofs.iter().all(Option::is_none));
    }

    #[test]
    fn anchor_checkpoint_vec_growth_charges_parse_credit_hook() {
        // Review Indep Medium #4: pushing many message-boundary checkpoints MUST invoke the
        // host-credit callback before growing `AnchorBuilder::anchors` and fail closed with
        // `HostCreditUnavailable` when credit is capped below checkpoint peak!
        let mut msgs = Vec::with_capacity(200);
        for i in 0..200 {
            msgs.push(serde_json::json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("m{i}"),
            }));
        }
        let body = serde_json::to_vec(&serde_json::json!({"model": "deepseek-flash", "messages": msgs})).unwrap();
        let cb = chunked(&body, 0);
        let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let base = doc.arena.allocated_bytes();
        let mut peak_seen = 0usize;
        let mut ok_credit = |needed: usize| {
            peak_seen = peak_seen.max(needed);
            true
        };
        let _ = normalize_request_meta_until_with_credit(
            "/v1/chat/completions",
            &doc,
            &cb,
            None,
            &NormalizeOptions::default(),
            &mut ok_credit,
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(
            peak_seen > base + 8_192,
            "checkpoint Vec growth MUST charge host-credit beyond base arena (base={base}, peak_seen={peak_seen})"
        );
        // Now cap credit tightly right above base arena -> MUST fail closed with HostCreditUnavailable!
        let cap = base + 2_048;
        let mut tight_credit = |needed: usize| needed <= cap;
        let err = normalize_request_meta_until_with_credit(
            "/v1/chat/completions",
            &doc,
            &cb,
            None,
            &NormalizeOptions::default(),
            &mut tight_credit,
            &AtomicBool::new(false),
            far(),
        )
        .unwrap_err();
        assert_eq!(err, FoldError::HostCreditUnavailable);
    }

    #[test]
    fn strict_last_user_scan_does_not_steal_wave1_body_budget() {
        // Review Indep Medium #3: a history near the default `BODY_NODES_SMALL` (8_192) limit MUST
        // produce non-lossy Wave 1 anchors because the strict last-user scan uses its own budget
        // instead of consuming `body_b`.
        let mut msgs = Vec::with_capacity(1_800);
        for i in 0..1_800 {
            msgs.push(serde_json::json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("t{i}"),
            }));
        }
        let body = serde_json::to_vec(&serde_json::json!({"model": "deepseek-flash", "messages": msgs})).unwrap();
        let parsed = parse_and_normalize(
            &chunked(&body, 0),
            "/v1/chat/completions",
            None,
            &NormalizeOptions::default(),
            &AtomicBool::new(false),
            far(),
        )
        .unwrap();
        assert!(
            !parsed.canonical_prompt_lossy,
            "strict last-user scan MUST NOT exhaust Wave 1 body_b on a valid 1800-message history"
        );
    }

    #[test]
    fn final_truncation_checkpoint_credit_rejection_is_propagated() {
        // Review Indep3 Medium #1 + Indep4 Medium #1: single-pass `build_request_anchors` test
        // that deterministically isolates ONLY the post-`\x1eTRUNC` `end_boundary()` checkpoint!
        // 16 short messages fill initial `anchors` capacity 16 (`total_calls == 1`). The 17th
        // message contains 2,200 empty `{"type":"text"}` blocks (~35 KiB <= 64 KiB inline limit,
        // > 4,096 nodes, emitting < 4 KiB bytes so ZERO block checkpoints fire inside the loop),
        // exhausting `body_b` (`body_truncated == true`) with `anchors.len() == 16`. Therefore the
        // ONLY 2nd credit call (`16 -> 32`) is the final `\x1eTRUNC` + `end_boundary()` checkpoint
        // right before `builder.finish()`! Rejecting ONLY call #2 MUST return `HostCreditUnavailable`.
        let mut msgs = Vec::with_capacity(19);
        for i in 0..18 {
            msgs.push(serde_json::json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("m{i}"),
            }));
        }
        let empty_blocks: Vec<serde_json::Value> = (0..2_200)
            .map(|_| serde_json::json!({"type": "text"}))
            .collect();
        msgs.push(serde_json::json!({
            "role": "user",
            "content": empty_blocks,
        }));
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "deepseek-flash",
            "messages": msgs,
        }))
        .unwrap();
        assert!(body.len() <= INLINE_PARSE_MAX_BYTES, "body must stay inside single-pass inline budget");
        let cb = chunked(&body, 0);
        let doc = parse_chunked_body(&cb, &AtomicBool::new(false), far()).unwrap();
        let CompactVal::Object(root) = doc.root else {
            panic!("expected root object");
        };
        let meta = RouteMeta::new("/v1/chat/completions");
        let ctx = Ctx { arena: &doc.arena, body: &cb };
        let cancel = AtomicBool::new(false);
        let mut calls_needed: Vec<usize> = Vec::new();
        let mut count_credit = |needed: usize| {
            calls_needed.push(needed);
            true
        };
        let out_ok = build_request_anchors(
            ctx,
            &root,
            &meta,
            0,
            false,
            None,
            body.len(),
            false,
            Some(&mut count_credit),
            &cancel,
            far(),
        )
        .unwrap();
        assert!(out_ok.body_truncated, "19th message must exhaust inline body_b (single pass)");
        assert_eq!(out_ok.anchors.len(), 33, "32 pre-truncation checkpoints + 1 final TRUNC checkpoint");
        let total_calls = calls_needed.len();
        let final_needed = *calls_needed.last().expect("at least one credit call");
        let max_before_final = calls_needed[..total_calls - 1].iter().copied().max().unwrap_or(0);
        assert!(
            final_needed > max_before_final,
            "final call ({final_needed}) must be the unique peak from the 32->64 TRUNC checkpoint growth (prev max={max_before_final})"
        );

        let mut seen = 0usize;
        let mut reject_only_trunc_checkpoint = |needed: usize| {
            seen += 1;
            if seen == total_calls {
                assert_eq!(needed, final_needed);
                false
            } else {
                true
            }
        };
        let Err(err) = build_request_anchors(
            ctx,
            &root,
            &meta,
            0,
            false,
            None,
            body.len(),
            false,
            Some(&mut reject_only_trunc_checkpoint),
            &cancel,
            far(),
        ) else {
            panic!("credit rejection on final TRUNC checkpoint MUST propagate HostCreditUnavailable");
        };
        assert_eq!(
            err,
            FoldError::HostCreditUnavailable,
            "credit rejection on final TRUNC checkpoint MUST propagate HostCreditUnavailable"
        );
        assert_eq!(seen, total_calls);
    }

    #[test]
    fn mcp_tool_param_key_shuffle_matches_anchors_and_toolsearch_mutation_diverges() {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let pad = "a".repeat(2048);
        let parse_anchors = |path: &str, raw: &str| {
            let cb = ChunkedBody::from_bytes(raw.as_bytes().to_vec().into());
            let doc = parse_chunked_body(&cb, &cancel, dl).unwrap();
            let mut m = normalize_request_meta(path, &doc, &cb, None, &NormalizeOptions::default());
            (m.take_routing_anchors(), m.canonical_prompt_bytes, m.canonical_prompt_lossy)
        };
        let oa_2131 = format!(
            r#"{{"model":"ds","tools":[{{"type":"function","function":{{"name":"mcp__computer-use__app_menu","description":"List menu","parameters":{{"type":"object","required":["app","path"],"properties":{{"path":{{"type":"string","description":"Menu path"}},"app":{{"type":"string","description":"App name"}}}}}}}}}},{{"type":"function","function":{{"name":"ToolSearch","description":"Tools: mcp__agent-mail","parameters":{{"type":"object"}}}}}}],"messages":[{{"role":"user","content":"{pad}"}}]}}"#
        );
        let oa_2143 = format!(
            r#"{{"model":"ds","tools":[{{"type":"function","function":{{"name":"mcp__computer-use__app_menu","description":"List menu","parameters":{{"required":["app","path"],"type":"object","properties":{{"app":{{"description":"App name","type":"string"}},"path":{{"description":"Menu path","type":"string"}}}}}}}}}},{{"type":"function","function":{{"name":"ToolSearch","description":"Tools: mcp__agent-mail","parameters":{{"type":"object"}}}}}}],"messages":[{{"role":"user","content":"{pad}"}}]}}"#
        );
        let oa_1862 = oa_2131.replace("mcp__agent-mail", "mcp__sheetagent");
        let oa_req_reordered = oa_2131.replace(r#"["app","path"]"#, r#"["path","app"]"#);
        let (a1, b1, l1) = parse_anchors("/v1/chat/completions", &oa_2131);
        let (a2, b2, l2) = parse_anchors("/v1/chat/completions", &oa_2143);
        let (a3, _, _) = parse_anchors("/v1/chat/completions", &oa_1862);
        let (a4, _, _) = parse_anchors("/v1/chat/completions", &oa_req_reordered);
        assert!(!l1 && !l2);
        assert_eq!(a1.lookup(), a2.lookup(), "OpenAI shuffled MCP tool parameter keys must match anchors");
        assert_eq!(b1, b2);
        assert_ne!(a1.lookup(), a3.lookup(), "ToolSearch description mutation must diverge anchors");
        assert_ne!(a1.lookup(), a4.lookup(), "required array reordering must diverge anchors");
        // Anthropic input_schema parity
        let an_a = format!(
            r#"{{"model":"ds","max_tokens":16,"tools":[{{"name":"mcp__computer-use__app_menu","description":"List menu","input_schema":{{"type":"object","required":["app","path"],"properties":{{"path":{{"type":"string"}},"app":{{"type":"string"}}}}}}}}],"messages":[{{"role":"user","content":"{pad}"}}]}}"#
        );
        let an_b = format!(
            r#"{{"model":"ds","max_tokens":16,"tools":[{{"name":"mcp__computer-use__app_menu","description":"List menu","input_schema":{{"required":["app","path"],"type":"object","properties":{{"app":{{"type":"string"}},"path":{{"type":"string"}}}}}}}}],"messages":[{{"role":"user","content":"{pad}"}}]}}"#
        );
        let (aa, ba, _) = parse_anchors("/v1/messages", &an_a);
        let (ab, bb, _) = parse_anchors("/v1/messages", &an_b);
        assert_eq!(aa.lookup(), ab.lookup(), "Anthropic shuffled input_schema keys must match anchors");
        assert_eq!(ba, bb);
    }

    #[test]
    fn spool_img_hashes_validate_strict_base64_detect_mid_mutation_and_cap_128() {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let parse_body = |path: &str, raw: &[u8]| {
            let cb = ChunkedBody::from_bytes(raw.to_vec().into());
            let doc = parse_chunked_body(&cb, &cancel, dl).unwrap();
            normalize_request_meta(path, &doc, &cb, None, &NormalizeOptions::default())
        };
        let b64_encode = |bytes: &[u8]| -> String {
            const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(ALPHA[((n >> 18) & 63) as usize] as char);
                out.push(ALPHA[((n >> 12) & 63) as usize] as char);
                out.push(if chunk.len() > 1 { ALPHA[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { ALPHA[(n & 63) as usize] as char } else { '=' });
            }
            out
        };

        // 1. Strict base64 invariance across JSON escaping (`\/`), split TCP chunks, and middle-byte mutation.
        let mut raw_img_a = vec![0x42u8; 16_384];
        let mut raw_img_b = raw_img_a.clone();
        raw_img_b[8192] ^= 0x55; // middle byte diff outside HMT sample windows
        let b64_a = b64_encode(&raw_img_a);
        let b64_b = b64_encode(&raw_img_b);
        let b64_a_escaped = b64_a.replace('/', "\\/");
        let mk_openai = |payload: &str| {
            format!(
                r#"{{"model":"ds","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{payload}"}}}},{{"type":"text","text":"{}"}}]}}]}}"#,
                "p".repeat(4096)
            )
        };
        let s_a = mk_openai(&b64_a);
        let s_a_esc = mk_openai(&b64_a_escaped);
        let s_b = mk_openai(&b64_b);
        let ma = parse_body("/v1/chat/completions", s_a.as_bytes());
        let ma_esc = parse_body("/v1/chat/completions", s_a_esc.as_bytes());
        let mb = parse_body("/v1/chat/completions", s_b.as_bytes());

        // Split across tiny chunks to verify streaming decoder boundary invariance.
        let cb_split = ChunkedBody::from_chunks(
            s_a.as_bytes().chunks(7).map(|c| c.to_vec().into()).collect(),
        );
        let doc_split = parse_chunked_body(&cb_split, &cancel, dl).unwrap();
        let ma_split = normalize_request_meta("/v1/chat/completions", &doc_split, &cb_split, None, &NormalizeOptions::default());

        assert_eq!(ma.spool_img_hashes.len(), 1);
        assert_eq!(
            ma.spool_img_hashes[0],
            crate::crypto::blake2b_16(&raw_img_a),
            "spool hash must equal raw decoded BLAKE2b-128"
        );
        assert_eq!(ma.spool_img_hashes, ma_esc.spool_img_hashes, "JSON escaping must produce identical decoded hash");
        assert_eq!(ma.spool_img_hashes, ma_split.spool_img_hashes, "chunk splitting must not alter decoded hash");
        assert_ne!(ma.spool_img_hashes, mb.spool_img_hashes, "middle-byte mutation must produce distinct BLAKE2b-128");
        assert!(!ma.anchors.is_empty(), "prefix anchors must remain populated");

        // Also test unpadded length 1 mod 4 and padding with non-zero trailing bits or whitespace/url-safe rejected.
        let mut s_non_b64_raw = Vec::new();
        raw_img_a.resize(16_385, 0);
        s_non_b64_raw.extend_from_slice(&raw_img_a);
        for bad_b64 in [
            "QUJD RA==", // whitespace inside base64
            "QUJD-A==", // url-safe '-' rejected
            "QUJDA===", // 3 padding bytes invalid
            "QUJD=Q==", // '=' before end invalid
            "QUJDA",    // length % 4 == 1 invalid
            "Zh==",     // non-zero unused bits in '==' padded quartet (canonical is "Zg==")
            "Zm9=",     // non-zero unused bits in '=' padded quartet (canonical is "Zm8=")
        ] {
            let bad_s = mk_openai(bad_b64);
            let m_bad = parse_body("/v1/chat/completions", bad_s.as_bytes());
            assert!(
                m_bad.spool_img_hashes.is_empty(),
                "invalid base64 `{bad_b64}` must be rejected from spool_img_hashes"
            );
            // Also verify split across chunk boundaries (1-byte chunks around final quartet).
            let cb_bad_split = ChunkedBody::from_chunks(
                bad_s.as_bytes().chunks(3).map(|c| c.to_vec().into()).collect(),
            );
            let doc_bad_split = parse_chunked_body(&cb_bad_split, &cancel, dl).unwrap();
            let m_bad_split = normalize_request_meta(
                "/v1/chat/completions",
                &doc_bad_split,
                &cb_bad_split,
                None,
                &NormalizeOptions::default(),
            );
            assert!(
                m_bad_split.spool_img_hashes.is_empty(),
                "split invalid base64 `{bad_b64}` must be rejected from spool_img_hashes"
            );
        }

        // 2. Anthropic active image block + dedup + cap 128 across 140 unique images (with 10 duplicates).
        let mut content_items = Vec::new();
        for i in 0..150u16 {
            let unique_id = if i >= 140 { i - 140 } else { i };
            let raw = format!("img-payload-{unique_id:04}-{}", "z".repeat(40));
            let b64 = b64_encode(raw.as_bytes());
            content_items.push(serde_json::json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64}
            }));
        }
        let anth_body = serde_json::json!({
            "model": "ds",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": content_items}]
        });
        let anth_bytes = serde_json::to_vec(&anth_body).unwrap();
        let m_anth = parse_body("/v1/messages", &anth_bytes);
        assert_eq!(m_anth.spool_img_hashes.len(), MAX_SPOOL_IMG_HASHES);
        let first_expected = crate::crypto::blake2b_16(
            format!("img-payload-0000-{}", "z".repeat(40)).as_bytes(),
        );
        assert_eq!(m_anth.spool_img_hashes[0], first_expected);

        // 3. VisionHealthPayload optional encoder_id & alias encoder_identity parsing.
        let base_vp = VisionHealthPayload {
            vision_cost_v1: true,
            frontend_instance_id: 1,
            chunked_vision: true,
            vision_active_imgs: 0,
            vision_queued_imgs: 0,
            vision_pre_permit_imgs: 0,
            http_body_prep_reqs: 0,
            vision_all_idle: true,
            body_mandatory_inflight_bytes: 0,
            ewma_vision_encode_us_per_img: None,
            encoder_timeout_degraded: false,
            encoder_id: None,
            vision_policy: VisionPolicy {
                max_body_bytes: 16 * 1024 * 1024,
                max_inflight_body_bytes: 64 * 1024 * 1024,
                max_context: 131_072,
                tokenize_threads: 4,
                max_tok_cache_bytes: 4 * 1024 * 1024,
                encoding: "v4".into(),
                max_images: 128,
                pin_head: 0,
                batch: 16,
                put_batch: 8,
                encoder_max_images: Some(128),
                encoder_max_bytes: Some(128 * 1024 * 1024),
                permits_total: 16,
                permits_available: 16,
                permits_rows_only: true,
                release_at_end: false,
                release_delay_ms: 0,
                queue_timeout_ms: 30_000,
                effective_tool_choice_mode: "enforce".into(),
                effective_response_format_mode: "enforce".into(),
                default_thinking: true,
                anthropic_enabled: true,
                anthropic_map_claude: true,
                anthropic_keep_attribution: true,
                model_set_hash: 1,
            },
        };
        let mut v_enc_id = serde_json::to_value(&base_vp).unwrap();
        v_enc_id["encoder_id"] = serde_json::json!("enc-v2-hash");
        let vp1: VisionHealthPayload = serde_json::from_value(v_enc_id).unwrap();
        assert_eq!(vp1.encoder_id.as_deref(), Some("enc-v2-hash"));

        let mut v_enc_alias = serde_json::to_value(&base_vp).unwrap();
        v_enc_alias["encoder_identity"] = serde_json::json!("enc-alias");
        let vp2: VisionHealthPayload = serde_json::from_value(v_enc_alias).unwrap();
        assert_eq!(vp2.encoder_id.as_deref(), Some("enc-alias"));

        let vp3 = parse_vision_health_payload(&serde_json::to_vec(&base_vp).unwrap()).unwrap();
        assert_eq!(vp3.encoder_id, None);
    }

    #[test]
    fn model_scan_preserves_252_to_256_byte_base_with_nsfw_and_rejects_257() {
        assert_eq!(MAX_MODEL_BASE_BYTES, 256);
        assert_eq!(NSFW_SUFFIX, ":nsfw");
        assert_eq!(MAX_MODEL_WIRE_BYTES, 261);

        for base_len in 252..=256 {
            let base = "a".repeat(base_len);
            let wire = format!("{base}:nsfw");
            let wire_json = serde_json::to_string(&wire).unwrap();

            // OpenAI protocol: full 257..=261 wire string preserved before stripping `:nsfw`.
            let oa = meta_of("/v1/chat/completions", &wire_json, "");
            assert!(!oa.rdp_invalid, "oai base_len={base_len} must be valid: {}", oa.rdp_error_msg);
            assert!(oa.is_nsfw, "oai base_len={base_len} must set is_nsfw");
            assert_eq!(oa.effective_lambda, 1.0);
            assert_eq!(oa.model, wire);
            assert_eq!(oa.base_model, base);

            // Anthropic protocol (both bare `:nsfw` and `:nsfw[1m]`):
            let an = meta_of("/v1/messages", &wire_json, "");
            assert!(!an.rdp_invalid, "anth base_len={base_len} must be valid: {}", an.rdp_error_msg);
            assert!(an.is_nsfw, "anth base_len={base_len} must set is_nsfw");
            assert_eq!(an.effective_lambda, 1.0);
            assert_eq!(an.model, wire);
            assert_eq!(an.base_model, base);

            let wire_1m = format!("{base}:nsfw[1m]");
            let wire_1m_json = serde_json::to_string(&wire_1m).unwrap();
            let an_1m = meta_of("/v1/messages", &wire_1m_json, "");
            assert!(!an_1m.rdp_invalid, "anth[1m] base_len={base_len} must be valid");
            assert!(an_1m.is_nsfw);
            assert_eq!(an_1m.effective_lambda, 1.0);
            assert_eq!(an_1m.model, wire);
            assert_eq!(an_1m.base_model, base);
        }

        // Base length 257 MUST be rejected on BOTH protocols (plain AND with `:nsfw`)!
        let bad_base = "a".repeat(257);
        for wire in [bad_base.clone(), format!("{bad_base}:nsfw")] {
            let wire_json = serde_json::to_string(&wire).unwrap();
            let oa_bad = meta_of("/v1/chat/completions", &wire_json, "");
            assert!(oa_bad.rdp_invalid, "oai 257-byte base must be rejected");
            let an_bad = meta_of("/v1/messages", &wire_json, "");
            assert!(an_bad.rdp_invalid, "anth 257-byte base must be rejected");
        }
    }

    #[test]
    fn parse_vision_health_response_handles_readiness_only_and_detailed_schemas() {
        // 1. Native mode (`front/src/xs_contract.rs`)
        let native_body = br#"{"status":"ok","ready":true,"vision_enabled":true,"external_vision":false,"mode":"native","generation":0}"#;
        let native = parse_vision_health_response(native_body).unwrap();
        assert_eq!(
            native,
            VisionHealthResponse::ReadinessOnly(VisionReadinessPayload {
                status: "ok".into(),
                ready: true,
                vision_enabled: true,
                external_vision: false,
                mode: "native".into(),
                generation: 0,
                model_id: None,
                error: None,
            })
        );
        if let VisionHealthResponse::ReadinessOnly(r) = native {
            assert!(r.is_available());
        }

        // 2. External mode (`front/src/external_vision.rs` uses "external_spool"; also accept "external")
        let ext_spool_body = br#"{"status":"ok","ready":true,"vision_enabled":true,"external_vision":true,"mode":"external_spool","generation":3,"model_id":"pico-vision/v1:ViT-1214@gb10"}"#;
        let ext_spool = parse_vision_health_response(ext_spool_body).unwrap();
        match ext_spool {
            VisionHealthResponse::ReadinessOnly(r) => {
                assert!(r.is_available());
                assert!(r.external_vision);
                assert_eq!(r.mode, "external_spool");
                assert_eq!(r.generation, 3);
                assert_eq!(r.model_id.as_deref(), Some("pico-vision/v1:ViT-1214@gb10"));
                assert_eq!(r.error, None);
            }
            other => panic!("expected ReadinessOnly, got {other:?}"),
        }
        let ext_plain_body = br#"{"status":"ok","ready":true,"vision_enabled":true,"external_vision":true,"mode":"external","generation":1}"#;
        match parse_vision_health_response(ext_plain_body).unwrap() {
            VisionHealthResponse::ReadinessOnly(r) => {
                assert!(r.is_available());
                assert_eq!(r.mode, "external");
            }
            other => panic!("expected ReadinessOnly, got {other:?}"),
        }

        // 3. Disabled mode (`mode="off"`)
        let off_body = br#"{"status":"ok","ready":false,"vision_enabled":false,"external_vision":false,"mode":"off","generation":0}"#;
        match parse_vision_health_response(off_body).unwrap() {
            VisionHealthResponse::ReadinessOnly(r) => {
                assert!(!r.is_available());
                assert!(!r.ready);
                assert!(!r.vision_enabled);
                assert_eq!(r.mode, "off");
            }
            other => panic!("expected ReadinessOnly, got {other:?}"),
        }

        // 4. Degraded external encoder (`status="error"`, `ready=false`, `error=...`)
        let deg_body = br#"{"status":"error","ready":false,"vision_enabled":true,"external_vision":true,"mode":"external_spool","generation":4,"model_id":"pico-vision/v1:ViT-1214@gb10","error":"external vision encoder unavailable"}"#;
        match parse_vision_health_response(deg_body).unwrap() {
            VisionHealthResponse::ReadinessOnly(r) => {
                assert!(!r.is_available());
                assert_eq!(r.status, "error");
                assert_eq!(r.error.as_deref(), Some("external vision encoder unavailable"));
            }
            other => panic!("expected ReadinessOnly, got {other:?}"),
        }

        // 5. Detailed `vision_cost_v1` payload continues parsing into `Detailed`
        let detailed_payload = VisionHealthPayload {
            vision_cost_v1: true,
            frontend_instance_id: 99,
            chunked_vision: true,
            vision_active_imgs: 2,
            vision_queued_imgs: 1,
            vision_pre_permit_imgs: 0,
            http_body_prep_reqs: 1,
            vision_all_idle: false,
            body_mandatory_inflight_bytes: 1024,
            ewma_vision_encode_us_per_img: Some(100_000),
            encoder_timeout_degraded: false,
            encoder_id: Some("enc-1".into()),
            vision_policy: VisionPolicy {
                max_body_bytes: 16 * 1024 * 1024,
                max_inflight_body_bytes: 64 * 1024 * 1024,
                max_context: 131_072,
                tokenize_threads: 4,
                max_tok_cache_bytes: 4 * 1024 * 1024,
                encoding: "v4".into(),
                max_images: 128,
                pin_head: 0,
                batch: 16,
                put_batch: 8,
                encoder_max_images: Some(128),
                encoder_max_bytes: Some(128 * 1024 * 1024),
                permits_total: 16,
                permits_available: 14,
                permits_rows_only: true,
                release_at_end: false,
                release_delay_ms: 0,
                queue_timeout_ms: 30_000,
                effective_tool_choice_mode: "enforce".into(),
                effective_response_format_mode: "enforce".into(),
                default_thinking: true,
                anthropic_enabled: true,
                anthropic_map_claude: true,
                anthropic_keep_attribution: true,
                model_set_hash: 7,
            },
        };
        let detailed_bytes = serde_json::to_vec(&detailed_payload).unwrap();
        assert_eq!(
            parse_vision_health_response(&detailed_bytes),
            Some(VisionHealthResponse::Detailed(detailed_payload))
        );

        // 6. Oversized, malformed, empty status/mode, or truncated payloads return None
        let oversized = vec![b' '; VISION_PROBE_MAX_BYTES + 1];
        assert!(parse_vision_health_response(&oversized).is_none());
        assert!(parse_vision_health_response(b"{}").is_none());
        assert!(parse_vision_health_response(br#"{"vision_cost_v1":true}"#).is_none());
        assert!(parse_vision_health_response(
            br#"{"status":"","ready":true,"vision_enabled":true,"mode":"native"}"#
        )
        .is_none());
        assert!(parse_vision_health_response(
            br#"{"status":"ok","ready":true,"vision_enabled":true,"mode":""}"#
        )
        .is_none());
    }
}
