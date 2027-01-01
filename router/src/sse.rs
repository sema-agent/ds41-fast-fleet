//! Incremental chunk-invariant SSE inspector (1:1 mirror of `tools/deepseek-router/sse.py`).
//!
//! Guarantees identical behavior regardless of arbitrary TCP chunk boundaries (1B, 7B, full frame):
//! - Maintains cross-chunk `pending_cr` so split `\r` + `\n` never swallows event boundaries.
//! - Enforces 64 KiB per-event cap; if ANY event overflows, sets `frame_dropped = true` which
//!   permanently suppresses publishing prefix anchors for that stream.
//! - Separates keep-alive/empty frames, substantive model output (TTFT), and clean terminal
//!   completion (`[DONE]` without error on OpenAI; `message_stop` without `error` on Anthropic).

use bytes::Bytes;
use serde_json::Value;

pub const MAX_EVENT_BUF_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireProtocol {
    OpenAi,
    Anthropic,
}

impl WireProtocol {
    fn finish_reasons(self) -> &'static [&'static str] {
        match self {
            Self::OpenAi => &["stop", "length", "tool_calls", "function_call", "content_filter"],
            Self::Anthropic => &["end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"],
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            WireProtocol::OpenAi => "openai",
            WireProtocol::Anthropic => "anthropic",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheUsage {
    Hit,
    Miss,
    #[default]
    Unknown,
}

impl CacheUsage {
    fn from_counts(cached: Option<u64>, prompt: Option<u64>, protocol: WireProtocol) -> Self {
        // Anthropic input_tokens excludes the cache-read portion.
        match cached {
            Some(n) if protocol == WireProtocol::OpenAi && prompt.is_some_and(|p| n > p) => Self::Unknown,
            Some(0) => Self::Miss,
            Some(_) => Self::Hit,
            None => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self { Self::Hit => "hit", Self::Miss => "miss", Self::Unknown => "unknown" }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheDepth {
    Miss,
    Shallow,
    Partial,
    Deep,
    Unknown,
}

impl CacheDepth {
    pub const ALL: [Self; 5] = [Self::Miss, Self::Shallow, Self::Partial, Self::Deep, Self::Unknown];

    pub fn from_counts(cached: Option<u64>, prompt: Option<u64>) -> Self {
        let (Some(cached), Some(prompt)) = (cached, prompt) else { return Self::Unknown };
        let (cached, prompt) = (u128::from(cached), u128::from(prompt));
        if prompt == 0 || cached > prompt {
            Self::Unknown
        } else if cached == 0 {
            Self::Miss
        } else if cached * 4 < prompt {
            Self::Shallow
        } else if cached * 5 < prompt * 4 {
            Self::Partial
        } else {
            Self::Deep
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Miss => "miss",
            Self::Shallow => "shallow",
            Self::Partial => "partial",
            Self::Deep => "deep",
            Self::Unknown => "unknown",
        }
    }
}

// Outer None means absent. A present invalid or overflowing counter stays unknown.
// The slab scanner and the SSE parser resolve aliases and denominators identically.
type UsageCounter = Option<Option<u64>>;

#[derive(Default, Clone, Copy)]
struct UsageFields {
    nested: UsageCounter,
    cached: UsageCounter,
    ds_hit: UsageCounter,
    read: UsageCounter,
    create: UsageCounter,
    prompt: UsageCounter,
    input: UsageCounter,
    output: UsageCounter,
    completion: UsageCounter,
}

impl UsageFields {
    fn from_value(usage: &Value) -> Self {
        let field = |path: &str| usage.pointer(path).map(Value::as_u64);
        Self {
            nested: field("/prompt_tokens_details/cached_tokens"),
            cached: field("/cached_tokens"), ds_hit: field("/prompt_cache_hit_tokens"),
            read: field("/cache_read_input_tokens"), create: field("/cache_creation_input_tokens"),
            prompt: field("/prompt_tokens"), input: field("/input_tokens"), output: None, completion: None,
        }
    }

    fn counts(self, protocol: WireProtocol) -> (Option<u64>, Option<u64>) {
        let openai_cached = self.nested.or(self.cached).or(self.ds_hit);
        let reported_cache = match protocol {
            WireProtocol::OpenAi => openai_cached.or(self.read),
            WireProtocol::Anthropic => self.read.or(openai_cached),
        };
        let cached = reported_cache.flatten();
        let prompt = match protocol {
            WireProtocol::OpenAi => self.prompt.flatten(),
            WireProtocol::Anthropic => self.input.flatten().and_then(|input| {
                input.checked_add(reported_cache.unwrap_or(Some(0))?)?
                    .checked_add(self.create.unwrap_or(Some(0))?)
            }),
        };
        (cached, prompt)
    }

    fn update(&mut self, next: Self) {
        self.nested = next.nested.or(self.nested);
        self.cached = next.cached.or(self.cached);
        self.ds_hit = next.ds_hit.or(self.ds_hit);
        self.read = next.read.or(self.read);
        self.create = next.create.or(self.create);
        self.prompt = next.prompt.or(self.prompt);
        self.input = next.input.or(self.input);
    }
}

pub struct SseStreamInspector {
    protocol: WireProtocol,
    buf: Vec<u8>,
    pending_cr: bool,
    skipping_oversized: bool,
    pub frame_dropped: bool,
    pub saw_substantive_output: bool,
    pub confirmed_first_output: bool,
    pub semantic_events: u64,
    pub estimated_cache_usage: CacheUsage,
    pub measured_cache_usage: CacheUsage,
    cache_fields: UsageFields,
    malformed_usage_frame: bool,
    invalid_finish_reason: bool,
    pub explicitly_cancelled: bool,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub saw_error: bool,
    pub saw_terminal_success: bool,
    /// `true` iff EOF arrived with an unfinished non-comment frame still buffered (or while
    /// skipping an oversized frame), so truncated trailing events after `[DONE]` / `message_stop`
    /// cannot settle credit cleanly or publish prefix anchors (Review Code R11 M4).
    pub has_incomplete_trailing_frame: bool,
}

impl SseStreamInspector {
    pub fn new(protocol: WireProtocol) -> Self {
        Self {
            protocol,
            buf: Vec::new(),
            pending_cr: false,
            skipping_oversized: false,
            frame_dropped: false,
            saw_substantive_output: false,
            confirmed_first_output: false,
            semantic_events: 0,
            estimated_cache_usage: CacheUsage::Unknown,
            measured_cache_usage: CacheUsage::Unknown,
            cache_fields: UsageFields::default(),
            malformed_usage_frame: false,
            invalid_finish_reason: false,
            explicitly_cancelled: false,
            prompt_tokens: None,
            cached_tokens: None,
            output_tokens: None,
            saw_error: false,
            saw_terminal_success: false,
            has_incomplete_trailing_frame: false,
        }
    }

    /// Feed raw chunk bytes. Returns `true` on the exact chunk where substantive output first appears.
    pub fn feed(&mut self, chunk: &[u8]) -> bool {
        if chunk.is_empty() {
            return false;
        }
        let before = self.saw_substantive_output;
        let mut normalized = Vec::with_capacity(chunk.len() + 1);
        let mut idx = 0usize;
        let n = chunk.len();
        if self.pending_cr {
            if chunk[0] == b'\n' {
                normalized.push(b'\n');
                idx = 1;
            } else {
                normalized.push(b'\n');
            }
            self.pending_cr = false;
        }
        while idx < n {
            let b = chunk[idx];
            if b == b'\r' {
                if idx + 1 < n {
                    if chunk[idx + 1] == b'\n' {
                        normalized.push(b'\n');
                        idx += 2;
                        continue;
                    }
                    normalized.push(b'\n');
                    idx += 1;
                    continue;
                }
                self.pending_cr = true;
                break;
            }
            normalized.push(b);
            idx += 1;
        }
        self.consume_normalized(&normalized);
        (!before) && self.saw_substantive_output
    }

    /// Returns `true` iff residual EOF bytes contain any non-blank, non-comment SSE line.
    fn buf_has_non_comment_frame(buf: &[u8]) -> bool {
        buf.split(|&b| b == b'\n').any(|line| {
            let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
            !trimmed.is_empty() && !trimmed.starts_with(b":")
        })
    }

    /// Flush any trailing pending CR at EOF and flag any unterminated non-comment SSE frame
    /// (Review Code R11 M4).
    pub fn finish(&mut self) {
        if self.pending_cr {
            self.pending_cr = false;
            self.consume_normalized(b"\n");
        }
        if self.skipping_oversized || Self::buf_has_non_comment_frame(&self.buf) {
            self.has_incomplete_trailing_frame = true;
        }
    }

    pub fn is_clean_terminal_eof(&self) -> bool {
        self.saw_terminal_success
            && (!self.saw_error)
            && (!self.frame_dropped)
            && (!self.has_incomplete_trailing_frame)
    }

    pub fn clean_output_sample(&self) -> Option<u64> {
        self.is_clean_protocol_terminal().then_some(self.output_tokens).flatten()
    }

    pub fn is_clean_protocol_terminal(&self) -> bool {
        self.is_clean_terminal_eof() && !self.malformed_usage_frame && !self.invalid_finish_reason
    }

    pub fn should_publish_anchors(&self) -> bool {
        self.confirmed_first_output && self.is_clean_terminal_eof()
    }

    fn find_sep(data: &[u8]) -> Option<usize> {
        let mut i = 0usize;
        while i + 1 < data.len() {
            match memchr::memchr(b'\n', &data[i..data.len() - 1]) {
                Some(rel) => {
                    let pos = i + rel;
                    if data[pos + 1] == b'\n' {
                        return Some(pos);
                    }
                    i = pos + 1;
                }
                None => return None,
            }
        }
        None
    }

    fn consume_normalized(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut pos = 0usize;
        let n = data.len();
        while pos < n {
            if self.skipping_oversized {
                let had_prev = !self.buf.is_empty();
                let prev_nl = had_prev && self.buf[self.buf.len() - 1] == b'\n';
                if prev_nl && data[pos] == b'\n' {
                    self.buf.clear();
                    self.skipping_oversized = false;
                    pos += 1;
                    continue;
                }
                if let Some(sep) = Self::find_sep(&data[pos..]) {
                    self.buf.clear();
                    self.skipping_oversized = false;
                    pos += sep + 2;
                    continue;
                }
                self.buf.clear();
                self.buf.push(data[n - 1]);
                return;
            }

            self.buf.extend_from_slice(&data[pos..]);
            pos = n;
            loop {
                match Self::find_sep(&self.buf) {
                    None => {
                        let limit_before_sep = MAX_EVENT_BUF_BYTES + usize::from(self.buf.ends_with(b"\n"));
                        if self.buf.len() > limit_before_sep {
                            let last_byte = self.buf[self.buf.len() - 1];
                            self.buf.clear();
                            self.buf.push(last_byte);
                            self.skipping_oversized = true;
                            self.frame_dropped = true;
                        }
                        break;
                    }
                    Some(sep) => {
                        if sep > MAX_EVENT_BUF_BYTES {
                            self.buf.drain(..sep + 2);
                            self.frame_dropped = true;
                            continue;
                        }
                        let raw_event = self.buf[..sep].to_vec();
                        self.buf.drain(..sep + 2);
                        self.inspect_event(&raw_event);
                    }
                }
            }
        }
    }

    fn record_semantic_event(&mut self) {
        // Capture validity at the event boundary. A later error or oversized
        // frame may arrive in the same TCP read as the first token.
        if self.saw_terminal_success {
            self.saw_terminal_success = false;
            self.saw_error = true;
        }
        if !self.saw_substantive_output && !self.saw_error && !self.frame_dropped {
            self.confirmed_first_output = true;
        }
        self.saw_substantive_output = true;
        self.semantic_events += 1;
    }

    fn observe_finish_reason(&mut self, reason: &Value) {
        // Streaming deltas commonly carry null until the terminal choice arrives.
        if reason.is_null() { return; }
        let value = reason.as_str();
        self.explicitly_cancelled |= matches!(value, Some("cancelled" | "canceled"));
        self.invalid_finish_reason |= !value.is_some_and(|name| self.protocol.finish_reasons().contains(&name));
    }

    fn observe_cache_fields(&mut self, usage: &Value, measured: bool) {
        let fields = UsageFields::from_value(usage);
        let (cached, prompt) = fields.counts(self.protocol);
        let usage = CacheUsage::from_counts(cached, prompt, self.protocol);
        if measured {
            if fields.nested.or(fields.cached).or(fields.ds_hit).or(fields.read).is_some() {
                self.measured_cache_usage = usage;
            }
        } else {
            self.estimated_cache_usage = usage;
        }
        // Anthropic commonly sends input counts at message_start and output alone at
        // message_delta. A later cache-read update also changes the denominator.
        if self.protocol == WireProtocol::Anthropic {
            self.cache_fields.update(fields);
        } else if fields.prompt.is_some() || fields.nested.or(fields.cached).or(fields.ds_hit).or(fields.read).is_some() {
            self.cache_fields = fields;
        }
        (self.cached_tokens, self.prompt_tokens) = self.cache_fields.counts(self.protocol);
    }

    pub fn cache_depth(&self) -> CacheDepth {
        if self.is_clean_protocol_terminal() {
            CacheDepth::from_counts(self.cached_tokens, self.prompt_tokens)
        } else {
            CacheDepth::Unknown
        }
    }

    fn inspect_event(&mut self, raw_event: &[u8]) {
        if raw_event.is_empty() {
            return;
        }
        let mut event_name = String::new();
        let mut data_lines: Vec<&[u8]> = Vec::new();
        for line in raw_event.split(|&b| b == b'\n') {
            if line.is_empty() || line[0] == b':' {
                continue;
            }
            if let Some(rest) = line.strip_prefix(b"event:") {
                event_name = String::from_utf8_lossy(rest).trim().to_string();
            } else if let Some(rest) = line.strip_prefix(b"data:") {
                // lstrip ASCII spaces only (mirrors Python `line[5:].lstrip(b" ")`)
                let mut k = 0;
                while k < rest.len() && rest[k] == b' ' {
                    k += 1;
                }
                data_lines.push(&rest[k..]);
            }
        }
        if event_name == "error" {
            self.saw_error = true;
            self.saw_terminal_success = false;
            return;
        }
        if data_lines.is_empty() && event_name.is_empty() {
            return;
        }
        let mut data_blob = Vec::new();
        for (i, dl) in data_lines.iter().enumerate() {
            if i > 0 {
                data_blob.push(b'\n');
            }
            data_blob.extend_from_slice(dl);
        }

        if self.protocol == WireProtocol::OpenAi && data_blob == b"[DONE]" {
            self.saw_terminal_success = !self.saw_error;
            return;
        }
        let obj = serde_json::from_slice::<Value>(&data_blob).ok();
        if !data_blob.is_empty() && obj.is_none() { self.malformed_usage_frame = true; }
        if obj.as_ref().and_then(|v| v.get("error")).is_some_and(|err| !err.is_null()) {
            self.saw_error = true;
            self.saw_terminal_success = false;
            return;
        }

        match self.protocol {
            WireProtocol::OpenAi => {
                let Some(Value::Object(obj)) = obj else { return };
                if let Some(usage) = obj.get("usage") {
                    self.observe_cache_fields(usage, true);
                }
                if let Some(n) = obj.get("usage").and_then(|u| u.get("completion_tokens")) {
                    self.output_tokens = n.as_u64();
                }
                if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
                    for reason in choices.iter().filter_map(|choice| choice.get("finish_reason")) {
                        self.observe_finish_reason(reason);
                    }
                }
                let semantic = obj.get("choices").and_then(Value::as_array).is_some_and(|choices| {
                    choices.iter().filter_map(|ch| ch.get("delta")).any(|delta| {
                        let nonempty = |v: Option<&Value>| v.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
                        nonempty(delta.get("content")) || nonempty(delta.get("reasoning_content"))
                            || delta.get("tool_calls").and_then(Value::as_array).is_some_and(|calls| {
                                calls.iter().any(|c| nonempty(c.get("id")) || nonempty(c.pointer("/function/name"))
                                    || nonempty(c.pointer("/function/arguments")))
                            })
                    })
                });
                if semantic {
                    self.record_semantic_event();
                }
            }
            WireProtocol::Anthropic => {
                if event_name == "ping" {
                    return;
                }
                let ev_type = obj
                    .as_ref()
                    .and_then(|v| v.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                // Both type markers, when present, must identify the source of a usage frame.
                let usage_event = if event_name.is_empty() || event_name == ev_type { ev_type }
                    else if ev_type.is_empty() { event_name.as_str() } else { "" };
                if let Some(payload) = &obj {
                    for reason in [payload.pointer("/delta/stop_reason"), payload.pointer("/message/stop_reason"),
                                   payload.get("stop_reason")].into_iter().flatten() {
                        self.observe_finish_reason(reason);
                    }
                }
                match usage_event {
                    "message_start" => {
                        if let Some(usage) = obj.as_ref().and_then(|v| v.pointer("/message/usage")) {
                            self.observe_cache_fields(usage, false);
                        }
                    }
                    "message_delta" => {
                        if let Some(usage) = obj.as_ref().and_then(|v| v.get("usage")) {
                            self.observe_cache_fields(usage, true);
                        }
                    }
                    _ => {}
                }
                if usage_event == "message_delta" {
                    if let Some(n) = obj.as_ref().and_then(|v| v.pointer("/usage/output_tokens")) {
                        self.output_tokens = n.as_u64();
                    }
                }
                if ev_type == "error" {
                    self.saw_error = true;
                    self.saw_terminal_success = false;
                    return;
                }
                if event_name == "message_stop" || ev_type == "message_stop" {
                    // Accept both wire representations. If both specify a type they must agree.
                    let valid = (event_name.is_empty() || event_name == "message_stop")
                        && obj.as_ref().and_then(Value::as_object).is_some_and(|data| {
                            data.get("type").is_none_or(|kind| kind.as_str() == Some("message_stop"))
                        });
                    self.saw_error |= !valid;
                    self.saw_terminal_success = !self.saw_error;
                    return;
                }
                if event_name == "content_block_start" || ev_type == "content_block_start" {
                    if let Some(cb) = obj.as_ref().and_then(|v| v.get("content_block")).and_then(Value::as_object) {
                        let nonempty = |key: &str| cb.get(key).and_then(Value::as_str).is_some_and(|s| !s.is_empty());
                        let semantic = if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                            nonempty("name")
                        } else {
                            nonempty("text") || nonempty("thinking")
                        };
                        if semantic {
                            self.record_semantic_event();
                        }
                    }
                    return;
                }
                if event_name == "content_block_delta" || ev_type == "content_block_delta" {
                    if let Some(delta) = obj.as_ref().and_then(|v| v.get("delta")).and_then(Value::as_object) {
                        for fld in ["text", "thinking", "partial_json"] {
                            if delta.get(fld).and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
                                self.record_semantic_event();
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

const MAX_NON_STREAM_JSON_DEPTH: usize = 128;

#[derive(Default)]
struct SmallStr {
    buf: [u8; 32],
    len: usize,
    overflow: bool,
    non_empty: bool,
}

impl SmallStr {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.non_empty = true;
        if !self.overflow && self.len < self.buf.len() {
            self.buf[self.len] = b;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    fn push_char(&mut self, c: char) {
        let mut tmp = [0u8; 4];
        for &b in c.encode_utf8(&mut tmp).as_bytes() {
            self.push_byte(b);
        }
    }

    #[inline]
    fn eq_bytes(&self, target: &[u8]) -> bool {
        !self.overflow && &self.buf[..self.len] == target
    }
}

#[derive(Clone, Copy)]
enum SliceSource<'a> {
    Single(&'a [u8]),
    Chunks(&'a [Bytes]),
}

/// Zero-heap-allocation strict RFC 8259 streaming scanner over single or segmented byte slices.
/// Never buffers arbitrary keys or values on the heap (O(1) stack memory even on 32 MiB JSON).
#[derive(Clone)]
struct NonStreamJsonScanner<'a> {
    has_finish: bool,
    clean_completion: bool,
    sample_tokens: Option<u64>,
    cache_usage: CacheUsage,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    output_tokens: Option<u64>,
    src: SliceSource<'a>,
    idx: usize,
    off: usize,
}

impl<'a> NonStreamJsonScanner<'a> {
    fn from_slice(body: &'a [u8]) -> Self {
        Self {
            has_finish: false,
            clean_completion: false,
            sample_tokens: None,
            cache_usage: CacheUsage::Unknown,
            prompt_tokens: None,
            cached_tokens: None,
            output_tokens: None,
            src: SliceSource::Single(body),
            idx: 0,
            off: 0,
        }
    }

    fn from_chunks(chunks: &'a [Bytes]) -> Self {
        Self {
            has_finish: false,
            clean_completion: false,
            sample_tokens: None,
            cache_usage: CacheUsage::Unknown,
            prompt_tokens: None,
            cached_tokens: None,
            output_tokens: None,
            src: SliceSource::Chunks(chunks),
            idx: 0,
            off: 0,
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        match self.src {
            SliceSource::Single(s) => s.get(self.off).copied(),
            SliceSource::Chunks(cs) => {
                while self.idx < cs.len() {
                    if self.off < cs[self.idx].len() {
                        return Some(cs[self.idx][self.off]);
                    }
                    self.idx += 1;
                    self.off = 0;
                }
                None
            }
        }
    }

    #[inline]
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.off += 1;
        Some(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.off += 1;
        }
    }

    fn read_hex4(&mut self) -> Option<u16> {
        let mut v = 0u16;
        for _ in 0..4 {
            let d = match self.bump()? {
                b @ b'0'..=b'9' => (b - b'0') as u16,
                b @ b'a'..=b'f' => (b - b'a' + 10) as u16,
                b @ b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return None,
            };
            v = (v << 4) | d;
        }
        Some(v)
    }

    fn scan_string(&mut self) -> Option<SmallStr> {
        if self.bump()? != b'"' {
            return None;
        }
        let mut out = SmallStr::default();
        loop {
            let b = self.bump()?;
            match b {
                b'"' => return Some(out),
                b'\\' => match self.bump()? {
                    b'"' => out.push_byte(b'"'),
                    b'\\' => out.push_byte(b'\\'),
                    b'/' => out.push_byte(b'/'),
                    b'b' => out.push_byte(0x08),
                    b'f' => out.push_byte(0x0C),
                    b'n' => out.push_byte(b'\n'),
                    b'r' => out.push_byte(b'\r'),
                    b't' => out.push_byte(b'\t'),
                    b'u' => {
                        let u = self.read_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&u) {
                            if self.bump()? != b'\\' || self.bump()? != b'u' {
                                return None;
                            }
                            let low = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            char::from_u32(cp)?
                        } else if (0xDC00..=0xDFFF).contains(&u) {
                            return None;
                        } else {
                            char::from_u32(u as u32)?
                        };
                        out.push_char(ch);
                    }
                    _ => return None,
                },
                0x00..=0x1F => return None,
                0x20..=0x7F => out.push_byte(b),
                0xC2..=0xDF => {
                    let b1 = self.bump()?;
                    if !(0x80..=0xBF).contains(&b1) {
                        return None;
                    }
                    out.push_byte(b);
                    out.push_byte(b1);
                }
                0xE0..=0xEF => {
                    let b1 = self.bump()?;
                    let b2 = self.bump()?;
                    let ok1 = match b {
                        0xE0 => (0xA0..=0xBF).contains(&b1),
                        0xED => (0x80..=0x9F).contains(&b1),
                        _ => (0x80..=0xBF).contains(&b1),
                    };
                    if !ok1 || !(0x80..=0xBF).contains(&b2) {
                        return None;
                    }
                    out.push_byte(b);
                    out.push_byte(b1);
                    out.push_byte(b2);
                }
                0xF0..=0xF4 => {
                    let b1 = self.bump()?;
                    let b2 = self.bump()?;
                    let b3 = self.bump()?;
                    let ok1 = match b {
                        0xF0 => (0x90..=0xBF).contains(&b1),
                        0xF4 => (0x80..=0x8F).contains(&b1),
                        _ => (0x80..=0xBF).contains(&b1),
                    };
                    if !ok1 || !(0x80..=0xBF).contains(&b2) || !(0x80..=0xBF).contains(&b3) {
                        return None;
                    }
                    out.push_byte(b);
                    out.push_byte(b1);
                    out.push_byte(b2);
                    out.push_byte(b3);
                }
                _ => return None,
            }
        }
    }

    fn skip_literal(&mut self, lit: &[u8]) -> bool {
        for &want in lit {
            if self.bump() != Some(want) {
                return false;
            }
        }
        true
    }

    fn skip_number(&mut self) -> bool {
        if self.peek() == Some(b'-') {
            self.off += 1;
        }
        match self.bump() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.off += 1;
                }
            }
            _ => return false,
        }
        if self.peek() == Some(b'.') {
            self.off += 1;
            if !matches!(self.bump(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.off += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.off += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.off += 1;
            }
            if !matches!(self.bump(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.off += 1;
            }
        }
        true
    }

    fn skip_value(&mut self, depth: usize) -> bool {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return false;
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.scan_string().is_some(),
            Some(b't') => self.skip_literal(b"true"),
            Some(b'f') => self.skip_literal(b"false"),
            Some(b'n') => self.skip_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(b'[') => {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.off += 1;
                    return true;
                }
                loop {
                    if !self.skip_value(depth + 1) {
                        return false;
                    }
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b']') => return true,
                        _ => return false,
                    }
                }
            }
            Some(b'{') => {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.off += 1;
                    return true;
                }
                loop {
                    self.skip_ws();
                    if self.scan_string().is_none() {
                        return false;
                    }
                    self.skip_ws();
                    if self.bump() != Some(b':') {
                        return false;
                    }
                    if !self.skip_value(depth + 1) {
                        return false;
                    }
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b'}') => return true,
                        _ => return false,
                    }
                }
            }
            _ => false,
        }
    }

    fn scan_is_null(&mut self, depth: usize) -> Option<bool> {
        self.skip_ws();
        if self.peek() == Some(b'n') {
            self.skip_literal(b"null").then_some(true)
        } else {
            self.skip_value(depth).then_some(false)
        }
    }

    fn scan_openai_tool_calls(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return self.skip_value(depth).then_some(false);
        }
        self.off += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.off += 1;
            return Some(false);
        }
        let mut has_output = false;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'{') {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.off += 1;
                } else {
                    let mut has_id = false;
                    let mut has_fn_name = false;
                    let mut has_fn_args = false;
                    loop {
                        self.skip_ws();
                        let k = self.scan_string()?;
                        self.skip_ws();
                        if self.bump() != Some(b':') {
                            return None;
                        }
                        self.skip_ws();
                        if k.eq_bytes(b"id") {
                            if self.peek() == Some(b'"') {
                                has_id = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_id = false;
                            }
                        } else if k.eq_bytes(b"function") {
                            has_fn_name = false;
                            has_fn_args = false;
                            if self.peek() == Some(b'{') {
                                self.off += 1;
                                self.skip_ws();
                                if self.peek() == Some(b'}') {
                                    self.off += 1;
                                } else {
                                    loop {
                                        self.skip_ws();
                                        let fk = self.scan_string()?;
                                        self.skip_ws();
                                        if self.bump() != Some(b':') {
                                            return None;
                                        }
                                        self.skip_ws();
                                        if fk.eq_bytes(b"name") {
                                            if self.peek() == Some(b'"') {
                                                has_fn_name = self.scan_string()?.non_empty;
                                            } else {
                                                if !self.skip_value(depth + 3) {
                                                    return None;
                                                }
                                                has_fn_name = false;
                                            }
                                        } else if fk.eq_bytes(b"arguments") {
                                            if self.peek() == Some(b'"') {
                                                let _ = self.scan_string()?;
                                                has_fn_args = true;
                                            } else {
                                                if !self.skip_value(depth + 3) {
                                                    return None;
                                                }
                                                has_fn_args = false;
                                            }
                                        } else if !self.skip_value(depth + 3) {
                                            return None;
                                        }
                                        self.skip_ws();
                                        match self.bump() {
                                            Some(b',') => continue,
                                            Some(b'}') => break,
                                            _ => return None,
                                        }
                                    }
                                }
                            } else if !self.skip_value(depth + 2) {
                                return None;
                            }
                        } else if !self.skip_value(depth + 2) {
                            return None;
                        }
                        self.skip_ws();
                        match self.bump() {
                            Some(b',') => continue,
                            Some(b'}') => break,
                            _ => return None,
                        }
                    }
                    // Buffered OpenAI tool call requires complete id + function.name + function.arguments string.
                    has_output |= has_id && has_fn_name && has_fn_args;
                }
            } else if !self.skip_value(depth + 1) {
                return None;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Some(has_output),
                _ => return None,
            }
        }
    }

    fn scan_openai_message(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return self.skip_value(depth).then_some(false);
        }
        self.off += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.off += 1;
            return Some(false);
        }
        let mut has_content = false;
        let mut has_reasoning = false;
        let mut has_tools = false;
        loop {
            self.skip_ws();
            let k = self.scan_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return None;
            }
            self.skip_ws();
            if k.eq_bytes(b"content") {
                if self.peek() == Some(b'"') {
                    has_content = self.scan_string()?.non_empty;
                } else if self.peek() == Some(b'[') {
                    has_content = self.scan_openai_content_parts(depth + 1)?;
                } else {
                    if !self.skip_value(depth + 1) {
                        return None;
                    }
                    has_content = false;
                }
            } else if k.eq_bytes(b"reasoning_content") {
                if self.peek() == Some(b'"') {
                    has_reasoning = self.scan_string()?.non_empty;
                } else {
                    if !self.skip_value(depth + 1) {
                        return None;
                    }
                    has_reasoning = false;
                }
            } else if k.eq_bytes(b"tool_calls") {
                has_tools = self.scan_openai_tool_calls(depth + 1)?;
            } else if !self.skip_value(depth + 1) {
                return None;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Some(has_content || has_reasoning || has_tools),
                _ => return None,
            }
        }
    }

    fn scan_openai_content_parts(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return self.skip_value(depth).then_some(false);
        }
        self.off += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.off += 1;
            return Some(false);
        }
        let mut has_output = false;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'{') {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.off += 1;
                } else {
                    let mut is_text_part = false;
                    let mut is_refusal_part = false;
                    let mut has_text = false;
                    let mut has_refusal = false;
                    loop {
                        self.skip_ws();
                        let pk = self.scan_string()?;
                        self.skip_ws();
                        if self.bump() != Some(b':') {
                            return None;
                        }
                        self.skip_ws();
                        if pk.eq_bytes(b"type") {
                            if self.peek() == Some(b'"') {
                                let s = self.scan_string()?;
                                is_text_part = s.eq_bytes(b"text") || s.eq_bytes(b"output_text");
                                is_refusal_part = s.eq_bytes(b"refusal");
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                is_text_part = false;
                                is_refusal_part = false;
                            }
                        } else if pk.eq_bytes(b"text") {
                            if self.peek() == Some(b'"') {
                                has_text = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_text = false;
                            }
                        } else if pk.eq_bytes(b"refusal") {
                            if self.peek() == Some(b'"') {
                                has_refusal = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_refusal = false;
                            }
                        } else if !self.skip_value(depth + 2) {
                            return None;
                        }
                        self.skip_ws();
                        match self.bump() {
                            Some(b',') => continue,
                            Some(b'}') => break,
                            _ => return None,
                        }
                    }
                    has_output |= (is_text_part && has_text) || (is_refusal_part && has_refusal);
                }
            } else if !self.skip_value(depth + 1) {
                return None;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Some(has_output),
                _ => return None,
            }
        }
    }

    fn scan_openai_choices(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return None;
        }
        self.has_finish = false;
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return self.skip_value(depth).then_some(false);
        }
        self.off += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.off += 1;
            return Some(false);
        }
        let mut has_output = false;
        let mut all_finished = true;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'{') {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.off += 1;
                    all_finished = false;
                } else {
                    let mut finished = false;
                    let mut choice_text = false;
                    let mut choice_msg = false;
                    loop {
                        self.skip_ws();
                        let k = self.scan_string()?;
                        self.skip_ws();
                        if self.bump() != Some(b':') {
                            return None;
                        }
                        self.skip_ws();
                        if k.eq_bytes(b"text") {
                            if self.peek() == Some(b'"') {
                                choice_text = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                choice_text = false;
                            }
                        } else if k.eq_bytes(b"finish_reason") && self.peek() == Some(b'"') {
                            let reason = self.scan_string()?;
                            finished = WireProtocol::OpenAi.finish_reasons().iter()
                                .any(|name| reason.eq_bytes(name.as_bytes()));
                        } else if k.eq_bytes(b"message") {
                            choice_msg = self.scan_openai_message(depth + 2)?;
                        } else if !self.skip_value(depth + 2) {
                            return None;
                        }
                        self.skip_ws();
                        match self.bump() {
                            Some(b',') => continue,
                            Some(b'}') => break,
                            _ => return None,
                        }
                    }
                    all_finished &= finished;
                    has_output |= choice_text || choice_msg;
                }
            } else {
                all_finished = false;
                if !self.skip_value(depth + 1) { return None; }
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => { self.has_finish = all_finished; return Some(has_output); }
                _ => return None,
            }
        }
    }

    fn scan_anthropic_content(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_NON_STREAM_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return self.skip_value(depth).then_some(false);
        }
        self.off += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.off += 1;
            return Some(false);
        }
        let mut has_output = false;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'{') {
                self.off += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.off += 1;
                } else {
                    let mut block_kind: u8 = 0; // 1=text, 2=thinking, 3=tool_use
                    let mut has_text = false;
                    let mut has_thinking = false;
                    let mut has_tool_name = false;
                    let mut has_tool_id = false;
                    let mut has_tool_input = false;
                    loop {
                        self.skip_ws();
                        let k = self.scan_string()?;
                        self.skip_ws();
                        if self.bump() != Some(b':') {
                            return None;
                        }
                        self.skip_ws();
                        if k.eq_bytes(b"type") {
                            if self.peek() == Some(b'"') {
                                let s = self.scan_string()?;
                                block_kind = if s.eq_bytes(b"text") {
                                    1
                                } else if s.eq_bytes(b"thinking") {
                                    2
                                } else if s.eq_bytes(b"tool_use") {
                                    3
                                } else {
                                    0
                                };
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                block_kind = 0;
                            }
                        } else if k.eq_bytes(b"text") {
                            if self.peek() == Some(b'"') {
                                has_text = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_text = false;
                            }
                        } else if k.eq_bytes(b"thinking") {
                            if self.peek() == Some(b'"') {
                                has_thinking = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_thinking = false;
                            }
                        } else if k.eq_bytes(b"name") {
                            if self.peek() == Some(b'"') {
                                has_tool_name = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_tool_name = false;
                            }
                        } else if k.eq_bytes(b"id") {
                            if self.peek() == Some(b'"') {
                                has_tool_id = self.scan_string()?.non_empty;
                            } else {
                                if !self.skip_value(depth + 2) {
                                    return None;
                                }
                                has_tool_id = false;
                            }
                        } else if k.eq_bytes(b"input") {
                            let is_obj = self.peek() == Some(b'{');
                            if !self.skip_value(depth + 2) {
                                return None;
                            }
                            has_tool_input = is_obj;
                        } else if !self.skip_value(depth + 2) {
                            return None;
                        }
                        self.skip_ws();
                        match self.bump() {
                            Some(b',') => continue,
                            Some(b'}') => break,
                            _ => return None,
                        }
                    }
                    // Buffered Anthropic tool_use requires complete id + name + input object.
                    has_output |= match block_kind {
                        1 => has_text,
                        2 => has_thinking,
                        3 => has_tool_id && has_tool_name && has_tool_input,
                        _ => false,
                    };
                }
            } else if !self.skip_value(depth + 1) {
                return None;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Some(has_output),
                _ => return None,
            }
        }
    }

    /// Read an optional integer counter while applying the normal strict JSON
    /// validation to every value (including non-integer and unknown fields).
    fn usage_counter(&mut self, depth: usize) -> Option<Option<u64>> {
        let mut digits = self.clone();
        if !self.skip_value(depth) { return None; }
        if !matches!(digits.peek(), Some(b'0'..=b'9')) { return Some(None); }
        let mut value = 0u64;
        while let Some(b @ b'0'..=b'9') = digits.peek() {
            digits.off += 1;
            let Some(n) = value.checked_mul(10).and_then(|n| n.checked_add(u64::from(b - b'0'))) else {
                return Some(None);
            };
            value = n;
        }
        Some((!matches!(digits.peek(), Some(b'.' | b'e' | b'E'))).then_some(value))
    }

    fn scan_usage(&mut self, depth: usize, details: bool) -> Option<UsageFields> {
        if self.peek() != Some(b'{') {
            return self.skip_value(depth).then_some(UsageFields::default());
        }
        self.off += 1;
        self.skip_ws();
        let mut fields = UsageFields::default();
        if self.peek() == Some(b'}') {
            self.off += 1;
            return Some(UsageFields::default());
        }
        loop {
            self.skip_ws();
            let key = self.scan_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') { return None; }
            self.skip_ws();
            if key.eq_bytes(b"cached_tokens") {
                fields.cached = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"prompt_cache_hit_tokens") {
                fields.ds_hit = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"cache_read_input_tokens") {
                fields.read = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"cache_creation_input_tokens") {
                fields.create = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"prompt_tokens") {
                fields.prompt = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"input_tokens") {
                fields.input = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"completion_tokens") {
                fields.completion = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"output_tokens") {
                fields.output = Some(self.usage_counter(depth + 1)?);
            } else if !details && key.eq_bytes(b"prompt_tokens_details") {
                fields.nested = self.scan_usage(depth + 1, true)?.cached;
            } else if !self.skip_value(depth + 1) { return None; }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => {
                    return Some(fields);
                }
                _ => return None,
            }
        }
    }

    fn inspect_root(&mut self, protocol: WireProtocol) -> bool {
        self.skip_ws();
        if self.bump() != Some(b'{') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.off += 1;
            self.skip_ws();
            // Empty object `{}` carries no substantive completion output.
            return false;
        }
        let mut has_error = false;
        let mut type_is_error = false;
        let mut has_output = false;
        let mut has_output_array = false;
        loop {
            self.skip_ws();
            let Some(key) = self.scan_string() else {
                return false;
            };
            self.skip_ws();
            if self.bump() != Some(b':') {
                return false;
            }
            self.skip_ws();
            if key.eq_bytes(b"usage") {
                let Some(fields) = self.scan_usage(1, false) else { return false; };
                (self.cached_tokens, self.prompt_tokens) = fields.counts(protocol);
                self.output_tokens = fields.completion.or(fields.output).flatten();
                self.sample_tokens = match protocol {
                    WireProtocol::OpenAi => fields.completion,
                    WireProtocol::Anthropic => fields.output,
                }.flatten();
                self.cache_usage = CacheUsage::from_counts(self.cached_tokens, self.prompt_tokens, protocol);
            } else if key.eq_bytes(b"error") {
                let Some(is_null) = self.scan_is_null(1) else {
                    return false;
                };
                has_error |= !is_null;
            } else if protocol == WireProtocol::Anthropic && key.eq_bytes(b"type") {
                if self.peek() == Some(b'"') {
                    let Some(s) = self.scan_string() else {
                        return false;
                    };
                    type_is_error = s.eq_bytes(b"error");
                } else {
                    if !self.skip_value(1) {
                        return false;
                    }
                    type_is_error = false;
                }
            } else if protocol == WireProtocol::Anthropic && key.eq_bytes(b"stop_reason") && self.peek() == Some(b'"') {
                let Some(reason) = self.scan_string() else { return false; };
                self.has_finish = WireProtocol::Anthropic.finish_reasons().iter()
                    .any(|name| reason.eq_bytes(name.as_bytes()));
            } else if protocol == WireProtocol::OpenAi && key.eq_bytes(b"choices") {
                has_output_array = self.peek() == Some(b'[');
                let Some(out) = self.scan_openai_choices(1) else {
                    return false;
                };
                has_output = out;
            } else if protocol == WireProtocol::Anthropic && key.eq_bytes(b"content") {
                has_output_array = self.peek() == Some(b'[');
                let Some(out) = self.scan_anthropic_content(1) else {
                    return false;
                };
                has_output = out;
            } else if !self.skip_value(1) {
                return false;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return false,
            }
        }
        self.skip_ws();
        let complete_json = self.peek().is_none() && !has_error && !type_is_error;
        self.clean_completion = complete_json && has_output_array && self.has_finish;
        complete_json && has_output
    }

    /// Zero-heap-allocation strict RFC 8259 validator for `/v1/messages/count_tokens` responses:
    /// requires a complete top-level JSON object with non-negative integer `input_tokens`, no
    /// non-null `error` field, no `"type": "error"`, and zero trailing bytes (Review Code R12 M2).
    fn inspect_count_tokens(&mut self) -> bool {
        self.skip_ws();
        if self.bump() != Some(b'{') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.off += 1;
            self.skip_ws();
            return false;
        }
        let mut has_error = false;
        let mut type_is_error = false;
        let mut has_input_tokens = false;
        loop {
            self.skip_ws();
            let Some(key) = self.scan_string() else {
                return false;
            };
            self.skip_ws();
            if self.bump() != Some(b':') {
                return false;
            }
            self.skip_ws();
            if key.eq_bytes(b"input_tokens") {
                let Some(cnt) = self.usage_counter(1) else {
                    return false;
                };
                has_input_tokens = cnt.is_some();
            } else if key.eq_bytes(b"error") {
                let Some(is_null) = self.scan_is_null(1) else {
                    return false;
                };
                has_error |= !is_null;
            } else if key.eq_bytes(b"type") {
                if self.peek() == Some(b'"') {
                    let Some(s) = self.scan_string() else {
                        return false;
                    };
                    type_is_error = s.eq_bytes(b"error");
                } else {
                    if !self.skip_value(1) {
                        return false;
                    }
                    type_is_error = false;
                }
            } else if !self.skip_value(1) {
                return false;
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return false,
            }
        }
        self.skip_ws();
        self.peek().is_none() && !has_error && !type_is_error && has_input_tokens
    }
}

/// Zero-heap-allocation validator for close-delimited `/v1/messages/count_tokens` slab buffers.
pub fn inspect_count_tokens_chunks(chunks: &[Bytes]) -> bool {
    NonStreamJsonScanner::from_chunks(chunks).inspect_count_tokens()
}

/// Zero-heap-allocation, strict RFC 8259 validator for non-stream responses.
/// Requires protocol-specific substantive completion output (`choices` / `content`)
/// and absence of errors before licensing hot-prefix anchor publication.
pub fn inspect_non_stream_success(protocol: WireProtocol, body: &[u8]) -> bool {
    NonStreamJsonScanner::from_slice(body).inspect_root(protocol)
}

/// Zero-flattening, zero-heap-allocation variant of [`inspect_non_stream_success`] over segmented slabs.
pub fn inspect_non_stream_success_chunks(protocol: WireProtocol, chunks: &[Bytes]) -> bool {
    inspect_non_stream_usage_chunks(protocol, chunks).0
}

pub fn inspect_non_stream_usage_chunks(protocol: WireProtocol, chunks: &[Bytes]) -> (bool, CacheUsage) {
    let (success, usage, _, _, _) = inspect_non_stream_usage_detail_chunks(protocol, chunks);
    (success, usage)
}

pub fn inspect_non_stream_usage_detail_chunks(
    protocol: WireProtocol,
    chunks: &[Bytes],
) -> (bool, CacheUsage, Option<u64>, Option<u64>, Option<u64>) {
    inspect_buffered_completion(protocol, chunks).affinity_usage
}

type BufferedUsage = (bool, CacheUsage, Option<u64>, Option<u64>, Option<u64>);

pub struct BufferedCompletion {
    pub affinity_usage: BufferedUsage,
    pub protocol_clean: bool,
    pub sample_tokens: Option<u64>,
}

/// Preserve the affinity publication contract while accepting clean length-limited
/// model work whose visible text was empty for estimator calibration.
pub fn inspect_buffered_completion(protocol: WireProtocol, chunks: &[Bytes]) -> BufferedCompletion {
    let mut scanner = NonStreamJsonScanner::from_chunks(chunks);
    let success = scanner.inspect_root(protocol);
    let sample = scanner.clean_completion.then_some(scanner.sample_tokens).flatten();
    let usage = if success {
        (true, scanner.cache_usage, scanner.prompt_tokens, scanner.cached_tokens, scanner.output_tokens)
    } else if scanner.clean_completion {
        // The prompt was evaluated even when a length-limited response has no
        // visible output. Preserve the legacy affinity-publication decision.
        (false, CacheUsage::Unknown, scanner.prompt_tokens, scanner.cached_tokens, None)
    } else {
        (false, CacheUsage::Unknown, None, None, None)
    };
    BufferedCompletion {
        affinity_usage: usage,
        protocol_clean: scanner.clean_completion,
        sample_tokens: sample,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffered_estimator_requires_clean_finish_accepts_empty_length_output() {
        for (protocol, json, expected) in [
            (WireProtocol::OpenAi, r#"{"choices":[{"message":{"content":""},"finish_reason":"length"}],"usage":{"completion_tokens":8192}}"#, Some(8192)),
            (WireProtocol::Anthropic, r#"{"content":[],"stop_reason":"max_tokens","usage":{"output_tokens":64}}"#, Some(64)),
            (WireProtocol::OpenAi, r#"{"choices":[{"text":"x"}],"usage":{"completion_tokens":64}}"#, None),
            (WireProtocol::OpenAi, r#"{"choices":[{"finish_reason":"length"}],"usage":{"completion_tokens":-1}}"#, None),
            (WireProtocol::OpenAi, r#"{"choices":[{"finish_reason":"length"}],"usage":{"output_tokens":12}}"#, None),
            (WireProtocol::Anthropic, r#"{"content":[],"stop_reason":"max_tokens","usage":{"output_tokens":64},"error":{}}"#, None),
        ] {
            let slabs = json.as_bytes().chunks(3).map(Bytes::copy_from_slice).collect::<Vec<_>>();
            assert_eq!(inspect_buffered_completion(protocol, &slabs).sample_tokens, expected);
        }
    }

    #[test]
    fn explicit_sse_finish_reasons_gate_samples_independently_of_legacy_anchors() {
        use serde_json::json;
        for protocol in [WireProtocol::OpenAi, WireProtocol::Anthropic] {
            let mut cases = vec![
                (Value::Null, true, false), (json!("cancelled"), false, true),
                (json!("canceled"), false, true), (json!("error"), false, false),
                (json!("unknown"), false, false), (json!(true), false, false),
            ];
            cases.extend(protocol.finish_reasons().iter().map(|reason| (json!(reason), true, false)));
            for (reason, valid, cancelled) in cases {
                let (frames, terminal) = match protocol {
                    WireProtocol::OpenAi => (vec![
                        json!({"choices":[{"delta":{"content":"x"}}]}),
                        json!({"choices":[{"finish_reason":"stop"},{"finish_reason":reason}]}),
                        json!({"choices":[],"usage":{"completion_tokens":1}}),
                    ], "[DONE]"),
                    WireProtocol::Anthropic => (vec![
                        json!({"type":"content_block_delta","delta":{"text":"x"}}),
                        json!({"type":"message_delta","delta":{"stop_reason":reason}}),
                        json!({"type":"message_delta","usage":{"output_tokens":1}}),
                    ], r#"{"type":"message_stop"}"#),
                };
                let mut stream = SseStreamInspector::new(protocol);
                for frame in frames {
                    stream.feed(format!("data: {frame}\n\n").as_bytes());
                }
                stream.feed(format!("data: {terminal}\n\n").as_bytes());
                stream.finish();
                assert!(stream.should_publish_anchors());
                assert_eq!(stream.clean_output_sample(), valid.then_some(1));
                assert_eq!(stream.explicitly_cancelled, cancelled);
            }
        }
    }

    #[test]
    fn streaming_estimator_requires_valid_usage_and_unbroken_terminal() {
        let mut inspector = SseStreamInspector::new(WireProtocol::OpenAi);
        inspector.feed(b"data: {\"usage\":{\"completion_tokens\":8192}}\n\n");
        inspector.finish();
        assert_eq!(inspector.clean_output_sample(), None);
        inspector.feed(b"data: [DONE]\n\n");
        inspector.finish();
        assert_eq!(inspector.clean_output_sample(), Some(8192));
        let mut malformed = SseStreamInspector::new(WireProtocol::OpenAi);
        malformed.feed(b"data: {\"usage\":{\"completion_tokens\":12}}\n\ndata: {broken\n\ndata: [DONE]\n\n");
        malformed.finish();
        assert_eq!(malformed.clean_output_sample(), None);
    }

    #[test]
    fn chunk_invariance_1b_7b_full_openai_and_anthropic() {
        let oa = b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n";
        for step in [1usize, 3, 7, oa.len()] {
            let mut ins = SseStreamInspector::new(WireProtocol::OpenAi);
            let mut ttft_hits = 0;
            for c in oa.chunks(step) {
                if ins.feed(c) {
                    ttft_hits += 1;
                }
            }
            ins.finish();
            assert_eq!(ttft_hits, 1, "step={step}");
            assert!(ins.should_publish_anchors(), "step={step}");
        }

        // R11 M4: truncated non-comment frame after `[DONE]` MUST invalidate clean EOF & anchors,
        // while a harmless trailing `: keepalive` comment remains clean.
        let mut trunc_after_done = SseStreamInspector::new(WireProtocol::OpenAi);
        trunc_after_done.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\ndata: {\"error\":\"cut");
        trunc_after_done.finish();
        assert!(trunc_after_done.has_incomplete_trailing_frame);
        assert!(!trunc_after_done.is_clean_terminal_eof());
        assert!(!trunc_after_done.should_publish_anchors());

        let mut trailing_comment = SseStreamInspector::new(WireProtocol::OpenAi);
        trailing_comment.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n: keepalive\n");
        trailing_comment.finish();
        assert!(!trailing_comment.has_incomplete_trailing_frame);
        assert!(trailing_comment.is_clean_terminal_eof());
        assert!(trailing_comment.should_publish_anchors());

        // R12 M2: zero-allocation chunked count_tokens scanner across slab boundaries.
        let ok_ct = [Bytes::from_static(b"{\"input_"), Bytes::from_static(b"tokens\": 123, \"extra\": [1,2]}")];
        assert!(inspect_count_tokens_chunks(&ok_ct));
        assert!(!inspect_count_tokens_chunks(&[Bytes::from_static(b"{\"input_tokens\": 123} trailing")]));
        assert!(!inspect_count_tokens_chunks(&[Bytes::from_static(b"{\"input_tokens\": -1}")]));
        assert!(!inspect_count_tokens_chunks(&[Bytes::from_static(b"{\"input_tokens\": 12, \"type\": \"error\"}")]));
        assert!(!inspect_count_tokens_chunks(&[Bytes::from_static(b"{\"input_tokens\":")]));

        let anth = b"event: ping\r\ndata: {}\r\n\r\nevent: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\r\n\r\nevent: message_stop\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n";
        for step in [1usize, 5, anth.len()] {
            let mut ins = SseStreamInspector::new(WireProtocol::Anthropic);
            for c in anth.chunks(step) {
                ins.feed(c);
            }
            ins.finish();
            assert!(ins.should_publish_anchors(), "anth step={step}");
        }
    }

    #[test]
    fn tool_metadata_needs_a_nonempty_semantic_field() {
        let mut oa = SseStreamInspector::new(WireProtocol::OpenAi);
        for delta in [serde_json::json!({"role": "assistant"}), serde_json::json!({"tool_calls":[{"index":0}]})] {
            let wire = format!("data: {}\n\n", serde_json::json!({"choices":[{"delta":delta}]}));
            assert!(!oa.feed(wire.as_bytes()));
        }
        for field in [serde_json::json!({"id":"t"}), serde_json::json!({"function":{"name":"f"}}),
                      serde_json::json!({"function":{"arguments":"{}"}})] {
            let mut stream = SseStreamInspector::new(WireProtocol::OpenAi);
            let wire = format!("data: {}\n\n", serde_json::json!({"choices":[{"delta":{"tool_calls":[field]}}]}));
            assert!(stream.feed(wire.as_bytes()));
        }
        let mut anth = SseStreamInspector::new(WireProtocol::Anthropic);
        assert!(!anth.feed(b"event: message_start\ndata: {}\n\n"));
        assert!(!anth.feed(b"event: content_block_delta\ndata: {\"delta\":{\"partial_json\":\"\"}}\n\n"));
        assert!(anth.feed(b"event: content_block_start\ndata: {\"content_block\":{\"type\":\"tool_use\",\"name\":\"f\"}}\n\n"));
        anth.feed(b"event: message_delta\ndata: {\"usage\":{\"output_tokens\":2}}\n\n");
        anth.feed(b"event: message_delta\ndata: {}\n\n");
        assert_eq!(anth.output_tokens, Some(2));
        assert_eq!(anth.semantic_events, 1);
    }

    #[test]
    fn cache_depth_uses_exact_ratios_and_rejects_invalid_denominators() {
        use CacheDepth::*;
        for (cached, prompt, expected) in [
            (None, Some(100), Unknown), (Some(1), None, Unknown),
            (Some(0), Some(0), Unknown), (Some(101), Some(100), Unknown),
            (Some(0), Some(100), Miss), (Some(24), Some(100), Shallow),
            (Some(25), Some(100), Partial), (Some(79), Some(100), Partial),
            (Some(80), Some(100), Deep), (Some(u64::MAX), Some(u64::MAX), Deep),
        ] {
            assert_eq!(CacheDepth::from_counts(cached, prompt), expected);
        }
    }

    #[test]
    fn buffered_protocol_finish_is_independent_of_output_and_affinity() {
        for (body, clean, sample, publish) in [
            (r#"{"choices":[{"message":{"content":""},"finish_reason":"length"}],"usage":{"completion_tokens":64}}"#, true, Some(64), false),
            (r#"{"choices":[{"message":{"content":""},"finish_reason":"length"}],"usage":{"completion_tokens":-1}}"#, true, None, false),
            (r#"{"choices":[{"message":{"content":"hello"}}],"usage":{"completion_tokens":5}}"#, false, None, true),
            (r#"{"choices":[{"finish_reason":"length"}],"error":{},"usage":{"completion_tokens":64}}"#, false, None, false),
        ] {
            let result = inspect_buffered_completion(WireProtocol::OpenAi, &[Bytes::copy_from_slice(body.as_bytes())]);
            assert_eq!(result.protocol_clean, clean);
            assert_eq!(result.sample_tokens, sample);
            assert_eq!(result.affinity_usage.0, publish);
        }
    }

    #[test]
    fn clean_budget_cutoff_with_empty_text_still_measures_cached_prompt() {
        let raw = Bytes::from_static(br#"{"choices":[{"message":{"content":""},"finish_reason":"length"}],"usage":{"prompt_tokens":100,"prompt_cache_hit_tokens":80,"completion_tokens":64}}"#);
        let (publish, _, prompt, cached, _) = inspect_non_stream_usage_detail_chunks(WireProtocol::OpenAi, &[raw]);
        assert!(!publish);
        assert_eq!(CacheDepth::from_counts(cached, prompt), CacheDepth::Deep);
    }

    #[test]
    fn cache_depth_matches_across_buffered_and_sse_parsers() {
        use serde_json::json;
        for (protocol, usage, expected) in [
            (WireProtocol::OpenAi, json!({"prompt_tokens":756285,"prompt_cache_hit_tokens":2048}), CacheDepth::Shallow),
            (WireProtocol::Anthropic, json!({"input_tokens":10,"cache_creation_input_tokens":10,"cache_read_input_tokens":80}), CacheDepth::Deep),
            (WireProtocol::Anthropic, json!({"input_tokens":u64::MAX,"cache_read_input_tokens":10}), CacheDepth::Unknown),
            (WireProtocol::Anthropic, json!({"input_tokens":10,"cache_creation_input_tokens":-1,"cache_read_input_tokens":80}), CacheDepth::Unknown),
        ] {
            let (response, frame, terminal) = match protocol {
                WireProtocol::OpenAi => (json!({"choices":[{"text":"ok"}],"usage":usage}),
                    json!({"choices":[],"usage":usage}), "[DONE]"),
                WireProtocol::Anthropic => (json!({"type":"message","content":[{"type":"text","text":"ok"}],"usage":usage}),
                    json!({"type":"message_start","message":{"usage":usage}}), r#"{"type":"message_stop"}"#),
            };
            let raw = serde_json::to_vec(&response).unwrap();
            let chunks: Vec<_> = raw.chunks(3).map(Bytes::copy_from_slice).collect();
            let (ok, legacy, pt, ct, _) = inspect_non_stream_usage_detail_chunks(protocol, &chunks);
            assert!(ok);
            if expected == CacheDepth::Shallow { assert_eq!(legacy, CacheUsage::Hit); }
            assert_eq!(CacheDepth::from_counts(ct, pt), expected);
            let mut inspector = SseStreamInspector::new(protocol);
            let wire = format!("data: {frame}\n\ndata: {terminal}\n\n");
            for chunk in wire.as_bytes().chunks(3) { inspector.feed(chunk); }
            inspector.finish();
            assert_eq!(inspector.cache_depth(), expected);
            inspector.feed(b"data: {");
            inspector.finish();
            assert_eq!(inspector.cache_depth(), CacheDepth::Unknown);
        }
    }

    #[test]
    fn cache_usage_is_chunk_invariant_and_optional() {
        for (usage, expected) in [
            (serde_json::json!(null), CacheUsage::Unknown),
            (serde_json::json!({"completion_tokens":1}), CacheUsage::Unknown),
            (serde_json::json!({"cached_tokens":-1}), CacheUsage::Unknown),
            (serde_json::json!({"cached_tokens":2.5}), CacheUsage::Unknown),
            (serde_json::json!({"cached_tokens":20,"prompt_tokens":10}), CacheUsage::Unknown),
            (serde_json::json!({"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":0}}), CacheUsage::Miss),
            (serde_json::json!({"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":9}}), CacheUsage::Hit),
            (serde_json::json!({"prompt_tokens_details":{"cached_tokens":9},"cached_tokens":0}), CacheUsage::Hit),
            (serde_json::json!({"cached_tokens":0,"prompt_tokens_details":{"cached_tokens":9}}), CacheUsage::Hit),
        ] {
            let response = serde_json::json!({"usage":usage,"choices":[{"text":"ok"}]});
            let raw = serde_json::to_vec(&response).unwrap();
            let chunks = raw.chunks(3).map(Bytes::copy_from_slice).collect::<Vec<_>>();
            assert_eq!(inspect_non_stream_usage_chunks(WireProtocol::OpenAi, &chunks), (true, expected));
            let mut stream = SseStreamInspector::new(WireProtocol::OpenAi);
            for part in format!("data: {response}\n\n").as_bytes().chunks(3) { stream.feed(part); }
            assert_eq!(stream.measured_cache_usage, expected);
        }
    }

    #[test]
    fn first_token_confirmation_is_independent_of_tcp_boundaries() {
        let token = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        let error = b"data: {\"error\":{}}\n\n";
        for (frames, confirmed) in [([token.as_slice(), error.as_slice()], true), ([error.as_slice(), token.as_slice()], false)] {
            let wire = frames.concat();
            for step in [1, wire.len()] {
                let mut stream = SseStreamInspector::new(WireProtocol::OpenAi);
                for chunk in wire.chunks(step) { stream.feed(chunk); }
                assert_eq!(stream.confirmed_first_output, confirmed);
                assert!(!stream.should_publish_anchors());
            }
        }
    }

    #[test]
    fn anthropic_terminal_requires_valid_output_and_error_free_stream() {
        let token = b"event: content_block_start\ndata: {\"content_block\":{\"type\":\"text\",\"text\":\"hi\"}}\n\n".as_slice();
        let stop = b"event: message_stop\ndata: {}\n\n".as_slice();
        let error = b"data: {\"error\":{\"message\":\"failed\"}}\n\n".as_slice();
        for frames in [
            vec![token, error, stop], vec![stop, token], vec![token, stop, token],
            vec![token, b"event: message_stop\n\n"],
            vec![token, b"event: message_stop\ndata: {\n\n"],
            vec![token, b"event: message_stop\ndata: {\"type\":\"content_block_delta\"}\n\n"],
        ] {
            let mut stream = SseStreamInspector::new(WireProtocol::Anthropic);
            for frame in frames { stream.feed(frame); }
            stream.finish();
            assert!(!stream.should_publish_anchors());
        }
    }

    #[test]
    fn anthropic_block_start_recognizes_initial_text_and_thinking() {
        for (block, semantic) in [
            (serde_json::json!({"type":"text","text":"hi"}), true),
            (serde_json::json!({"type":"thinking","thinking":"hi"}), true),
            (serde_json::json!({"type":"text","text":""}), false),
            (serde_json::json!({"type":"tool_use","text":"ignored","name":""}), false),
        ] {
            let mut stream = SseStreamInspector::new(WireProtocol::Anthropic);
            let event = serde_json::json!({"type":"content_block_start","content_block":block});
            assert_eq!(stream.feed(format!("data: {event}\n\n").as_bytes()), semantic);
            assert_eq!(stream.semantic_events, u64::from(semantic));
        }
    }

    #[test]
    fn oversized_event_permanently_disables_anchor_publish() {
        let mut payload = b"data: ".to_vec();
        payload.extend_from_slice(&vec![b'x'; MAX_EVENT_BUF_BYTES + 128]);
        payload.extend_from_slice(b"\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n");
        let mut ins = SseStreamInspector::new(WireProtocol::OpenAi);
        for c in payload.chunks(4096) {
            ins.feed(c);
        }
        ins.finish();
        assert!(ins.frame_dropped);
        assert!(ins.saw_substantive_output);
        assert!(ins.saw_terminal_success);
        assert!(!ins.should_publish_anchors());
    }

    #[test]
    fn non_stream_zero_dom_inspector_matches_across_slabs() {
        let cases: &[(&[u8], WireProtocol, bool)] = &[
            (br#"{"id":"1","choices":[{"message":{"content":"ok"}}]}"#, WireProtocol::OpenAi, true),
            (br#"{"id":"1","error":null,"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"f","arguments":"{}"}}]}}]}"#, WireProtocol::OpenAi, true),
            (br#"{"id":"1","choices":[{"message":{"reasoning_content":"step"}}]}"#, WireProtocol::OpenAi, true),
            (br#"{"id":"1","choices":[{"text":"ok"}]}"#, WireProtocol::OpenAi, true),
            (br#"{"id":"1","choices":[{"message":{"content":[{"type":"text","text":"ok"}]}}]}"#, WireProtocol::OpenAi, true),
            // Invalid content array elements / empty object / empty choices must NOT license anchors.
            (br#"{"id":"1","choices":[{"message":{"content":[null]}}]}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","choices":[{"message":{"content":[{"type":"text","text":""}]}}]}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","choices":[{"message":{"content":[{"text":"missing-type"}]}}]}"#, WireProtocol::OpenAi, false),
            (br#"{}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","error":null,"choices":[]}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","choices":[{"message":{"role":"assistant","content":""}}]}"#, WireProtocol::OpenAi, false),
            // ID-only / incomplete buffered tool calls must NOT license hot-prefix anchors.
            (br#"{"id":"1","choices":[{"message":{"tool_calls":[{"id":"c1"}]}}]}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"f"}}]}}]}"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","error":{"message":"boom"},"choices":[{"message":{"content":"ok"}}]}"#, WireProtocol::OpenAi, false),
            (br#"{"type":"message","content":[{"type":"text","text":"ok"}]}"#, WireProtocol::Anthropic, true),
            (br#"{"type":"message","content":[{"type":"tool_use","id":"t1","name":"read","input":{}}]}"#, WireProtocol::Anthropic, true),
            (br#"{"type":"message","content":[{"type":"tool_use","id":"t1"}]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[{"type":"tool_use","id":"t1","name":"read"}]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[{"type":"thinking","thinking":"hmm"}]}"#, WireProtocol::Anthropic, true),
            // Missing or mismatched Anthropic block type must NOT license hot-prefix anchors.
            (br#"{"type":"message","content":[{"text":"missing-type"}]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[{"type":"image","text":"wrong-type"}]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[{"type":"text","thinking":"mismatched-field"}]}"#, WireProtocol::Anthropic, false),
            (br#"{}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"message","content":[{"type":"text","text":""}]}"#, WireProtocol::Anthropic, false),
            (br#"{"type":"error","error":{"type":"api_error"},"content":[{"type":"text","text":"ok"}]}"#, WireProtocol::Anthropic, false),
            (br#"[1,2,3]"#, WireProtocol::OpenAi, false),
            (br#"{"id":"1","choices":[{"message":{"content":"ok"}}]} trailing"#, WireProtocol::OpenAi, false),
        ];
        for &(raw, proto, want) in cases {
            assert_eq!(inspect_non_stream_success(proto, raw), want, "slice {:?}", String::from_utf8_lossy(raw));
            let slabs: Vec<Bytes> = raw.chunks(5).map(Bytes::copy_from_slice).collect();
            assert_eq!(inspect_non_stream_success_chunks(proto, &slabs), want, "slabs {:?}", String::from_utf8_lossy(raw));
        }
        // Huge 200 KiB top-level key spanning multiple slabs validates with zero heap key buffering.
        let mut huge = Vec::with_capacity(210_000);
        huge.extend_from_slice(br#"{"#);
        huge.push(b'"');
        huge.resize(huge.len() + 200_000, b'k');
        huge.extend_from_slice(br#"":1,"choices":[{"message":{"content":"ok"}}]}"#);
        let slabs: Vec<Bytes> = huge.chunks(4096).map(Bytes::copy_from_slice).collect();
        assert!(inspect_non_stream_success_chunks(WireProtocol::OpenAi, &slabs));

        let (ok, usage, pt, ct, ot) = inspect_non_stream_usage_detail_chunks(
            WireProtocol::Anthropic,
            &[Bytes::from_static(
                br#"{"type":"message","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":10,"cache_read_input_tokens":500,"cache_creation_input_tokens":200,"output_tokens":7}}"#,
            )],
        );
        assert!(ok);
        assert_eq!(usage, CacheUsage::Hit);
        assert_eq!(pt, Some(710));
        assert_eq!(ct, Some(500));
        assert_eq!(ot, Some(7));
    }
}
