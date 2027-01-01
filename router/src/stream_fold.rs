//! Single-pass strict RFC 8259 streaming JSON parser into a fixed-slab, hard-capped `CompactArena`.
//!
//! Design (`DESIGN.md §3.2`):
//! - Every parsed product (string / number bytes, array & object chunk nodes, `CompactVal`s inside
//!   them, `FoldedSlot` records) lives in fixed `64 KiB` slabs of a [`CompactArena`]. Old slabs are
//!   NEVER reallocated or copied (only the tiny slab *directory* grows) so there is no 2x `Vec`
//!   doubling peak. Before any new slab is created the arena checks
//!   `allocated_bytes + SLAB_COST <= MAX_COMPACT_BYTES (16 MiB)`.
//! - Strings are decoded once (escapes resolved, UTF-8 and UTF-16 surrogates validated) into a
//!   *virtual contiguous string space* made of consecutive slabs, so a string may span slabs
//!   without ever being copied or reallocated.
//! - Arrays/objects are chained fixed-size chunks (16 inline slots). Duplicate object keys are
//!   resolved last-wins in the *first* key position (identical to `orjson`/`serde_json`/CPython `dict`).
//! - A string that is the direct value of key `"url" | "data" | "image_url"` anywhere below the
//!   top-level `"messages"` member and whose raw JSON bytes (excluding quotes) exceed 32 KiB is
//!   NOT stored: it becomes the typed variant `CompactVal::Folded(slot_id)`. The variant is
//!   disjoint from `CompactVal::Str`, therefore no literal string can ever collide with a folded
//!   marker. Folded content is later streamed straight from the raw `ChunkedBody` range.
//! - The scanner is a strict RFC 8259 validator; cancellation / deadline are polled every
//!   `64 KiB` of raw bytes or `4096` structural tokens.

use crate::budget::ChunkedBody;
use crate::crypto::Blake2b16;
use bytes::Bytes;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const SLAB_BYTES: usize = 64 * 1024;
/// Directory-table bookkeeping charged per slab on top of the slab payload itself.
pub const SLAB_DIR_COST: usize = 32;
pub const SLAB_COST: usize = SLAB_BYTES + SLAB_DIR_COST;
pub const MAX_COMPACT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_STRUCT_TOKENS: usize = 300_000;
pub const MAX_NESTING_DEPTH: usize = 1024;
pub const FOLD_MIN_RAW_BYTES: usize = 32 * 1024;
pub const CHECK_EVERY_BYTES: usize = 64 * 1024;
pub const CHECK_EVERY_TOKENS: usize = 4096;
pub const CHUNK_SLOTS: usize = 16;
const NIL: u32 = u32::MAX;
const HEAD_KEEP: usize = 64;
const LINEAR_DEDUPE_MAX: u32 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    InvalidJson,
    TooComplex,
    ArenaLimit,
    HostCreditUnavailable,
    Cancelled,
    TimedOut,
}

impl std::fmt::Display for FoldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FoldError::InvalidJson => write!(f, "invalid JSON"),
            FoldError::TooComplex => write!(f, "request payload too complex"),
            FoldError::ArenaLimit => write!(f, "request metadata exceeds 16 MiB parser arena limit"),
            FoldError::HostCreditUnavailable => write!(f, "host memory credit unavailable"),
            FoldError::Cancelled => write!(f, "parse cancelled"),
            FoldError::TimedOut => write!(f, "parse timed out"),
        }
    }
}

impl std::error::Error for FoldError {}

// ---------------------------------------------------------------------------------------------
// Arena value types
// ---------------------------------------------------------------------------------------------

/// Decoded UTF-8 bytes stored in the arena's virtual string space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStr {
    off: u32,
    len: u32,
}

impl ArenaStr {
    pub const EMPTY: ArenaStr = ArenaStr { off: 0, len: 0 };
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayHead {
    first: u32,
    len: u32,
}

impl ArrayHead {
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjHead {
    first: u32,
    len: u32,
}

impl ObjHead {
    /// Number of UNIQUE keys (duplicates already resolved last-wins).
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactVal {
    Null,
    Bool(bool),
    /// Raw RFC 8259 number text.
    Num(ArenaStr),
    Str(ArenaStr),
    /// Typed folded-string slot id (never a text sentinel).
    Folded(u32),
    Array(ArrayHead),
    Object(ObjHead),
}

#[derive(Clone, Copy)]
struct ArrayChunk {
    vals: [CompactVal; CHUNK_SLOTS],
    n: u8,
    next: u32,
}

#[derive(Clone, Copy)]
struct ObjEntry {
    key: ArenaStr,
    val: CompactVal,
}

#[derive(Clone, Copy)]
struct ObjChunk {
    entries: [ObjEntry; CHUNK_SLOTS],
    n: u8,
    next: u32,
}

/// Metadata of one folded (not stored) long string. `byte_start..byte_end` is the RAW JSON range
/// (without the surrounding quotes) inside the original `ChunkedBody`.
#[derive(Debug, Clone, Copy)]
pub struct FoldedSlot {
    pub byte_start: u64,
    pub byte_end: u64,
    /// Unicode scalar count of the DECODED string (Python `len(str)`).
    pub char_len: u64,
    /// `True` iff every decoded char is ASCII (Python `str.isascii()`).
    pub is_ascii: bool,
    /// Unescaped strings are already decoded in the original body.
    has_escapes: bool,
    /// First (up to 64) decoded UTF-8 bytes (whole chars only); stored in the arena string slabs.
    pub head: ArenaStr,
}

const EMPTY_VAL: CompactVal = CompactVal::Null;

/// Fixed-size-slab typed pool: each inner `Vec` is created with its final capacity and never grows.
struct Slabs<T: Copy> {
    slabs: Vec<Vec<T>>,
    per: usize,
}

impl<T: Copy> Slabs<T> {
    fn new() -> Self {
        let per = (SLAB_BYTES / std::mem::size_of::<T>()).max(1);
        Self { slabs: Vec::new(), per }
    }
    #[inline]
    fn needs_new_slab(&self) -> bool {
        match self.slabs.last() {
            None => true,
            Some(s) => s.len() >= self.per,
        }
    }
    /// Caller must have charged a slab if `needs_new_slab()`.
    fn push(&mut self, v: T) -> u32 {
        if self.needs_new_slab() {
            self.slabs.push(Vec::with_capacity(self.per));
        }
        let si = self.slabs.len() - 1;
        let s = &mut self.slabs[si];
        debug_assert!(s.len() < s.capacity());
        s.push(v);
        (si * self.per + s.len() - 1) as u32
    }
    #[inline]
    fn get(&self, id: u32) -> &T {
        let id = id as usize;
        &self.slabs[id / self.per][id % self.per]
    }
    #[inline]
    fn get_mut(&mut self, id: u32) -> &mut T {
        let id = id as usize;
        &mut self.slabs[id / self.per][id % self.per]
    }
    fn slab_count(&self) -> usize {
        self.slabs.len()
    }
    /// Bytes already physically written into permanent slabs (strictly excludes unallocated
    /// capacity and any transient auxiliary scratch memory).
    fn touched_bytes(&self) -> usize {
        let full = self.slabs.len().saturating_sub(1).saturating_mul(self.per);
        let tail = self.slabs.last().map_or(0, Vec::len);
        full.saturating_add(tail).saturating_mul(std::mem::size_of::<T>())
    }
}

pub struct CompactArena {
    str_slabs: Vec<Box<[u8]>>,
    str_pos: usize,
    str_touched: usize,
    arr: Slabs<ArrayChunk>,
    obj: Slabs<ObjChunk>,
    folded: Slabs<FoldedSlot>,
    allocated_bytes: usize,
    credit: Option<Box<dyn FnMut(usize, usize) -> bool + Send>>,
}

impl Default for CompactArena {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactArena {
    pub fn new() -> Self {
        Self {
            str_slabs: Vec::new(),
            str_pos: 0,
            str_touched: 0,
            arr: Slabs::new(),
            obj: Slabs::new(),
            folded: Slabs::new(),
            allocated_bytes: 0,
            credit: None,
        }
    }

    /// Create an arena whose credit hook receives `(permanent_touched_bytes, next_peak_bytes)`
    /// BEFORE every slab or auxiliary allocation. `permanent_touched_bytes` counts ONLY bytes
    /// already written into permanent slabs (never transient `KeyTable` scratch or pending slabs)
    /// and is guaranteed monotonically non-decreasing until the arena drops.
    pub fn with_credit(credit: impl FnMut(usize, usize) -> bool + Send + 'static) -> Self {
        let mut arena = Self::new();
        arena.credit = Some(Box::new(credit));
        arena
    }

    /// Strict physical byte ledger (slab payloads + directory bookkeeping + active aux scratch).
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Bytes already written into permanent arena slabs that will not be freed until this
    /// arena drops (strictly excludes `KeyTable` / auxiliary scratch and unwritten tail space).
    #[inline]
    pub fn permanent_touched_bytes(&self) -> usize {
        self.str_touched
            .saturating_add(self.arr.touched_bytes())
            .saturating_add(self.obj.touched_bytes())
            .saturating_add(self.folded.touched_bytes())
    }

    pub fn slab_count(&self) -> usize {
        self.str_slabs.len() + self.arr.slab_count() + self.obj.slab_count() + self.folded.slab_count()
    }

    fn charge_bytes(&mut self, bytes: usize) -> Result<(), FoldError> {
        let next = self.allocated_bytes.saturating_add(bytes);
        if next > MAX_COMPACT_BYTES {
            return Err(FoldError::ArenaLimit);
        }
        let touched = self.permanent_touched_bytes();
        if let Some(check) = self.credit.as_mut() {
            if !check(touched, next) {
                return Err(FoldError::HostCreditUnavailable);
            }
        }
        self.allocated_bytes = next;
        Ok(())
    }

    fn charge_slab(&mut self) -> Result<(), FoldError> {
        self.charge_bytes(SLAB_COST)
    }

    /// Charge auxiliary parser scratch memory (e.g., `KeyTable` hash slots) against the same hard
    /// `MAX_COMPACT_BYTES` ledger so peak heap allocation during parsing can never exceed 16 MiB.
    fn charge_aux(&mut self, bytes: usize) -> Result<(), FoldError> {
        self.charge_bytes(bytes)
    }

    fn release_aux(&mut self, bytes: usize) {
        self.allocated_bytes = self.allocated_bytes.saturating_sub(bytes);
    }

    // ---- strings ----

    #[inline]
    fn str_pos_u32(&self) -> u32 {
        self.str_pos as u32
    }

    /// Append decoded bytes into the virtual string space (may span slabs).
    pub fn str_push(&mut self, mut data: &[u8]) -> Result<(), FoldError> {
        while !data.is_empty() {
            let si = self.str_pos / SLAB_BYTES;
            if si >= self.str_slabs.len() {
                self.charge_slab()?;
                self.str_slabs.push(vec![0u8; SLAB_BYTES].into_boxed_slice());
            }
            let off = self.str_pos % SLAB_BYTES;
            let take = (SLAB_BYTES - off).min(data.len());
            self.str_slabs[si][off..off + take].copy_from_slice(&data[..take]);
            self.str_pos += take;
            if self.str_pos > self.str_touched {
                self.str_touched = self.str_pos;
            }
            data = &data[take..];
        }
        Ok(())
    }

    /// Rewind the string bump pointer (only valid for the most recent string allocation).
    fn str_rewind(&mut self, to: u32) {
        debug_assert!((to as usize) <= self.str_pos);
        self.str_pos = to as usize;
    }

    /// Store a standalone string (utility used by tests and by `FoldedSlot.head`).
    pub fn alloc_str(&mut self, data: &[u8]) -> Result<ArenaStr, FoldError> {
        let off = self.str_pos_u32();
        self.str_push(data)?;
        Ok(ArenaStr { off, len: data.len() as u32 })
    }

    pub fn str_segments(&self, s: ArenaStr) -> StrSegs<'_> {
        StrSegs { arena: self, pos: s.off as usize, end: s.off as usize + s.len as usize }
    }

    pub fn str_to_vec(&self, s: ArenaStr) -> Vec<u8> {
        let mut v = Vec::with_capacity(s.len());
        for seg in self.str_segments(s) {
            v.extend_from_slice(seg);
        }
        v
    }

    pub fn str_eq_bytes(&self, s: ArenaStr, other: &[u8]) -> bool {
        if s.len() != other.len() {
            return false;
        }
        let mut p = 0usize;
        for seg in self.str_segments(s) {
            if &other[p..p + seg.len()] != seg {
                return false;
            }
            p += seg.len();
        }
        true
    }

    pub fn str_eq(&self, a: ArenaStr, b: ArenaStr) -> bool {
        if a.len != b.len {
            return false;
        }
        if a.off == b.off {
            return true;
        }
        let mut ia = self.str_segments(a);
        let mut ib = self.str_segments(b);
        let mut sa: &[u8] = &[];
        let mut sb: &[u8] = &[];
        loop {
            if sa.is_empty() {
                sa = ia.next().unwrap_or(&[]);
            }
            if sb.is_empty() {
                sb = ib.next().unwrap_or(&[]);
            }
            if sa.is_empty() || sb.is_empty() {
                return sa.is_empty() && sb.is_empty();
            }
            let n = sa.len().min(sb.len());
            if sa[..n] != sb[..n] {
                return false;
            }
            sa = &sa[n..];
            sb = &sb[n..];
        }
    }

    /// Python `len(str)` for a stored string (Unicode scalar count).
    pub fn str_char_len(&self, s: ArenaStr) -> usize {
        let mut n = 0usize;
        for seg in self.str_segments(s) {
            n += seg.iter().filter(|&&b| (b & 0xC0) != 0x80).count();
        }
        n
    }

    pub fn str_is_ascii(&self, s: ArenaStr) -> bool {
        self.str_segments(s).all(|seg| seg.is_ascii())
    }

    // ---- arrays ----

    fn alloc_arr_chunk(&mut self) -> Result<u32, FoldError> {
        if self.arr.needs_new_slab() {
            self.charge_slab()?;
        }
        Ok(self.arr.push(ArrayChunk { vals: [EMPTY_VAL; CHUNK_SLOTS], n: 0, next: NIL }))
    }

    fn alloc_obj_chunk(&mut self) -> Result<u32, FoldError> {
        if self.obj.needs_new_slab() {
            self.charge_slab()?;
        }
        let empty = ObjEntry { key: ArenaStr::EMPTY, val: EMPTY_VAL };
        Ok(self.obj.push(ObjChunk { entries: [empty; CHUNK_SLOTS], n: 0, next: NIL }))
    }

    /// Test/diagnostic hook: allocate one raw array chunk node (counts against the 16 MiB ledger).
    pub fn debug_alloc_array_chunk(&mut self) -> Result<(), FoldError> {
        self.alloc_arr_chunk().map(|_| ())
    }

    fn push_folded(&mut self, slot: FoldedSlot) -> Result<u32, FoldError> {
        if self.folded.needs_new_slab() {
            self.charge_slab()?;
        }
        Ok(self.folded.push(slot))
    }

    pub fn folded(&self, id: u32) -> &FoldedSlot {
        self.folded.get(id)
    }

    pub fn folded_count(&self) -> usize {
        self.folded.slabs.iter().map(|s| s.len()).sum()
    }

    pub fn arr_iter(&self, h: &ArrayHead) -> ArrIter<'_> {
        ArrIter { arena: self, chunk: h.first, idx: 0 }
    }

    /// Chunk ids for O(1) random access (`arr_get`).
    pub fn arr_chunk_ids(&self, h: &ArrayHead) -> Vec<u32> {
        let mut ids = Vec::with_capacity((h.len as usize + CHUNK_SLOTS - 1) / CHUNK_SLOTS);
        let mut c = h.first;
        while c != NIL {
            ids.push(c);
            c = self.arr.get(c).next;
        }
        ids
    }

    pub fn arr_get(&self, ids: &[u32], idx: usize) -> CompactVal {
        self.arr.get(ids[idx / CHUNK_SLOTS]).vals[idx % CHUNK_SLOTS]
    }

    pub fn obj_iter(&self, h: &ObjHead) -> ObjIter<'_> {
        ObjIter { arena: self, chunk: h.first, idx: 0 }
    }

    /// Last-wins lookup of `key` (keys are already unique in the arena).
    pub fn obj_get(&self, h: &ObjHead, key: &[u8]) -> Option<CompactVal> {
        for (k, v) in self.obj_iter(h) {
            if self.str_eq_bytes(k, key) {
                return Some(v);
            }
        }
        None
    }

    pub fn obj_contains(&self, h: &ObjHead, key: &[u8]) -> bool {
        self.obj_get(h, key).is_some()
    }
}

pub struct StrSegs<'a> {
    arena: &'a CompactArena,
    pos: usize,
    end: usize,
}

impl<'a> Iterator for StrSegs<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.pos >= self.end {
            return None;
        }
        let si = self.pos / SLAB_BYTES;
        let off = self.pos % SLAB_BYTES;
        let take = (SLAB_BYTES - off).min(self.end - self.pos);
        let s = &self.arena.str_slabs[si][off..off + take];
        self.pos += take;
        Some(s)
    }
}

pub struct ArrIter<'a> {
    arena: &'a CompactArena,
    chunk: u32,
    idx: usize,
}

impl<'a> Iterator for ArrIter<'a> {
    type Item = CompactVal;
    fn next(&mut self) -> Option<CompactVal> {
        loop {
            if self.chunk == NIL {
                return None;
            }
            let c = self.arena.arr.get(self.chunk);
            if self.idx < c.n as usize {
                let v = c.vals[self.idx];
                self.idx += 1;
                return Some(v);
            }
            self.chunk = c.next;
            self.idx = 0;
        }
    }
}

pub struct ObjIter<'a> {
    arena: &'a CompactArena,
    chunk: u32,
    idx: usize,
}

impl<'a> Iterator for ObjIter<'a> {
    type Item = (ArenaStr, CompactVal);
    fn next(&mut self) -> Option<(ArenaStr, CompactVal)> {
        loop {
            if self.chunk == NIL {
                return None;
            }
            let c = self.arena.obj.get(self.chunk);
            if self.idx < c.n as usize {
                let e = c.entries[self.idx];
                self.idx += 1;
                return Some((e.key, e.val));
            }
            self.chunk = c.next;
            self.idx = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Parse result
// ---------------------------------------------------------------------------------------------

pub struct ParsedDoc {
    pub arena: CompactArena,
    pub root: CompactVal,
    pub folded_strings: u64,
    pub folded_bytes: u64,
    pub tokens: usize,
}

impl ParsedDoc {
    pub fn slot(&self, id: u32) -> &FoldedSlot {
        self.arena.folded(id)
    }
    /// Decoded head (<=64 bytes) of a folded string.
    pub fn folded_head(&self, id: u32) -> Vec<u8> {
        self.arena.str_to_vec(self.arena.folded(id).head)
    }
}

// ---------------------------------------------------------------------------------------------
// Number helpers
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NumVal {
    Int(i64),
    UInt(u64),
    Float(f64),
}

impl NumVal {
    pub fn is_zero(&self) -> bool {
        match *self {
            NumVal::Int(i) => i == 0,
            NumVal::UInt(u) => u == 0,
            NumVal::Float(f) => f == 0.0,
        }
    }
    pub fn as_f64(&self) -> f64 {
        match *self {
            NumVal::Int(i) => i as f64,
            NumVal::UInt(u) => u as f64,
            NumVal::Float(f) => f,
        }
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            NumVal::Float(_) => "float",
            _ => "int",
        }
    }
}

/// Mirror of `orjson.loads` number typing: integer syntax that fits `i64`/`u64` -> int, else float.
pub fn classify_number(text: &[u8]) -> NumVal {
    let s = std::str::from_utf8(text).unwrap_or("0");
    let is_intish = !text.iter().any(|&b| b == b'.' || b == b'e' || b == b'E');
    if is_intish {
        if let Ok(i) = s.parse::<i64>() {
            return NumVal::Int(i);
        }
        if let Ok(u) = s.parse::<u64>() {
            return NumVal::UInt(u);
        }
    }
    NumVal::Float(s.parse::<f64>().unwrap_or(0.0))
}

/// Max significant decimal digits kept by [`float_from_arena`] before the sticky digit (IEEE-754 binary64 needs
/// at most 767 digits to decide every rounding; 800 leaves headroom).
const FLOAT_KEEP_DIGITS: usize = 800;
/// Stack scratch for the normalised literal: sign + 800 digits + sticky + `e` + exponent text.
const FLOAT_SCRATCH: usize = 2048;
/// Decimal magnitudes beyond these bounds are decided without calling the float parser.
const FLOAT_MAG_INF: i64 = 400;
const FLOAT_MAG_ZERO: i64 = -400;

/// Exact IEEE-754 value of a JSON number stored in the arena, computed with ZERO heap allocation: the segments
/// are streamed through a fixed `[u8; 2048]` stack buffer that holds the normalised literal (no integer leading
/// zeros, no trailing zeros, leading fraction zeros folded into the exponent, at most 800 significant digits plus
/// ONE sticky `1` when any later digit is non-zero), and only that short string reaches `str::parse::<f64>`.
/// Out-of-range magnitudes are decided arithmetically (`±inf` / `±0.0`). Input must be a valid JSON number
/// (guaranteed by the scanner); a malformed value yields `0.0`.
pub fn float_from_arena(arena: &CompactArena, s: ArenaStr) -> f64 {
    #[derive(PartialEq, Clone, Copy)]
    enum Ph {
        Sign,
        Int,
        Frac,
        ExpSign,
        Exp,
    }
    let mut buf = [0u8; FLOAT_SCRATCH];
    let mut nd = 0usize; // digits stored in buf[1..]
    let mut total: i64 = 0; // significant digit positions seen (after the first non-zero digit)
    let mut sticky = false;
    let mut neg = false;
    let mut frac_len: i64 = 0;
    let mut exp_neg = false;
    let mut exp_val: i64 = 0;
    let mut ph = Ph::Sign;
    for seg in arena.str_segments(s) {
        for &b in seg {
            match ph {
                Ph::Sign if b == b'-' => {
                    neg = true;
                    ph = Ph::Int;
                    continue;
                }
                Ph::Sign | Ph::Int | Ph::Frac if b.is_ascii_digit() => {
                    if ph == Ph::Sign {
                        ph = Ph::Int;
                    }
                    if ph == Ph::Frac {
                        frac_len += 1;
                    }
                    if total == 0 && b == b'0' {
                        continue; // leading zero (integer or fraction): value-neutral
                    }
                    total += 1;
                    if nd < FLOAT_KEEP_DIGITS {
                        buf[1 + nd] = b;
                        nd += 1;
                    } else if b != b'0' {
                        sticky = true;
                    }
                }
                Ph::Int if b == b'.' => ph = Ph::Frac,
                Ph::Int | Ph::Frac if b == b'e' || b == b'E' => ph = Ph::ExpSign,
                Ph::ExpSign if b == b'+' || b == b'-' => {
                    exp_neg = b == b'-';
                    ph = Ph::Exp;
                }
                Ph::ExpSign | Ph::Exp if b.is_ascii_digit() => {
                    ph = Ph::Exp;
                    if exp_val < (1 << 40) {
                        exp_val = exp_val * 10 + (b - b'0') as i64;
                    }
                }
                _ => return 0.0,
            }
        }
    }
    let signed_zero = if neg { -0.0 } else { 0.0 };
    if total == 0 {
        return signed_zero;
    }
    // trailing zeros of the kept digits are value-neutral (only when no sticky digit follows them)
    if sticky {
        buf[1 + nd] = b'1';
        nd += 1;
    } else {
        while nd > 0 && buf[nd] == b'0' {
            nd -= 1;
        }
    }
    let exp10 = (if exp_neg { -exp_val } else { exp_val }) - frac_len + (total - nd as i64);
    let mag = exp10 + nd as i64; // value is in [10^(mag-1), 10^mag)
    if mag > FLOAT_MAG_INF {
        return if neg { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if mag < FLOAT_MAG_ZERO {
        return signed_zero;
    }
    let mut start = 1usize;
    if neg {
        buf[0] = b'-';
        start = 0;
    }
    let mut end = 1 + nd;
    buf[end] = b'e';
    end += 1;
    // exponent text (|exp10| <= ~15M + 1200): written backwards into a small array
    let mut tmp = [0u8; 24];
    let mut t = tmp.len();
    let mut v = exp10.unsigned_abs();
    loop {
        t -= 1;
        tmp[t] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if exp10 < 0 {
        t -= 1;
        tmp[t] = b'-';
    }
    buf[end..end + (tmp.len() - t)].copy_from_slice(&tmp[t..]);
    end += tmp.len() - t;
    std::str::from_utf8(&buf[start..end]).ok().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0)
}

/// [`classify_number`] over an arena string without copying the literal to the heap: integer syntax that fits
/// `i64` / `u64` -> int (decided on a 32-byte stack copy), everything else -> [`float_from_arena`].
pub fn classify_number_from_arena(arena: &CompactArena, s: ArenaStr) -> NumVal {
    if s.len() <= 24 {
        let mut b = [0u8; 24];
        let mut n = 0usize;
        for seg in arena.str_segments(s) {
            b[n..n + seg.len()].copy_from_slice(seg);
            n += seg.len();
        }
        return classify_number(&b[..n]);
    }
    NumVal::Float(float_from_arena(arena, s))
}

// ---------------------------------------------------------------------------------------------
// Reader over ChunkedBody
// ---------------------------------------------------------------------------------------------

struct Reader<'a> {
    chunks: &'a [Bytes],
    ci: usize,
    off: usize,
    abs: u64,
}

impl<'a> Reader<'a> {
    fn new(chunks: &'a [Bytes]) -> Self {
        Self { chunks, ci: 0, off: 0, abs: 0 }
    }

    /// Unconsumed bytes of the current (non-empty) chunk; empty slice at EOF.
    #[inline]
    fn rest(&mut self) -> &'a [u8] {
        let chunks: &'a [Bytes] = self.chunks;
        while self.ci < chunks.len() && self.off >= chunks[self.ci].len() {
            self.ci += 1;
            self.off = 0;
        }
        if self.ci >= chunks.len() {
            return &[];
        }
        &chunks[self.ci][self.off..]
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.off += n;
        self.abs += n as u64;
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.rest().first().copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.consume(1);
        Some(b)
    }
}

// ---------------------------------------------------------------------------------------------
// String accumulator
// ---------------------------------------------------------------------------------------------

enum Esc {
    None,
    Backslash,
    Hex { n: u8, val: u32 },
    HiBackslash { hi: u32 },
    HiU { hi: u32 },
    LoHex { hi: u32, n: u8, val: u32 },
}

struct StrAcc {
    fold_ok: bool,
    folded: bool,
    start_pos: u32,
    raw: usize,
    chars: u64,
    ascii: bool,
    has_escapes: bool,
    head: [u8; HEAD_KEEP],
    head_len: usize,
    head_full: bool,
}

impl StrAcc {
    fn new(fold_ok: bool, start_pos: u32) -> Self {
        Self {
            fold_ok,
            folded: false,
            start_pos,
            raw: 0,
            chars: 0,
            ascii: true,
            has_escapes: false,
            head: [0u8; HEAD_KEEP],
            head_len: 0,
            head_full: false,
        }
    }

    #[inline]
    fn maybe_fold(&mut self, arena: &mut CompactArena) {
        if self.fold_ok && !self.folded && self.raw > FOLD_MIN_RAW_BYTES {
            self.folded = true;
            arena.str_rewind(self.start_pos);
        }
    }

    fn emit_ascii(&mut self, arena: &mut CompactArena, run: &[u8]) -> Result<(), FoldError> {
        self.chars += run.len() as u64;
        if self.fold_ok && !self.head_full {
            let room = HEAD_KEEP - self.head_len;
            let take = room.min(run.len());
            self.head[self.head_len..self.head_len + take].copy_from_slice(&run[..take]);
            self.head_len += take;
            if self.head_len >= HEAD_KEEP {
                self.head_full = true;
            }
        }
        self.maybe_fold(arena);
        if !self.folded {
            arena.str_push(run)?;
        }
        Ok(())
    }

    /// One complete non-ASCII (or escape-produced) char encoded as UTF-8.
    fn emit_char(&mut self, arena: &mut CompactArena, ch: &[u8]) -> Result<(), FoldError> {
        self.chars += 1;
        if ch.len() > 1 {
            self.ascii = false;
        }
        if self.fold_ok && !self.head_full {
            if self.head_len + ch.len() <= HEAD_KEEP {
                self.head[self.head_len..self.head_len + ch.len()].copy_from_slice(ch);
                self.head_len += ch.len();
            } else {
                self.head_full = true;
            }
        }
        self.maybe_fold(arena);
        if !self.folded {
            arena.str_push(ch)?;
        }
        Ok(())
    }
}

enum StrOut {
    Stored(ArenaStr),
    Folded(u32),
}

#[inline]
fn hex_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn encode_utf8(cp: u32, out: &mut [u8; 4]) -> usize {
    if cp < 0x80 {
        out[0] = cp as u8;
        1
    } else if cp < 0x800 {
        out[0] = 0xC0 | (cp >> 6) as u8;
        out[1] = 0x80 | (cp & 0x3F) as u8;
        2
    } else if cp < 0x10000 {
        out[0] = 0xE0 | (cp >> 12) as u8;
        out[1] = 0x80 | ((cp >> 6) & 0x3F) as u8;
        out[2] = 0x80 | (cp & 0x3F) as u8;
        3
    } else {
        out[0] = 0xF0 | (cp >> 18) as u8;
        out[1] = 0x80 | ((cp >> 12) & 0x3F) as u8;
        out[2] = 0x80 | ((cp >> 6) & 0x3F) as u8;
        out[3] = 0x80 | (cp & 0x3F) as u8;
        4
    }
}

/// 256-entry table: bytes that may be copied verbatim inside a JSON string (printable ASCII except `"` / `\`).
const fn build_plain_table() -> [bool; 256] {
    let mut t = [false; 256];
    let mut i = 0x20usize;
    while i < 0x80 {
        t[i] = true;
        i += 1;
    }
    t[b'"' as usize] = false;
    t[b'\\' as usize] = false;
    t
}
static PLAIN: [bool; 256] = build_plain_table();

// ---------------------------------------------------------------------------------------------
// Object key table (large-object dedupe)
// ---------------------------------------------------------------------------------------------

struct KeyTable {
    slots: Vec<u64>, // 0 = empty, else ((chunk << 8) | slot) + 1
    mask: usize,
    count: usize,
    state: RandomState,
}

impl KeyTable {
    fn with_entries(arena: &mut CompactArena, n: usize) -> Result<Self, FoldError> {
        let cap = (n * 4).next_power_of_two().max(64);
        let bytes = cap.saturating_mul(std::mem::size_of::<u64>());
        arena.charge_aux(bytes)?;
        Ok(Self { slots: vec![0u64; cap], mask: cap - 1, count: 0, state: RandomState::new() })
    }

    fn charged_bytes(&self) -> usize {
        self.slots.len().saturating_mul(std::mem::size_of::<u64>())
    }

    fn hash(&self, arena: &CompactArena, key: ArenaStr) -> u64 {
        let mut h = self.state.build_hasher();
        for seg in arena.str_segments(key) {
            h.write(seg);
        }
        h.finish()
    }

    fn find(&self, arena: &CompactArena, key: ArenaStr) -> Option<(u32, u8)> {
        let mut i = (self.hash(arena, key) as usize) & self.mask;
        loop {
            let s = self.slots[i];
            if s == 0 {
                return None;
            }
            let packed = s - 1;
            let (c, sl) = ((packed >> 8) as u32, (packed & 0xff) as u8);
            if arena.str_eq(arena.obj.get(c).entries[sl as usize].key, key) {
                return Some((c, sl));
            }
            i = (i + 1) & self.mask;
        }
    }

    fn insert_nogrow(&mut self, arena: &CompactArena, key: ArenaStr, chunk: u32, slot: u8) {
        let mut i = (self.hash(arena, key) as usize) & self.mask;
        while self.slots[i] != 0 {
            i = (i + 1) & self.mask;
        }
        self.slots[i] = (((chunk as u64) << 8) | slot as u64) + 1;
        self.count += 1;
    }

    fn insert(
        &mut self,
        arena: &mut CompactArena,
        key: ArenaStr,
        chunk: u32,
        slot: u8,
        first_chunk: u32,
    ) -> Result<(), FoldError> {
        if (self.count + 1) * 2 > self.slots.len() {
            // Rebuild from the chunk chain (which already contains the entry being inserted).
            // Drop old buffer before allocating or account for both so transient peak stays <= 16 MiB.
            let old_bytes = self.charged_bytes();
            let ncap = self.slots.len().saturating_mul(2);
            let new_bytes = ncap.saturating_mul(std::mem::size_of::<u64>());
            // Release old vec BEFORE allocating new vec so peak physical RAM never holds both.
            self.slots = Vec::new();
            arena.release_aux(old_bytes);
            if let Err(e) = arena.charge_aux(new_bytes) {
                self.mask = 0;
                self.count = 0;
                return Err(e);
            }
            self.slots = vec![0u64; ncap];
            self.mask = ncap - 1;
            self.count = 0;
            let mut c = first_chunk;
            while c != NIL {
                let ch = arena.obj.get(c);
                for s in 0..ch.n as usize {
                    self.insert_nogrow(arena, ch.entries[s].key, c, s as u8);
                }
                c = ch.next;
            }
            return Ok(());
        }
        self.insert_nogrow(arena, key, chunk, slot);
        Ok(())
    }
}

struct ObjBuild {
    head: u32,
    tail: u32,
    len: u32,
    table: Option<KeyTable>,
}

impl ObjBuild {
    fn new() -> Self {
        Self { head: NIL, tail: NIL, len: 0, table: None }
    }

    fn release_table(&mut self, arena: &mut CompactArena) {
        if let Some(t) = self.table.take() {
            let bytes = t.charged_bytes();
            drop(t);
            arena.release_aux(bytes);
        }
    }

    fn find(&self, arena: &CompactArena, key: ArenaStr) -> Option<(u32, u8)> {
        if let Some(t) = &self.table {
            return t.find(arena, key);
        }
        let mut c = self.head;
        while c != NIL {
            let ch = arena.obj.get(c);
            for s in 0..ch.n as usize {
                if arena.str_eq(ch.entries[s].key, key) {
                    return Some((c, s as u8));
                }
            }
            c = ch.next;
        }
        None
    }

    fn push(&mut self, arena: &mut CompactArena, key: ArenaStr, val: CompactVal) -> Result<(), FoldError> {
        let need_chunk = self.tail == NIL || arena.obj.get(self.tail).n as usize >= CHUNK_SLOTS;
        if need_chunk {
            let nc = arena.alloc_obj_chunk()?;
            if self.tail == NIL {
                self.head = nc;
            } else {
                arena.obj.get_mut(self.tail).next = nc;
            }
            self.tail = nc;
        }
        let ch = arena.obj.get_mut(self.tail);
        let slot = ch.n;
        ch.entries[slot as usize] = ObjEntry { key, val };
        ch.n += 1;
        self.len += 1;
        let tail = self.tail;
        if let Some(t) = &mut self.table {
            t.insert(arena, key, tail, slot, self.head)?;
        } else if self.len > LINEAR_DEDUPE_MAX {
            let mut t = KeyTable::with_entries(arena, self.len as usize)?;
            let mut c = self.head;
            while c != NIL {
                let ch = arena.obj.get(c);
                for s in 0..ch.n as usize {
                    t.insert_nogrow(arena, ch.entries[s].key, c, s as u8);
                }
                c = ch.next;
            }
            self.table = Some(t);
        }
        Ok(())
    }
}

struct ArrBuild {
    head: u32,
    tail: u32,
    len: u32,
}

impl ArrBuild {
    fn push(&mut self, arena: &mut CompactArena, v: CompactVal) -> Result<(), FoldError> {
        let need_chunk = self.tail == NIL || arena.arr.get(self.tail).n as usize >= CHUNK_SLOTS;
        if need_chunk {
            let nc = arena.alloc_arr_chunk()?;
            if self.tail == NIL {
                self.head = nc;
            } else {
                arena.arr.get_mut(self.tail).next = nc;
            }
            self.tail = nc;
        }
        let ch = arena.arr.get_mut(self.tail);
        ch.vals[ch.n as usize] = v;
        ch.n += 1;
        self.len += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------------------------

struct Parser<'a> {
    rd: Reader<'a>,
    arena: CompactArena,
    tokens: usize,
    cancel: &'a AtomicBool,
    deadline: Instant,
    bytes_since: usize,
    tok_since: usize,
    folded_strings: u64,
    folded_bytes: u64,
    fold_enabled: bool,
}

fn is_fold_key(arena: &CompactArena, k: ArenaStr) -> bool {
    match k.len() {
        3 => arena.str_eq_bytes(k, b"url"),
        4 => arena.str_eq_bytes(k, b"data"),
        9 => arena.str_eq_bytes(k, b"image_url"),
        _ => false,
    }
}

impl<'a> Parser<'a> {
    fn check(&self) -> Result<(), FoldError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(FoldError::Cancelled);
        }
        if Instant::now() >= self.deadline {
            return Err(FoldError::TimedOut);
        }
        Ok(())
    }

    #[inline]
    fn tick_bytes(&mut self, n: usize) -> Result<(), FoldError> {
        self.bytes_since += n;
        if self.bytes_since >= CHECK_EVERY_BYTES {
            self.bytes_since = 0;
            self.check()?;
        }
        Ok(())
    }

    #[inline]
    fn count_token(&mut self) -> Result<(), FoldError> {
        self.tokens += 1;
        if self.tokens > MAX_STRUCT_TOKENS {
            return Err(FoldError::TooComplex);
        }
        self.tok_since += 1;
        if self.tok_since >= CHECK_EVERY_TOKENS {
            self.tok_since = 0;
            self.check()?;
        }
        Ok(())
    }

    fn skip_ws(&mut self) -> Result<(), FoldError> {
        loop {
            let rest = self.rd.rest();
            if rest.is_empty() {
                return Ok(());
            }
            let mut i = 0;
            while i < rest.len() && matches!(rest[i], b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            self.rd.consume(i);
            self.tick_bytes(i)?;
            if i < rest.len() {
                return Ok(());
            }
        }
    }

    fn expect(&mut self, want: u8) -> Result<(), FoldError> {
        match self.rd.bump() {
            Some(b) if b == want => Ok(()),
            _ => Err(FoldError::InvalidJson),
        }
    }

    fn parse_root(mut self) -> Result<ParsedDoc, FoldError> {
        self.check()?;
        self.skip_ws()?;
        let root = self.parse_value(0, false, false, true)?;
        self.skip_ws()?;
        if self.rd.peek().is_some() {
            return Err(FoldError::InvalidJson);
        }
        Ok(ParsedDoc {
            arena: self.arena,
            root,
            folded_strings: self.folded_strings,
            folded_bytes: self.folded_bytes,
            tokens: self.tokens,
        })
    }

    fn parse_value(&mut self, depth: usize, in_msgs: bool, fold_ok: bool, is_root: bool) -> Result<CompactVal, FoldError> {
        self.skip_ws()?;
        self.count_token()?;
        let b = self.rd.peek().ok_or(FoldError::InvalidJson)?;
        match b {
            b'{' => self.parse_object(depth + 1, in_msgs, is_root),
            b'[' => self.parse_array(depth + 1, in_msgs),
            b'"' => {
                self.rd.consume(1);
                match self.scan_string(fold_ok)? {
                    StrOut::Stored(s) => Ok(CompactVal::Str(s)),
                    StrOut::Folded(id) => Ok(CompactVal::Folded(id)),
                }
            }
            b't' => self.literal(b"true", CompactVal::Bool(true)),
            b'f' => self.literal(b"false", CompactVal::Bool(false)),
            b'n' => self.literal(b"null", CompactVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(FoldError::InvalidJson),
        }
    }

    fn literal(&mut self, word: &'static [u8], v: CompactVal) -> Result<CompactVal, FoldError> {
        for &w in word {
            match self.rd.bump() {
                Some(b) if b == w => {}
                _ => return Err(FoldError::InvalidJson),
            }
        }
        Ok(v)
    }

    fn parse_number(&mut self) -> Result<CompactVal, FoldError> {
        let start = self.arena.str_pos_u32();
        let mut len = 0usize;
        let mut is_float = false;
        fn push(p: &mut Parser<'_>, b: u8, len: &mut usize) -> Result<(), FoldError> {
            p.arena.str_push(&[b])?;
            *len += 1;
            Ok(())
        }
        let mut int_digits;
        // optional '-'
        if self.rd.peek() == Some(b'-') {
            self.rd.consume(1);
            push(self, b'-', &mut len)?;
        }
        // int part
        match self.rd.peek() {
            Some(b'0') => {
                self.rd.consume(1);
                push(self, b'0', &mut len)?;
                int_digits = 1;
            }
            Some(b @ b'1'..=b'9') => {
                self.rd.consume(1);
                push(self, b, &mut len)?;
                int_digits = 1;
                while let Some(d @ b'0'..=b'9') = self.rd.peek() {
                    self.rd.consume(1);
                    push(self, d, &mut len)?;
                    int_digits += 1;
                }
            }
            _ => return Err(FoldError::InvalidJson),
        }
        // fraction
        if self.rd.peek() == Some(b'.') {
            is_float = true;
            self.rd.consume(1);
            push(self, b'.', &mut len)?;
            let mut n = 0;
            while let Some(d @ b'0'..=b'9') = self.rd.peek() {
                self.rd.consume(1);
                push(self, d, &mut len)?;
                n += 1;
            }
            if n == 0 {
                return Err(FoldError::InvalidJson);
            }
        }
        // exponent
        if let Some(e @ (b'e' | b'E')) = self.rd.peek() {
            is_float = true;
            self.rd.consume(1);
            push(self, e, &mut len)?;
            if let Some(s @ (b'+' | b'-')) = self.rd.peek() {
                self.rd.consume(1);
                push(self, s, &mut len)?;
            }
            let mut n = 0;
            while let Some(d @ b'0'..=b'9') = self.rd.peek() {
                self.rd.consume(1);
                push(self, d, &mut len)?;
                n += 1;
            }
            if n == 0 {
                return Err(FoldError::InvalidJson);
            }
        }
        let s = ArenaStr { off: start, len: len as u32 };
        self.tick_bytes(len)?;
        // orjson rejects numbers that overflow f64 ("number is infinity when parsed as double").
        if is_float || int_digits >= 20 {
            if !is_float && int_digits > 309 {
                return Err(FoldError::InvalidJson);
            }
            // zero-allocation, cross-slab exact check (no copy of the literal outside the arena ledger)
            if !float_from_arena(&self.arena, s).is_finite() {
                return Err(FoldError::InvalidJson);
            }
        }
        Ok(CompactVal::Num(s))
    }

    fn parse_array(&mut self, depth: usize, in_msgs: bool) -> Result<CompactVal, FoldError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(FoldError::TooComplex);
        }
        self.rd.consume(1); // '['
        self.skip_ws()?;
        let mut ab = ArrBuild { head: NIL, tail: NIL, len: 0 };
        if self.rd.peek() == Some(b']') {
            self.rd.consume(1);
            return Ok(CompactVal::Array(ArrayHead { first: NIL, len: 0 }));
        }
        loop {
            let v = self.parse_value(depth, in_msgs, false, false)?;
            ab.push(&mut self.arena, v)?;
            self.skip_ws()?;
            match self.rd.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(FoldError::InvalidJson),
            }
        }
        Ok(CompactVal::Array(ArrayHead { first: ab.head, len: ab.len }))
    }

    fn parse_object(&mut self, depth: usize, in_msgs: bool, is_root: bool) -> Result<CompactVal, FoldError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(FoldError::TooComplex);
        }
        self.rd.consume(1); // '{'
        self.skip_ws()?;
        let mut ob = ObjBuild::new();
        if self.rd.peek() == Some(b'}') {
            self.rd.consume(1);
            return Ok(CompactVal::Object(ObjHead { first: NIL, len: 0 }));
        }
        let res = self.parse_object_entries(&mut ob, depth, in_msgs, is_root);
        ob.release_table(&mut self.arena);
        res?;
        Ok(CompactVal::Object(ObjHead { first: ob.head, len: ob.len }))
    }

    fn parse_object_entries(
        &mut self,
        ob: &mut ObjBuild,
        depth: usize,
        in_msgs: bool,
        is_root: bool,
    ) -> Result<(), FoldError> {
        loop {
            self.skip_ws()?;
            self.expect(b'"')?;
            self.count_token()?;
            let key = match self.scan_string(false)? {
                StrOut::Stored(s) => s,
                StrOut::Folded(_) => return Err(FoldError::InvalidJson), // unreachable: keys never fold
            };
            let existing = ob.find(&self.arena, key);
            if existing.is_some() {
                // key bytes are the most recent string allocation: reclaim them.
                self.arena.str_rewind(key.off);
            }
            self.skip_ws()?;
            self.expect(b':')?;
            let child_in_msgs = in_msgs || (is_root && self.arena_key_is(key, existing, b"messages"));
            let child_fold_ok = self.fold_enabled && in_msgs && self.key_is_fold(key, existing);
            let v = self.parse_value(depth, child_in_msgs, child_fold_ok, false)?;
            match existing {
                Some((c, s)) => {
                    self.arena.obj.get_mut(c).entries[s as usize].val = v;
                }
                None => ob.push(&mut self.arena, key, v)?,
            }
            self.skip_ws()?;
            match self.rd.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(()),
                _ => return Err(FoldError::InvalidJson),
            }
        }
    }

    /// After a duplicate was detected the key string was rewound (its bytes may be overwritten by later
    /// allocations); compare through the stored first occurrence instead.
    fn arena_key_is(&self, key: ArenaStr, existing: Option<(u32, u8)>, lit: &[u8]) -> bool {
        match existing {
            Some((c, s)) => self.arena.str_eq_bytes(self.arena.obj.get(c).entries[s as usize].key, lit),
            None => self.arena.str_eq_bytes(key, lit),
        }
    }

    fn key_is_fold(&self, key: ArenaStr, existing: Option<(u32, u8)>) -> bool {
        match existing {
            Some((c, s)) => is_fold_key(&self.arena, self.arena.obj.get(c).entries[s as usize].key),
            None => is_fold_key(&self.arena, key),
        }
    }

    /// Scan the remainder of a JSON string (opening quote already consumed).
    fn scan_string(&mut self, fold_ok: bool) -> Result<StrOut, FoldError> {
        let start_pos = self.arena.str_pos_u32();
        let content_start = self.rd.abs;
        let mut acc = StrAcc::new(fold_ok, start_pos);
        let mut esc = Esc::None;
        // pending multi-byte UTF-8 char
        let mut ch = [0u8; 4];
        let mut ch_len = 0usize;
        let mut ch_need = 0u8;
        let mut ch_lo = 0x80u8;
        let mut ch_hi = 0xBFu8;
        let content_end;
        'outer: loop {
            let rest_all = self.rd.rest();
            if rest_all.is_empty() {
                return Err(FoldError::InvalidJson); // unterminated
            }
            let rest = &rest_all[..rest_all.len().min(CHECK_EVERY_BYTES)];
            let mut i = 0usize;
            while i < rest.len() {
                // ---- fast path: plain ASCII run in neutral state ----
                if matches!(esc, Esc::None) && ch_need == 0 {
                    let s0 = i;
                    while i < rest.len() && PLAIN[rest[i] as usize] {
                        i += 1;
                    }
                    if i > s0 {
                        acc.raw += i - s0;
                        acc.emit_ascii(&mut self.arena, &rest[s0..i])?;
                    }
                    if i >= rest.len() {
                        break;
                    }
                }
                let b = rest[i];
                i += 1;
                // closing quote consumes one raw byte but is not content
                if ch_need > 0 {
                    acc.raw += 1;
                    if b < ch_lo || b > ch_hi {
                        return Err(FoldError::InvalidJson);
                    }
                    ch[ch_len] = b;
                    ch_len += 1;
                    ch_need -= 1;
                    ch_lo = 0x80;
                    ch_hi = 0xBF;
                    if ch_need == 0 {
                        acc.emit_char(&mut self.arena, &ch[..ch_len])?;
                        ch_len = 0;
                    }
                    continue;
                }
                match esc {
                    Esc::None => match b {
                        b'"' => {
                            // done: position = abs of closing quote
                            let consumed = i;
                            self.rd.consume(consumed);
                            self.tick_bytes(consumed)?;
                            content_end = self.rd.abs - 1;
                            break 'outer;
                        }
                        b'\\' => {
                            acc.raw += 1;
                            acc.has_escapes = true;
                            esc = Esc::Backslash;
                        }
                        0x00..=0x1f => return Err(FoldError::InvalidJson),
                        0x20..=0x7f => {
                            // only reachable via table mismatch; keep correct anyway
                            acc.raw += 1;
                            acc.emit_ascii(&mut self.arena, &[b])?;
                        }
                        0xC2..=0xDF => {
                            acc.raw += 1;
                            ch[0] = b;
                            ch_len = 1;
                            ch_need = 1;
                            ch_lo = 0x80;
                            ch_hi = 0xBF;
                        }
                        0xE0..=0xEF => {
                            acc.raw += 1;
                            ch[0] = b;
                            ch_len = 1;
                            ch_need = 2;
                            ch_lo = if b == 0xE0 { 0xA0 } else { 0x80 };
                            ch_hi = if b == 0xED { 0x9F } else { 0xBF };
                        }
                        0xF0..=0xF4 => {
                            acc.raw += 1;
                            ch[0] = b;
                            ch_len = 1;
                            ch_need = 3;
                            ch_lo = if b == 0xF0 { 0x90 } else { 0x80 };
                            ch_hi = if b == 0xF4 { 0x8F } else { 0xBF };
                        }
                        _ => return Err(FoldError::InvalidJson),
                    },
                    Esc::Backslash => {
                        acc.raw += 1;
                        let out = match b {
                            b'"' => Some(b'"'),
                            b'\\' => Some(b'\\'),
                            b'/' => Some(b'/'),
                            b'b' => Some(0x08),
                            b'f' => Some(0x0c),
                            b'n' => Some(b'\n'),
                            b'r' => Some(b'\r'),
                            b't' => Some(b'\t'),
                            b'u' => None,
                            _ => return Err(FoldError::InvalidJson),
                        };
                        match out {
                            Some(c) => {
                                esc = Esc::None;
                                acc.emit_ascii(&mut self.arena, &[c])?;
                            }
                            None => esc = Esc::Hex { n: 0, val: 0 },
                        }
                    }
                    Esc::Hex { n, val } => {
                        acc.raw += 1;
                        let d = hex_val(b).ok_or(FoldError::InvalidJson)?;
                        let val = val * 16 + d;
                        if n + 1 < 4 {
                            esc = Esc::Hex { n: n + 1, val };
                        } else if (0xD800..=0xDBFF).contains(&val) {
                            esc = Esc::HiBackslash { hi: val };
                        } else if (0xDC00..=0xDFFF).contains(&val) {
                            return Err(FoldError::InvalidJson);
                        } else {
                            esc = Esc::None;
                            let mut buf = [0u8; 4];
                            let l = encode_utf8(val, &mut buf);
                            if l == 1 {
                                acc.emit_ascii(&mut self.arena, &buf[..1])?;
                            } else {
                                acc.emit_char(&mut self.arena, &buf[..l])?;
                            }
                        }
                    }
                    Esc::HiBackslash { hi } => {
                        acc.raw += 1;
                        if b != b'\\' {
                            return Err(FoldError::InvalidJson);
                        }
                        esc = Esc::HiU { hi };
                    }
                    Esc::HiU { hi } => {
                        acc.raw += 1;
                        if b != b'u' {
                            return Err(FoldError::InvalidJson);
                        }
                        esc = Esc::LoHex { hi, n: 0, val: 0 };
                    }
                    Esc::LoHex { hi, n, val } => {
                        acc.raw += 1;
                        let d = hex_val(b).ok_or(FoldError::InvalidJson)?;
                        let val = val * 16 + d;
                        if n + 1 < 4 {
                            esc = Esc::LoHex { hi, n: n + 1, val };
                        } else if !(0xDC00..=0xDFFF).contains(&val) {
                            return Err(FoldError::InvalidJson);
                        } else {
                            esc = Esc::None;
                            let cp = 0x10000 + ((hi - 0xD800) << 10) + (val - 0xDC00);
                            let mut buf = [0u8; 4];
                            let l = encode_utf8(cp, &mut buf);
                            acc.emit_char(&mut self.arena, &buf[..l])?;
                        }
                    }
                }
            }
            self.rd.consume(i);
            self.tick_bytes(i)?;
        }
        debug_assert_eq!(acc.raw as u64, content_end - content_start);
        if acc.folded {
            let head = {
                let hl = acc.head_len;
                let hb: Vec<u8> = acc.head[..hl].to_vec();
                self.arena.alloc_str(&hb)?
            };
            let slot = FoldedSlot {
                byte_start: content_start,
                byte_end: content_end,
                char_len: acc.chars,
                is_ascii: acc.ascii,
                has_escapes: acc.has_escapes,
                head,
            };
            let id = self.arena.push_folded(slot)?;
            self.folded_strings += 1;
            self.folded_bytes += content_end - content_start;
            Ok(StrOut::Folded(id))
        } else {
            let len = self.arena.str_pos_u32() - start_pos;
            Ok(StrOut::Stored(ArenaStr { off: start_pos, len }))
        }
    }
}

/// Parse a chunked request body in one pass. Cooperative `cancel` / `deadline` polling every 64 KiB raw
/// bytes or 4096 structural tokens.
pub fn parse_chunked_body(body: &ChunkedBody, cancel: &AtomicBool, deadline: Instant) -> Result<ParsedDoc, FoldError> {
    parse_chunked_body_opts(body, cancel, deadline, true)
}

/// Same as [`parse_chunked_body`], invoking `credit(permanent_touched_bytes, next_peak_bytes)`
/// before every slab or auxiliary allocation so host-wide memory credit can fail closed before
/// touching unreserved pages without ever publishing transient `KeyTable` or unallocated bytes.
pub fn parse_chunked_body_with_credit(
    body: &ChunkedBody,
    cancel: &AtomicBool,
    deadline: Instant,
    credit: impl FnMut(usize, usize) -> bool + Send + 'static,
) -> Result<ParsedDoc, FoldError> {
    let p = Parser {
        rd: Reader::new(body.chunks()),
        arena: CompactArena::with_credit(credit),
        tokens: 0,
        cancel,
        deadline,
        bytes_since: 0,
        tok_since: 0,
        folded_strings: 0,
        folded_bytes: 0,
        fold_enabled: true,
    };
    p.parse_root()
}

/// Same as [`parse_chunked_body`] but `fold = false` stores every string in the arena (the "unfolded direct
/// parse" reference used by equivalence tests; also subject to the 16 MiB cap).
pub fn parse_chunked_body_opts(
    body: &ChunkedBody,
    cancel: &AtomicBool,
    deadline: Instant,
    fold: bool,
) -> Result<ParsedDoc, FoldError> {
    let p = Parser {
        rd: Reader::new(body.chunks()),
        arena: CompactArena::new(),
        tokens: 0,
        cancel,
        deadline,
        bytes_since: 0,
        tok_since: 0,
        folded_strings: 0,
        folded_bytes: 0,
        fold_enabled: fold,
    };
    p.parse_root()
}

// ---------------------------------------------------------------------------------------------
// Folded-slot streaming decoder + `_hmt_str` sampler
// ---------------------------------------------------------------------------------------------

/// Zero-whole-string-allocation streaming decode of `body[slot.byte_start..slot.byte_end]` (raw JSON string
/// content) into UTF-8 pieces. The callback returns `false` to stop early (truncation).
/// Returns `true` iff the whole string was delivered.
pub fn stream_decoded_utf8(body: &ChunkedBody, slot: &FoldedSlot, mut f: impl FnMut(&[u8]) -> bool) -> bool {
    let start = slot.byte_start as usize;
    let end = slot.byte_end as usize;
    if !slot.has_escapes {
        return body.iter_range(start, end).flat_map(|slice| slice.chunks(CHECK_EVERY_BYTES)).all(f);
    }
    stream_raw_json_range(body, start, end, &mut f)
}

const OUT_BUF: usize = 4096;

fn stream_raw_json_range(body: &ChunkedBody, start: usize, end: usize, f: &mut dyn FnMut(&[u8]) -> bool) -> bool {
    let mut out = [0u8; OUT_BUF + 8];
    let mut n = 0usize;
    // escape state
    let mut esc: u8 = 0; // 0 none, 1 after '\', 2 hex, 3 expect '\', 4 expect 'u', 5 low hex
    let mut hex_n = 0u8;
    let mut hex_val_acc = 0u32;
    let mut hi = 0u32;
    macro_rules! flush {
        () => {
            if n > 0 {
                if !f(&out[..n]) {
                    return false;
                }
                n = 0;
            }
        };
    }
    for slice in body.iter_range(start, end) {
        let mut i = 0usize;
        while i < slice.len() {
            if esc == 0 {
                // bulk copy up to next backslash
                let run_end = match memchr::memchr(b'\\', &slice[i..]) {
                    Some(p) => i + p,
                    None => slice.len(),
                };
                let mut s = i;
                while s < run_end {
                    if n >= OUT_BUF {
                        flush!();
                    }
                    let take = (OUT_BUF - n).min(run_end - s);
                    out[n..n + take].copy_from_slice(&slice[s..s + take]);
                    n += take;
                    s += take;
                }
                i = run_end;
                if i < slice.len() {
                    esc = 1; // consumed the backslash
                    i += 1;
                }
                continue;
            }
            let b = slice[i];
            i += 1;
            match esc {
                1 => {
                    let c = match b {
                        b'"' => Some(b'"'),
                        b'\\' => Some(b'\\'),
                        b'/' => Some(b'/'),
                        b'b' => Some(0x08),
                        b'f' => Some(0x0c),
                        b'n' => Some(b'\n'),
                        b'r' => Some(b'\r'),
                        b't' => Some(b'\t'),
                        _ => None,
                    };
                    match c {
                        Some(c) => {
                            out[n] = c;
                            n += 1;
                            esc = 0;
                        }
                        None => {
                            // 'u' (validated by the scanner)
                            esc = 2;
                            hex_n = 0;
                            hex_val_acc = 0;
                        }
                    }
                }
                2 => {
                    hex_val_acc = hex_val_acc * 16 + hex_val(b).unwrap_or(0);
                    hex_n += 1;
                    if hex_n == 4 {
                        if (0xD800..=0xDBFF).contains(&hex_val_acc) {
                            hi = hex_val_acc;
                            esc = 3;
                        } else {
                            let mut buf = [0u8; 4];
                            let l = encode_utf8(hex_val_acc, &mut buf);
                            out[n..n + l].copy_from_slice(&buf[..l]);
                            n += l;
                            esc = 0;
                        }
                    }
                }
                3 => esc = 4,
                4 => {
                    esc = 5;
                    hex_n = 0;
                    hex_val_acc = 0;
                }
                _ => {
                    hex_val_acc = hex_val_acc * 16 + hex_val(b).unwrap_or(0);
                    hex_n += 1;
                    if hex_n == 4 {
                        let cp = 0x10000 + ((hi.wrapping_sub(0xD800)) << 10) + hex_val_acc.wrapping_sub(0xDC00);
                        let mut buf = [0u8; 4];
                        let l = encode_utf8(cp, &mut buf);
                        out[n..n + l].copy_from_slice(&buf[..l]);
                        n += l;
                        esc = 0;
                    }
                }
            }
            if n >= OUT_BUF {
                flush!();
            }
        }
    }
    if n > 0 && !f(&out[..n]) {
        return false;
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmtResult {
    /// `"a"` (pure ASCII) or `"u"`.
    pub enc: &'static str,
    /// Unicode scalar count (`len(str)` in Python).
    pub n: u64,
    pub hash: [u8; 16],
}

impl HmtResult {
    pub fn hash_hex(&self) -> String {
        crate::crypto::hex_encode(&self.hash)
    }
}

/// Streaming implementation of `protocol.py:_hmt_str` sampling over decoded UTF-8 bytes, in Unicode
/// scalar coordinates. Feed decoded bytes in order; `finish()` returns the BLAKE2b-128 of the sample.
pub struct HmtSampler {
    hasher: Blake2b16,
    ascii: bool,
    n: u64,
    full: bool,
    k: u64,
    mid: u64,
    pos: u64, // chars seen so far (for ascii: bytes seen)
}

impl HmtSampler {
    pub fn new(char_len: u64, is_ascii: bool) -> Self {
        let (full, k, mid) = if is_ascii {
            if char_len <= 3072 {
                (true, 0, 0)
            } else {
                (false, 1024, (char_len / 2) - 512)
            }
        } else if char_len <= 768 {
            (true, 0, 0)
        } else {
            (false, 256, (char_len / 2) - 128)
        };
        Self { hasher: Blake2b16::new(), ascii: is_ascii, n: char_len, full, k, mid, pos: 0 }
    }

    #[inline]
    fn wanted(&self, idx: u64) -> bool {
        self.full || idx < self.k || (idx >= self.mid && idx < self.mid + self.k) || idx >= self.n.saturating_sub(self.k)
    }

    fn ascii_regions(&self) -> [(u64, u64); 3] {
        if self.full {
            [(0, self.n), (0, 0), (0, 0)]
        } else {
            [(0, self.k), (self.mid, self.mid + self.k), (self.n - self.k, self.n)]
        }
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        if self.full {
            self.hasher.update(bytes);
            self.pos += if self.ascii { bytes.len() as u64 } else { 0 };
            return;
        }
        if self.ascii {
            // intersect [pos, pos+len) with the three regions
            let lo = self.pos;
            let hi = lo + bytes.len() as u64;
            for (a, b) in self.ascii_regions() {
                let s = a.max(lo);
                let e = b.min(hi);
                if s < e {
                    self.hasher.update(&bytes[(s - lo) as usize..(e - lo) as usize]);
                }
            }
            self.pos = hi;
        } else {
            // `pos` = number of chars STARTED; current char index = pos-1
            let mut run_start: Option<usize> = None;
            for (i, &b) in bytes.iter().enumerate() {
                if (b & 0xC0) != 0x80 {
                    self.pos += 1;
                }
                let idx = self.pos.wrapping_sub(1);
                let want = self.pos > 0 && self.wanted(idx);
                match (want, run_start) {
                    (true, None) => run_start = Some(i),
                    (false, Some(s)) => {
                        self.hasher.update(&bytes[s..i]);
                        run_start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = run_start {
                self.hasher.update(&bytes[s..]);
            }
        }
    }

    pub fn finish(self) -> HmtResult {
        HmtResult { enc: if self.ascii { "a" } else { "u" }, n: self.n, hash: self.hasher.finalize() }
    }
}

/// Unescaped ASCII has identical byte and character offsets. Read only the sampled ranges.
/// `ascii_prefix_len` allows a data URL to sample its payload without sampling the header.
pub(crate) fn try_sample_raw_ascii_hmt(
    body: &ChunkedBody,
    slot: &FoldedSlot,
    ascii_prefix_len: usize,
    mut check: impl FnMut() -> Result<(), FoldError>,
) -> Result<Option<HmtResult>, FoldError> {
    if !slot.is_ascii || slot.has_escapes {
        return Ok(None);
    }
    let start = slot.byte_start as usize + ascii_prefix_len;
    let mut sampler = HmtSampler::new(slot.char_len - ascii_prefix_len as u64, true);
    for (lo, hi) in sampler.ascii_regions() {
        for piece in body.iter_range(start + lo as usize, start + hi as usize) {
            check()?;
            sampler.hasher.update(piece);
        }
    }
    Ok(Some(sampler.finish()))
}

/// `protocol.py:_hmt_str` over a folded slot: streams `ChunkedBody[byte_start..byte_end]` with zero
/// whole-string allocation.
pub fn compute_hmt(body: &ChunkedBody, slot: &FoldedSlot) -> HmtResult {
    if let Some(result) = try_sample_raw_ascii_hmt(body, slot, 0, || Ok(())).unwrap() {
        return result;
    }
    let mut s = HmtSampler::new(slot.char_len, slot.is_ascii);
    stream_decoded_utf8(body, slot, |piece| {
        s.feed(piece);
        true
    });
    s.finish()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    fn parse(s: &[u8]) -> Result<ParsedDoc, FoldError> {
        let b = ChunkedBody::from_bytes(Bytes::copy_from_slice(s));
        parse_chunked_body(&b, &AtomicBool::new(false), far())
    }

    fn parse_split(s: &[u8], sz: usize) -> Result<ParsedDoc, FoldError> {
        let chunks: Vec<Bytes> = s.chunks(sz).map(Bytes::copy_from_slice).collect();
        let b = ChunkedBody::from_chunks(chunks);
        parse_chunked_body(&b, &AtomicBool::new(false), far())
    }

    fn str_of(d: &ParsedDoc, v: CompactVal) -> String {
        match v {
            CompactVal::Str(s) => String::from_utf8(d.arena.str_to_vec(s)).unwrap(),
            _ => panic!("not str: {v:?}"),
        }
    }

    fn get(d: &ParsedDoc, v: CompactVal, k: &str) -> Option<CompactVal> {
        match v {
            CompactVal::Object(h) => d.arena.obj_get(&h, k.as_bytes()),
            _ => None,
        }
    }

    #[test]
    fn parses_basic_and_last_wins() {
        let d = parse(br#" {"a": 1, "b": [true, false, null, "x\u00e9\ud83d\ude00\n"], "a": 2, "c": {"d": -1.5e3}} "#).unwrap();
        let root = d.root;
        match get(&d, root, "a").unwrap() {
            CompactVal::Num(s) => assert_eq!(d.arena.str_to_vec(s), b"2"),
            v => panic!("{v:?}"),
        }
        if let CompactVal::Object(h) = root {
            assert_eq!(h.len(), 3, "dup key collapsed");
            let keys: Vec<Vec<u8>> = d.arena.obj_iter(&h).map(|(k, _)| d.arena.str_to_vec(k)).collect();
            assert_eq!(keys, vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()], "first position preserved");
        } else {
            panic!()
        }
        if let Some(CompactVal::Array(h)) = get(&d, root, "b") {
            let items: Vec<_> = d.arena.arr_iter(&h).collect();
            assert_eq!(items.len(), 4);
            assert_eq!(str_of(&d, items[3]), "xé😀\n");
        } else {
            panic!()
        }
    }

    #[test]
    fn chunk_boundary_invariance_every_split() {
        let doc = "{\"k\":\"h\\u00e9llo \\ud83d\\ude00 😀 é\",\"n\":-12.5e+3,\"a\":[1,2,{\"x\":null}],\"t\":true}".as_bytes();
        let base = parse(doc).unwrap();
        for sz in 1..=doc.len() {
            let d = parse_split(doc, sz).unwrap();
            assert_eq!(str_of(&d, get(&d, d.root, "k").unwrap()), str_of(&base, get(&base, base.root, "k").unwrap()), "split {sz}");
            assert_eq!(d.tokens, base.tokens);
        }
    }

    #[test]
    fn rejects_invalid_json() {
        let bad: &[&[u8]] = &[
            b"",
            b"   ",
            b"{",
            b"{\"a\"}",
            b"{\"a\":}",
            b"{\"a\":1,}",
            b"[1,]",
            b"[1 2]",
            b"{\"a\":1} x",
            b"{} {}",
            b"\"abc",
            b"\"a\x01b\"",     // raw control char
            b"\"a\nb\"",       // raw newline
            b"\"\\x41\"",      // bad escape
            b"\"\\u12G4\"",    // bad hex
            b"\"\\ud800\"",    // lone high surrogate
            b"\"\\ud800\\u0041\"", // high + non-low
            b"\"\\udc00\"",    // lone low surrogate
            b"\"\xff\"",       // invalid UTF-8
            b"\"\xc0\x80\"",   // overlong
            b"\"\xed\xa0\x80\"", // encoded surrogate
            b"\"\xf5\x80\x80\x80\"",
            b"\"\xe2\x82\"",   // truncated multibyte
            b"01",
            b"-",
            b"1.",
            b".5",
            b"+1",
            b"1e",
            b"1e+",
            b"--1",
            b"tru",
            b"nul",
            b"truee",
            b"NaN",
            b"Infinity",
            b"\xef\xbb\xbf{}",
            b"1e999",
            b"[1,2",
            b"{\"a\":1 \"b\":2}",
            b"{1:2}",
            b"{'a':1}",
        ];
        for b in bad {
            assert_eq!(parse(b).err(), Some(FoldError::InvalidJson), "{:?}", String::from_utf8_lossy(b));
        }
        let good: &[&[u8]] = &[b"{}", b"[]", b"0", b"-0", b"1e5", b"\"\\u0000\"", b"\"\x7f\"", b" \t\r\n{} \n"];
        for g in good {
            parse(g).unwrap_or_else(|e| panic!("{:?} -> {e:?}", String::from_utf8_lossy(g)));
        }
    }

    #[test]
    fn depth_and_token_limits() {
        let mk = |n: usize| {
            let mut s = "[".repeat(n);
            s.push_str(&"]".repeat(n));
            s
        };
        assert!(parse(mk(MAX_NESTING_DEPTH).as_bytes()).is_ok());
        assert_eq!(parse(mk(MAX_NESTING_DEPTH + 1).as_bytes()).err(), Some(FoldError::TooComplex));
        // tokens: 299_999 numbers + 1 array container = 300_000 ok; one more -> TooComplex
        let mk_tok = |n: usize| {
            let mut s = String::from("[");
            for i in 0..n {
                if i > 0 {
                    s.push(',');
                }
                s.push('1');
            }
            s.push(']');
            s
        };
        assert!(parse(mk_tok(MAX_STRUCT_TOKENS - 1).as_bytes()).is_ok());
        assert_eq!(parse(mk_tok(MAX_STRUCT_TOKENS).as_bytes()).err(), Some(FoldError::TooComplex));
    }

    #[test]
    fn arena_physical_cap_exact_boundary() {
        let mut a = CompactArena::new();
        let mut n = 0usize;
        loop {
            match a.debug_alloc_array_chunk() {
                Ok(()) => n += 1,
                Err(e) => {
                    assert_eq!(e, FoldError::ArenaLimit);
                    break;
                }
            }
            assert!(a.allocated_bytes() <= MAX_COMPACT_BYTES);
        }
        assert!(n > 10_000);
        assert!(a.allocated_bytes() <= MAX_COMPACT_BYTES);
        assert!(a.allocated_bytes() + SLAB_COST > MAX_COMPACT_BYTES, "stopped exactly at the cap boundary");
        // string space shares the same ledger: no further slab can be created
        assert_eq!(a.str_push(b"x").err(), Some(FoldError::ArenaLimit));
    }

    #[test]
    fn many_small_containers_hit_cap_via_parser() {
        // each `[1]` consumes one 200B array chunk; 16 MiB / 200B ~ 83k -> ~110k arrays must overflow
        // while staying well under the 300k token budget (2 tokens each).
        let mut s = String::from("[");
        let n = 120_000usize;
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            s.push_str("[1]");
        }
        s.push(']');
        assert_eq!(parse(s.as_bytes()).err(), Some(FoldError::ArenaLimit));
        // a smaller request is fine and strictly below the cap
        let mut s = String::from("[");
        for i in 0..20_000usize {
            if i > 0 {
                s.push(',');
            }
            s.push_str("[1]");
        }
        s.push(']');
        let d = parse(s.as_bytes()).unwrap();
        assert!(d.arena.allocated_bytes() < MAX_COMPACT_BYTES);
    }

    #[test]
    fn large_strings_cap_and_span_slabs() {
        // 3 MiB string spans many slabs and round-trips exactly
        let big: String = (0..3 * 1024 * 1024).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let doc = format!("{{\"t\":\"{big}\"}}");
        let d = parse(doc.as_bytes()).unwrap();
        assert_eq!(str_of(&d, get(&d, d.root, "t").unwrap()), big);
        // >16 MiB of string content -> ArenaLimit
        let huge = "a".repeat(17 * 1024 * 1024);
        let doc = format!("{{\"t\":\"{huge}\"}}");
        let err = parse(doc.as_bytes()).err();
        assert_eq!(err, Some(FoldError::ArenaLimit));
        assert_eq!(err.unwrap().to_string(), "request metadata exceeds 16 MiB parser arena limit");
    }

    #[test]
    fn dedupe_large_object_with_table() {
        let mut s = String::from("{");
        for i in 0..5000 {
            s.push_str(&format!("\"k{i}\":{i},"));
        }
        // duplicates scattered, last wins, original position kept
        for i in (0..5000).step_by(7) {
            s.push_str(&format!("\"k{i}\":\"dup{i}\","));
        }
        s.push_str("\"end\":1}");
        let d = parse(s.as_bytes()).unwrap();
        if let CompactVal::Object(h) = d.root {
            assert_eq!(h.len(), 5001);
            let items: Vec<_> = d.arena.obj_iter(&h).collect();
            assert_eq!(items.len(), 5001);
            for (idx, (k, v)) in items.iter().enumerate().take(5000) {
                assert_eq!(d.arena.str_to_vec(*k), format!("k{idx}").into_bytes());
                if idx % 7 == 0 {
                    assert_eq!(str_of(&d, *v), format!("dup{idx}"));
                } else {
                    assert!(matches!(v, CompactVal::Num(_)));
                }
            }
        } else {
            panic!()
        }
    }

    fn fold_doc(url_json: &str) -> String {
        format!(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{url_json}\"}}}}]}}],\"url\":\"{url_json}\"}}"
        )
    }

    #[test]
    fn folds_only_in_messages_and_over_32k_typed() {
        let big = "A".repeat(FOLD_MIN_RAW_BYTES + 1);
        let doc = fold_doc(&big);
        let d = parse(doc.as_bytes()).unwrap();
        assert_eq!(d.folded_strings, 1, "top-level `url` outside messages is NOT folded");
        assert_eq!(d.folded_bytes, (FOLD_MIN_RAW_BYTES + 1) as u64);
        // exactly 32 KiB stays a normal Str
        let exact = "A".repeat(FOLD_MIN_RAW_BYTES);
        let d2 = parse(fold_doc(&exact).as_bytes()).unwrap();
        assert_eq!(d2.folded_strings, 0);
        // locate the slot and verify metadata
        let msgs = get(&d, d.root, "messages").unwrap();
        let CompactVal::Array(ah) = msgs else { panic!() };
        let m0 = d.arena.arr_iter(&ah).next().unwrap();
        let CompactVal::Array(ch) = get(&d, m0, "content").unwrap() else { panic!() };
        let blk = d.arena.arr_iter(&ch).next().unwrap();
        let iu = get(&d, blk, "image_url").unwrap();
        match get(&d, iu, "url").unwrap() {
            CompactVal::Folded(id) => {
                let s = d.slot(id);
                assert_eq!(s.char_len, (FOLD_MIN_RAW_BYTES + 1) as u64);
                assert!(s.is_ascii);
                assert_eq!(d.folded_head(id), vec![b'A'; 64]);
                assert_eq!(s.byte_end - s.byte_start, (FOLD_MIN_RAW_BYTES + 1) as u64);
            }
            v => panic!("{v:?}"),
        }
        // a literal string whose text looks like any sentinel is a plain Str, never Folded
        let d3 = parse(br#"{"messages":[{"url":"\u0000FOLD:0","data":"__FOLDED__"}]}"#).unwrap();
        assert_eq!(d3.folded_strings, 0);
    }

    #[test]
    fn folded_slot_hmt_matches_reference_semantics() {
        // ASCII long
        let mut raw = String::new();
        for i in 0..50_000u32 {
            raw.push((b'A' + (i % 26) as u8) as char);
        }
        let d = parse(fold_doc(&raw).as_bytes()).unwrap();
        let body = ChunkedBody::from_bytes(Bytes::from(fold_doc(&raw).into_bytes()));
        let CompactVal::Array(ah) = get(&d, d.root, "messages").unwrap() else { panic!() };
        let m0 = d.arena.arr_iter(&ah).next().unwrap();
        let CompactVal::Array(ch) = get(&d, m0, "content").unwrap() else { panic!() };
        let blk = d.arena.arr_iter(&ch).next().unwrap();
        let iu = get(&d, blk, "image_url").unwrap();
        let CompactVal::Folded(id) = get(&d, iu, "url").unwrap() else { panic!() };
        let r = compute_hmt(&body, d.slot(id));
        // reference
        let n = raw.len();
        let mid = n / 2 - 512;
        let sample = format!("{}{}{}", &raw[..1024], &raw[mid..mid + 1024], &raw[n - 1024..]);
        assert_eq!(r.enc, "a");
        assert_eq!(r.n, n as u64);
        assert_eq!(r.hash, crate::crypto::blake2b_16(sample.as_bytes()));
    }

    #[test]
    fn folded_ascii_hmt_touches_only_sample_ranges_and_polls_checkpoints() {
        let prefix = "data:image/png;base64,";
        let data: String = (0..1_048_581u64).map(|i| (b'A' + ((i * 23) % 53 % 26) as u8) as char).collect();
        let doc = fold_doc(&format!("{prefix}{data}"));
        let body = ChunkedBody::from_chunks(doc.as_bytes().chunks(997).map(Bytes::copy_from_slice).collect());
        let parsed = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
        assert_eq!(parsed.folded_strings, 1);
        let slot = parsed.slot(0);
        assert!(!slot.has_escapes);
        let n = data.len();
        let mid = n / 2 - 512;
        let reference = format!("{}{}{}", &data[..1024], &data[mid..mid + 1024], &data[n - 1024..]);
        let mut visited = 0;
        let r = try_sample_raw_ascii_hmt(&body, slot, prefix.len(), || {
            visited += 1;
            Ok(())
        }).unwrap().unwrap();
        assert_eq!(r.n, n as u64);
        assert_eq!(r.hash, crate::crypto::blake2b_16(reference.as_bytes()));
        // Each 1024-byte region spans at most three 997-byte chunks.
        assert!((6..=9).contains(&visited), "visited {visited} chunks out of {}", body.chunks().len());
        let mut checks = 0;
        assert_eq!(try_sample_raw_ascii_hmt(&body, slot, prefix.len(), || {
            checks += 1;
            if checks == 3 { Err(FoldError::TimedOut) } else { Ok(()) }
        }), Err(FoldError::TimedOut));
        assert_eq!(checks, 3);
    }

    #[test]
    fn hmt_sampler_non_ascii_char_coordinates() {
        // unit: `é` (2B) + `😀` (4B) + `中` (3B) mixture, reference on chars
        let unit: Vec<char> = "éabc😀中x".chars().collect();
        let mut chars: Vec<char> = Vec::new();
        for _ in 0..400 {
            chars.extend_from_slice(&unit);
        }
        let n = chars.len();
        let s: String = chars.iter().collect();
        let mid = n / 2 - 128;
        let sample: String = chars[..256].iter().chain(&chars[mid..mid + 256]).chain(&chars[n - 256..]).collect();
        for piece in [1usize, 2, 3, 5, 7, 64, 1000, 1 << 20] {
            let mut h = HmtSampler::new(n as u64, false);
            // feed on arbitrary byte boundaries (even mid-char)
            for c in s.as_bytes().chunks(piece) {
                h.feed(c);
            }
            let r = h.finish();
            assert_eq!(r.hash, crate::crypto::blake2b_16(sample.as_bytes()), "piece {piece}");
            assert_eq!(r.enc, "u");
        }
        // short non-ascii (<=768 chars): full string
        let short: String = "é".repeat(700);
        let mut h = HmtSampler::new(700, false);
        h.feed(short.as_bytes());
        assert_eq!(h.finish().hash, crate::crypto::blake2b_16(short.as_bytes()));
    }

    #[test]
    fn stream_decoded_utf8_escapes_and_early_stop() {
        // raw JSON with escapes spanning chunk boundaries, > 32KiB so it folds
        let unit = "ab\\u00e9\\ud83d\\ude00\\n\\\"x/中";
        let reps = 3000;
        let raw: String = unit.repeat(reps);
        let doc = fold_doc(&raw);
        for sz in [7usize, 64, 1000, 65536] {
            let chunks: Vec<Bytes> = doc.as_bytes().chunks(sz).map(Bytes::copy_from_slice).collect();
            let body = ChunkedBody::from_chunks(chunks);
            let d = parse_chunked_body(&body, &AtomicBool::new(false), far()).unwrap();
            let slot = *{
                let CompactVal::Array(ah) = get(&d, d.root, "messages").unwrap() else { panic!() };
                let m0 = d.arena.arr_iter(&ah).next().unwrap();
                let CompactVal::Array(ch) = get(&d, m0, "content").unwrap() else { panic!() };
                let blk = d.arena.arr_iter(&ch).next().unwrap();
                let iu = get(&d, blk, "image_url").unwrap();
                let CompactVal::Folded(id) = get(&d, iu, "url").unwrap() else { panic!("not folded") };
                d.slot(id)
            };
            let mut got = Vec::new();
            assert!(stream_decoded_utf8(&body, &slot, |p| {
                got.extend_from_slice(p);
                true
            }));
            let expect = "abé😀\n\"x/中".repeat(reps);
            assert_eq!(got, expect.as_bytes(), "split {sz}");
            assert_eq!(slot.char_len as usize, expect.chars().count());
            assert!(!slot.is_ascii);
            // early stop
            let mut seen = 0usize;
            let done = stream_decoded_utf8(&body, &slot, |p| {
                seen += p.len();
                false
            });
            assert!(!done);
            assert!(seen <= 4096 + 8);
        }
    }

    #[test]
    fn cancel_and_deadline_are_polled() {
        let mut s = String::from("[");
        for i in 0..20_000 {
            if i > 0 {
                s.push(',');
            }
            s.push('1');
        }
        s.push(']');
        let b = ChunkedBody::from_bytes(Bytes::from(s.clone().into_bytes()));
        let cancel = AtomicBool::new(true);
        assert_eq!(parse_chunked_body(&b, &cancel, far()).err(), Some(FoldError::Cancelled));
        let past = Instant::now() - Duration::from_millis(1);
        assert_eq!(parse_chunked_body(&b, &AtomicBool::new(false), past).err(), Some(FoldError::TimedOut));
    }

    // ---- differential parity against orjson (accept/reject + canonical re-dump) ----

    fn ser(d: &ParsedDoc, v: CompactVal, out: &mut Vec<u8>) {
        use crate::protocol::{orjson_float, write_json_str};
        match v {
            CompactVal::Null => out.extend_from_slice(b"null"),
            CompactVal::Bool(b) => out.extend_from_slice(if b { b"true" } else { b"false" }),
            CompactVal::Num(n) => match classify_number(&d.arena.str_to_vec(n)) {
                NumVal::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
                NumVal::UInt(u) => out.extend_from_slice(u.to_string().as_bytes()),
                NumVal::Float(f) => out.extend_from_slice(orjson_float(f).as_bytes()),
            },
            CompactVal::Str(s) => write_json_str(out, &d.arena.str_to_vec(s)),
            CompactVal::Folded(_) => panic!("folding disabled in this test"),
            CompactVal::Array(h) => {
                out.push(b'[');
                for (i, x) in d.arena.arr_iter(&h).enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    ser(d, x, out);
                }
                out.push(b']');
            }
            CompactVal::Object(h) => {
                out.push(b'{');
                for (i, (k, x)) in d.arena.obj_iter(&h).enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_json_str(out, &d.arena.str_to_vec(k));
                    out.push(b':');
                    ser(d, x, out);
                }
                out.push(b'}');
            }
        }
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn differential_parity_with_orjson_accept_reject_and_values() {
        let corpus: serde_json::Value = serde_json::from_str(include_str!("../testdata/fold_fuzz_corpus.json")).unwrap();
        let cases = corpus.as_array().unwrap();
        assert!(cases.len() >= 1400);
        let (mut ok_n, mut bad_n) = (0, 0);
        for c in cases {
            let input = unhex(c["in"].as_str().unwrap());
            let want_ok = c["ok"].as_bool().unwrap();
            for split in [usize::MAX, 1, 5] {
                let chunks: Vec<Bytes> = if split == usize::MAX {
                    vec![Bytes::copy_from_slice(&input)]
                } else {
                    input.chunks(split).map(Bytes::copy_from_slice).collect()
                };
                let body = ChunkedBody::from_chunks(chunks);
                let r = parse_chunked_body_opts(&body, &AtomicBool::new(false), far(), false);
                match (&r, want_ok) {
                    (Ok(d), true) => {
                        let mut out = Vec::new();
                        ser(d, d.root, &mut out);
                        assert_eq!(hex_of(&out), c["out"].as_str().unwrap(), "value mismatch for input {:?} (split {split})", String::from_utf8_lossy(&input));
                    }
                    (Err(FoldError::InvalidJson), false) => {}
                    other => panic!("accept/reject mismatch for {:?} (split {split}): rust={:?} orjson_ok={}", String::from_utf8_lossy(&input), other.0.as_ref().map(|_| "ok"), want_ok),
                }
            }
            if want_ok {
                ok_n += 1;
            } else {
                bad_n += 1;
            }
        }
        assert!(ok_n > 400 && bad_n > 300, "corpus balance {ok_n}/{bad_n}");
    }

    fn hex_of(b: &[u8]) -> String {
        crate::crypto::hex_encode(b)
    }

    // ---------------------------------------------------------------------------------------
    // H3: zero-allocation cross-slab number classification + peak-heap regression
    // ---------------------------------------------------------------------------------------

    /// Thread-local live / peak heap accounting for this test binary (per-thread, so parallel tests do not
    /// pollute each other; every measured allocation happens on the measuring thread).
    pub(crate) mod probe {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        thread_local! {
            static LIVE: Cell<isize> = const { Cell::new(0) };
            static PEAK: Cell<isize> = const { Cell::new(0) };
        }

        pub struct Counting;

        // SAFETY: pure delegation to `System`; the counters are const-initialised thread locals (no allocation).
        unsafe impl GlobalAlloc for Counting {
            unsafe fn alloc(&self, l: Layout) -> *mut u8 {
                let p = unsafe { System.alloc(l) };
                if !p.is_null() {
                    let _ = LIVE.try_with(|v| {
                        v.set(v.get() + l.size() as isize);
                        let _ = PEAK.try_with(|k| k.set(k.get().max(v.get())));
                    });
                }
                p
            }
            unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
                let p = unsafe { System.alloc_zeroed(l) };
                if !p.is_null() {
                    let _ = LIVE.try_with(|v| {
                        v.set(v.get() + l.size() as isize);
                        let _ = PEAK.try_with(|k| k.set(k.get().max(v.get())));
                    });
                }
                p
            }
            unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
                let _ = LIVE.try_with(|v| v.set(v.get() - l.size() as isize));
                unsafe { System.dealloc(p, l) }
            }
            unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
                let q = unsafe { System.realloc(p, l, n) };
                if !q.is_null() {
                    let _ = LIVE.try_with(|v| {
                        v.set(v.get() + n as isize - l.size() as isize);
                        let _ = PEAK.try_with(|k| k.set(k.get().max(v.get())));
                    });
                }
                q
            }
        }

        #[global_allocator]
        static A: Counting = Counting;

        /// Run `f` and return its result plus the PEAK extra live heap bytes (relative to entry) on this thread.
        pub fn peak_delta<R>(f: impl FnOnce() -> R) -> (R, usize) {
            let base = LIVE.with(|v| v.get());
            PEAK.with(|k| k.set(base));
            let r = f();
            let peak = PEAK.with(|k| k.get());
            (r, (peak - base).max(0) as usize)
        }
    }

    fn arena_num(text: &str, pad: usize) -> (CompactArena, ArenaStr) {
        let mut a = CompactArena::new();
        a.str_push(&vec![b'p'; pad]).unwrap();
        let s = a.alloc_str(text.as_bytes()).unwrap();
        (a, s)
    }

    fn assert_float_matches_std(text: &str, pad: usize) {
        let (a, s) = arena_num(text, pad);
        let got = float_from_arena(&a, s);
        let want: f64 = text.parse().unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "float_from_arena({:?}...) pad={pad}", &text[..text.len().min(60)]);
        assert_eq!(got.is_finite(), want.is_finite());
        let want_cls = classify_number(text.as_bytes());
        match (classify_number_from_arena(&a, s), want_cls) {
            (NumVal::Float(x), NumVal::Float(y)) => assert_eq!(x.to_bits(), y.to_bits(), "{text}"),
            (x, y) => assert_eq!(x, y, "{text}"),
        }
    }

    #[test]
    fn float_from_arena_bit_exact_against_std_on_edge_cases() {
        let long = |head: &str, zeros: usize, tail: &str| format!("{head}{}{tail}", "0".repeat(zeros));
        let mut cases: Vec<String> = vec![
            "0", "-0", "0.0", "-0.0", "0e0", "0e999999999999999999", "1", "-1", "1.5", "123456789012345678901234567890", "9007199254740993",
            "9007199254740993.0000000000000000000001", "9007199254740992.9999999999999999999", "9007199254740995", "1.7976931348623157e308",
            "1.7976931348623158e308", "1.7976931348623159e308", "1.8e308", "1e309", "-1e309", "4.9e-324", "2.4703282292062327e-324",
            "2.4703282292062328e-324", "1e-324", "1e-400", "1e-99999999999999999999", "1e99999999999999999999", "5e-324", "2.2250738585072014e-308",
            "2.2250738585072011e-308", "0.000000000000000000000000000000000000000000000000000001", "1E+2", "1e-0", "1e+0", "100e-2", "0.1e1",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // > 800 significant digits: sticky digit must decide the rounding side of an exact halfway point
        cases.push(long("9007199254740993.", 900, "1"));
        cases.push(long("9007199254740993.", 900, ""));
        cases.push(long("9007199254740993", 0, "e0"));
        cases.push(long("0.", 1_000, "9007199254740993"));
        cases.push(long("0.", 800, "9007199254740993"));
        cases.push(long("1.", 5_000, ""));
        cases.push(long("1", 400, "e-400"));
        cases.push(long("1", 300, "e10"));
        cases.push(long("0.", 5_000, "1e5000"));
        cases.push(long("0.", 5_000, "1e5400"));
        cases.push(long("0.", 5_000, "1e5100"));
        cases.push(long("-0.", 700, "2e700"));
        // exact halfway between two doubles (2^1023 + half ulp family) written out in full
        let half = {
            // (2^53 + 1) * 2^970 is NOT representable: use std's own printing of a boundary decimal
            let m = 9007199254740993f64; // already rounded to ...992 by Rust; digits below add exact tie material
            format!("{m:.0}")
        };
        cases.push(half);
        for pad in [0usize, SLAB_BYTES - 3, SLAB_BYTES - 1, SLAB_BYTES, 2 * SLAB_BYTES - 7] {
            for c in &cases {
                assert_float_matches_std(c, pad);
            }
        }
    }

    #[test]
    fn float_from_arena_randomised_differential_vs_std() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for i in 0..6000 {
            let int_len = 1 + (rnd() % 30) as usize;
            let frac_len = (rnd() % if i % 50 == 0 { 1200 } else { 40 }) as usize;
            let mut t = String::new();
            if rnd() % 3 == 0 {
                t.push('-');
            }
            t.push((b'1' + (rnd() % 9) as u8) as char);
            for _ in 1..int_len {
                t.push((b'0' + (rnd() % 10) as u8) as char);
            }
            if i % 7 == 0 {
                t = t.replacen(|c: char| c.is_ascii_digit(), "0", 1);
                if t.starts_with("-0") || t.starts_with('0') {
                    // JSON-valid: a lone leading 0 only
                    t = format!("{}0", if t.starts_with('-') { "-" } else { "" });
                }
            }
            if frac_len > 0 {
                t.push('.');
                for _ in 0..frac_len {
                    // bias towards runs of zeros (the shape that stresses trimming / folding)
                    let d = if rnd() % 3 == 0 { (rnd() % 10) as u8 } else { 0 };
                    t.push((b'0' + d) as char);
                }
                if rnd() % 2 == 0 {
                    t.push('1');
                }
            }
            if rnd() % 2 == 0 {
                let e = (rnd() % 700) as i64 - 350;
                t.push_str(&format!("e{e}"));
            }
            assert_float_matches_std(&t, (rnd() % (2 * SLAB_BYTES as u64)) as usize);
        }
    }

    fn doc_with_number(n: &str) -> ChunkedBody {
        let mut v = Vec::with_capacity(n.len() + 16);
        v.extend_from_slice(b"{\"t\":");
        v.extend_from_slice(n.as_bytes());
        v.extend_from_slice(b"}");
        ChunkedBody::from_bytes(Bytes::from(v))
    }

    fn parse_measured(n: &str) -> (Result<ParsedDoc, FoldError>, usize) {
        let body = doc_with_number(n);
        probe::peak_delta(|| parse_chunked_body(&body, &AtomicBool::new(false), far()))
    }

    #[test]
    fn long_valid_decimals_stay_inside_the_16mib_ledger_with_no_outside_copy() {
        const N: usize = 12_000_000;
        // (text, expected finite value)
        let cases: Vec<(String, f64)> = vec![
            (format!("0.{}1", "0".repeat(N)), 0.0),
            (format!("1.{}", "0".repeat(N)), 1.0),
            (format!("0.{}1e{}", "0".repeat(N), N + 6), 1e5),
            (format!("-1.5{}e0", "0".repeat(N)), -1.5),
        ];
        for (text, want) in cases {
            let (r, peak) = parse_measured(&text);
            let d = r.unwrap_or_else(|e| panic!("valid long decimal rejected: {e:?}"));
            let CompactVal::Object(h) = d.root else { panic!() };
            let CompactVal::Num(s) = d.arena.obj_get(&h, b"t").unwrap() else { panic!() };
            assert_eq!(s.len(), text.len());
            assert!(d.arena.allocated_bytes() <= MAX_COMPACT_BYTES);
            // exactness through the arena-native classifier too
            match classify_number_from_arena(&d.arena, s) {
                NumVal::Float(f) => assert_eq!(f, want, "{}", &text[..8]),
                other => panic!("{other:?}"),
            }
            // peak heap during the whole parse never exceeds the ledger (+ small fixed slack); the old code held
            // slab (~12 MiB) + a full contiguous copy (~12 MiB) = ~24 MiB.
            assert!(peak <= MAX_COMPACT_BYTES, "peak extra heap {peak} B exceeds the 16 MiB ledger for a {} B number", text.len());
            assert!(peak <= d.arena.allocated_bytes() + 256 * 1024, "peak {peak} vs ledger {}", d.arena.allocated_bytes());
        }
    }

    #[test]
    fn long_overflowing_exponent_and_digit_runs_are_rejected_without_outside_copy() {
        const N: usize = 12_000_000;
        // exponent folding pushes the magnitude past f64::MAX -> non-finite -> InvalidJson (as orjson)
        let over = format!("0.{}1e{}", "0".repeat(N), N + 1 + 400);
        let (r, peak) = parse_measured(&over);
        assert_eq!(r.err(), Some(FoldError::InvalidJson));
        assert!(peak <= MAX_COMPACT_BYTES, "peak {peak}");
        // 12M-digit integer: rejected by the 309-digit rule
        let big_int = format!("1{}", "0".repeat(N));
        let (r, peak) = parse_measured(&big_int);
        assert_eq!(r.err(), Some(FoldError::InvalidJson));
        assert!(peak <= MAX_COMPACT_BYTES, "peak {peak}");
        // plain exponent overflow / underflow
        assert_eq!(parse_measured("1e400").0.err(), Some(FoldError::InvalidJson));
        assert!(parse_measured("1e-400").0.is_ok(), "underflow to zero is finite");
        assert!(parse_measured(&format!("0.{}1e{}", "0".repeat(1000), 1000 + 1 + 308)).0.is_ok(), "1e308 is finite");
        assert_eq!(parse_measured(&format!("0.{}1e{}", "0".repeat(1000), 1000 + 1 + 309)).0.err(), Some(FoldError::InvalidJson));
    }

    #[test]
    fn parse_credit_hook_never_publishes_unallocated_or_key_table_bytes() {
        // 40,000 unique keys trigger multiple KeyTable doublings (up to 1 MiB aux table)
        // followed by KeyTable release when the object closes.
        let mut raw = String::from("{");
        for i in 0..40_000 {
            if i > 0 {
                raw.push(',');
            }
            raw.push_str(&format!("\"k{i}\":1"));
        }
        raw.push('}');
        let body = ChunkedBody::from_bytes(Bytes::from(raw));
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(usize, usize)>::new()));
        let log_cb = log.clone();
        let doc = parse_chunked_body_with_credit(&body, &AtomicBool::new(false), far(), move |touched, peak| {
            log_cb.lock().unwrap().push((touched, peak));
            true
        })
        .unwrap();
        let events = log.lock().unwrap();
        assert!(!events.is_empty());
        let final_perm = doc.arena.permanent_touched_bytes();
        let final_alloc = doc.arena.allocated_bytes();
        assert!(final_perm <= final_alloc);
        let mut prev_touched = 0usize;
        let mut saw_aux_above_final = false;
        for &(touched, peak) in events.iter() {
            assert!(touched >= prev_touched, "permanent_touched_bytes must be monotonic: {touched} < {prev_touched}");
            assert!(touched <= peak, "touched {touched} exceeded peak {peak}");
            // KeyTable bytes are transient and must NEVER push `touched` above permanent slabs.
            assert!(touched <= final_perm, "touched {touched} exceeded final permanent slabs {final_perm}");
            if peak > final_alloc {
                saw_aux_above_final = true;
            }
            prev_touched = touched;
        }
        assert!(saw_aux_above_final, "expected KeyTable aux growth above post-release arena size");
    }
}
