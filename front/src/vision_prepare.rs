//! Single-pass vision normalization, deterministic head-locking batch omission
//! (`try_omit_plan_v2`, H=128 / P=16 / B=32), and unified cross-attempt two-phase
//! DiskImageSpool submit driver (ABI v5: 128 images / 131,072 visual rows).

#![allow(dead_code)]

use crate::encoding1214::{ChatMessage, ContentBlock};
use crate::external_vision::{ExtErr, ExternalVision, VisionIdentitySnapshot};
use crate::ffi;
use crate::vision::{self, PreparedImage};
use crate::vision_cache::{FeatureCache, Grid, Lookup, SourceId};
use crate::JsonVal;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};

pub const DEFAULT_IMG_MAX_H: usize = 128;
pub const DEFAULT_IMG_PIN_P: usize = 16;
pub const DEFAULT_IMG_BATCH_B: usize = 32;
pub const MAX_SUBMIT_IMAGE_DATA_RETRIES: usize = 2;
pub const OMITTED_IMAGE_PLACEHOLDER: &str = "[图已省略]";
pub const DEFAULT_SPOOL_WAIT_TIMEOUT_MS: u32 = 30_000;
/// Internal sentinel returned by the driver thread when `external_vision` identity generation
/// advanced between HTTP-thread preparation and actual `engine_submit` execution (forces rekey).
pub const DS41_ERR_VISION_STALE_GEN: i32 = -2_000_002;

/// Controls whether `external_spool` skips the legacy all-unpinned Attempt 0 probe when all
/// images carry valid non-zero `spool_key`s (`DS41_VISION_SKIP_UNPINNED_PROBE`, default `1`;
/// also accepts alias `DS41_SKIP_UNPINNED_VISION_PROBE` with primary name taking precedence).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpoolSubmitPolicy {
    pub skip_unpinned_probe: bool,
}

pub fn parse_skip_unpinned_probe(env_val: Option<&str>) -> bool {
    match env_val.map(str::trim) {
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

pub fn skip_unpinned_probe_from_envs(primary: Option<&str>, alias: Option<&str>) -> bool {
    let selected = primary
        .filter(|v| !v.trim().is_empty())
        .or_else(|| alias.filter(|v| !v.trim().is_empty()));
    parse_skip_unpinned_probe(selected)
}

pub fn skip_unpinned_probe_default() -> bool {
    let primary = std::env::var("DS41_VISION_SKIP_UNPINNED_PROBE").ok();
    let alias = std::env::var("DS41_SKIP_UNPINNED_VISION_PROBE").ok();
    skip_unpinned_probe_from_envs(primary.as_deref(), alias.as_deref())
}

impl Default for SpoolSubmitPolicy {
    fn default() -> Self {
        Self {
            skip_unpinned_probe: skip_unpinned_probe_default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OmitPolicy {
    pub max_h: usize,
    pub pin_p: usize,
    pub batch_b: usize,
}

impl Default for OmitPolicy {
    fn default() -> Self {
        Self::production_default()
    }
}

impl OmitPolicy {
    pub const fn production_default() -> Self {
        Self {
            max_h: DEFAULT_IMG_MAX_H,
            pin_p: DEFAULT_IMG_PIN_P,
            batch_b: DEFAULT_IMG_BATCH_B,
        }
    }
}

/// Deterministic head-locking + batch omission plan (H=128, P=16, B=32).
/// - When `total_images <= max_h`: keeps every image (`omitted_count == 0`).
/// - When `total_images > max_h`: locks the first `pin_p` images `[0..pin_p)` and omits
///   `ceil((total_images - max_h) / batch_b) * batch_b` images starting right after the pinned
///   head `[pin_p .. pin_p + omit_n)` so prefix KV reuse stays maximally stable across turns.
///   Example: 129 images with (128, 16, 32) -> excess=1 -> omits 32 images `[16..48)` -> keeps 97.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmitPlan {
    pub total_images: usize,
    pub omitted_count: usize,
    pub kept_count: usize,
    /// `true` at index `i` iff image `i` is kept; `false` iff omitted (replaced by `[图已省略]`).
    pub keep_mask: Vec<bool>,
}

pub fn try_omit_plan_v2(total_images: usize, policy: OmitPolicy) -> Result<OmitPlan, String> {
    if policy.max_h == 0 || policy.batch_b == 0 || policy.pin_p >= policy.max_h {
        return Err("invalid image omission policy".to_string());
    }
    if total_images <= policy.max_h {
        return Ok(OmitPlan {
            total_images,
            omitted_count: 0,
            kept_count: total_images,
            keep_mask: vec![true; total_images],
        });
    }
    let excess = total_images - policy.max_h;
    let batches = excess.div_ceil(policy.batch_b);
    let max_omittable = total_images.saturating_sub(policy.pin_p);
    let omit_n = (batches.saturating_mul(policy.batch_b)).min(max_omittable);
    let mut keep_mask = vec![true; total_images];
    for slot in &mut keep_mask[policy.pin_p..policy.pin_p + omit_n] {
        *slot = false;
    }
    Ok(OmitPlan {
        total_images,
        omitted_count: omit_n,
        kept_count: total_images - omit_n,
        keep_mask,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrepareError {
    BadRequest(String),
    VisionUnavailable(String),
    Engine(i32),
    Cancelled,
}

impl PrepareError {
    pub fn http_status(&self) -> &'static str {
        match self {
            Self::BadRequest(_) => "400 Bad Request",
            Self::VisionUnavailable(_) => "503 Service Unavailable",
            Self::Engine(ffi::DS41_ERR_OOM_FLOOR | ffi::DS41_ERR_ADMISSION) => "503 Service Unavailable",
            Self::Engine(ffi::DS41_ERR_INVALID_ARG) => "400 Bad Request",
            Self::Engine(_) => "500 Internal Server Error",
            Self::Cancelled => "499 Client Closed Request",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            Self::BadRequest(s) | Self::VisionUnavailable(s) => s,
            Self::Engine(_) => "engine submission failed",
            Self::Cancelled => "request cancelled",
        }
    }
}

#[derive(Debug)]
pub struct NormalizedVisionRequest {
    pub messages: Vec<ChatMessage>,
    pub kept_images: Vec<PreparedImage>,
    pub omitted_count: usize,
    pub total_vision_tokens: u32,
}

/// Validates disallowed media block types (audio, video, Responses `input_image`).
pub(crate) fn reject_unsupported_media_kind(kind: &str) -> Result<(), PrepareError> {
    match kind {
        "input_image" => Err(PrepareError::BadRequest(
            "block type 'input_image' is not supported; use 'image_url' or 'image'".to_string(),
        )),
        "input_audio" | "audio" | "audio_url" | "input_video" | "video" | "video_url" => Err(
            PrepareError::BadRequest(format!("unsupported media block type '{kind}'")),
        ),
        _ => Ok(()),
    }
}

fn is_image_block_kind(kind: &str) -> bool {
    matches!(kind, "image" | "image_url")
}

/// Counts image blocks inside a content value while validating unsupported media types & roles
/// WITHOUT decoding any base64 payload!
fn scan_content_blocks(val: &JsonVal, role: &str, allow_images: bool, count: &mut usize) -> Result<(), PrepareError> {
    let Some(items) = val.as_arr() else {
        return Ok(());
    };
    for item in items {
        let kind = item.get("type").and_then(JsonVal::as_str).unwrap_or("text");
        reject_unsupported_media_kind(kind)?;
        if is_image_block_kind(kind) {
            if !allow_images {
                return Err(PrepareError::BadRequest(format!(
                    "images are not supported in '{role}' messages"
                )));
            }
            *count += 1;
        } else if kind == "tool_result" {
            if let Some(sub) = item.get("content") {
                scan_content_blocks(sub, role, allow_images, count)?;
            }
        }
    }
    Ok(())
}

/// Decodes a single kept image JSON block into raw bytes (NEVER called for omitted images!).
fn decode_image_block_raw(item: &JsonVal) -> Result<Vec<u8>, PrepareError> {
    let kind = item.get("type").and_then(JsonVal::as_str).unwrap_or("");
    let res = match kind {
        "image_url" => {
            let iu = item
                .get("image_url")
                .ok_or_else(|| PrepareError::BadRequest("image_url block missing 'image_url' field".into()))?;
            let url = match iu {
                JsonVal::Str(s) => s.as_str(),
                JsonVal::Obj(_) => iu
                    .get("url")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| PrepareError::BadRequest("image_url object missing string 'url' field".into()))?,
                _ => return Err(PrepareError::BadRequest("invalid 'image_url' field type".into())),
            };
            vision::parse_data_image_url(url)
        }
        "image" => {
            if let Some(source) = item.get("source") {
                let src_type = source.get("type").and_then(JsonVal::as_str).unwrap_or("base64");
                if src_type == "url" {
                    let url = source
                        .get("url")
                        .and_then(JsonVal::as_str)
                        .ok_or_else(|| PrepareError::BadRequest("image source missing 'url'".into()))?;
                    vision::parse_data_image_url(url)
                } else if src_type == "base64" {
                    let media_type = source
                        .get("media_type")
                        .and_then(JsonVal::as_str)
                        .ok_or_else(|| PrepareError::BadRequest("base64 image source missing 'media_type'".into()))?;
                    if !vision::is_supported_media_type(media_type) {
                        return Err(PrepareError::BadRequest(format!(
                            "unsupported image media_type '{media_type}'"
                        )));
                    }
                    let data = source
                        .get("data")
                        .and_then(JsonVal::as_str)
                        .ok_or_else(|| PrepareError::BadRequest("base64 image source missing 'data'".into()))?;
                    vision::decode_base64(data)
                } else {
                    return Err(PrepareError::BadRequest(format!(
                        "unsupported Anthropic image source type '{src_type}'"
                    )));
                }
            } else if let Some(url) = item.get("url").and_then(JsonVal::as_str) {
                vision::parse_data_image_url(url)
            } else {
                return Err(PrepareError::BadRequest("image block missing 'source' or 'url'".into()));
            }
        }
        other => return Err(PrepareError::BadRequest(format!("unsupported image block type '{other}'"))),
    };
    res.map_err(PrepareError::BadRequest)
}

#[allow(clippy::too_many_arguments)]
fn build_content_blocks(
    val: &JsonVal,
    vision_enabled: bool,
    plan: &OmitPlan,
    img_cursor: &mut usize,
    kept_images: &mut Vec<PreparedImage>,
    total_vis_tokens: &mut u32,
    max_vis_tokens: u32,
    is_count_tokens: bool,
    vid: Option<&VisionIdentitySnapshot>,
    cache: &FeatureCache,
) -> Result<Vec<ContentBlock>, PrepareError> {
    match val {
        JsonVal::Str(s) => Ok(vec![ContentBlock::Text(s.clone())]),
        JsonVal::Arr(items) => {
            let mut out = Vec::new();
            for item in items {
                let kind = item.get("type").and_then(JsonVal::as_str).unwrap_or("text");
                reject_unsupported_media_kind(kind)?;
                match kind {
                    "text" => {
                        out.push(ContentBlock::Text(
                            item.get("text").and_then(JsonVal::as_str).unwrap_or("").to_string(),
                        ));
                    }
                    "thinking" | "redacted_thinking" => {}
                    "image" | "image_url" => {
                        if !vision_enabled {
                            return Err(PrepareError::BadRequest(
                                "vision is disabled; restart without --no-vision".into(),
                            ));
                        }
                        let idx = *img_cursor;
                        *img_cursor += 1;
                        if !plan.keep_mask[idx] {
                            // Omitted image: DO NOT decode base64! Emit literal placeholder text.
                            out.push(ContentBlock::Text(OMITTED_IMAGE_PLACEHOLDER.to_string()));
                            continue;
                        }
                        let raw = decode_image_block_raw(item)?;
                        let prepared = if is_count_tokens {
                            // Dimension-only preparation for count_tokens: drops raw bytes
                            // immediately and consumes ZERO host memory reservation or RPCs.
                            let (w, h) = vision::image_dimensions(&raw).map_err(PrepareError::BadRequest)?;
                            let gp = vision::plan_image_grid_1214(w, h).map_err(PrepareError::BadRequest)?;
                            let id = cache.source_id(&raw);
                            PreparedImage::dimension_only(
                                Grid {
                                    n_vit_h: gp.n_vit_h,
                                    n_vit_w: gp.n_vit_w,
                                    n_llm_h: gp.n_llm_h,
                                    n_llm_w: gp.n_llm_w,
                                    span_tokens: gp.span_tokens,
                                },
                                id,
                            )
                            .map_err(PrepareError::BadRequest)?
                        } else if let Some(snap) = vid {
                            crate::external_vision::resolve_or_defer_with_identity(raw, cache, snap)
                                .map_err(PrepareError::BadRequest)?
                        } else {
                            let (w, h) = vision::image_dimensions(&raw).map_err(PrepareError::BadRequest)?;
                            let gp = vision::plan_image_grid_1214(w, h).map_err(PrepareError::BadRequest)?;
                            let id = cache.source_id(&raw);
                            PreparedImage::deferred_external(
                                Grid {
                                    n_vit_h: gp.n_vit_h,
                                    n_vit_w: gp.n_vit_w,
                                    n_llm_h: gp.n_llm_h,
                                    n_llm_w: gp.n_llm_w,
                                    span_tokens: gp.span_tokens,
                                },
                                id,
                                raw,
                            )
                            .map_err(PrepareError::BadRequest)?
                        };
                        let next_total = total_vis_tokens.saturating_add(prepared.span_tokens);
                        if next_total > max_vis_tokens {
                            return Err(PrepareError::BadRequest(format!(
                                "total image tokens ({next_total}) exceeds per-request limit ({max_vis_tokens})"
                            )));
                        }
                        *total_vis_tokens = next_total;
                        out.push(ContentBlock::Image(kept_images.len()));
                        kept_images.push(prepared);
                    }
                    "tool_result" => {
                        let sub = match item.get("content") {
                            Some(c) => build_content_blocks(
                                c,
                                vision_enabled,
                                plan,
                                img_cursor,
                                kept_images,
                                total_vis_tokens,
                                max_vis_tokens,
                                is_count_tokens,
                                vid,
                                cache,
                            )?,
                            None => Vec::new(),
                        };
                        let id = item
                            .get("tool_use_id")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_string();
                        out.push(ContentBlock::ToolResult { id, blocks: sub });
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(JsonVal::as_str) {
                            out.push(ContentBlock::Text(t.to_string()));
                        } else {
                            out.push(ContentBlock::Unsupported(kind.to_string()));
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

/// Single-pass request structural normalization & deterministic omission (`H=128, P=16, B=32`):
/// - Permits images in `"user"` and `"tool"` messages (including screenshots in `tool_result`).
/// - Rejects images in `"system"`, `"assistant"`, `"developer"`, `"latest_reminder"` with 400.
/// - Rejects `"input_image"`, audio, and video blocks with 400.
/// - Omitted images are NEVER base64-decoded and are replaced by `"[图已省略]"`.
/// - When `is_count_tokens == true`: NEVER contacts `pico-vision` (0 RPCs!), performing only
///   header dimension + `plan_image_grid_1214` token counting.
pub fn normalize_vision_request(
    root: &JsonVal,
    vision_enabled: bool,
    policy: OmitPolicy,
    max_vis_tokens: u32,
    is_count_tokens: bool,
    vid: Option<&VisionIdentitySnapshot>,
    cache: &FeatureCache,
) -> Result<NormalizedVisionRequest, PrepareError> {
    let arr = root
        .get("messages")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| PrepareError::BadRequest("missing or non-array 'messages' field".into()))?;

    // Pass A (lightweight structural scan — zero base64 decodes):
    // validate roles/media types and count total images for deterministic omission.
    let mut total_images = 0usize;
    if let Some(sys_val) = root.get("system") {
        scan_content_blocks(sys_val, "system", false, &mut total_images)?;
    }
    for item in arr {
        let role = item
            .get("role")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| PrepareError::BadRequest("message missing string 'role'".into()))?;
        let allow_imgs = matches!(role, "user" | "tool");
        if let Some(c) = item.get("content") {
            scan_content_blocks(c, role, allow_imgs, &mut total_images)?;
        }
    }

    if total_images > 0 && !vision_enabled {
        return Err(PrepareError::BadRequest(
            "vision is disabled; restart without --no-vision".into(),
        ));
    }

    let plan = try_omit_plan_v2(total_images, policy).map_err(PrepareError::BadRequest)?;

    // Pass B: build normalized messages, decoding ONLY kept images (omitted images never touch base64!).
    let mut msgs = Vec::new();
    let mut kept_images = Vec::with_capacity(plan.kept_count);
    let mut total_vis_tokens = 0u32;
    let mut img_cursor = 0usize;

    if let Some(sys_val) = root.get("system") {
        let blocks = build_content_blocks(
            sys_val,
            vision_enabled,
            &plan,
            &mut img_cursor,
            &mut kept_images,
            &mut total_vis_tokens,
            max_vis_tokens,
            is_count_tokens,
            if is_count_tokens { None } else { vid },
            cache,
        )?;
        if !blocks.is_empty() {
            msgs.push(ChatMessage {
                role: "system".to_string(),
                blocks,
                ..Default::default()
            });
        }
    }

    for item in arr {
        let role = item.get("role").and_then(JsonVal::as_str).unwrap_or("").to_string();
        let blocks = match item.get("content") {
            None | Some(JsonVal::Null) if role == "user" => vec![ContentBlock::Text(String::new())],
            Some(c) => build_content_blocks(
                c,
                vision_enabled,
                &plan,
                &mut img_cursor,
                &mut kept_images,
                &mut total_vis_tokens,
                max_vis_tokens,
                is_count_tokens,
                if is_count_tokens { None } else { vid },
                cache,
            )?,
            None => Vec::new(),
        };
        msgs.push(ChatMessage {
            role,
            blocks,
            tool_call_id: item
                .get("tool_call_id")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string(),
            ..Default::default()
        });
    }

    let msgs = crate::encoding1214::normalize_messages(msgs);
    let mut unordered: Vec<Option<PreparedImage>> = kept_images.into_iter().map(Some).collect();
    let ordered: Vec<PreparedImage> = crate::encoding1214::image_order(&msgs)
        .into_iter()
        .filter_map(|i| unordered.get_mut(i).and_then(Option::take))
        .collect();

    Ok(NormalizedVisionRequest {
        messages: msgs,
        kept_images: ordered,
        omitted_count: plan.omitted_count,
        total_vision_tokens: total_vis_tokens,
    })
}

// ============================================================================
// Unified Cross-Attempt Two-Phase DiskImageSpool Submit Driver
// ============================================================================

/// Abstraction over `ffi::LoadedEngine` enabling deterministic host testing of every
/// cross-attempt eviction, waiter coalescing, and generation rekey race.
pub trait SpoolSubmitBackend {
    fn spool_acquire_batch(
        &self,
        reqs: &[ffi::Ds41SpoolKeyReq],
        timeout_ms: u32,
        cancelled: &AtomicBool,
    ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32>;

    fn spool_commit_key(
        &self,
        batch_handle: u64,
        spool_key: &[u8; 32],
        vision_identity_sha256: &[u8; 32],
        rows: u32,
        bf16_rows: &[u16],
    ) -> Result<u64, i32>;

    fn spool_abort_key(&self, batch_handle: u64, spool_key: &[u8; 32]) -> i32;

    fn spool_wait_inflight(
        &self,
        batch_handle: u64,
        timeout_ms: u32,
        cancelled: &AtomicBool,
        inout_res: &mut [ffi::Ds41SpoolKeyRes],
    ) -> i32;

    fn spool_release_batch(&self, batch_handle: u64);

    fn submit_images_ex(
        &self,
        params: &ffi::Ds41ReqParams,
        prompt: &[i32],
        images: &mut [ffi::Ds41ImageRef],
        opts: &ffi::Ds41SubmitOpts,
        expected_identity_gen: u64,
    ) -> Result<u32, i32>;
}

unsafe extern "C" fn check_cancel_cb(user: *mut c_void) -> c_int {
    if user.is_null() {
        return 0;
    }
    let flag = unsafe { &*(user as *const AtomicBool) };
    c_int::from(flag.load(Ordering::Acquire))
}

impl SpoolSubmitBackend for ffi::LoadedEngine {
    fn spool_acquire_batch(
        &self,
        reqs: &[ffi::Ds41SpoolKeyReq],
        timeout_ms: u32,
        cancelled: &AtomicBool,
    ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
        let mut out = vec![ffi::Ds41SpoolKeyRes::default(); reqs.len()];
        let handle = self.spool_acquire_batch(
            reqs,
            timeout_ms,
            Some(check_cancel_cb),
            (cancelled as *const AtomicBool).cast_mut().cast(),
            &mut out,
        )?;
        Ok((handle, out))
    }

    fn spool_commit_key(
        &self,
        batch_handle: u64,
        spool_key: &[u8; 32],
        vision_identity_sha256: &[u8; 32],
        rows: u32,
        bf16_rows: &[u16],
    ) -> Result<u64, i32> {
        self.spool_commit_key(batch_handle, spool_key, vision_identity_sha256, rows, bf16_rows)
    }

    fn spool_abort_key(&self, batch_handle: u64, spool_key: &[u8; 32]) -> i32 {
        self.spool_abort_key(batch_handle, spool_key)
    }

    fn spool_wait_inflight(
        &self,
        batch_handle: u64,
        timeout_ms: u32,
        cancelled: &AtomicBool,
        inout_res: &mut [ffi::Ds41SpoolKeyRes],
    ) -> i32 {
        self.spool_wait_inflight(
            batch_handle,
            timeout_ms,
            Some(check_cancel_cb),
            (cancelled as *const AtomicBool).cast_mut().cast(),
            inout_res,
        )
    }

    fn spool_release_batch(&self, batch_handle: u64) {
        self.spool_release_batch(batch_handle);
    }

    fn submit_images_ex(
        &self,
        params: &ffi::Ds41ReqParams,
        prompt: &[i32],
        images: &mut [ffi::Ds41ImageRef],
        opts: &ffi::Ds41SubmitOpts,
        _expected_identity_gen: u64,
    ) -> Result<u32, i32> {
        self.submit_images_ex(params, prompt, images, opts)
    }
}

/// RAII guard guaranteeing `spool_release_batch(handle)` runs on EVERY exit path.
struct SpoolBatchGuard<'a, B: SpoolSubmitBackend + ?Sized> {
    backend: &'a B,
    handle: u64,
    pending_writers: Vec<SourceId>,
}

impl<'a, B: SpoolSubmitBackend + ?Sized> SpoolBatchGuard<'a, B> {
    fn new(backend: &'a B, handle: u64) -> Self {
        Self {
            backend,
            handle,
            pending_writers: Vec::new(),
        }
    }

    fn track_writers(&mut self, keys: Vec<SourceId>) {
        self.pending_writers = keys;
    }

    fn mark_writer_done(&mut self, key: &SourceId) {
        self.pending_writers.retain(|k| k != key);
    }

    fn abort_all_pending_writers(&mut self) {
        for k in self.pending_writers.drain(..) {
            let _ = self.backend.spool_abort_key(self.handle, &k);
        }
    }
}

impl<B: SpoolSubmitBackend + ?Sized> Drop for SpoolBatchGuard<'_, B> {
    fn drop(&mut self) {
        if self.handle != 0 {
            self.abort_all_pending_writers();
            self.backend.spool_release_batch(self.handle);
            self.handle = 0;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpoolSubmitOutcome {
    pub cached_tokens: u32,
    pub identity_gen: u64,
    pub attempts: usize,
    pub rekeys: usize,
}

/// Unified cross-attempt two-phase Spool submit driver:
/// - Every `submit_images_ex` releases its batch handle immediately on return (success OR failure!).
/// - Attempt 0: submits with no new Spool writes (pure prefix hits complete with 0 RPC / 0 disk I/O).
/// - On `DS41_ERR_IMAGE_DATA`:
///   - Releases previous batch handle FIRST (0 pins, 0 writers held!).
///   - Attempt 1 acquires ONLY `DS41_IMAGE_NEEDED` unique keys in ONE all-or-nothing atomic batch.
///   - Attempt 2 (if concurrent eviction caused another miss) acquires ALL unique images in the request.
///   - Strictly executes Phase A (commit/abort ALL `WRITER_OWNED` keys via L1 hit or `pico-vision` RPC)
///     BEFORE Phase B (`spool_wait_inflight`), guaranteeing an acyclic wait graph.
///   - On identity generation change (`ExtErr::Identity` or `current_gen > req_vid.gen`): releases all
///     old-gen pins, resets `PreparedImage`s from retained `raw` bytes, and restarts at most 1 time!
/// - Releases `raw` bytes on all `PreparedImage`s ONLY once `submit_images_ex` returns `DS41_OK`!
#[allow(clippy::too_many_arguments, dead_code)]
pub fn submit_images_spool_two_phase<B: SpoolSubmitBackend + ?Sized>(
    backend: &B,
    ext_vision: &ExternalVision,
    cache: &FeatureCache,
    params: &ffi::Ds41ReqParams,
    prompt: &[i32],
    images: &mut [PreparedImage],
    base_opts: &ffi::Ds41SubmitOpts,
    timeout_ms: u32,
    cancelled: &AtomicBool,
) -> Result<SpoolSubmitOutcome, PrepareError> {
    submit_images_spool_two_phase_with_cancel(
        backend,
        ext_vision,
        cache,
        params,
        prompt,
        images,
        base_opts,
        timeout_ms,
        crate::external_vision::CancelToken::from_flag(cancelled),
    )
}

fn record_spool_submit_counters(
    cache: &FeatureCache,
    images: &[PreparedImage],
    rpc_encoded_keys: &std::collections::HashSet<SourceId>,
) {
    let c = &cache.counters;
    for img in images {
        let grid = img.grid();
        match img.result {
            ffi::DS41_IMAGE_SKIPPED => {
                c.skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cache.admit(img.source_id, grid, None);
            }
            ffi::DS41_IMAGE_SPOOLED | ffi::DS41_IMAGE_CACHED => {
                if rpc_encoded_keys.contains(&img.source_id) {
                    c.encoded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    c.cached.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                cache.admit(img.source_id, grid, None);
            }
            ffi::DS41_IMAGE_ENCODED => {
                c.encoded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cache.admit(img.source_id, grid, None);
            }
            _ => {}
        }
    }
}

/// Live-cancellable two-phase DiskImageSpool submit driver propagating `CancelToken`
/// (live disconnect predicate + absolute HTTP deadline) through identity probes, RPC admission,
/// socket polling, and spool waits.
#[allow(clippy::too_many_arguments)]
pub fn submit_images_spool_two_phase_with_cancel<B: SpoolSubmitBackend + ?Sized>(
    backend: &B,
    ext_vision: &ExternalVision,
    cache: &FeatureCache,
    params: &ffi::Ds41ReqParams,
    prompt: &[i32],
    images: &mut [PreparedImage],
    base_opts: &ffi::Ds41SubmitOpts,
    timeout_ms: u32,
    cancel: crate::external_vision::CancelToken<'_>,
) -> Result<SpoolSubmitOutcome, PrepareError> {
    submit_images_spool_two_phase_with_policy(
        backend,
        ext_vision,
        cache,
        params,
        prompt,
        images,
        base_opts,
        timeout_ms,
        cancel,
        SpoolSubmitPolicy::default(),
    )
}

/// Validates `params`, `prompt`, `images`, and `opts` BEFORE acquiring any DiskImageSpool
/// batch or triggering external encoding/commits so malformed requests fail fast with 400.
fn validate_spool_submit_inputs(
    params: &ffi::Ds41ReqParams,
    prompt: &[i32],
    images: &[PreparedImage],
    opts: &ffi::Ds41SubmitOpts,
) -> Result<(), PrepareError> {
    if images.is_empty() {
        return Err(PrepareError::BadRequest(
            "submit_images_spool_two_phase requires at least one image".into(),
        ));
    }
    if images.len() > vision::MAX_SPOOL_IMAGES_PER_REQUEST {
        return Err(PrepareError::BadRequest(format!(
            "too many images ({}) for spool submission (max {})",
            images.len(),
            vision::MAX_SPOOL_IMAGES_PER_REQUEST
        )));
    }
    if prompt.is_empty() {
        return Err(PrepareError::BadRequest(
            "prompt must not be empty for vision submission".into(),
        ));
    }
    for (idx, &tok) in prompt.iter().enumerate() {
        if !(0..crate::VOCAB_SIZE).contains(&tok) {
            return Err(PrepareError::BadRequest(format!(
                "prompt token[{idx}]={tok} out of vocabulary range [0, {})",
                crate::VOCAB_SIZE
            )));
        }
    }
    if opts.reserved != 0
        || opts.reserved2 != [0u8; 6]
        || opts.vision_host_mib > 1024
        || (opts.vision_mode != ffi::DS41_REQ_VISION_DEFAULT
            && opts.vision_mode != ffi::DS41_REQ_VISION_SPOOL)
    {
        return Err(PrepareError::BadRequest(
            "unsupported Ds41SubmitOpts vision_mode, vision_host_mib, or reserved field".into(),
        ));
    }
    if opts.cache_salt_hash != 0 || opts.ignore_eos != 0 {
        return Err(PrepareError::BadRequest(
            "cache_salt and ignore_eos are not supported on multimodal requests".into(),
        ));
    }
    if !opts.min_p.is_finite() || opts.min_p < 0.0 || opts.min_p > 1.0 {
        return Err(PrepareError::BadRequest(
            "min_p must be finite in [0.0, 1.0]".into(),
        ));
    }
    if params.max_tokens <= 0 {
        return Err(PrepareError::BadRequest(
            "max_tokens must be positive".into(),
        ));
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(PrepareError::BadRequest(
            "temperature must be finite and non-negative".into(),
        ));
    }
    if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
        return Err(PrepareError::BadRequest(
            "top_p must be finite in (0.0, 1.0]".into(),
        ));
    }
    if params.top_k < 0 {
        return Err(PrepareError::BadRequest(
            "top_k must be non-negative".into(),
        ));
    }

    let img_tok = crate::encoding1214::IMAGE_TOKEN_ID;
    let mut prev_end = 0u64;
    let mut total_span_tokens = 0u64;
    for (idx, img) in images.iter().enumerate() {
        if img.n_vit_h == 0
            || img.n_vit_w == 0
            || img.n_vit_h > vision::VISION_MAX_VIT_DIM
            || img.n_vit_w > vision::VISION_MAX_VIT_DIM
            || u64::from(img.n_vit_h) * u64::from(img.n_vit_w) > vision::VISION_MAX_PATCHES
        {
            return Err(PrepareError::BadRequest(format!(
                "image[{idx}] has invalid ViT grid dimensions {}x{}",
                img.n_vit_h, img.n_vit_w
            )));
        }
        let exp_llm_h = img.n_vit_h.div_ceil(vision::VISION_DOWNSAMPLE_RATIO);
        let exp_llm_w = img.n_vit_w.div_ceil(vision::VISION_DOWNSAMPLE_RATIO);
        if img.n_llm_h != exp_llm_h || img.n_llm_w != exp_llm_w {
            return Err(PrepareError::BadRequest(format!(
                "image[{idx}] n_llm grid {}x{} does not match ceil(n_vit / {})",
                img.n_llm_h,
                img.n_llm_w,
                vision::VISION_DOWNSAMPLE_RATIO
            )));
        }
        let exp_len = exp_llm_h
            .saturating_mul(exp_llm_w.saturating_add(1))
            .saturating_add(2);
        if exp_len == 0
            || exp_len > vision::VISION_MAX_IMAGE_TOKENS
            || img.span_tokens != exp_len
        {
            return Err(PrepareError::BadRequest(format!(
                "image[{idx}] span_tokens={} does not match expected {}",
                img.span_tokens, exp_len
            )));
        }
        total_span_tokens += u64::from(img.span_tokens);
        if total_span_tokens > u64::from(vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST) {
            return Err(PrepareError::BadRequest(format!(
                "total image span tokens ({total_span_tokens}) exceeds limit ({})",
                vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST
            )));
        }
        let st = u64::from(img.span_start);
        let en = st + u64::from(img.span_tokens);
        if idx > 0 && st < prev_end {
            return Err(PrepareError::BadRequest(format!(
                "overlapping or unsorted image span at index {idx} (start={st} < prev_end={prev_end})"
            )));
        }
        if en > prompt.len() as u64 {
            return Err(PrepareError::BadRequest(format!(
                "image[{idx}] span [{st}, {en}) exceeds prompt_len={}",
                prompt.len()
            )));
        }
        let st_u = st as usize;
        let en_u = en as usize;
        if prompt[prev_end as usize..st_u].contains(&img_tok) {
            return Err(PrepareError::BadRequest(
                "prompt contains unmatched image placeholder token outside image spans".into(),
            ));
        }
        if prompt[st_u..en_u].iter().any(|&t| t != img_tok) {
            return Err(PrepareError::BadRequest(format!(
                "prompt tokens inside image[{idx}] span [{st_u}, {en_u}) do not match IMAGE_TOKEN_ID"
            )));
        }
        prev_end = en;
    }
    if prompt[prev_end as usize..].contains(&img_tok) {
        return Err(PrepareError::BadRequest(
            "prompt contains unmatched image placeholder token outside image spans".into(),
        ));
    }
    Ok(())
}

/// Configurable version of [`submit_images_spool_two_phase_with_cancel`] allowing explicit
/// `SpoolSubmitPolicy` selection (skipping the guaranteed-failing unpinned Attempt 0 probe when
/// targeting a mandatory-pin engine, or running the legacy probe when configured).
#[allow(clippy::too_many_arguments)]
pub fn submit_images_spool_two_phase_with_policy<B: SpoolSubmitBackend + ?Sized>(
    backend: &B,
    ext_vision: &ExternalVision,
    cache: &FeatureCache,
    params: &ffi::Ds41ReqParams,
    prompt: &[i32],
    images: &mut [PreparedImage],
    base_opts: &ffi::Ds41SubmitOpts,
    timeout_ms: u32,
    cancel: crate::external_vision::CancelToken<'_>,
    policy: SpoolSubmitPolicy,
) -> Result<SpoolSubmitOutcome, PrepareError> {
    let cancelled = cancel.flag();
    validate_spool_submit_inputs(params, prompt, images, base_opts)?;

    let mut opts = *base_opts;
    opts.vision_mode = ffi::DS41_REQ_VISION_SPOOL;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SubmitStage {
        UnpinnedProbe,
        AcquireNeeded,
        AcquireAll,
    }

    let mut total_attempts = 0usize;
    let mut image_data_retries = 0usize;

    for rekey_idx in 0..=1usize {
        if cancel.is_cancelled() {
            return Err(PrepareError::Cancelled);
        }
        // When the external encoder is temporarily offline after having served earlier requests,
        // reuse its last known identity so prefix hits, DiskImageSpool hits, and L1 cache hits
        // continue serving 200 OK without requiring a live TCP probe. Only require online identity
        // immediately if no identity was ever observed (or when retrying after a generation rekey).
        let req_vid = if rekey_idx == 0 {
            match ext_vision.last_known_identity() {
                Some(snap) => snap,
                None => ext_vision.require_identity_with_cancel(cancel).map_err(|e| {
                    if cancel.is_cancelled() {
                        PrepareError::Cancelled
                    } else {
                        PrepareError::VisionUnavailable(e.message().to_string())
                    }
                })?,
            }
        } else {
            ext_vision.require_identity_with_cancel(cancel).map_err(|e| {
                if cancel.is_cancelled() {
                    PrepareError::Cancelled
                } else {
                    PrepareError::VisionUnavailable(e.message().to_string())
                }
            })?
        };

        // Rebind every image's source_id to `req_vid.identity_sha256` from retained raw bytes.
        // Skip O(raw_bytes) SHA-256 recomputation when parse already bound the same `identity_sha256`,
        // and check `cancel.is_cancelled()` before every image so large 128-image rekeys abort immediately!
        for img in images.iter_mut() {
            if cancel.is_cancelled() {
                return Err(PrepareError::Cancelled);
            }
            if !img.raw_bytes().is_empty() {
                let already_bound = rekey_idx == 0
                    && img.identity_sha256 == Some(req_vid.identity_sha256);
                if !already_bound {
                    let sid = FeatureCache::source_id_for_identity(&req_vid.identity_sha256, img.raw_bytes());
                    if img.source_id != sid || rekey_idx > 0 {
                        img.reset_for_rekey(sid);
                    }
                    img.identity_sha256 = Some(req_vid.identity_sha256);
                }
            }
            img.clear_spool_pin();
        }
        let mut rpc_encoded_keys: std::collections::HashSet<SourceId> = std::collections::HashSet::new();

        // Freshness gate before Attempt 0: if global generation already advanced, rekey immediately.
        if ext_vision.current_identity_gen() > req_vid.gen {
            if rekey_idx == 0 {
                continue;
            }
            return Err(PrepareError::VisionUnavailable(
                "external vision identity changed repeatedly".into(),
            ));
        }

        let mut need_rekey = false;
        const MAX_WAIT_INFLIGHT_ABORT_RETRIES: usize = 1;

        // Track acquisition strategy (`SubmitStage`) independently from retry budget (`image_data_retries`)
        // so upfront pinned submission retains the full `MAX_SUBMIT_IMAGE_DATA_RETRIES` budget!
        // Also only skip the unpinned probe when the external encoder appears online; if offline or if
        // an upfront encode RPC fails, fall back once to `UnpinnedProbe` so prefix reuse still works.
        let all_valid_spool_keys = images
            .iter()
            .all(|img| img.source_id != [0u8; 32] && img.span_tokens > 0);
        let encoder_online = ext_vision.current_identity().is_some();
        let mut stage = if policy.skip_unpinned_probe && all_valid_spool_keys && encoder_online {
            SubmitStage::AcquireAll
        } else {
            SubmitStage::UnpinnedProbe
        };
        let mut unpinned_probe_attempted = false;
        let mut deferred_vision_err: Option<PrepareError> = None;
        let mut failed_rpc_sids: std::collections::HashSet<SourceId> = std::collections::HashSet::new();
        let mut wait_abort_retries = 0usize;
        loop {
            if cancel.is_cancelled() {
                return Err(PrepareError::Cancelled);
            }
            if ext_vision.current_identity_gen() > req_vid.gen {
                need_rekey = true;
                break;
            }

            if stage == SubmitStage::UnpinnedProbe {
                total_attempts += 1;
                unpinned_probe_attempted = true;
                let mut refs: Vec<ffi::Ds41ImageRef> = images.iter().map(PreparedImage::ffi_ref_spool).collect();
                if cancel.is_cancelled() {
                    return Err(PrepareError::Cancelled);
                }
                if ext_vision.current_identity_gen() > req_vid.gen {
                    need_rekey = true;
                    break;
                }
                match backend.submit_images_ex(params, prompt, &mut refs, &opts, req_vid.gen) {
                    Ok(cached) => {
                        for (img, r) in images.iter_mut().zip(refs.iter()) {
                            img.result = r.result;
                            img.features = None;
                            img.release_raw();
                        }
                        record_spool_submit_counters(cache, images, &rpc_encoded_keys);
                        return Ok(SpoolSubmitOutcome {
                            cached_tokens: cached,
                            identity_gen: req_vid.gen,
                            attempts: total_attempts,
                            rekeys: rekey_idx,
                        });
                    }
                    Err(DS41_ERR_VISION_STALE_GEN) => {
                        need_rekey = true;
                        break;
                    }
                    Err(ffi::DS41_ERR_IMAGE_DATA) => {
                        for (img, r) in images.iter_mut().zip(refs.iter()) {
                            img.result = r.result;
                        }
                        // If we fell back to unpinned probe after an upfront RPC failure and EVERY
                        // NEEDED image was already one of the failed RPC keys, fail directly with 503.
                        if let Some(vis_err) = deferred_vision_err.take() {
                            let all_needed_failed_rpc = images
                                .iter()
                                .filter(|img| img.result == ffi::DS41_IMAGE_NEEDED)
                                .all(|img| failed_rpc_sids.contains(&img.source_id));
                            if all_needed_failed_rpc {
                                return Err(vis_err);
                            }
                        }
                        if image_data_retries >= MAX_SUBMIT_IMAGE_DATA_RETRIES {
                            return Err(PrepareError::Engine(ffi::DS41_ERR_IMAGE_DATA));
                        }
                        image_data_retries += 1;
                        stage = SubmitStage::AcquireNeeded;
                        wait_abort_retries = 0;
                        continue;
                    }
                    Err(rc) => return Err(PrepareError::Engine(rc)),
                }
            }

            // Build deduplicated target set for `AcquireNeeded` (NEEDED only) or `AcquireAll` (ALL unique images).
            let mut target_reqs: Vec<ffi::Ds41SpoolKeyReq> = Vec::new();
            let mut key_to_rep_idx: HashMap<SourceId, usize> = HashMap::new();
            let mut key_to_target_pos: HashMap<SourceId, usize> = HashMap::new();
            for (idx, img) in images.iter().enumerate() {
                let include = stage == SubmitStage::AcquireAll || img.result == ffi::DS41_IMAGE_NEEDED;
                if !include {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = key_to_rep_idx.entry(img.source_id) {
                    e.insert(idx);
                    key_to_target_pos.insert(img.source_id, target_reqs.len());
                    target_reqs.push(ffi::Ds41SpoolKeyReq {
                        spool_key: img.source_id,
                        rows: img.span_tokens,
                        reserved: 0,
                    });
                }
            }
            if target_reqs.is_empty() {
                return Err(PrepareError::Engine(ffi::DS41_ERR_INTERNAL));
            }

            // Single all-or-nothing atomic Spool batch acquisition (holding 0 old pins / 0 old writers!).
            let (batch_handle, mut res_vec) = match backend.spool_acquire_batch(&target_reqs, timeout_ms, cancelled) {
                Ok(v) => v,
                Err(ffi::DS41_ERR_CANCELLED) => return Err(PrepareError::Cancelled),
                Err(rc) => return Err(PrepareError::Engine(rc)),
            };
            let mut batch_guard = SpoolBatchGuard::new(backend, batch_handle);

            // Register EVERY WRITER_OWNED key on `batch_guard` IMMEDIATELY before ANY early exit
            // (cancel / rekey / malformed state) so every writer is strictly committed or aborted
            // before `spool_release_batch` (`include/ds41_fast.h`: DS41_SPOOL_KEY_WRITER_OWNED).
            let mut writer_keys: Vec<SourceId> = Vec::new();
            let mut writer_img_indices: Vec<usize> = Vec::new();
            let mut has_waiters = false;
            let mut invalid_state = false;
            for (req, res) in target_reqs.iter().zip(res_vec.iter()) {
                match res.state {
                    ffi::DS41_SPOOL_KEY_WRITER_OWNED => {
                        writer_keys.push(req.spool_key);
                        writer_img_indices.push(key_to_rep_idx[&req.spool_key]);
                    }
                    ffi::DS41_SPOOL_KEY_WAITER_INFLIGHT => {
                        has_waiters = true;
                    }
                    ffi::DS41_SPOOL_KEY_HIT_PINNED => {}
                    _ => {
                        invalid_state = true;
                    }
                }
            }
            batch_guard.track_writers(writer_keys);

            if invalid_state {
                drop(batch_guard);
                return Err(PrepareError::Engine(ffi::DS41_ERR_INTERNAL));
            }
            // Revalidate cancellation & identity generation after registering writers.
            if cancel.is_cancelled() {
                drop(batch_guard);
                return Err(PrepareError::Cancelled);
            }
            if ext_vision.current_identity_gen() > req_vid.gen {
                drop(batch_guard);
                need_rekey = true;
                break;
            }

            // --- Phase A (acyclic invariant): finish ALL WRITER_OWNED keys BEFORE wait_inflight! ---
            // Commit L1-cached writer keys safely (bounded slice length check), then stream remaining
            // writer keys micro-batch by micro-batch (`<= 40 MiB` peak BF16 RAM) directly into
            // DiskImageSpool, checking cancellation & identity generation before every commit!
            if !writer_img_indices.is_empty() {
                let mut need_rpc_indices: Vec<usize> = Vec::new();
                for &rep_idx in &writer_img_indices {
                    if cancel.is_cancelled() {
                        drop(batch_guard);
                        return Err(PrepareError::Cancelled);
                    }
                    if ext_vision.current_identity_gen() > req_vid.gen {
                        need_rekey = true;
                        break;
                    }
                    let sid = images[rep_idx].source_id;
                    let local_feat = images[rep_idx].features.take().or_else(|| match cache.lookup(&sid) {
                        Lookup::Hit(_, f) => Some(f),
                        _ => None,
                    });
                    if let Some(feat) = local_feat {
                        let expected_elems = (images[rep_idx].span_tokens as usize)
                            .checked_mul(crate::vision_cache::FEATURE_DIM)
                            .ok_or(PrepareError::Engine(ffi::DS41_ERR_INVALID_ARG))?;
                        let bf16 = feat.as_slice();
                        if bf16.len() != expected_elems {
                            drop(feat);
                            drop(batch_guard);
                            return Err(PrepareError::Engine(ffi::DS41_ERR_INVALID_ARG));
                        }
                        // Reserve transient BF16 host memory while `feat` is held across synchronous
                        // `spool_commit_key`, so concurrent L1 eviction + cache refill + RPC staging
                        // can never bypass the 256 MiB aggregate vision host memory cap!
                        let commit_res = match vision::VisionHostReservation::try_reserve(feat.bytes() as usize) {
                            Ok(r) => r,
                            Err(e) => {
                                drop(feat);
                                drop(batch_guard);
                                return Err(PrepareError::VisionUnavailable(format!("vision_overloaded: {e}")));
                            }
                        };
                        let ti = key_to_target_pos[&sid];
                        let commit_rc = backend.spool_commit_key(
                            batch_handle,
                            &sid,
                            &req_vid.identity_sha256,
                            images[rep_idx].span_tokens,
                            bf16,
                        );
                        // Drop `feat` strictly BEFORE `commit_res` so physical RAM is released
                        // before decrementing the 256 MiB aggregate host reservation counter.
                        drop(feat);
                        drop(commit_res);
                        match commit_rc {
                            Ok(fgen) => {
                                batch_guard.mark_writer_done(&sid);
                                res_vec[ti].state = ffi::DS41_SPOOL_KEY_HIT_PINNED;
                                res_vec[ti].file_gen = fgen;
                            }
                            Err(rc) => {
                                drop(batch_guard);
                                return Err(PrepareError::Engine(rc));
                            }
                        }
                    } else {
                        need_rpc_indices.push(rep_idx);
                    }
                }
                if need_rekey {
                    drop(batch_guard);
                    break;
                }

                if !need_rpc_indices.is_empty() {
                    // External encoder RPC is now genuinely required: verify live online identity
                    // (waking a previously offline backend immediately if it came back up).
                    let live_vid = match ext_vision.require_identity_with_cancel(cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            drop(batch_guard);
                            for img in images.iter_mut() {
                                img.clear_spool_pin();
                            }
                            if cancel.is_cancelled() {
                                return Err(PrepareError::Cancelled);
                            }
                            let msg = e.message().to_string();
                            if !unpinned_probe_attempted && stage == SubmitStage::AcquireAll {
                                for &idx in &need_rpc_indices {
                                    let sid = images[idx].source_id;
                                    if !rpc_encoded_keys.contains(&sid) {
                                        failed_rpc_sids.insert(sid);
                                    }
                                }
                                deferred_vision_err = Some(PrepareError::VisionUnavailable(msg));
                                stage = SubmitStage::UnpinnedProbe;
                                wait_abort_retries = 0;
                                continue;
                            }
                            return Err(PrepareError::VisionUnavailable(msg));
                        }
                    };
                    if live_vid.gen > req_vid.gen || live_vid.identity_sha256 != req_vid.identity_sha256 {
                        drop(batch_guard);
                        need_rekey = true;
                        break;
                    }
                    let mut commit_err: Option<PrepareError> = None;
                    let encode_res = ext_vision.encode_streaming_batches_for_identity_with_cancel(
                        &req_vid,
                        images,
                        &need_rpc_indices,
                        cache,
                        cancel,
                        |batch_items| {
                            for (rep_idx, sid, feat) in batch_items {
                                if cancel.is_cancelled() {
                                    commit_err = Some(PrepareError::Cancelled);
                                    return Err(ExtErr::Unavailable("cancelled".into()));
                                }
                                if ext_vision.current_identity_gen() > req_vid.gen {
                                    return Err(ExtErr::Identity);
                                }
                                let rows = images[*rep_idx].span_tokens;
                                let Some(expected_elems) = (rows as usize)
                                    .checked_mul(crate::vision_cache::FEATURE_DIM)
                                else {
                                    commit_err = Some(PrepareError::Engine(ffi::DS41_ERR_INVALID_ARG));
                                    return Err(ExtErr::Unavailable("invalid rows".into()));
                                };
                                let bf16 = feat.as_slice();
                                if bf16.len() != expected_elems {
                                    commit_err = Some(PrepareError::Engine(ffi::DS41_ERR_INVALID_ARG));
                                    return Err(ExtErr::Unavailable("feature buffer length mismatch".into()));
                                }
                                match backend.spool_commit_key(
                                    batch_handle,
                                    sid,
                                    &req_vid.identity_sha256,
                                    rows,
                                    bf16,
                                ) {
                                    Ok(fgen) => {
                                        batch_guard.mark_writer_done(sid);
                                        rpc_encoded_keys.insert(*sid);
                                        let ti = key_to_target_pos[sid];
                                        res_vec[ti].state = ffi::DS41_SPOOL_KEY_HIT_PINNED;
                                        res_vec[ti].file_gen = fgen;
                                    }
                                    Err(rc) => {
                                        commit_err = Some(PrepareError::Engine(rc));
                                        return Err(ExtErr::Unavailable("spool commit failed".into()));
                                    }
                                }
                            }
                            Ok(())
                        },
                    );
                    if let Some(err) = commit_err {
                        drop(batch_guard);
                        return Err(err);
                    }
                    match encode_res {
                        Ok(()) => {}
                        Err(ExtErr::Identity) => {
                            need_rekey = true;
                            drop(batch_guard); // aborts all writers & releases all old-gen pins!
                            break;
                        }
                        Err(ExtErr::BadImage(m)) => {
                            drop(batch_guard);
                            return Err(PrepareError::BadRequest(m));
                        }
                        Err(ExtErr::Unavailable(m)) => {
                            drop(batch_guard);
                            for img in images.iter_mut() {
                                img.clear_spool_pin();
                            }
                            if cancel.is_cancelled() {
                                return Err(PrepareError::Cancelled);
                            }
                            if !unpinned_probe_attempted && stage == SubmitStage::AcquireAll {
                                for &idx in &need_rpc_indices {
                                    let sid = images[idx].source_id;
                                    if !rpc_encoded_keys.contains(&sid) {
                                        failed_rpc_sids.insert(sid);
                                    }
                                }
                                deferred_vision_err = Some(PrepareError::VisionUnavailable(m));
                                stage = SubmitStage::UnpinnedProbe;
                                wait_abort_retries = 0;
                                continue;
                            }
                            return Err(PrepareError::VisionUnavailable(m));
                        }
                    }
                }
            }

            // --- Phase B: now ZERO WRITER_OWNED keys remain -> safe to wait_inflight! ---
            if has_waiters {
                if cancel.is_cancelled() {
                    drop(batch_guard);
                    return Err(PrepareError::Cancelled);
                }
                if ext_vision.current_identity_gen() > req_vid.gen {
                    drop(batch_guard);
                    need_rekey = true;
                    break;
                }
                let wrc = backend.spool_wait_inflight(batch_handle, timeout_ms, cancelled, &mut res_vec);
                if wrc == ffi::DS41_ERR_CANCELLED {
                    drop(batch_guard);
                    return Err(PrepareError::Cancelled);
                }
                if wrc != ffi::DS41_OK {
                    drop(batch_guard);
                    if wrc == ffi::DS41_ERR_NOT_FOUND {
                        if wait_abort_retries < MAX_WAIT_INFLIGHT_ABORT_RETRIES {
                            // Peer writer aborted: release batch and retry the SAME attempt target
                            // set (`NEEDED` only on `AcquireNeeded`) without expanding into `SKIPPED` images!
                            wait_abort_retries += 1;
                            continue;
                        }
                        return Err(PrepareError::VisionUnavailable(
                            "vision_unavailable: concurrent vision writer aborted; retry (Retry-After: 1)".into(),
                        ));
                    }
                    return Err(PrepareError::Engine(wrc));
                }
            }

            // Final pre-submission freshness & cancellation gate:
            // NEVER submit stale-generation pins or a cancelled request into the engine!
            if cancel.is_cancelled() {
                drop(batch_guard);
                for img in images.iter_mut() {
                    img.clear_spool_pin();
                }
                return Err(PrepareError::Cancelled);
            }
            if ext_vision.current_identity_gen() > req_vid.gen {
                drop(batch_guard);
                for img in images.iter_mut() {
                    img.clear_spool_pin();
                }
                need_rekey = true;
                break;
            }

            // Map committed (key -> file_gen) back onto every PreparedImage covered by this batch.
            let mut key_to_gen: HashMap<SourceId, u64> = HashMap::with_capacity(target_reqs.len());
            for (req, res) in target_reqs.iter().zip(res_vec.iter()) {
                if res.state != ffi::DS41_SPOOL_KEY_HIT_PINNED || res.file_gen == 0 {
                    drop(batch_guard);
                    return Err(PrepareError::Engine(ffi::DS41_ERR_INTERNAL));
                }
                key_to_gen.insert(req.spool_key, res.file_gen);
            }
            for img in images.iter_mut() {
                if let Some(&fgen) = key_to_gen.get(&img.source_id) {
                    img.set_spool_pin(batch_handle, fgen);
                } else {
                    img.clear_spool_pin();
                }
            }

            // Submit to engine; ALWAYS drop `batch_guard` immediately after return!
            total_attempts += 1;
            let mut refs: Vec<ffi::Ds41ImageRef> = images.iter().map(PreparedImage::ffi_ref_spool).collect();
            let submit_res = backend.submit_images_ex(params, prompt, &mut refs, &opts, req_vid.gen);
            drop(batch_guard); // Guaranteed release on BOTH success and failure!

            for img in images.iter_mut() {
                img.clear_spool_pin();
            }

            match submit_res {
                Ok(cached) => {
                    for (img, r) in images.iter_mut().zip(refs.iter()) {
                        img.result = r.result;
                        img.features = None;
                        img.release_raw();
                    }
                    record_spool_submit_counters(cache, images, &rpc_encoded_keys);
                    return Ok(SpoolSubmitOutcome {
                        cached_tokens: cached,
                        identity_gen: req_vid.gen,
                        attempts: total_attempts,
                        rekeys: rekey_idx,
                    });
                }
                Err(DS41_ERR_VISION_STALE_GEN) => {
                    need_rekey = true;
                    break;
                }
                Err(ffi::DS41_ERR_IMAGE_DATA) => {
                    for (img, r) in images.iter_mut().zip(refs.iter()) {
                        img.result = r.result;
                    }
                    if image_data_retries >= MAX_SUBMIT_IMAGE_DATA_RETRIES {
                        return Err(PrepareError::Engine(ffi::DS41_ERR_IMAGE_DATA));
                    }
                    image_data_retries += 1;
                    stage = SubmitStage::AcquireAll;
                    wait_abort_retries = 0;
                    continue;
                }
                Err(rc) => return Err(PrepareError::Engine(rc)),
            }
        }

        if need_rekey && rekey_idx == 0 {
            continue;
        }
        return Err(if need_rekey {
            PrepareError::VisionUnavailable("external vision identity changed during retry".into())
        } else {
            PrepareError::Engine(ffi::DS41_ERR_IMAGE_DATA)
        });
    }

    Err(PrepareError::Engine(ffi::DS41_ERR_INTERNAL))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_json;
    use std::collections::HashSet;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    fn make_vl_prompt_for_test(imgs: &mut [PreparedImage]) -> Vec<i32> {
        let mut prompt = vec![10];
        for (idx, img) in imgs.iter_mut().enumerate() {
            img.span_start = prompt.len() as u32;
            prompt.extend(std::iter::repeat_n(
                crate::encoding1214::IMAGE_TOKEN_ID,
                img.span_tokens as usize,
            ));
            prompt.push(20 + idx as i32);
        }
        prompt
    }

    // Cross-module ABI v5 contract & symbol visibility test.
    #[test]
    fn abi_v5_methods_and_constants_match_frozen_contract() {
        let _c_async: fn(&ffi::LoadedEngine, u64) -> i32 = ffi::LoadedEngine::cancel_async;
        let _c_mem: fn(&ffi::LoadedEngine) -> Result<ffi::Ds41ClusterMemV2, i32> =
            ffi::LoadedEngine::cluster_mem_v2;
        let _c_rt: fn(&ffi::LoadedEngine) -> Result<ffi::Ds41RuntimeStats, i32> =
            ffi::LoadedEngine::runtime_stats;
        let _c_sup: fn(&ffi::LoadedEngine) -> bool = ffi::LoadedEngine::supports_img_spool;
        let _c_acq = ffi::LoadedEngine::spool_acquire_batch;
        let _c_com = ffi::LoadedEngine::spool_commit_key;
        let _c_ab = ffi::LoadedEngine::spool_abort_key;
        let _c_wt = ffi::LoadedEngine::spool_wait_inflight;
        let _c_rel = ffi::LoadedEngine::spool_release_batch;
        let _c_st = ffi::LoadedEngine::spool_stats;
        let _c_prov: fn(&ffi::LoadedEngine) -> u64 = ffi::LoadedEngine::math_prov_sig;
        assert_eq!(ffi::DS41_ABI_VERSION, 7);
        assert_eq!(ffi::DS41_SUBMIT_OPTS_ABI_VERSION, 7);
        assert_eq!(ffi::DS41_CAP_RDP, 1u64 << 15);
        assert_eq!(ffi::DS41_CAP_TOKEN_FILTER, 1u64 << 13);
        assert_eq!(ffi::DS41_CAP_IMG_SPOOL, 1u64 << 16);
        assert_eq!(ffi::DS41_CAP_HOST_CREDIT_SHM, 1u64 << 17);
        assert_eq!(ffi::DS41_VISION_MODE_OFF, 0);
        assert_eq!(ffi::DS41_VISION_MODE_NATIVE, 1);
        assert_eq!(ffi::DS41_VISION_MODE_EXTERNAL_SPOOL, 2);
        assert_eq!(ffi::DS41_REQ_VISION_DEFAULT, 0);
        assert_eq!(ffi::DS41_REQ_VISION_SPOOL, 1);
        assert_eq!(ffi::DS41_FAULT_VIS_SPOOL_CORRUPT, 4); // as in ds41_fast.h
        assert_eq!(ffi::DS41_FAULT_VIS_IO_TIMEOUT, 5);
        assert_eq!(ffi::DS41_FAULT_VIS_OOM, 6);
        assert_eq!(ffi::DS41_RANK_MEM_FAULTED, 5);
        assert_eq!(ffi::DS41_IMAGE_SPOOLED, 5);
        assert_eq!(ffi::DS41_IMAGE_FLAG_SPOOL, 1u32 << 1);
        assert_eq!(std::mem::size_of::<ffi::Ds41SubmitOpts>(), 24);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, cache_salt_hash), 0);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, ignore_eos), 8);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, flags), 9);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, vision_mode), 10);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, reserved), 11);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, min_p), 12);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, vision_host_mib), 16);
        assert_eq!(std::mem::offset_of!(ffi::Ds41SubmitOpts, reserved2), 18);
        assert_eq!(std::mem::size_of::<ffi::Ds41ImageRef>(), 104);
        assert_eq!(std::mem::offset_of!(ffi::Ds41ImageRef, spool_batch_handle), 88);
        assert_eq!(std::mem::offset_of!(ffi::Ds41ImageRef, spool_file_gen), 96);
    }

    #[test]
    fn omit_plan_v2_128_16_32_semantics() {
        let p = OmitPolicy::production_default();
        assert_eq!((p.max_h, p.pin_p, p.batch_b), (128, 16, 32));

        // 128 images: keep all, omit 0
        let r128 = try_omit_plan_v2(128, p).unwrap();
        assert_eq!(r128.omitted_count, 0);
        assert_eq!(r128.kept_count, 128);
        assert!(r128.keep_mask.iter().all(|&k| k));

        // 129 images: excess=1 -> omits 32 images [16..48), locks head [0..16), keeps [48..129) -> 97 kept!
        let r129 = try_omit_plan_v2(129, p).unwrap();
        assert_eq!(r129.omitted_count, 32);
        assert_eq!(r129.kept_count, 97);
        assert!(r129.keep_mask[0..16].iter().all(|&k| k));
        assert!(r129.keep_mask[16..48].iter().all(|&k| !k));
        assert!(r129.keep_mask[48..129].iter().all(|&k| k));

        // 160 images: excess=32 -> omits 32 images [16..48) -> 128 kept
        let r160 = try_omit_plan_v2(160, p).unwrap();
        assert_eq!(r160.omitted_count, 32);
        assert_eq!(r160.kept_count, 128);

        // 161 images: excess=33 -> omits 64 images [16..80) -> 97 kept
        let r161 = try_omit_plan_v2(161, p).unwrap();
        assert_eq!(r161.omitted_count, 64);
        assert_eq!(r161.kept_count, 97);
    }

    #[test]
    fn normalize_omits_without_decoding_base64_allows_tool_and_rejects_input_image() {
        let valid_b64 = crate::tests::png_base64(2, 2, &[0; 14]);
        // Build 129 images where indices 16..48 have INTENTIONALLY INVALID base64 ("!!!NOT_BASE64!!!"):
        // if omitted images were base64-decoded, this test would fail!
        let mut blocks_json = Vec::with_capacity(129);
        for i in 0..129 {
            let b64 = if (16..48).contains(&i) {
                "!!!NOT_BASE64_MUST_NOT_DECODE!!!"
            } else {
                valid_b64.as_str()
            };
            blocks_json.push(format!(
                r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{b64}"}}}}"#
            ));
        }
        // Put first 100 in user, last 29 in tool screenshot role!
        let req_str = format!(
            r#"{{"messages":[{{"role":"user","content":[{}]}},{{"role":"tool","tool_call_id":"t1","content":[{}]}}]}}"#,
            blocks_json[..100].join(","),
            blocks_json[100..].join(",")
        );
        let root = parse_json(&req_str).unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let norm = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST,
            true, // count_tokens: 0 RPCs!
            None,
            &cache,
        )
        .unwrap();
        assert_eq!(norm.omitted_count, 32);
        assert_eq!(norm.kept_images.len(), 97);
        assert_eq!(norm.total_vision_tokens, 97 * norm.kept_images[0].span_tokens);

        // Verify literal "[图已省略]" appeared 32 times!
        let mut omit_texts = 0usize;
        for m in &norm.messages {
            for b in &m.blocks {
                if let ContentBlock::Text(t) = b {
                    if t == OMITTED_IMAGE_PLACEHOLDER {
                        omit_texts += 1;
                    }
                }
            }
        }
        assert_eq!(omit_texts, 32);

        // Reject input_image, audio, video, and system/assistant images with 400!
        for bad_json in [
            format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"input_image","image_url":"data:image/png;base64,{valid_b64}"}}]}}]}}"#),
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","data":"AAAA"}]}]}"#.to_string(),
            r#"{"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"x"}}]}]}"#.to_string(),
            format!(r#"{{"messages":[{{"role":"assistant","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{valid_b64}"}}}}]}}]}}"#),
            format!(r#"{{"messages":[{{"role":"system","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{valid_b64}"}}}}]}}]}}"#),
        ] {
            let r = parse_json(&bad_json).unwrap();
            let err = normalize_vision_request(
                &r,
                true,
                OmitPolicy::production_default(),
                vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST,
                false,
                None,
                &cache,
            )
            .unwrap_err();
            assert_eq!(err.http_status(), "400 Bad Request", "expected 400 for {bad_json}");
        }
    }

    #[test]
    fn static_webp_vp8_vp8l_vp8x_and_reject_animated() {
        // Minimal valid VP8X static WebP (100 x 200) WITH matching VP8 bitstream chunk
        let mut vp8x = Vec::new();
        vp8x.extend_from_slice(b"RIFF");
        vp8x.extend_from_slice(&40u32.to_le_bytes()); // 4("WEBP") + 18(VP8X) + 18(VP8 )
        vp8x.extend_from_slice(b"WEBP");
        vp8x.extend_from_slice(b"VP8X");
        vp8x.extend_from_slice(&10u32.to_le_bytes());
        let w_m1 = 99u32;
        let h_m1 = 199u32;
        vp8x.extend_from_slice(&[
            0x00, 0, 0, 0, // flags = 0 (static)
            (w_m1 & 0xFF) as u8, ((w_m1 >> 8) & 0xFF) as u8, ((w_m1 >> 16) & 0xFF) as u8,
            (h_m1 & 0xFF) as u8, ((h_m1 >> 8) & 0xFF) as u8, ((h_m1 >> 16) & 0xFF) as u8,
        ]);
        vp8x.extend_from_slice(b"VP8 ");
        vp8x.extend_from_slice(&10u32.to_le_bytes());
        vp8x.extend_from_slice(&[0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A]);
        vp8x.extend_from_slice(&100u16.to_le_bytes());
        vp8x.extend_from_slice(&200u16.to_le_bytes());
        assert_eq!(vision::parse_static_webp_dimensions(&vp8x).unwrap(), (100, 200));

        // Negative 1: VP8X-only container with NO VP8/VP8L bitstream MUST be rejected!
        let mut vp8x_only = Vec::new();
        vp8x_only.extend_from_slice(b"RIFF");
        vp8x_only.extend_from_slice(&22u32.to_le_bytes());
        vp8x_only.extend_from_slice(b"WEBP");
        vp8x_only.extend_from_slice(&vp8x[12..30]);
        assert!(vision::parse_static_webp_dimensions(&vp8x_only).is_err());

        // Negative 2: VP8X canvas mismatching VP8 bitstream dimensions MUST be rejected!
        let mut vp8x_mismatch = vp8x.clone();
        vp8x_mismatch[44..46].copy_from_slice(&101u16.to_le_bytes());
        assert!(vision::parse_static_webp_dimensions(&vp8x_mismatch).is_err());

        // Animated VP8X (flag bit 1 set) MUST be rejected!
        let mut vp8x_anim = vp8x.clone();
        vp8x_anim[20] = 0x02;
        assert!(vision::parse_static_webp_dimensions(&vp8x_anim).is_err());

        // Minimal valid VP8L lossless WebP (320 x 240)
        let mut vp8l = Vec::new();
        vp8l.extend_from_slice(b"RIFF");
        vp8l.extend_from_slice(&18u32.to_le_bytes());
        vp8l.extend_from_slice(b"WEBP");
        vp8l.extend_from_slice(b"VP8L");
        vp8l.extend_from_slice(&5u32.to_le_bytes());
        let bits: u32 = (319u32) | (239u32 << 14);
        vp8l.push(0x2F);
        vp8l.extend_from_slice(&bits.to_le_bytes());
        vp8l.push(0x00); // even padding byte
        assert_eq!(vision::parse_static_webp_dimensions(&vp8l).unwrap(), (320, 240));

        // Minimal valid VP8 lossy WebP (640 x 480)
        let mut vp8 = Vec::new();
        vp8.extend_from_slice(b"RIFF");
        vp8.extend_from_slice(&22u32.to_le_bytes());
        vp8.extend_from_slice(b"WEBP");
        vp8.extend_from_slice(b"VP8 ");
        vp8.extend_from_slice(&10u32.to_le_bytes());
        vp8.extend_from_slice(&[0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A]);
        vp8.extend_from_slice(&640u16.to_le_bytes());
        vp8.extend_from_slice(&480u16.to_le_bytes());
        assert_eq!(vision::parse_static_webp_dimensions(&vp8).unwrap(), (640, 480));

        assert!(vision::is_supported_media_type("image/webp"));
    }

    struct MockSpoolBackend {
        state: Mutex<MockSpoolState>,
    }
    #[derive(Default)]
    struct MockSpoolState {
        next_handle: u64,
        next_gen: u64,
        active_handles: HashSet<u64>,
        released_handles: Vec<u64>,
        committed: HashMap<SourceId, u64>,
        submit_calls: usize,
        /// Simulate concurrent donor eviction between Attempt 1 and Attempt 2!
        evict_donor_on_attempt1: bool,
    }
    impl SpoolSubmitBackend for MockSpoolBackend {
        fn spool_acquire_batch(
            &self,
            reqs: &[ffi::Ds41SpoolKeyReq],
            _timeout_ms: u32,
            _cancelled: &AtomicBool,
        ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
            let mut g = self.state.lock().unwrap();
            assert!(
                g.active_handles.is_empty(),
                "acquired new batch while previous batch handle still open!"
            );
            g.next_handle += 1;
            let h = g.next_handle;
            g.active_handles.insert(h);
            let mut res = Vec::with_capacity(reqs.len());
            for r in reqs {
                if let Some(&gen) = g.committed.get(&r.spool_key) {
                    res.push(ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_HIT_PINNED,
                        reserved: 0,
                        file_gen: gen,
                    });
                } else {
                    res.push(ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_WRITER_OWNED,
                        reserved: 0,
                        file_gen: 0,
                    });
                }
            }
            Ok((h, res))
        }
        fn spool_commit_key(
            &self,
            batch_handle: u64,
            spool_key: &[u8; 32],
            _vision_identity_sha256: &[u8; 32],
            _rows: u32,
            _bf16_rows: &[u16],
        ) -> Result<u64, i32> {
            let mut g = self.state.lock().unwrap();
            assert!(g.active_handles.contains(&batch_handle));
            g.next_gen += 1;
            let gen = g.next_gen;
            g.committed.insert(*spool_key, gen);
            Ok(gen)
        }
        fn spool_abort_key(&self, _batch_handle: u64, _spool_key: &[u8; 32]) -> i32 {
            ffi::DS41_OK
        }
        fn spool_wait_inflight(
            &self,
            _batch_handle: u64,
            _timeout_ms: u32,
            _cancelled: &AtomicBool,
            _inout_res: &mut [ffi::Ds41SpoolKeyRes],
        ) -> i32 {
            ffi::DS41_OK
        }
        fn spool_release_batch(&self, batch_handle: u64) {
            let mut g = self.state.lock().unwrap();
            assert!(g.active_handles.remove(&batch_handle));
            g.released_handles.push(batch_handle);
        }
        fn submit_images_ex(
            &self,
            _params: &ffi::Ds41ReqParams,
            _prompt: &[i32],
            images: &mut [ffi::Ds41ImageRef],
            opts: &ffi::Ds41SubmitOpts,
            _expected_identity_gen: u64,
        ) -> Result<u32, i32> {
            assert_eq!(opts.vision_mode, ffi::DS41_REQ_VISION_SPOOL);
            let mut g = self.state.lock().unwrap();
            let call = g.submit_calls;
            g.submit_calls += 1;
            if call == 0 {
                if images.len() == 1 {
                    images[0].result = ffi::DS41_IMAGE_NEEDED;
                } else {
                    // Attempt 0: image 0 is skipped (in prefix), image 1 is NEEDED!
                    images[0].result = ffi::DS41_IMAGE_SKIPPED;
                    images[1].result = ffi::DS41_IMAGE_NEEDED;
                }
                return Err(ffi::DS41_ERR_IMAGE_DATA);
            }
            if call == 1 && g.evict_donor_on_attempt1 {
                // Concurrent donor eviction: now image 0 is ALSO needed!
                assert_eq!(images[0].flags, 0);
                assert_eq!(images[1].flags, ffi::DS41_IMAGE_FLAG_SPOOL);
                images[0].result = ffi::DS41_IMAGE_NEEDED;
                images[1].result = ffi::DS41_IMAGE_SPOOLED;
                return Err(ffi::DS41_ERR_IMAGE_DATA);
            }
            // Attempt 2: BOTH images must carry valid SPOOL pins!
            for im in images.iter_mut() {
                assert_eq!(im.flags, ffi::DS41_IMAGE_FLAG_SPOOL);
                assert!(im.spool_batch_handle != 0 && im.spool_file_gen != 0);
                im.result = ffi::DS41_IMAGE_SPOOLED;
            }
            Ok(0)
        }
    }

    #[test]
    fn two_phase_spool_submit_handles_eviction_and_releases_every_batch() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // 1. initial probe
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v1"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 2. encode call(s): serve valid BF16 payloads for requested images
            for _ in 0..2 {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                if s.read_exact(&mut sz).is_err() {
                    break;
                }
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let req = parse_json(std::str::from_utf8(&b).unwrap()).unwrap();
                let arr = req.get("images").unwrap().as_arr().unwrap();
                let mut metas = Vec::new();
                let mut total_bytes = 0u64;
                for item in arr {
                    let raw = vision::decode_base64(item.get("data").unwrap().as_str().unwrap()).unwrap();
                    let (w, h) = vision::image_dimensions(&raw).unwrap();
                    let gp = vision::plan_image_grid_1214(w, h).unwrap();
                    let hash = u64::from_le_bytes(crate::sha256::digest(&[&raw])[..8].try_into().unwrap());
                    total_bytes += gp.span_tokens as u64 * crate::vision_cache::FEATURE_DIM as u64 * 2;
                    metas.push(format!(
                        r#"{{"rows":{},"grid":[{},{},{},{}],"bytes":{},"hash":{}}}"#,
                        gp.span_tokens, gp.n_vit_h, gp.n_vit_w, gp.n_llm_h, gp.n_llm_w, raw.len(), hash
                    ));
                }
                let hdr = format!(r#"{{"ok":true,"model_id":"mock-v1","images":[{}]}}"#, metas.join(","));
                s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
                s.write_all(hdr.as_bytes()).unwrap();
                s.write_all(&total_bytes.to_le_bytes()).unwrap();
                s.write_all(&vec![0x55u8; total_bytes as usize]).unwrap();
            }
        });

        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"mock-v1");

        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
        let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[0; 20])).unwrap();
        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid).unwrap(),
            crate::external_vision::resolve_or_defer_with_identity(raw1, &cache, &vid).unwrap(),
        ];

        let backend = MockSpoolBackend {
            state: Mutex::new(MockSpoolState {
                evict_donor_on_attempt1: true,
                ..Default::default()
            }),
        };
        let params = ffi::Ds41ReqParams {
            request_id: 42,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 50,
            thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let out = submit_images_spool_two_phase_with_policy(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy {
                skip_unpinned_probe: false,
            },
        )
        .unwrap();
        assert_eq!(out.attempts, 3, "Attempt 0 -> Attempt 1 (evicted) -> Attempt 2 (all pinned)");
        assert_eq!(out.rekeys, 0);
        // Raw bytes released ONLY after DS41_OK!
        assert!(imgs.iter().all(|i| i.raw_bytes().is_empty()));
        let st = backend.state.lock().unwrap();
        assert!(st.active_handles.is_empty(), "zero leaked Spool batch handles!");
        assert_eq!(st.released_handles.len(), 2, "both Attempt 1 and Attempt 2 batches released!");
        drop(st);
        let _ = srv.join();
    }

    #[test]
    fn two_phase_spool_submit_rekeys_cleanly_on_generation_change() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // 1. Initial probe -> mock-v1
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v1"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 2. Encode under v1 -> server replies with model_id=mock-v2 (identity mismatch!)
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v2","images":[]}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 3. Fresh probe -> confirms mock-v2
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v2"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 4. Encode under v2 -> succeeds!
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let req = parse_json(std::str::from_utf8(&b).unwrap()).unwrap();
                let arr = req.get("images").unwrap().as_arr().unwrap();
                let mut metas = Vec::new();
                let mut total_bytes = 0u64;
                for item in arr {
                    let raw = vision::decode_base64(item.get("data").unwrap().as_str().unwrap()).unwrap();
                    let (w, h) = vision::image_dimensions(&raw).unwrap();
                    let gp = vision::plan_image_grid_1214(w, h).unwrap();
                    let hash = u64::from_le_bytes(crate::sha256::digest(&[&raw])[..8].try_into().unwrap());
                    total_bytes += gp.span_tokens as u64 * crate::vision_cache::FEATURE_DIM as u64 * 2;
                    metas.push(format!(
                        r#"{{"rows":{},"grid":[{},{},{},{}],"bytes":{},"hash":{}}}"#,
                        gp.span_tokens, gp.n_vit_h, gp.n_vit_w, gp.n_llm_h, gp.n_llm_w, raw.len(), hash
                    ));
                }
                let hdr = format!(r#"{{"ok":true,"model_id":"mock-v2","images":[{}]}}"#, metas.join(","));
                s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
                s.write_all(hdr.as_bytes()).unwrap();
                s.write_all(&total_bytes.to_le_bytes()).unwrap();
                s.write_all(&vec![0x77u8; total_bytes as usize]).unwrap();
            }
        });

        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid1 = ext.require_identity().unwrap();
        assert_eq!(vid1.gen, 1);
        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"mock");

        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid1).unwrap(),
        ];
        let v1_sid = imgs[0].source_id;

        struct SimpleBackend(Mutex<MockSpoolState>);
        impl SpoolSubmitBackend for SimpleBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                let mut g = self.0.lock().unwrap();
                assert!(g.active_handles.is_empty());
                g.next_handle += 1;
                let h = g.next_handle;
                g.active_handles.insert(h);
                Ok((h, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                    state: ffi::DS41_SPOOL_KEY_WRITER_OWNED,
                    reserved: 0,
                    file_gen: 0,
                }).collect()))
            }
            fn spool_commit_key(&self, h: u64, k: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                let mut g = self.0.lock().unwrap();
                assert!(g.active_handles.contains(&h));
                g.next_gen += 1;
                let gen = g.next_gen;
                g.committed.insert(*k, gen);
                Ok(gen)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, h: u64) {
                let mut g = self.0.lock().unwrap();
                assert!(g.active_handles.remove(&h));
                g.released_handles.push(h);
            }
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                if imgs[0].flags == 0 {
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                imgs[0].result = ffi::DS41_IMAGE_SPOOLED;
                Ok(0)
            }
        }

        let backend = SimpleBackend(Mutex::new(MockSpoolState::default()));
        let params = ffi::Ds41ReqParams {
            request_id: 99,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 50,
            thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let out = submit_images_spool_two_phase(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            &cancelled,
        )
        .unwrap();
        assert_eq!(out.rekeys, 1);
        assert_eq!(out.identity_gen, 2);
        assert_ne!(imgs[0].source_id, v1_sid);
        let st = backend.0.lock().unwrap();
        assert!(st.active_handles.is_empty());
        assert_eq!(st.released_handles.len(), 2, "old-gen aborted batch AND new-gen committed batch both released");
        drop(st);
        let _ = srv.join();
    }

    /// Build a minimal valid static WebP VP8 bitstream with arbitrary dimensions (<= 16383x16383)
    /// so we can test 128 x ~1024-row (= 131,072-row / 1.28 GiB BF16) requests cleanly!
    fn make_vp8_webp(w: u16, h: u16, pad_tag: u8) -> Vec<u8> {
        let mut raw = Vec::with_capacity(32);
        raw.extend_from_slice(b"RIFF");
        raw.extend_from_slice(&24u32.to_le_bytes()); // 4("WEBP") + 8("VP8 ") + 12(payload)
        raw.extend_from_slice(b"WEBP");
        raw.extend_from_slice(b"VP8 ");
        raw.extend_from_slice(&12u32.to_le_bytes());
        raw.extend_from_slice(&[0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A]);
        raw.extend_from_slice(&w.to_le_bytes());
        raw.extend_from_slice(&h.to_le_bytes());
        raw.extend_from_slice(&[pad_tag, pad_tag ^ 0x5A]);
        raw
    }

    /// 128 images producing ~1,024 rows each (~131,072 rows = ~1.28 GiB BF16) MUST succeed
    /// in BOTH `count_tokens` (0 host reservation) AND Spool normalization/streaming without
    /// exceeding the 256 MiB global host memory cap, while exceeding 131,072 rows is rejected!
    #[test]
    fn h01_128_large_images_succeed_under_256mib_host_cap_and_reject_over_131072() {
        if std::env::var_os("OWN_TEST_PROCESS").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vision_prepare::tests::h01_128_large_images_succeed_under_256mib_host_cap_and_reject_over_131072",
                ])
                .env("OWN_TEST_PROCESS", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let sample = make_vp8_webp(2048, 2048, 0);
        let (w, h) = vision::image_dimensions(&sample).unwrap();
        let gp = vision::plan_image_grid_1214(w, h).unwrap();
        assert!(gp.span_tokens >= 994, "expected ~1024 rows per image, got {}", gp.span_tokens);

        let mut blocks = Vec::with_capacity(128);
        for i in 0..128u8 {
            let webp = make_vp8_webp(2048, 2048, i);
            let mut b64 = String::new();
            const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for ch in webp.chunks(3) {
                let n = u32::from_be_bytes([0, ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)]);
                for j in 0..4 {
                    b64.push(if j <= ch.len() { TBL[((n >> (18 - j * 6)) & 63) as usize] as char } else { '=' });
                }
            }
            blocks.push(format!(
                r#"{{"type":"image_url","image_url":{{"url":"data:image/webp;base64,{b64}"}}}}"#
            ));
        }
        let req_str = format!(r#"{{"messages":[{{"role":"user","content":[{}]}}]}}"#, blocks.join(","));
        let root = parse_json(&req_str).unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));

        // 1. count_tokens=true: dimension-only, 0 host reservation!
        let ct = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST,
            true,
            None,
            &cache,
        )
        .unwrap();
        assert_eq!(ct.kept_images.len(), 128);
        assert!(ct.kept_images.iter().all(|im| im.raw_bytes().is_empty()));
        drop(ct);

        // 2. Normal request (count_tokens=false): reserves ONLY raw bytes (~4 KiB total), NOT 1.24 GiB BF16!
        let norm = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST,
            false,
            None,
            &cache,
        )
        .unwrap();
        assert_eq!(norm.kept_images.len(), 128);
        assert!(norm.total_vision_tokens > 100_000);
        assert!(norm.total_vision_tokens <= vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST);
        assert!(
            vision::outstanding_vision_host_bytes() < 64 * 1024 * 1024,
            "deferred 128 images must reserve only raw bytes, not 1.24 GiB BF16"
        );

        // 3. Exceeding max_vis_tokens (e.g. cap = norm.total_vision_tokens - 1) MUST be rejected with 400!
        let over_err = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            norm.total_vision_tokens - 1,
            false,
            None,
            &cache,
        )
        .unwrap_err();
        assert_eq!(over_err.http_status(), "400 Bad Request");
        assert!(over_err.message().contains("exceeds per-request limit"));
    }

    /// All-hit Spool batch acquired under gen-1 MUST NOT be submitted if global identity
    /// advances to gen-2 while `spool_acquire_batch` is running!
    #[test]
    fn h03_stale_gen_all_hit_batch_rekeys_before_submit() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // 1. Initial probe -> mock-v1
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v1"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 2. Background probe -> mock-v2 (invoked during acquire!)
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"mock-v2"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
        });

        let ext = std::sync::Arc::new(ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        ));
        let vid1 = ext.require_identity().unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid1).unwrap(),
        ];
        let v1_sid = imgs[0].source_id;

        struct StaleRaceBackend {
            ext: std::sync::Arc<ExternalVision>,
            v1_sid: SourceId,
            state: Mutex<MockSpoolState>,
            bumped: AtomicBool,
        }
        impl SpoolSubmitBackend for StaleRaceBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                if !self.bumped.swap(true, Ordering::AcqRel) {
                    let v2 = self.ext.refresh_identity().unwrap();
                    assert_eq!(v2.gen, 2);
                }
                let mut g = self.state.lock().unwrap();
                assert!(g.active_handles.is_empty());
                g.next_handle += 1;
                let h = g.next_handle;
                g.active_handles.insert(h);
                Ok((h, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                    state: ffi::DS41_SPOOL_KEY_HIT_PINNED,
                    reserved: 0,
                    file_gen: 77,
                }).collect()))
            }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                unreachable!("all-hit batch should not commit")
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, h: u64) {
                let mut g = self.state.lock().unwrap();
                assert!(g.active_handles.remove(&h));
                g.released_handles.push(h);
            }
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                if imgs[0].flags == 0 {
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                assert_ne!(imgs[0].source_id, self.v1_sid, "stale gen-1 pins leaked into submit_images_ex!");
                imgs[0].result = ffi::DS41_IMAGE_SPOOLED;
                Ok(0)
            }
        }

        let backend = StaleRaceBackend {
            ext: std::sync::Arc::clone(&ext),
            v1_sid,
            state: Mutex::new(MockSpoolState::default()),
            bumped: AtomicBool::new(false),
        };
        let params = ffi::Ds41ReqParams {
            request_id: 103,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 50,
            thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let out = submit_images_spool_two_phase(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            &cancelled,
        )
        .unwrap();
        assert_eq!(out.rekeys, 1);
        assert_eq!(out.identity_gen, 2);
        let st = backend.state.lock().unwrap();
        assert!(st.active_handles.is_empty());
        assert_eq!(st.released_handles.len(), 2);
        drop(st);
        let _ = srv.join();
    }

    /// 1) Mismatched FeatureBuf length (10 rows on a 994-row image) rejected safely (NO UB!).
    /// 2) Cancellation triggered during commit #1 aborts immediately without committing #2 or calling submit!
    #[test]
    fn h04_mismatched_feature_buf_rejected_and_m02_cancel_mid_commit_aborts() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"mock-v1"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        let _ = srv.join();
        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"mock-v1");

        let params = ffi::Ds41ReqParams {
            request_id: 104,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 50,
            thinking_mode: 0,
        };

        // Part 1: attach undersized 10-row FeatureBuf to a 994-row image -> must reject INVALID_ARG!
        {
            let raw = make_vp8_webp(2048, 2048, 7);
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid).unwrap(),
            ];
            let tiny_buf = std::sync::Arc::new(
                crate::vision_cache::FeatureBuf::zeroed(10 * crate::vision_cache::FEATURE_DIM).unwrap(),
            );
            imgs[0].attach_external(tiny_buf);

            let backend = MockSpoolBackend { state: Mutex::new(MockSpoolState::default()) };
            let cancelled = AtomicBool::new(false);
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let err = submit_images_spool_two_phase(
                &backend,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                &cancelled,
            )
            .unwrap_err();
            assert_eq!(err, PrepareError::Engine(ffi::DS41_ERR_INVALID_ARG));
            assert!(backend.state.lock().unwrap().active_handles.is_empty());
        }

        // Part 2: cancel set inside first commit -> second key NEVER committed, submit NEVER called!
        {
            let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
            let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[0; 20])).unwrap();
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid).unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1, &cache, &vid).unwrap(),
            ];
            for im in &mut imgs {
                let fb = std::sync::Arc::new(
                    crate::vision_cache::FeatureBuf::zeroed(
                        im.span_tokens as usize * crate::vision_cache::FEATURE_DIM,
                    )
                    .unwrap(),
                );
                im.attach_external(fb);
            }

            let cancelled = std::sync::Arc::new(AtomicBool::new(false));
            struct CancelMidCommitBackend {
                cancelled: std::sync::Arc<AtomicBool>,
                commits: Mutex<usize>,
                aborts: Mutex<usize>,
                pinned_submits: Mutex<usize>,
                released: Mutex<usize>,
            }
            impl SpoolSubmitBackend for CancelMidCommitBackend {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                    -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    Ok((1, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_WRITER_OWNED,
                        reserved: 0,
                        file_gen: 0,
                    }).collect()))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                    let mut c = self.commits.lock().unwrap();
                    *c += 1;
                    // Trigger cancellation right as key #1 finishes committing!
                    self.cancelled.store(true, Ordering::Release);
                    Ok(*c as u64)
                }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 {
                    *self.aborts.lock().unwrap() += 1;
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_release_batch(&self, _: u64) {
                    *self.released.lock().unwrap() += 1;
                }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    if imgs[0].flags == 0 {
                        for im in imgs.iter_mut() {
                            im.result = ffi::DS41_IMAGE_NEEDED;
                        }
                        return Err(ffi::DS41_ERR_IMAGE_DATA);
                    }
                    *self.pinned_submits.lock().unwrap() += 1;
                    Ok(0)
                }
            }
            let backend = CancelMidCommitBackend {
                cancelled: std::sync::Arc::clone(&cancelled),
                commits: Mutex::new(0),
                aborts: Mutex::new(0),
                pinned_submits: Mutex::new(0),
                released: Mutex::new(0),
            };
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let err = submit_images_spool_two_phase(
                &backend,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                &cancelled,
            )
            .unwrap_err();
            assert_eq!(err, PrepareError::Cancelled);
            assert_eq!(*backend.commits.lock().unwrap(), 1, "must NOT commit 2nd key after cancel");
            assert_eq!(*backend.aborts.lock().unwrap(), 1, "must abort uncommitted 2nd writer key");
            assert_eq!(*backend.pinned_submits.lock().unwrap(), 0, "must NOT submit after cancel");
            assert_eq!(*backend.released.lock().unwrap(), 1, "must release batch guard on cancel");
        }
    }

    #[test]
    fn exact_128_images_131072_rows_allowed_and_131073_rejected_plus_phase_a_before_b() {
        // 3024 x 588 -> n_vit=216x42 -> n_llm=72x14 -> 14*(72+1)+2 = 1024 rows EXACTLY!
        // 128 images * 1024 rows = 131,072 rows EXACTLY!
        let sample = make_vp8_webp(3024, 588, 0);
        let (w, h) = vision::image_dimensions(&sample).unwrap();
        let gp = vision::plan_image_grid_1214(w, h).unwrap();
        assert_eq!(gp.span_tokens, 1024, "3024x588 must yield exact 1024 visual rows");

        let mut blocks = Vec::with_capacity(128);
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for i in 0..128u8 {
            let webp = make_vp8_webp(3024, 588, i);
            let mut b64 = String::new();
            for ch in webp.chunks(3) {
                let n = u32::from_be_bytes([0, ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)]);
                for j in 0..4 {
                    b64.push(if j <= ch.len() { TBL[((n >> (18 - j * 6)) & 63) as usize] as char } else { '=' });
                }
            }
            blocks.push(format!(
                r#"{{"type":"image_url","image_url":{{"url":"data:image/webp;base64,{b64}"}}}}"#
            ));
        }
        let req_str = format!(r#"{{"messages":[{{"role":"user","content":[{}]}}]}}"#, blocks.join(","));
        let root = parse_json(&req_str).unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));

        // Exact 128 imgs / 131,072 rows -> ALLOWED!
        let exact = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST,
            false,
            None,
            &cache,
        )
        .unwrap();
        assert_eq!(exact.kept_images.len(), 128);
        assert_eq!(exact.omitted_count, 0);
        assert_eq!(exact.total_vision_tokens, 131_072);

        // Limit = 131,071 (i.e. 1 row over cap) -> REJECTED 400!
        let err = normalize_vision_request(
            &root,
            true,
            OmitPolicy::production_default(),
            131_071,
            false,
            None,
            &cache,
        )
        .unwrap_err();
        assert_eq!(err.http_status(), "400 Bad Request");

        // Phase A (all WRITER_OWNED committed) MUST strictly precede Phase B (spool_wait_inflight)!
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"mock-v1"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        let _ = srv.join();
        let l1 = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        l1.activate(b"mock-v1");

        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
        let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[0; 20])).unwrap();
        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw0, &l1, &vid).unwrap(),
            crate::external_vision::resolve_or_defer_with_identity(raw1, &l1, &vid).unwrap(),
        ];
        // Pre-populate L1 for img 0 (WRITER_OWNED); img 1 will be WAITER_INFLIGHT.
        let fb0 = std::sync::Arc::new(
            crate::vision_cache::FeatureBuf::zeroed(imgs[0].span_tokens as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
        );
        imgs[0].attach_external(fb0);

        struct PhaseOrderBackend {
            events: Mutex<Vec<&'static str>>,
        }
        impl SpoolSubmitBackend for PhaseOrderBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                assert_eq!(reqs.len(), 2);
                self.events.lock().unwrap().push("acquire");
                Ok((
                    1,
                    vec![
                        ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 },
                        ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WAITER_INFLIGHT, reserved: 0, file_gen: 0 },
                    ],
                ))
            }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                self.events.lock().unwrap().push("commit_writer");
                Ok(11)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, inout_res: &mut [ffi::Ds41SpoolKeyRes]) -> i32 {
                self.events.lock().unwrap().push("wait_inflight");
                inout_res[1].state = ffi::DS41_SPOOL_KEY_HIT_PINNED;
                inout_res[1].file_gen = 22;
                ffi::DS41_OK
            }
            fn spool_release_batch(&self, _: u64) {
                self.events.lock().unwrap().push("release");
            }
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                if imgs[0].flags == 0 {
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    imgs[1].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                assert_eq!(imgs[0].spool_file_gen, 11);
                assert_eq!(imgs[1].spool_file_gen, 22);
                self.events.lock().unwrap().push("submit_pinned");
                Ok(0)
            }
        }
        let pb = PhaseOrderBackend { events: Mutex::new(Vec::new()) };
        let params = ffi::Ds41ReqParams {
            request_id: 205, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 50, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        submit_images_spool_two_phase(
            &pb, &ext, &l1, &params, &prompt, &mut imgs, &ffi::Ds41SubmitOpts::default(), 5_000, &cancelled,
        )
        .unwrap();
        assert_eq!(
            *pb.events.lock().unwrap(),
            vec!["acquire", "commit_writer", "wait_inflight", "submit_pinned", "release"]
        );
    }

    /// R1-H2: If cancel or generation change happens while `spool_acquire_batch` returns
    /// `WRITER_OWNED` keys, EVERY `WRITER_OWNED` key MUST get `spool_abort_key` exactly once
    /// strictly before `spool_release_batch`.
    #[test]
    fn r1_h2_acquire_then_cancel_or_rekey_aborts_every_writer_once() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            for model in ["mock-v1", "mock-v2"] {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = format!(r#"{{"ok":true,"model_id":"{model}"}}"#);
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
        });
        let ext = std::sync::Arc::new(ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(5),
            4,
            16,
        ));
        let vid1 = ext.require_identity().unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
        let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[0; 20])).unwrap();
        let params = ffi::Ds41ReqParams {
            request_id: 301, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 50, thinking_mode: 0,
        };

        // Case 1: cancel fires during acquire returning 2 WRITER_OWNED keys.
        {
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid1).unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1.clone(), &cache, &vid1).unwrap(),
            ];
            let cancelled = std::sync::Arc::new(AtomicBool::new(false));
            struct CancelOnAcquire {
                cancelled: std::sync::Arc<AtomicBool>,
                events: Mutex<Vec<(&'static str, Option<SourceId>)>>,
            }
            impl SpoolSubmitBackend for CancelOnAcquire {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                    -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    self.cancelled.store(true, Ordering::Release);
                    self.events.lock().unwrap().push(("acquire", None));
                    Ok((1, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0,
                    }).collect()))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                    unreachable!("cancelled before commit")
                }
                fn spool_abort_key(&self, _: u64, k: &[u8; 32]) -> i32 {
                    self.events.lock().unwrap().push(("abort", Some(*k)));
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) {
                    self.events.lock().unwrap().push(("release", None));
                }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    for im in imgs.iter_mut() { im.result = ffi::DS41_IMAGE_NEEDED; }
                    Err(ffi::DS41_ERR_IMAGE_DATA)
                }
            }
            let b = CancelOnAcquire { cancelled: std::sync::Arc::clone(&cancelled), events: Mutex::new(Vec::new()) };
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let err = submit_images_spool_two_phase(
                &b, &ext, &cache, &params, &prompt, &mut imgs, &ffi::Ds41SubmitOpts::default(), 5_000, &cancelled,
            ).unwrap_err();
            assert_eq!(err, PrepareError::Cancelled);
            let ev = b.events.lock().unwrap();
            assert_eq!(ev.len(), 4, "acquire + 2 aborts + release: {:?}", *ev);
            assert_eq!(ev[0].0, "acquire");
            assert_eq!(ev[1], ("abort", Some(imgs[0].source_id)));
            assert_eq!(ev[2], ("abort", Some(imgs[1].source_id)));
            assert_eq!(ev[3].0, "release");
        }

        // Case 2: gen advances 1 -> 2 during acquire returning 2 WRITER_OWNED keys -> aborts both before rekey!
        {
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid1).unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1, &cache, &vid1).unwrap(),
            ];
            let v1_keys = [imgs[0].source_id, imgs[1].source_id];
            struct RekeyOnAcquire {
                ext: std::sync::Arc<ExternalVision>,
                bumped: AtomicBool,
                aborted: Mutex<Vec<SourceId>>,
                released: Mutex<Vec<u64>>,
            }
            impl SpoolSubmitBackend for RekeyOnAcquire {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                    -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    if !self.bumped.swap(true, Ordering::AcqRel) {
                        let v2 = self.ext.refresh_identity().unwrap();
                        assert_eq!(v2.gen, 2);
                        return Ok((1, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                            state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0,
                        }).collect()));
                    }
                    Ok((2, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_HIT_PINNED, reserved: 0, file_gen: 99,
                    }).collect()))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                    unreachable!("v1 must abort on rekey, v2 hits pinned")
                }
                fn spool_abort_key(&self, h: u64, k: &[u8; 32]) -> i32 {
                    assert_eq!(h, 1);
                    self.aborted.lock().unwrap().push(*k);
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, h: u64) {
                    self.released.lock().unwrap().push(h);
                }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, exp_gen: u64) -> Result<u32, i32> {
                    if imgs[0].flags == 0 {
                        for im in imgs.iter_mut() { im.result = ffi::DS41_IMAGE_NEEDED; }
                        return Err(ffi::DS41_ERR_IMAGE_DATA);
                    }
                    assert_eq!(exp_gen, 2);
                    for im in imgs.iter_mut() { im.result = ffi::DS41_IMAGE_SPOOLED; }
                    Ok(0)
                }
            }
            let b = RekeyOnAcquire {
                ext: std::sync::Arc::clone(&ext),
                bumped: AtomicBool::new(false),
                aborted: Mutex::new(Vec::new()),
                released: Mutex::new(Vec::new()),
            };
            let cancelled = AtomicBool::new(false);
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let out = submit_images_spool_two_phase(
                &b, &ext, &cache, &params, &prompt, &mut imgs, &ffi::Ds41SubmitOpts::default(), 5_000, &cancelled,
            ).unwrap();
            assert_eq!(out.rekeys, 1);
            assert_eq!(out.identity_gen, 2);
            assert_eq!(*b.aborted.lock().unwrap(), vec![v1_keys[0], v1_keys[1]]);
            assert_eq!(*b.released.lock().unwrap(), vec![1, 2]);
        }
        let _ = srv.join();
    }

    /// R1-H3: When external encoder goes offline after serving earlier requests, prefix hits,
    /// DiskImageSpool hits, and L1 FeatureCache hits continue succeeding with 0 RPCs, while
    /// brand-new uncached images abort their writer cleanly and fail with `VisionUnavailable`.
    #[test]
    fn r1_h3_offline_encoder_serves_cached_prefix_and_l1_spool_hits_and_rejects_uncached() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"offline-test-v1"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
            // Listener drops immediately: encoder is now completely offline!
        });
        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_millis(200),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();
        // Simulate background probe marking encoder unavailable while offline.
        ext.mark_unavailable_for_test();
        assert!(ext.current_identity().is_none());
        assert!(ext.last_known_identity().is_some());

        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"offline-test-v1");
        let params = ffi::Ds41ReqParams {
            request_id: 302, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 50, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);

        // 1. Prefix hit (Attempt 0 DS41_OK) succeeds offline!
        {
            let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
            let mut imgs = vec![crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid).unwrap()];
            struct PrefixHitOnly;
            impl SpoolSubmitBackend for PrefixHitOnly {
                fn spool_acquire_batch(&self, _: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> { unreachable!() }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) {}
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                    Ok(184)
                }
            }
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let out = submit_images_spool_two_phase(
                &PrefixHitOnly,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                &cancelled,
            )
            .unwrap();
            assert_eq!(out.cached_tokens, 184);
            assert_eq!(out.attempts, 1);
        }

        // 2. Spool HIT_PINNED + L1 FeatureCache hit on WRITER_OWNED both succeed offline!
        {
            let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
            let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[0; 20])).unwrap();
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid).unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1, &cache, &vid).unwrap(),
            ];
            let fb1 = std::sync::Arc::new(
                crate::vision_cache::FeatureBuf::zeroed(imgs[1].span_tokens as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
            );
            imgs[1].attach_external(fb1);

            struct SpoolAndL1Backend(Mutex<MockSpoolState>);
            impl SpoolSubmitBackend for SpoolAndL1Backend {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                    -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    assert_eq!(reqs.len(), 2);
                    Ok((1, vec![
                        ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_HIT_PINNED, reserved: 0, file_gen: 10 },
                        ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 },
                    ]))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { Ok(20) }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, h: u64) { self.0.lock().unwrap().released_handles.push(h); }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    if imgs[0].flags == 0 {
                        for im in imgs.iter_mut() { im.result = ffi::DS41_IMAGE_NEEDED; }
                        return Err(ffi::DS41_ERR_IMAGE_DATA);
                    }
                    for im in imgs.iter_mut() { im.result = ffi::DS41_IMAGE_SPOOLED; }
                    Ok(0)
                }
            }
            let b = SpoolAndL1Backend(Mutex::new(MockSpoolState::default()));
            let prompt = make_vl_prompt_for_test(&mut imgs);
            submit_images_spool_two_phase(
                &b, &ext, &cache, &params, &prompt, &mut imgs, &ffi::Ds41SubmitOpts::default(), 5_000, &cancelled,
            ).unwrap();
            assert_eq!(b.0.lock().unwrap().released_handles, vec![1]);
        }

        // 3. Uncached image fails cleanly with VisionUnavailable and aborts its writer!
        {
            let raw_new = vision::decode_base64(&crate::tests::png_base64(4, 2, &[0; 26])).unwrap();
            let mut imgs = vec![crate::external_vision::resolve_or_defer_with_identity(raw_new, &cache, &vid).unwrap()];
            let aborts = std::sync::Arc::new(Mutex::new(0usize));
            let releases = std::sync::Arc::new(Mutex::new(0usize));
            struct UncachedOfflineBackend {
                aborts: std::sync::Arc<Mutex<usize>>,
                releases: std::sync::Arc<Mutex<usize>>,
            }
            impl SpoolSubmitBackend for UncachedOfflineBackend {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool)
                    -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    Ok((1, reqs.iter().map(|_| ffi::Ds41SpoolKeyRes {
                        state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0,
                    }).collect()))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { *self.aborts.lock().unwrap() += 1; ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) { *self.releases.lock().unwrap() += 1; }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    Err(ffi::DS41_ERR_IMAGE_DATA)
                }
            }
            let b = UncachedOfflineBackend { aborts: std::sync::Arc::clone(&aborts), releases: std::sync::Arc::clone(&releases) };
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let err = submit_images_spool_two_phase(
                &b, &ext, &cache, &params, &prompt, &mut imgs, &ffi::Ds41SubmitOpts::default(), 5_000, &cancelled,
            ).unwrap_err();
            assert!(matches!(err, PrepareError::VisionUnavailable(_)), "{err:?}");
            assert_eq!(*aborts.lock().unwrap(), 1);
            assert_eq!(*releases.lock().unwrap(), 1);
        }
    }

    /// R1-H4 + R1-H1:
    /// 1) Driver returning `DS41_ERR_VISION_STALE_GEN` on queued Attempt 0 (unpinned) or Attempt 1
    ///    (pinned) cleanly rekeys to gen-2 without leaking handles.
    /// 2) Shared pin ownership across HTTP thread and blocking driver thread guarantees
    ///    `spool_release_batch` runs STRICTLY AFTER `submit_images_ex` finishes on disconnect!
    #[test]
    fn r1_h4_driver_stale_gen_rekeys_and_h1_release_waits_for_inflight_submit() {
        // Part 1 (H4): Driver rejects queued Attempt 0 with DS41_ERR_VISION_STALE_GEN -> rekeys cleanly!
        {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                for model in ["gen1", "gen2"] {
                    let (mut s, _) = l.accept().unwrap();
                    let mut sz = [0u8; 4];
                    s.read_exact(&mut sz).unwrap();
                    let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                    s.read_exact(&mut b).unwrap();
                    let h = format!(r#"{{"ok":true,"model_id":"{model}"}}"#);
                    s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                    s.write_all(h.as_bytes()).unwrap();
                    s.write_all(&0u64.to_le_bytes()).unwrap();
                }
            });
            let ext = std::sync::Arc::new(ExternalVision::new_disconnected(
                addr, std::time::Duration::from_secs(3), std::time::Duration::from_secs(5), 4, 16,
            ));
            let vid1 = ext.require_identity().unwrap();
            let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
            let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[0; 14])).unwrap();
            let mut imgs = vec![crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid1).unwrap()];
            let v1_sid = imgs[0].source_id;

            struct StaleAtDriver {
                ext: std::sync::Arc<ExternalVision>,
                bumped: AtomicBool,
            }
            impl SpoolSubmitBackend for StaleAtDriver {
                fn spool_acquire_batch(&self, _: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> { unreachable!() }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) {}
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, exp_gen: u64) -> Result<u32, i32> {
                    if !self.bumped.swap(true, Ordering::AcqRel) {
                        assert_eq!(exp_gen, 1);
                        let _ = self.ext.refresh_identity().unwrap();
                        return Err(DS41_ERR_VISION_STALE_GEN);
                    }
                    assert_eq!(exp_gen, 2);
                    imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                    Ok(184)
                }
            }
            let b = StaleAtDriver { ext: std::sync::Arc::clone(&ext), bumped: AtomicBool::new(false) };
            let params = ffi::Ds41ReqParams {
                request_id: 303, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
                max_tokens: 16, reasoning_effort: 50, thinking_mode: 0,
            };
            let cancelled = AtomicBool::new(false);
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let out = submit_images_spool_two_phase_with_policy(
                &b,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy {
                    skip_unpinned_probe: false,
                },
            )
            .unwrap();
            assert_eq!(out.rekeys, 1);
            assert_eq!(out.identity_gen, 2);
            assert_ne!(imgs[0].source_id, v1_sid);
            srv.join().unwrap();
        }

        // Part 2 (H1): Shared pin holder keeps batch pinned across blocking driver submit when HTTP disconnects!
        {
            let events = std::sync::Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let submit_entered = std::sync::Arc::new(std::sync::Barrier::new(2));
            let allow_finish = std::sync::Arc::new(std::sync::Barrier::new(2));

            struct MockPin {
                events: std::sync::Arc<Mutex<Vec<&'static str>>>,
            }
            impl Drop for MockPin {
                fn drop(&mut self) {
                    self.events.lock().unwrap().push("release_batch");
                }
            }

            let pin_http = std::sync::Arc::new(MockPin { events: std::sync::Arc::clone(&events) });
            let pin_driver = std::sync::Arc::clone(&pin_http);
            let ev_d = std::sync::Arc::clone(&events);
            let entered_d = std::sync::Arc::clone(&submit_entered);
            let finish_d = std::sync::Arc::clone(&allow_finish);

            let driver_thr = std::thread::spawn(move || {
                ev_d.lock().unwrap().push("submit_start");
                entered_d.wait();
                finish_d.wait();
                ev_d.lock().unwrap().push("submit_end");
                drop(pin_driver);
            });

            // Wait until driver is inside blocking submit_images_ex, then HTTP disconnects and drops its pin!
            submit_entered.wait();
            drop(pin_http);
            // Batch MUST NOT be released while driver is still inside submit_images_ex!
            assert_eq!(*events.lock().unwrap(), vec!["submit_start"]);
            allow_finish.wait();
            driver_thr.join().unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                vec!["submit_start", "submit_end", "release_batch"]
            );
        }
    }

    /// R2-H2 + R2-M4:
    /// 1) `resolve_or_defer_with_identity` & `submit_images_spool_two_phase` NEVER eagerly pin
    ///    L1 `Arc<FeatureBuf>` on `PreparedImage` (so cache eviction frees RAM immediately).
    /// 2) `cache.counters` (`skipped`, `cached`, `encoded`) increment accurately on DS41_OK
    ///    without double-counting across retries.
    #[test]
    fn r2_h2_no_eager_l1_pin_and_m4_spool_counters_accurate() {
        let raw_skip = vision::decode_base64(&crate::tests::png_base64(2, 2, &[1; 14])).unwrap();
        let raw_disk = vision::decode_base64(&crate::tests::png_base64(2, 2, &[2; 14])).unwrap();
        let raw_rpc = vision::decode_base64(&crate::tests::png_base64(2, 2, &[3; 14])).unwrap();

        let (w, h) = vision::image_dimensions(&raw_rpc).unwrap();
        let p = vision::plan_image_grid_1214(w, h).unwrap();
        let grid = p.grid();
        let rows = grid.span_tokens;

        // Fake external vision server that probes once and encodes `raw_rpc` once.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // 1. Probe
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"r2-model"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
            drop(s);

            // 2. Encode single RPC image
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let req_j = parse_json(std::str::from_utf8(&b).unwrap()).unwrap();
            let req_imgs = req_j.get("images").unwrap().as_arr().unwrap();
            assert_eq!(req_imgs.len(), 1);
            let raw_b64 = req_imgs[0].get("data").unwrap().as_str().unwrap();
            let decoded = vision::decode_base64(raw_b64).unwrap();
            let h_val = crate::external_vision::source_hash(&decoded);
            let payload_bytes = (rows as u64) * (crate::vision_cache::FEATURE_DIM as u64) * 2;
            let hdr = format!(
                r#"{{"ok":true,"model_id":"r2-model","images":[{{"rows":{rows},"grid":[{},{},{},{}],"bytes":{},"hash":{h_val}}}]}}"#,
                grid.n_vit_h, grid.n_vit_w, grid.n_llm_h, grid.n_llm_w, decoded.len()
            );
            s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
            s.write_all(hdr.as_bytes()).unwrap();
            s.write_all(&payload_bytes.to_le_bytes()).unwrap();
            let zeros = vec![0u8; payload_bytes as usize];
            s.write_all(&zeros).unwrap();
        });

        let ext = ExternalVision::new_disconnected(
            addr, std::time::Duration::from_secs(3), std::time::Duration::from_secs(5), 4, 16,
        );
        let vid = ext.require_identity().unwrap();
        let cache = FeatureCache::new(64 * 1024 * 1024, 0, false, Box::new(|| None));
        cache.activate(b"r2-test");
        let sid_skip = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw_skip);
        let sid_disk = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw_disk);
        let sid_rpc = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw_rpc);

        // Pre-populate L1 cache for `raw_skip` and keep a Weak handle to verify zero eager pinning!
        let fb = std::sync::Arc::new(
            crate::vision_cache::FeatureBuf::zeroed(rows as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
        );
        let weak_fb = std::sync::Arc::downgrade(&fb);
        cache.admit_shared(sid_skip, grid, Some(fb));
        assert_eq!(weak_fb.strong_count(), 1, "only L1 cache holds FeatureBuf");

        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw_skip, &cache, &vid).unwrap(),
            crate::external_vision::resolve_or_defer_with_identity(raw_disk, &cache, &vid).unwrap(),
            crate::external_vision::resolve_or_defer_with_identity(raw_rpc, &cache, &vid).unwrap(),
        ];
        assert!(imgs.iter().all(|i| i.features.is_none()), "external_spool must never pin L1 Arc on PreparedImage");
        assert_eq!(weak_fb.strong_count(), 1, "PreparedImage must not hold extra strong count on L1 FeatureBuf");

        struct MixedBackend {
            sid_disk: SourceId,
            sid_rpc: SourceId,
            submits: Mutex<usize>,
        }
        impl SpoolSubmitBackend for MixedBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                let mut res = Vec::with_capacity(reqs.len());
                for r in reqs {
                    if r.spool_key == self.sid_disk {
                        res.push(ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_HIT_PINNED, reserved: 0, file_gen: 11 });
                    } else if r.spool_key == self.sid_rpc {
                        res.push(ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 });
                    } else {
                        unreachable!();
                    }
                }
                Ok((42, res))
            }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                Ok(22)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                let mut n = self.submits.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                    imgs[1].result = ffi::DS41_IMAGE_NEEDED;
                    imgs[2].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                imgs[1].result = ffi::DS41_IMAGE_SPOOLED;
                imgs[2].result = ffi::DS41_IMAGE_SPOOLED;
                Ok(512)
            }
        }
        let backend = MixedBackend { sid_disk, sid_rpc, submits: Mutex::new(0) };
        let params = ffi::Ds41ReqParams {
            request_id: 404, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 0, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let out = submit_images_spool_two_phase_with_policy(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy {
                skip_unpinned_probe: false,
            },
        )
        .unwrap();
        assert_eq!(out.cached_tokens, 512);
        assert_eq!(out.attempts, 2);
        assert!(imgs.iter().all(|i| i.features.is_none()));
        assert_eq!(weak_fb.strong_count(), 1, "strong count remains 1 after submit");
        assert_eq!(cache.counters.skipped.load(Ordering::Relaxed), 1);
        assert_eq!(cache.counters.cached.load(Ordering::Relaxed), 1);
        assert_eq!(cache.counters.encoded.load(Ordering::Relaxed), 1);
        srv.join().unwrap();
    }

    /// R2-M2: Consecutive `spool_wait_inflight == DS41_ERR_NOT_FOUND` (peer writer aborted across
    /// Attempt 1 and Attempt 2) must return `PrepareError::VisionUnavailable` (503 + Retry-After: 1),
    /// NOT `PrepareError::Engine(DS41_ERR_NOT_FOUND)` (which OpenAI would turn into 501).
    #[test]
    fn r2_m2_consecutive_wait_inflight_not_found_returns_vision_unavailable() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"wait-abort"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr, std::time::Duration::from_secs(3), std::time::Duration::from_secs(5), 4, 16,
        );
        let vid = ext.require_identity().unwrap();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[9; 14])).unwrap();
        let mut imgs = vec![crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid).unwrap()];

        struct AlwaysAbortingPeer {
            waits: Mutex<usize>,
            releases: Mutex<usize>,
        }
        impl SpoolSubmitBackend for AlwaysAbortingPeer {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                Ok((
                    88,
                    vec![
                        ffi::Ds41SpoolKeyRes {
                            state: ffi::DS41_SPOOL_KEY_WAITER_INFLIGHT,
                            reserved: 0,
                            file_gen: 0,
                        };
                        reqs.len()
                    ],
                ))
            }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 {
                *self.waits.lock().unwrap() += 1;
                ffi::DS41_ERR_NOT_FOUND
            }
            fn spool_release_batch(&self, _: u64) {
                *self.releases.lock().unwrap() += 1;
            }
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                Err(ffi::DS41_ERR_IMAGE_DATA)
            }
        }
        let backend = AlwaysAbortingPeer { waits: Mutex::new(0), releases: Mutex::new(0) };
        let params = ffi::Ds41ReqParams {
            request_id: 505, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 0, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let err = submit_images_spool_two_phase_with_policy(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy {
                skip_unpinned_probe: false,
            },
        )
        .unwrap_err();
        assert!(matches!(err, PrepareError::VisionUnavailable(_)), "expected VisionUnavailable, got {err:?}");
        assert_eq!(*backend.waits.lock().unwrap(), 2, "must try Attempt 1 and Attempt 2 before returning 503");
        assert_eq!(*backend.releases.lock().unwrap(), 2, "must release both batches cleanly");
        srv.join().unwrap();
    }

    /// R3-M1: Concurrent peer writer abort (`spool_wait_inflight == DS41_ERR_NOT_FOUND`) must retry
    /// the SAME `NEEDED`-only target set without escalating into `SKIPPED` images — so an offline
    /// encoder + SKIPPED image A (evicted from L1/disk) + L1-cached NEEDED image B succeeds 200 OK!
    #[test]
    fn r3_m1_writer_abort_retries_needed_only_preserves_offline_skipped_prefix() {
        let raw_a = vision::decode_base64(&crate::tests::png_base64(2, 2, &[5; 14])).unwrap();
        let raw_b = vision::decode_base64(&crate::tests::png_base64(2, 2, &[6; 14])).unwrap();

        let (w, h) = vision::image_dimensions(&raw_b).unwrap();
        let grid_b = vision::plan_image_grid_1214(w, h).unwrap().grid();

        // Bind & probe once, then shut down server so encoder is OFFLINE!
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"offline-mixed"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr, std::time::Duration::from_secs(2), std::time::Duration::from_secs(5), 4, 16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();
        // Mark encoder offline while retaining last_known_identity
        let _ = ext.refresh_identity();
        assert!(ext.current_identity().is_none());
        assert!(ext.last_known_identity().is_some());

        // Only image B is in L1 cache; image A is NOT in L1 and NOT on disk (prefix SKIPPED only!).
        let cache = FeatureCache::new(64 * 1024 * 1024, 0, false, Box::new(|| None));
        cache.activate(b"r3-m1");
        let sid_b = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw_b);
        let fb_b = std::sync::Arc::new(
            crate::vision_cache::FeatureBuf::zeroed(grid_b.span_tokens as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
        );
        cache.admit_shared(sid_b, grid_b, Some(fb_b));

        let mut imgs = vec![
            crate::external_vision::resolve_or_defer_with_identity(raw_a, &cache, &vid).unwrap(),
            crate::external_vision::resolve_or_defer_with_identity(raw_b, &cache, &vid).unwrap(),
        ];

        struct OfflineMixedBackend {
            sid_b: SourceId,
            acquires: Mutex<usize>,
            submits: Mutex<usize>,
        }
        impl SpoolSubmitBackend for OfflineMixedBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                // CRITICAL invariant: BOTH acquire calls must ask ONLY for `sid_b`, NEVER `SKIPPED` image A!
                assert_eq!(reqs.len(), 1, "must never expand into SKIPPED image A on writer abort");
                assert_eq!(reqs[0].spool_key, self.sid_b);
                let mut acq = self.acquires.lock().unwrap();
                *acq += 1;
                if *acq == 1 {
                    // First acquire sees concurrent peer writer that will abort!
                    Ok((101, vec![ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WAITER_INFLIGHT, reserved: 0, file_gen: 0 }]))
                } else {
                    // Second acquire wins WRITER_OWNED and commits from L1 without any RPC!
                    Ok((102, vec![ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 }]))
                }
            }
            fn spool_commit_key(&self, _: u64, key: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                assert_eq!(*key, self.sid_b);
                Ok(55)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 {
                ffi::DS41_ERR_NOT_FOUND
            }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                let mut n = self.submits.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                    imgs[1].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                assert_eq!(imgs[0].spool_batch_handle, 0, "SKIPPED image A stays unpinned");
                assert_eq!(imgs[1].spool_batch_handle, 102, "NEEDED image B pinned from L1 commit");
                imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                imgs[1].result = ffi::DS41_IMAGE_SPOOLED;
                Ok(256)
            }
        }
        let backend = OfflineMixedBackend { sid_b, acquires: Mutex::new(0), submits: Mutex::new(0) };
        let params = ffi::Ds41ReqParams {
            request_id: 707, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 0, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let out = submit_images_spool_two_phase(
            &backend,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            &cancelled,
        )
        .expect("offline encoder with SKIPPED A + L1 B must survive peer writer abort");
        assert_eq!(out.cached_tokens, 256);
        assert_eq!(*backend.acquires.lock().unwrap(), 2);
        assert_eq!(cache.counters.skipped.load(Ordering::Relaxed), 1);
        assert_eq!(cache.counters.cached.load(Ordering::Relaxed), 1);
        assert_eq!(cache.counters.encoded.load(Ordering::Relaxed), 0);
    }

    /// R4-M1: Phase A L1-hit synchronous `spool_commit_key` MUST reserve `feat.bytes()` against
    /// the 256 MiB host vision budget while blocked — even when `FeatureCache` concurrently evicts
    /// and refills L1 — and release the reservation strictly after `feat` drops!
    #[test]
    fn r4_m1_phase_a_l1_commit_reserves_host_budget_across_eviction_and_refill() {
        if std::env::var_os("OWN_TEST_PROCESS").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vision_prepare::tests::r4_m1_phase_a_l1_commit_reserves_host_budget_across_eviction_and_refill",
                ])
                .env("OWN_TEST_PROCESS", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[7; 14])).unwrap();
        let (w, h) = vision::image_dimensions(&raw).unwrap();
        let grid = vision::plan_image_grid_1214(w, h).unwrap().grid();
        let feat_bytes = grid.span_tokens as usize * crate::vision_cache::FEATURE_DIM * 2;

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"r4-m1-model"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr, std::time::Duration::from_secs(2), std::time::Duration::from_secs(5), 4, 16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();

        let cap = feat_bytes as u64; // fits exactly 1 entry so adding another immediately evicts!
        let cache = std::sync::Arc::new(FeatureCache::new(cap, 0, false, Box::new(|| None)));
        cache.activate(b"r4-m1");
        let sid = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw);
        let fb = std::sync::Arc::new(
            crate::vision_cache::FeatureBuf::zeroed(grid.span_tokens as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
        );
        let weak_fb = std::sync::Arc::downgrade(&fb);
        cache.admit_shared(sid, grid, Some(fb));
        let mut imgs = vec![crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid).unwrap()];

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let baseline_bytes = vision::outstanding_vision_host_bytes();

        struct BlockingCommitBackend {
            entered_tx: std::sync::mpsc::SyncSender<()>,
            release_rx: Mutex<std::sync::mpsc::Receiver<()>>,
            submits: Mutex<usize>,
        }
        impl SpoolSubmitBackend for BlockingCommitBackend {
            fn spool_acquire_batch(&self, _: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                Ok((201, vec![ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 }]))
            }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                let _ = self.entered_tx.send(());
                self.release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("release signal timed out");
                Ok(66)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                let mut n = self.submits.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                imgs[0].result = ffi::DS41_IMAGE_SPOOLED;
                Ok(128)
            }
        }

        let cache_bg = std::sync::Arc::clone(&cache);
        let thr = std::thread::spawn(move || -> Result<SpoolSubmitOutcome, PrepareError> {
            let backend = BlockingCommitBackend {
                entered_tx,
                release_rx: Mutex::new(release_rx),
                submits: Mutex::new(0),
            };
            let params = ffi::Ds41ReqParams {
                request_id: 808, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
                max_tokens: 16, reasoning_effort: 0, thinking_mode: 0,
            };
            let cancelled = AtomicBool::new(false);
            let prompt = make_vl_prompt_for_test(&mut imgs);
            submit_images_spool_two_phase_with_policy(
                &backend,
                &ext,
                &cache_bg,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy {
                    skip_unpinned_probe: false,
                },
            )
        });

        // Bounded wait for `spool_commit_key` entry (if worker errored early, sender drops immediately -> fast fail!).
        if let Err(err) = entered_rx.recv_timeout(std::time::Duration::from_secs(5)) {
            let worker_res = thr.join();
            panic!("worker did not enter spool_commit_key ({err:?}); worker_res={worker_res:?}");
        }
        let other_sid = [0xAB; 32];
        let fb2 = std::sync::Arc::new(
            crate::vision_cache::FeatureBuf::zeroed(grid.span_tokens as usize * crate::vision_cache::FEATURE_DIM).unwrap(),
        );
        cache.admit_shared(other_sid, grid, Some(fb2));
        // Original `fb` is evicted from L1, held ONLY by the blocked commit thread — and accounted in host budget!
        assert_eq!(weak_fb.strong_count(), 1);
        let active_now = vision::outstanding_vision_host_bytes();
        assert!(
            active_now >= baseline_bytes + feat_bytes,
            "blocked L1 commit must reserve feat_bytes ({feat_bytes}); active={active_now}, base={baseline_bytes}"
        );
        // Attempting to reserve the full 256 MiB cap concurrently MUST fail because `feat_bytes` is accounted!
        assert!(
            vision::VisionHostReservation::try_reserve(vision::MAX_OUTSTANDING_VISION_HOST_BYTES).is_err(),
            "concurrent reservation must respect L1 commit's active host budget"
        );

        release_tx.send(()).unwrap();
        let out = thr.join().unwrap().unwrap();
        assert_eq!(out.cached_tokens, 128);
        assert_eq!(weak_fb.strong_count(), 0, "evicted FeatureBuf must drop cleanly once commit completes");
        assert_eq!(
            vision::outstanding_vision_host_bytes(),
            baseline_bytes,
            "host reservation must return to baseline after commit finishes"
        );
    }

    /// R8-M2: When images are already bound to `req_vid.identity_sha256`, Attempt 0 skips redundant
    /// SHA-256 hashing in O(1); when a rekey/rebind IS needed, `cancel.is_cancelled()` is checked
    /// before EVERY image so disconnecting mid-128-image-rebind aborts immediately!
    #[test]
    fn r8_m2_rebind_skips_rehash_when_identity_unchanged_and_aborts_mid_loop_on_cancel() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"r8-m2-model"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr, std::time::Duration::from_secs(2), std::time::Duration::from_secs(5), 4, 16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();

        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[3; 14])).unwrap();

        // Part A: Already bound to `vid.identity_sha256` -> O(1) reuse (sentinel source_id proves
        // `source_id_for_identity` was NOT redundantly recomputed over raw bytes!).
        let mut img_bound = crate::external_vision::resolve_or_defer_with_identity(raw.clone(), &cache, &vid).unwrap();
        assert_eq!(img_bound.identity_sha256, Some(vid.identity_sha256));
        let sentinel_sid = [0xEE; 32];
        img_bound.source_id = sentinel_sid;

        struct EchoBackend;
        impl SpoolSubmitBackend for EchoBackend {
            fn spool_acquire_batch(&self, _: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> { unreachable!() }
            fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                assert_eq!(imgs[0].source_id, [0xEE; 32], "unchanged identity must reuse bound source_id without re-hashing");
                imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                Ok(64)
            }
        }
        let params = ffi::Ds41ReqParams {
            request_id: 2201, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 16, reasoning_effort: 0, thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);
        let prompt_bound = make_vl_prompt_for_test(std::slice::from_mut(&mut img_bound));
        let out = submit_images_spool_two_phase_with_policy(
            &EchoBackend,
            &ext,
            &cache,
            &params,
            &prompt_bound,
            std::slice::from_mut(&mut img_bound),
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy {
                skip_unpinned_probe: false,
            },
        )
        .unwrap();
        assert_eq!(out.cached_tokens, 64);

        // Part B: 128 unbound images with cancel predicate flipping true on image #3 -> MUST abort
        // mid-loop with Cancelled without hashing the remaining 125 images!
        let mut imgs_128: Vec<PreparedImage> = (0..128)
            .map(|_| {
                let mut im = crate::external_vision::resolve_or_defer_with_identity(raw.clone(), &cache, &vid).unwrap();
                im.identity_sha256 = None; // force rebind loop to hash
                im.source_id = [0; 32];
                im
            })
            .collect();
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let is_disc = || checks.fetch_add(1, Ordering::AcqRel) >= 3;
        let cancel_tok = crate::external_vision::CancelToken::with_live(
            &cancelled,
            &is_disc,
            std::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let prompt_128 = make_vl_prompt_for_test(&mut imgs_128);
        let err = submit_images_spool_two_phase_with_cancel(
            &EchoBackend, &ext, &cache, &params, &prompt_128, &mut imgs_128, &ffi::Ds41SubmitOpts::default(), 5_000, cancel_tok,
        ).unwrap_err();
        assert!(matches!(err, PrepareError::Cancelled), "expected Cancelled, got {err:?}");
        let hashed_count = imgs_128.iter().filter(|im| im.identity_sha256.is_some()).count();
        assert!(hashed_count <= 3, "must stop hashing immediately on mid-loop cancel; hashed={hashed_count}");
    }

    #[test]
    fn p0_1_mandatory_pin_engine_skips_unpinned_probe_and_covers_both_modes() {
        assert!(parse_skip_unpinned_probe(None));
        assert!(parse_skip_unpinned_probe(Some("1")));
        assert!(parse_skip_unpinned_probe(Some("true")));
        assert!(!parse_skip_unpinned_probe(Some("0")));
        assert!(!parse_skip_unpinned_probe(Some(" off ")));
        assert!(!parse_skip_unpinned_probe(Some("FALSE")));

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"p01-model"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
        });
        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_secs(2),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();

        let cache = FeatureCache::new(64 * 1024 * 1024, 0, false, Box::new(|| None));
        cache.activate(b"p01");
        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[11; 14])).unwrap();
        let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[12; 20])).unwrap();
        let params = ffi::Ds41ReqParams {
            request_id: 2901,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 0,
            thinking_mode: 0,
        };

        // 1. Mandatory-pin engine (290b6283 contract): rejects any unpinned probe with panic,
        //    succeeds in a SINGLE submit attempt when pins are acquired upfront!
        {
            struct MandatoryPinEngine {
                acquires: Mutex<usize>,
                submits: Mutex<usize>,
                active_handles: Mutex<HashSet<u64>>,
                released_handles: Mutex<Vec<u64>>,
            }
            impl SpoolSubmitBackend for MandatoryPinEngine {
                fn spool_acquire_batch(
                    &self,
                    reqs: &[ffi::Ds41SpoolKeyReq],
                    _: u32,
                    _: &AtomicBool,
                ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    *self.acquires.lock().unwrap() += 1;
                    assert_eq!(reqs.len(), 2, "must acquire both unique spool keys upfront");
                    self.active_handles.lock().unwrap().insert(501);
                    Ok((
                        501,
                        vec![
                            ffi::Ds41SpoolKeyRes {
                                state: ffi::DS41_SPOOL_KEY_HIT_PINNED,
                                reserved: 0,
                                file_gen: 7,
                            };
                            reqs.len()
                        ],
                    ))
                }
                fn spool_commit_key(
                    &self,
                    _: u64,
                    _: &[u8; 32],
                    _: &[u8; 32],
                    _: u32,
                    _: &[u16],
                ) -> Result<u64, i32> {
                    unreachable!("all keys HIT_PINNED")
                }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(
                    &self,
                    _: u64,
                    _: u32,
                    _: &AtomicBool,
                    _: &mut [ffi::Ds41SpoolKeyRes],
                ) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_release_batch(&self, h: u64) {
                    assert!(self.active_handles.lock().unwrap().remove(&h));
                    self.released_handles.lock().unwrap().push(h);
                }
                fn submit_images_ex(
                    &self,
                    _: &ffi::Ds41ReqParams,
                    _: &[i32],
                    imgs: &mut [ffi::Ds41ImageRef],
                    _: &ffi::Ds41SubmitOpts,
                    _: u64,
                ) -> Result<u32, i32> {
                    *self.submits.lock().unwrap() += 1;
                    for im in imgs.iter_mut() {
                        assert_eq!(
                            im.flags,
                            ffi::DS41_IMAGE_FLAG_SPOOL,
                            "mandatory-pin engine MUST NOT receive unpinned probe!"
                        );
                        assert!(im.spool_batch_handle != 0 && im.spool_file_gen == 7);
                        im.result = ffi::DS41_IMAGE_SKIPPED;
                    }
                    Ok(1024)
                }
            }
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid)
                    .unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1.clone(), &cache, &vid)
                    .unwrap(),
            ];
            let eng = MandatoryPinEngine {
                acquires: Mutex::new(0),
                submits: Mutex::new(0),
                active_handles: Mutex::new(HashSet::new()),
                released_handles: Mutex::new(Vec::new()),
            };
            let cancelled = AtomicBool::new(false);
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let out = submit_images_spool_two_phase_with_policy(
                &eng,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy {
                    skip_unpinned_probe: true,
                },
            )
            .unwrap();
            assert_eq!(out.attempts, 1, "single pinned submit without wasted probe");
            assert_eq!(out.cached_tokens, 1024);
            assert_eq!(*eng.acquires.lock().unwrap(), 1);
            assert_eq!(*eng.submits.lock().unwrap(), 1);
            assert!(eng.active_handles.lock().unwrap().is_empty());
            assert_eq!(*eng.released_handles.lock().unwrap(), vec![501]);
            assert!(imgs.iter().all(|i| i.raw_bytes().is_empty()));
        }

        // 2. Invalid/zero spool_key forces Attempt 0 fallback rather than pinning all-zero key!
        {
            struct FallbackProbeBackend {
                saw_unpinned_probe: Mutex<bool>,
                acquires: Mutex<usize>,
            }
            impl SpoolSubmitBackend for FallbackProbeBackend {
                fn spool_acquire_batch(
                    &self,
                    _: &[ffi::Ds41SpoolKeyReq],
                    _: u32,
                    _: &AtomicBool,
                ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    *self.acquires.lock().unwrap() += 1;
                    Err(ffi::DS41_ERR_INVALID_ARG)
                }
                fn spool_commit_key(
                    &self,
                    _: u64,
                    _: &[u8; 32],
                    _: &[u8; 32],
                    _: u32,
                    _: &[u16],
                ) -> Result<u64, i32> {
                    unreachable!()
                }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(
                    &self,
                    _: u64,
                    _: u32,
                    _: &AtomicBool,
                    _: &mut [ffi::Ds41SpoolKeyRes],
                ) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_release_batch(&self, _: u64) {}
                fn submit_images_ex(
                    &self,
                    _: &ffi::Ds41ReqParams,
                    _: &[i32],
                    imgs: &mut [ffi::Ds41ImageRef],
                    _: &ffi::Ds41SubmitOpts,
                    _: u64,
                ) -> Result<u32, i32> {
                    assert_eq!(imgs[0].flags, 0);
                    *self.saw_unpinned_probe.lock().unwrap() = true;
                    imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                    Ok(77)
                }
            }
            let mut zero_img =
                crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid).unwrap();
            zero_img.release_raw();
            zero_img.source_id = [0u8; 32];
            let backend = FallbackProbeBackend {
                saw_unpinned_probe: Mutex::new(false),
                acquires: Mutex::new(0),
            };
            let cancelled = AtomicBool::new(false);
            let prompt_zero = make_vl_prompt_for_test(std::slice::from_mut(&mut zero_img));
            let out = submit_images_spool_two_phase_with_policy(
                &backend,
                &ext,
                &cache,
                &params,
                &prompt_zero,
                std::slice::from_mut(&mut zero_img),
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy {
                    skip_unpinned_probe: true,
                },
            )
            .unwrap();
            assert!(*backend.saw_unpinned_probe.lock().unwrap());
            assert_eq!(*backend.acquires.lock().unwrap(), 0);
            assert_eq!(out.cached_tokens, 77);
            assert_eq!(out.attempts, 1);
        }

        // 3. Cancellation after upfront acquire under skip_unpinned_probe aborts writers & frees pins!
        {
            struct CancelUpfrontBackend {
                cancelled: std::sync::Arc<AtomicBool>,
                aborts: Mutex<usize>,
                releases: Mutex<usize>,
            }
            impl SpoolSubmitBackend for CancelUpfrontBackend {
                fn spool_acquire_batch(
                    &self,
                    reqs: &[ffi::Ds41SpoolKeyReq],
                    _: u32,
                    _: &AtomicBool,
                ) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    self.cancelled.store(true, Ordering::Release);
                    Ok((
                        601,
                        vec![
                            ffi::Ds41SpoolKeyRes {
                                state: ffi::DS41_SPOOL_KEY_WRITER_OWNED,
                                reserved: 0,
                                file_gen: 0,
                            };
                            reqs.len()
                        ],
                    ))
                }
                fn spool_commit_key(
                    &self,
                    _: u64,
                    _: &[u8; 32],
                    _: &[u8; 32],
                    _: u32,
                    _: &[u16],
                ) -> Result<u64, i32> {
                    unreachable!()
                }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 {
                    *self.aborts.lock().unwrap() += 1;
                    ffi::DS41_OK
                }
                fn spool_wait_inflight(
                    &self,
                    _: u64,
                    _: u32,
                    _: &AtomicBool,
                    _: &mut [ffi::Ds41SpoolKeyRes],
                ) -> i32 {
                    ffi::DS41_OK
                }
                fn spool_release_batch(&self, _: u64) {
                    *self.releases.lock().unwrap() += 1;
                }
                fn submit_images_ex(
                    &self,
                    _: &ffi::Ds41ReqParams,
                    _: &[i32],
                    _: &mut [ffi::Ds41ImageRef],
                    _: &ffi::Ds41SubmitOpts,
                    _: u64,
                ) -> Result<u32, i32> {
                    unreachable!("must not probe or submit after cancel")
                }
            }
            let cancelled = std::sync::Arc::new(AtomicBool::new(false));
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw1, &cache, &vid).unwrap(),
            ];
            let b = CancelUpfrontBackend {
                cancelled: std::sync::Arc::clone(&cancelled),
                aborts: Mutex::new(0),
                releases: Mutex::new(0),
            };
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let err = submit_images_spool_two_phase_with_policy(
                &b,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy {
                    skip_unpinned_probe: true,
                },
            )
            .unwrap_err();
            assert_eq!(err, PrepareError::Cancelled);
            assert_eq!(*b.aborts.lock().unwrap(), 1);
            assert_eq!(*b.releases.lock().unwrap(), 1);
        }
    }

    /// Concurrency & bounds regression checks:
    /// - M2: Invalid spans/tokens/options fail upfront with 400 BEFORE any spool acquire or RPC.
    /// - M1: Upfront pinned submit returning `DS41_ERR_IMAGE_DATA` retains full retry budget.
    /// - H1: Mid-flight RPC failure during upfront acquire falls back once to unpinned probe for
    ///   prefix reuse, and returns 503 only if the probe also returns `DS41_ERR_IMAGE_DATA`.
    #[test]
    fn reg_prevalidate_retry_budget_and_offline_prefix_fallback() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let h = r#"{"ok":true,"model_id":"r1-h1-m1-m2"}"#;
            s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
            s.write_all(h.as_bytes()).unwrap();
            s.write_all(&0u64.to_le_bytes()).unwrap();
            // Listener drops now, though `ext` still caches `current_identity()` until probed/refreshed.
        });
        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_millis(200),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        srv.join().unwrap();

        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"r1-h1-m1-m2");
        let raw0 = vision::decode_base64(&crate::tests::png_base64(2, 2, &[21; 14])).unwrap();
        let raw1 = vision::decode_base64(&crate::tests::png_base64(3, 2, &[22; 20])).unwrap();
        let params = ffi::Ds41ReqParams {
            request_id: 3901,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            reasoning_effort: 0,
            thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);

        // 1. M2: Invalid spans/tokens/options fail BEFORE touching `spool_acquire_batch` or `submit_images_ex`.
        {
            struct NeverCalledBackend;
            impl SpoolSubmitBackend for NeverCalledBackend {
                fn spool_acquire_batch(&self, _: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    panic!("M2: invalid request must not acquire spool batch");
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                    panic!("M2: invalid request must not commit spool key");
                }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) {}
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], _: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    panic!("M2: invalid request must not submit to engine");
                }
            }
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid).unwrap(),
                crate::external_vision::resolve_or_defer_with_identity(raw1.clone(), &cache, &vid).unwrap(),
            ];
            let valid_prompt = make_vl_prompt_for_test(&mut imgs);
            // Overlapping/unsorted spans
            imgs[1].span_start = imgs[0].span_start;
            let err = submit_images_spool_two_phase_with_policy(
                &NeverCalledBackend,
                &ext,
                &cache,
                &params,
                &valid_prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap_err();
            assert!(matches!(err, PrepareError::BadRequest(_)), "{err:?}");

            // Valid spans, wrong token inside span (missing IMAGE_TOKEN_ID)
            let mut imgs2 = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid).unwrap(),
            ];
            let mut bad_tok_prompt = make_vl_prompt_for_test(&mut imgs2);
            bad_tok_prompt[imgs2[0].span_start as usize] = 42;
            let err = submit_images_spool_two_phase_with_policy(
                &NeverCalledBackend,
                &ext,
                &cache,
                &params,
                &bad_tok_prompt,
                &mut imgs2,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap_err();
            assert!(matches!(err, PrepareError::BadRequest(_)), "{err:?}");

            // Unsupported option: cache_salt_hash != 0
            let good_prompt = make_vl_prompt_for_test(&mut imgs2);
            let bad_opts = ffi::Ds41SubmitOpts { cache_salt_hash: 99, ..Default::default() };
            let err = submit_images_spool_two_phase_with_policy(
                &NeverCalledBackend,
                &ext,
                &cache,
                &params,
                &good_prompt,
                &mut imgs2,
                &bad_opts,
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap_err();
            assert!(matches!(err, PrepareError::BadRequest(_)), "{err:?}");
        }

        // 2. M1: Upfront pinned submit returning DS41_ERR_IMAGE_DATA twice still gets full 2 retries (3 submits)!
        {
            struct RetryPinnedBackend {
                acquires: Mutex<usize>,
                submits: Mutex<usize>,
            }
            impl SpoolSubmitBackend for RetryPinnedBackend {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    let mut acq = self.acquires.lock().unwrap();
                    *acq += 1;
                    let h = *acq as u64;
                    Ok((
                        h,
                        vec![ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_HIT_PINNED, reserved: 0, file_gen: h * 10 }; reqs.len()],
                    ))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) {}
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    let mut n = self.submits.lock().unwrap();
                    *n += 1;
                    assert_eq!(imgs[0].flags, ffi::DS41_IMAGE_FLAG_SPOOL);
                    if *n <= MAX_SUBMIT_IMAGE_DATA_RETRIES {
                        imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                        return Err(ffi::DS41_ERR_IMAGE_DATA);
                    }
                    imgs[0].result = ffi::DS41_IMAGE_SPOOLED;
                    Ok(512)
                }
            }
            let mut imgs = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid).unwrap(),
            ];
            let prompt = make_vl_prompt_for_test(&mut imgs);
            let b = RetryPinnedBackend { acquires: Mutex::new(0), submits: Mutex::new(0) };
            let out = submit_images_spool_two_phase_with_policy(
                &b,
                &ext,
                &cache,
                &params,
                &prompt,
                &mut imgs,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap();
            assert_eq!(out.cached_tokens, 512);
            assert_eq!(*b.submits.lock().unwrap(), 3);
            assert_eq!(*b.acquires.lock().unwrap(), 3);
        }

        // 3. H1: Online-looking `ext` fails RPC during upfront `AcquireAll` -> aborts writer, falls back
        //    once to unpinned probe -> succeeds on prefix reuse, or returns 503 if probe returns IMAGE_DATA!
        {
            struct MidFlightOfflineFallback {
                prefix_hit: bool,
                aborts: Mutex<usize>,
                releases: Mutex<usize>,
                unpinned_probes: Mutex<usize>,
            }
            impl SpoolSubmitBackend for MidFlightOfflineFallback {
                fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                    Ok((
                        701,
                        vec![ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 }; reqs.len()],
                    ))
                }
                fn spool_commit_key(&self, _: u64, _: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> { unreachable!() }
                fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { *self.aborts.lock().unwrap() += 1; ffi::DS41_OK }
                fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
                fn spool_release_batch(&self, _: u64) { *self.releases.lock().unwrap() += 1; }
                fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                    assert_eq!(imgs[0].flags, 0, "fallback must run unpinned probe");
                    *self.unpinned_probes.lock().unwrap() += 1;
                    if self.prefix_hit {
                        imgs[0].result = ffi::DS41_IMAGE_SKIPPED;
                        Ok(256)
                    } else {
                        imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                        Err(ffi::DS41_ERR_IMAGE_DATA)
                    }
                }
            }
            // Note: `ext` still has `current_identity().is_some()` until `require_identity` probes dead socket!
            assert!(ext.current_identity().is_some());
            let mut imgs_hit = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0.clone(), &cache, &vid).unwrap(),
            ];
            let prompt_hit = make_vl_prompt_for_test(&mut imgs_hit);
            let b_hit = MidFlightOfflineFallback {
                prefix_hit: true,
                aborts: Mutex::new(0),
                releases: Mutex::new(0),
                unpinned_probes: Mutex::new(0),
            };
            let out = submit_images_spool_two_phase_with_policy(
                &b_hit,
                &ext,
                &cache,
                &params,
                &prompt_hit,
                &mut imgs_hit,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap();
            assert_eq!(out.cached_tokens, 256);
            assert_eq!(*b_hit.aborts.lock().unwrap(), 1);
            assert_eq!(*b_hit.releases.lock().unwrap(), 1);
            assert_eq!(*b_hit.unpinned_probes.lock().unwrap(), 1);

            // Now repeat with prefix_hit = false (using fresh ext with cached online identity that fails on RPC)
            let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr2 = l2.local_addr().unwrap();
            let srv2 = std::thread::spawn(move || {
                let (mut s, _) = l2.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"r1-h1-m1-m2"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            });
            let ext2 = ExternalVision::new_disconnected(
                addr2,
                std::time::Duration::from_millis(200),
                std::time::Duration::from_secs(5),
                4,
                16,
            );
            let _ = ext2.require_identity().unwrap();
            srv2.join().unwrap();

            let mut imgs_miss = vec![
                crate::external_vision::resolve_or_defer_with_identity(raw0, &cache, &vid).unwrap(),
            ];
            let prompt_miss = make_vl_prompt_for_test(&mut imgs_miss);
            let b_miss = MidFlightOfflineFallback {
                prefix_hit: false,
                aborts: Mutex::new(0),
                releases: Mutex::new(0),
                unpinned_probes: Mutex::new(0),
            };
            let err = submit_images_spool_two_phase_with_policy(
                &b_miss,
                &ext2,
                &cache,
                &params,
                &prompt_miss,
                &mut imgs_miss,
                &ffi::Ds41SubmitOpts::default(),
                5_000,
                crate::external_vision::CancelToken::from_flag(&cancelled),
                SpoolSubmitPolicy { skip_unpinned_probe: true },
            )
            .unwrap_err();
            assert!(matches!(err, PrepareError::VisionUnavailable(_)), "{err:?}");
            assert_eq!(*b_miss.aborts.lock().unwrap(), 1);
            assert_eq!(*b_miss.releases.lock().unwrap(), 1);
            assert_eq!(*b_miss.unpinned_probes.lock().unwrap(), 1);
        }
    }

    #[test]
    fn reg_partial_microbatch_commit_retry_cap_and_env_alias() {
        // LOW-01: Primary `DS41_VISION_SKIP_UNPINNED_PROBE` takes precedence over alias
        // `DS41_SKIP_UNPINNED_VISION_PROBE`, while alias still works when primary is unset/empty.
        assert!(skip_unpinned_probe_from_envs(None, None));
        assert!(!skip_unpinned_probe_from_envs(Some("0"), Some("1")));
        assert!(skip_unpinned_probe_from_envs(Some("1"), Some("0")));
        assert!(!skip_unpinned_probe_from_envs(None, Some("0")));
        assert!(!skip_unpinned_probe_from_envs(Some(""), Some("false")));
        assert!(skip_unpinned_probe_from_envs(None, Some("1")));

        // Build 9 unique images (> MAX_BATCH_IMAGES=8) so encoding splits into 2 microbatches:
        // Batch 1 commits images [0..8] into spool, Batch 2 (image 8) fails RPC!
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // 1. Initial identity probe (`ext.require_identity()` caches identity for `require_identity_with_cancel`)
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"r2-m1-m2"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 2. Microbatch 1 (8 images): succeeds
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let req = parse_json(std::str::from_utf8(&b).unwrap()).unwrap();
                let arr = req.get("images").unwrap().as_arr().unwrap();
                assert_eq!(arr.len(), crate::external_vision::MAX_BATCH_IMAGES);
                let mut metas = Vec::new();
                let mut total_bytes = 0u64;
                for item in arr {
                    let raw = vision::decode_base64(item.get("data").unwrap().as_str().unwrap()).unwrap();
                    let (w, h) = vision::image_dimensions(&raw).unwrap();
                    let gp = vision::plan_image_grid_1214(w, h).unwrap();
                    let hash = u64::from_le_bytes(crate::sha256::digest(&[&raw])[..8].try_into().unwrap());
                    total_bytes += gp.span_tokens as u64 * crate::vision_cache::FEATURE_DIM as u64 * 2;
                    metas.push(format!(
                        r#"{{"rows":{},"grid":[{},{},{},{}],"bytes":{},"hash":{}}}"#,
                        gp.span_tokens, gp.n_vit_h, gp.n_vit_w, gp.n_llm_h, gp.n_llm_w, raw.len(), hash
                    ));
                }
                let hdr = format!(r#"{{"ok":true,"model_id":"r2-m1-m2","images":[{}]}}"#, metas.join(","));
                s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
                s.write_all(hdr.as_bytes()).unwrap();
                s.write_all(&total_bytes.to_le_bytes()).unwrap();
                s.write_all(&vec![0x33u8; total_bytes as usize]).unwrap();
            }
            // 3. Microbatch 2 (1 image): fails RPC (drop socket immediately without response)
            {
                let (mut s, _) = l.accept().unwrap();
                let mut sz = [0u8; 4];
                let _ = s.read_exact(&mut sz);
                drop(s);
            }
            // Listener drops now so any unexpected extra RPC fails fast.
        });

        let ext = ExternalVision::new_disconnected(
            addr,
            std::time::Duration::from_millis(400),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid = ext.require_identity().unwrap();
        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"r2-m1-m2");

        let mut imgs: Vec<PreparedImage> = (0..9u8)
            .map(|i| {
                let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[50 + i; 14])).unwrap();
                crate::external_vision::resolve_or_defer_with_identity(raw, &cache, &vid).unwrap()
            })
            .collect();
        let prompt = make_vl_prompt_for_test(&mut imgs);
        let params = ffi::Ds41ReqParams {
            request_id: 4101,
            seed: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 8,
            reasoning_effort: 0,
            thinking_mode: 0,
        };
        let cancelled = AtomicBool::new(false);

        // M1: Batch 1 keys [0..8] are committed into spool (`committed`), Batch 2 key [8] fails RPC.
        // Unpinned probe marks ONLY image[0] (from Batch 1) as NEEDED and image[8] as SKIPPED (prefix hit).
        // Must NOT falsely return 503; must acquire image[0] as HIT_PINNED and succeed!
        struct PartialMicrobatchBackend {
            committed: Mutex<std::collections::HashSet<SourceId>>,
            acquires: Mutex<usize>,
            submits: Mutex<usize>,
            fail_all_image_data: bool,
        }
        impl SpoolSubmitBackend for PartialMicrobatchBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                let mut acq = self.acquires.lock().unwrap();
                *acq += 1;
                let h = *acq as u64;
                let committed = self.committed.lock().unwrap();
                let res = reqs
                    .iter()
                    .map(|r| {
                        if committed.contains(&r.spool_key) {
                            ffi::Ds41SpoolKeyRes {
                                state: ffi::DS41_SPOOL_KEY_HIT_PINNED,
                                reserved: 0,
                                file_gen: h * 10,
                            }
                        } else {
                            ffi::Ds41SpoolKeyRes {
                                state: ffi::DS41_SPOOL_KEY_WRITER_OWNED,
                                reserved: 0,
                                file_gen: 0,
                            }
                        }
                    })
                    .collect();
                Ok((h, res))
            }
            fn spool_commit_key(&self, _: u64, key: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                self.committed.lock().unwrap().insert(*key);
                Ok(99)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                let mut n = self.submits.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    // Unpinned probe: only image[0] (already committed in Batch 1) is NEEDED; [1..9] SKIPPED!
                    assert_eq!(imgs[0].flags, 0);
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    for img in &mut imgs[1..] {
                        img.result = ffi::DS41_IMAGE_SKIPPED;
                    }
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                if self.fail_all_image_data {
                    for img in imgs.iter_mut() {
                        img.result = ffi::DS41_IMAGE_NEEDED;
                    }
                    return Err(ffi::DS41_ERR_IMAGE_DATA);
                }
                // AcquireNeeded submit: image[0] is pinned from Batch 1's spool commit!
                assert_ne!(imgs[0].flags & ffi::DS41_IMAGE_FLAG_SPOOL, 0);
                imgs[0].result = ffi::DS41_IMAGE_SPOOLED;
                for img in &mut imgs[1..] {
                    img.result = ffi::DS41_IMAGE_SKIPPED;
                }
                Ok(1024)
            }
        }

        let b_m1 = PartialMicrobatchBackend {
            committed: Mutex::new(std::collections::HashSet::new()),
            acquires: Mutex::new(0),
            submits: Mutex::new(0),
            fail_all_image_data: false,
        };
        let out = submit_images_spool_two_phase_with_policy(
            &b_m1,
            &ext,
            &cache,
            &params,
            &prompt,
            &mut imgs,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy { skip_unpinned_probe: true },
        )
        .unwrap();
        srv.join().unwrap();
        assert_eq!(out.cached_tokens, 1024);
        assert_eq!(*b_m1.submits.lock().unwrap(), 2);
        assert_eq!(b_m1.committed.lock().unwrap().len(), 8);

        // M2: Even when entering `UnpinnedProbe` via deferred RPC fallback, the unified
        // `MAX_SUBMIT_IMAGE_DATA_RETRIES` (= 2 retries = max 3 total submits) invariant holds!
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = l2.local_addr().unwrap();
        let srv2 = std::thread::spawn(move || {
            // 1. Initial identity probe
            {
                let (mut s, _) = l2.accept().unwrap();
                let mut sz = [0u8; 4];
                s.read_exact(&mut sz).unwrap();
                let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
                s.read_exact(&mut b).unwrap();
                let h = r#"{"ok":true,"model_id":"r2-m2-cap"}"#;
                s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
                s.write_all(h.as_bytes()).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
            // 2. Microbatch 1 (8 images): succeeds; 3. Microbatch 2 (1 image): fails RPC!
            let (mut s, _) = l2.accept().unwrap();
            let mut sz = [0u8; 4];
            s.read_exact(&mut sz).unwrap();
            let mut b = vec![0u8; u32::from_le_bytes(sz) as usize];
            s.read_exact(&mut b).unwrap();
            let req = parse_json(std::str::from_utf8(&b).unwrap()).unwrap();
            let arr = req.get("images").unwrap().as_arr().unwrap();
            let mut metas = Vec::new();
            let mut total_bytes = 0u64;
            for item in arr {
                let raw = vision::decode_base64(item.get("data").unwrap().as_str().unwrap()).unwrap();
                let (w, h) = vision::image_dimensions(&raw).unwrap();
                let gp = vision::plan_image_grid_1214(w, h).unwrap();
                let hash = u64::from_le_bytes(crate::sha256::digest(&[&raw])[..8].try_into().unwrap());
                total_bytes += gp.span_tokens as u64 * crate::vision_cache::FEATURE_DIM as u64 * 2;
                metas.push(format!(
                    r#"{{"rows":{},"grid":[{},{},{},{}],"bytes":{},"hash":{}}}"#,
                    gp.span_tokens, gp.n_vit_h, gp.n_vit_w, gp.n_llm_h, gp.n_llm_w, raw.len(), hash
                ));
            }
            let hdr = format!(r#"{{"ok":true,"model_id":"r2-m2-cap","images":[{}]}}"#, metas.join(","));
            s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
            s.write_all(hdr.as_bytes()).unwrap();
            s.write_all(&total_bytes.to_le_bytes()).unwrap();
            s.write_all(&vec![0x44u8; total_bytes as usize]).unwrap();
            let (mut s2, _) = l2.accept().unwrap();
            let _ = s2.read_exact(&mut sz);
            drop(s2);
        });
        let ext2 = ExternalVision::new_disconnected(
            addr2,
            std::time::Duration::from_millis(400),
            std::time::Duration::from_secs(5),
            4,
            16,
        );
        let vid2 = ext2.require_identity().unwrap();
        let cache2 = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache2.activate(b"r2-m2-cap");
        let mut imgs2: Vec<PreparedImage> = (0..9u8)
            .map(|i| {
                let raw = vision::decode_base64(&crate::tests::png_base64(2, 2, &[70 + i; 14])).unwrap();
                crate::external_vision::resolve_or_defer_with_identity(raw, &cache2, &vid2).unwrap()
            })
            .collect();
        let prompt2 = make_vl_prompt_for_test(&mut imgs2);
        // Pre-populate cache2 for image[8] AFTER RPC failure? No, let `b_m2` keep all 9 committed
        // after AcquireNeeded/AcquireAll so submits #2 and #3 run and fail DS41_ERR_IMAGE_DATA!
        struct RetryCapDeferredBackend {
            committed: Mutex<std::collections::HashSet<SourceId>>,
            submits: Mutex<usize>,
            all_ids: Vec<SourceId>,
        }
        impl SpoolSubmitBackend for RetryCapDeferredBackend {
            fn spool_acquire_batch(&self, reqs: &[ffi::Ds41SpoolKeyReq], _: u32, _: &AtomicBool) -> Result<(u64, Vec<ffi::Ds41SpoolKeyRes>), i32> {
                let committed = self.committed.lock().unwrap();
                let res = reqs
                    .iter()
                    .map(|r| {
                        if committed.contains(&r.spool_key) {
                            ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_HIT_PINNED, reserved: 0, file_gen: 12 }
                        } else {
                            ffi::Ds41SpoolKeyRes { state: ffi::DS41_SPOOL_KEY_WRITER_OWNED, reserved: 0, file_gen: 0 }
                        }
                    })
                    .collect();
                Ok((1, res))
            }
            fn spool_commit_key(&self, _: u64, key: &[u8; 32], _: &[u8; 32], _: u32, _: &[u16]) -> Result<u64, i32> {
                self.committed.lock().unwrap().insert(*key);
                Ok(12)
            }
            fn spool_abort_key(&self, _: u64, _: &[u8; 32]) -> i32 { ffi::DS41_OK }
            fn spool_wait_inflight(&self, _: u64, _: u32, _: &AtomicBool, _: &mut [ffi::Ds41SpoolKeyRes]) -> i32 { ffi::DS41_OK }
            fn spool_release_batch(&self, _: u64) {}
            fn submit_images_ex(&self, _: &ffi::Ds41ReqParams, _: &[i32], imgs: &mut [ffi::Ds41ImageRef], _: &ffi::Ds41SubmitOpts, _: u64) -> Result<u32, i32> {
                let mut n = self.submits.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    // Unpinned probe: mark image[0] NEEDED and [1..9] SKIPPED to enter AcquireNeeded.
                    imgs[0].result = ffi::DS41_IMAGE_NEEDED;
                    for img in &mut imgs[1..] {
                        img.result = ffi::DS41_IMAGE_SKIPPED;
                    }
                    // Also mark image[8] as spooled by another concurrent worker before AcquireAll.
                    self.committed.lock().unwrap().insert(self.all_ids[8]);
                } else {
                    for img in imgs.iter_mut() {
                        img.result = ffi::DS41_IMAGE_NEEDED;
                    }
                }
                Err(ffi::DS41_ERR_IMAGE_DATA)
            }
        }
        let b_m2 = RetryCapDeferredBackend {
            committed: Mutex::new(std::collections::HashSet::new()),
            submits: Mutex::new(0),
            all_ids: imgs2.iter().map(|i| i.source_id).collect(),
        };
        let err_m2 = submit_images_spool_two_phase_with_policy(
            &b_m2,
            &ext2,
            &cache2,
            &params,
            &prompt2,
            &mut imgs2,
            &ffi::Ds41SubmitOpts::default(),
            5_000,
            crate::external_vision::CancelToken::from_flag(&cancelled),
            SpoolSubmitPolicy { skip_unpinned_probe: true },
        )
        .unwrap_err();
        srv2.join().unwrap();
        assert_eq!(err_m2, PrepareError::Engine(ffi::DS41_ERR_IMAGE_DATA));
        assert_eq!(
            *b_m2.submits.lock().unwrap(),
            MAX_SUBMIT_IMAGE_DATA_RETRIES + 1,
            "deferred fallback path must enforce max 2 retries (3 total submits)"
        );
    }
}
