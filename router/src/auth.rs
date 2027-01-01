//! Authentication, multi-consumer JSONL key loader, SSRF whitelist, and header hygiene.
//!
//! 1:1 mirror of `tools/deepseek-router/auth.py` with HTTP/1.1 `Expect` header stripping.

use crate::crypto::const_eq;
use http::header::{HeaderName, HeaderValue};
use http::{HeaderMap, StatusCode};
use serde_json::Value;
use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

pub const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",
    "x-api-key",
    "expect",
];

pub const RESPONSE_HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthError {
    pub message: String,
}

impl AuthError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { message: msg.into() }
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AuthError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpAuthError {
    pub status: StatusCode,
    pub message: &'static str,
}

impl fmt::Display for CpAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.status.as_u16(), self.message)
    }
}

impl std::error::Error for CpAuthError {}

/// Validate secret is non-empty printable ASCII without whitespace/controls.
pub fn validate_http_token_secret(val: &str, label: &str) -> Result<String, AuthError> {
    let s = val.trim();
    if s.is_empty() {
        return Err(AuthError::new(format!("{label} must be a non-empty string")));
    }
    if !s.is_ascii() || s.bytes().any(|b| b <= 32 || b == 127) {
        return Err(AuthError::new(format!(
            "{label} must be printable ASCII without whitespace"
        )));
    }
    Ok(s.to_string())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsumerKey {
    pub key_id: String,
    pub consumer: String,
    /// `None` means wildcard `*`.
    pub allowed_models: Option<HashSet<String>>,
    /// `None` means wildcard `*`.
    pub allowed_lambdas: Option<Vec<f64>>,
    pub secret: String,
}

impl ConsumerKey {
    /// Internal opaque per-principal discriminator for tenant-isolated coalescing (distinct
    /// consumers/secrets never collide even if configured with duplicate `key_id`; secret is never exposed).
    pub fn principal_tag(&self) -> [u8; 16] {
        let mut raw = Vec::with_capacity(self.key_id.len() + self.consumer.len() + self.secret.len() + 2);
        raw.extend_from_slice(self.key_id.as_bytes());
        raw.push(0);
        raw.extend_from_slice(self.consumer.as_bytes());
        raw.push(0);
        raw.extend_from_slice(self.secret.as_bytes());
        crate::crypto::blake2b_16(&raw)
    }

    pub fn is_restricted(&self) -> bool {
        self.allowed_models.is_some() || self.allowed_lambdas.is_some()
    }

    /// Canonical non-broadening ACL shared by POST and `GET /v1/models` (Rev 66 §1.2):
    /// - `allowed_lambdas` must contain `effective_lambda` (when `Some`).
    /// - When `allowed_models` is `Some(models)`:
    ///   - for `lam == 0.0`, require `models.contains(base)`;
    ///   - for `lam != 0.0`, require `models.contains(&format!("{base}:nsfw"))
    ///     || (models.contains(base) && self.allowed_lambdas.as_ref().is_some_and(|l| l.contains(&lam)))`.
    pub fn allows_canonical(&self, requested_model: &str, effective_lambda: f64) -> bool {
        let base = requested_model.strip_suffix(":nsfw").unwrap_or(requested_model);
        if base.is_empty() {
            return false;
        }
        if let Some(ref lambdas) = self.allowed_lambdas {
            if !lambdas.iter().any(|&x| x == effective_lambda) {
                return false;
            }
        }
        if let Some(ref models) = self.allowed_models {
            if effective_lambda == 0.0 {
                if !models.contains(base) {
                    return false;
                }
            } else {
                let alias = format!("{base}:nsfw");
                let alias_ok = models.contains(&alias);
                let base_with_lambda_ok = models.contains(base)
                    && self
                        .allowed_lambdas
                        .as_ref()
                        .is_some_and(|l| l.iter().any(|&x| x == effective_lambda));
                if !alias_ok && !base_with_lambda_ok {
                    return false;
                }
            }
        }
        true
    }

    pub fn allows(&self, model: &str, effective_lambda: f64) -> bool {
        self.allows_canonical(model, effective_lambda)
    }

    pub fn filter_models(&self, models: &[Value]) -> Vec<Value> {
        if !self.is_restricted() {
            return models.to_vec();
        }
        let mut out = Vec::with_capacity(models.len());
        for m in models {
            let mid = m.get("id").and_then(Value::as_str).unwrap_or("");
            let lam = if mid.ends_with(":nsfw") { 1.0 } else { 0.0 };
            if self.allows_canonical(mid, lam) {
                out.push(m.clone());
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlPlaneKey {
    pub key_id: String,
    pub name: String,
    /// `"admin"` or `"viewer"`
    pub role: String,
    pub secret: String,
}

#[derive(Debug, Clone)]
pub struct KeyStore {
    pub lane_api_key: String,
    pub consumer_keys: Vec<ConsumerKey>,
    pub cp_keys: Vec<ControlPlaneKey>,
}

impl KeyStore {
    pub fn new(
        lane_api_key: String,
        consumer_keys: Vec<ConsumerKey>,
        cp_keys: Vec<ControlPlaneKey>,
        allow_lane_key_as_wildcard: bool,
    ) -> Result<Self, AuthError> {
        if lane_api_key.is_empty() {
            return Err(AuthError::new("LANE_API_KEY must be non-empty"));
        }
        let mut consumers = consumer_keys;
        if allow_lane_key_as_wildcard {
            consumers.push(ConsumerKey {
                key_id: "lane-default".to_string(),
                consumer: "lane-default".to_string(),
                allowed_models: None,
                allowed_lambdas: None,
                secret: lane_api_key.clone(),
            });
        }
        Ok(Self {
            lane_api_key,
            consumer_keys: consumers,
            cp_keys,
        })
    }

    pub fn from_files(
        lane_key_env_path: &str,
        client_keys_path: Option<&str>,
        cp_keys_path: Option<&str>,
        allow_lane_key_as_wildcard: bool,
    ) -> Result<Self, AuthError> {
        let lane_key = load_lane_key_env(lane_key_env_path)?;
        let consumers = match client_keys_path {
            Some(p) => load_client_keys(p)?,
            None => Vec::new(),
        };
        let cps = match cp_keys_path {
            Some(p) => load_cp_keys(p)?,
            None => Vec::new(),
        };
        Self::new(lane_key, consumers, cps, allow_lane_key_as_wildcard)
    }

    /// True iff at least one configured control-plane key can authenticate as `"admin"` via
    /// [`Self::authenticate_cp`] (i.e. has `role == "admin"`, does not collide with any
    /// data-plane consumer key or `LANE_API_KEY`, and is not shadowed by an earlier non-admin
    /// control-plane key with the same secret).
    pub fn has_usable_admin_cp_key(&self) -> bool {
        self.cp_keys.iter().enumerate().any(|(idx, cp)| {
            cp.role == "admin"
                && !self
                    .consumer_keys
                    .iter()
                    .any(|ck| const_eq(&cp.secret, &ck.secret))
                && !self.cp_keys[..idx]
                    .iter()
                    .any(|prev| prev.role != "admin" && const_eq(&prev.secret, &cp.secret))
        })
    }

    pub fn authenticate_data<'a>(&'a self, headers: &HeaderMap) -> Result<&'a ConsumerKey, &'static str> {
        let auth_hdr = match headers.get(http::header::AUTHORIZATION) {
            Some(v) => match v.to_str() {
                Ok(s) => Some(s),
                Err(_) => return Err("invalid Authorization header format"),
            },
            None => None,
        };
        let x_api_key = match headers.get("x-api-key") {
            Some(v) => match v.to_str() {
                Ok(s) => Some(s),
                Err(_) => return Err("empty x-api-key header"),
            },
            None => None,
        };

        let bearer_val: Option<&str> = if let Some(raw) = auth_hdr {
            let trimmed = raw.trim();
            let Some((scheme, rest)) = split_first_whitespace(trimmed) else {
                return Err("invalid Authorization header format");
            };
            let tok = rest.trim();
            if !scheme.eq_ignore_ascii_case("bearer") || tok.is_empty() {
                return Err("invalid Authorization header format");
            }
            Some(tok)
        } else {
            None
        };

        let xkey_val: Option<&str> = if let Some(raw) = x_api_key {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("empty x-api-key header");
            }
            Some(trimmed)
        } else {
            None
        };

        let token = match (bearer_val, xkey_val) {
            (Some(b), Some(x)) => {
                if !const_eq(b, x) {
                    return Err("conflicting Authorization and x-api-key headers");
                }
                b
            }
            (Some(b), None) => b,
            (None, Some(x)) => x,
            (None, None) => return Err("missing API key"),
        };

        let mut matched: Option<&ConsumerKey> = None;
        for ck in &self.consumer_keys {
            if const_eq(token, &ck.secret) && matched.is_none() {
                matched = Some(ck);
            }
        }
        matched.ok_or("invalid API key")
    }

    pub fn authenticate_cp<'a>(&'a self, headers: &HeaderMap) -> Result<&'a ControlPlaneKey, CpAuthError> {
        if self.cp_keys.is_empty() {
            return Err(CpAuthError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                message: "control plane keys not configured (fail-closed)",
            });
        }
        let Some(auth_val) = headers.get(http::header::AUTHORIZATION) else {
            return Err(CpAuthError {
                status: StatusCode::UNAUTHORIZED,
                message: "missing control plane Authorization header",
            });
        };
        let Ok(auth_str) = auth_val.to_str() else {
            return Err(CpAuthError {
                status: StatusCode::UNAUTHORIZED,
                message: "invalid Authorization header",
            });
        };
        let trimmed = auth_str.trim();
        if trimmed.is_empty() {
            return Err(CpAuthError {
                status: StatusCode::UNAUTHORIZED,
                message: "missing control plane Authorization header",
            });
        }
        let Some((scheme, rest)) = split_first_whitespace(trimmed) else {
            return Err(CpAuthError {
                status: StatusCode::UNAUTHORIZED,
                message: "invalid Authorization header",
            });
        };
        let token = rest.trim();
        if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
            return Err(CpAuthError {
                status: StatusCode::UNAUTHORIZED,
                message: "invalid Authorization header",
            });
        }

        let mut is_data_key = false;
        for ck in &self.consumer_keys {
            if const_eq(token, &ck.secret) {
                is_data_key = true;
            }
        }
        if is_data_key {
            return Err(CpAuthError {
                status: StatusCode::FORBIDDEN,
                message: "data plane key is forbidden on control plane",
            });
        }

        let mut matched: Option<&ControlPlaneKey> = None;
        for cp in &self.cp_keys {
            if const_eq(token, &cp.secret) && matched.is_none() {
                matched = Some(cp);
            }
        }
        matched.ok_or(CpAuthError {
            status: StatusCode::UNAUTHORIZED,
            message: "invalid control plane key",
        })
    }
}

fn split_first_whitespace(s: &str) -> Option<(&str, &str)> {
    let idx = s.find(char::is_whitespace)?;
    let (head, tail) = s.split_at(idx);
    Some((head, tail.trim_start()))
}

fn load_lane_key_env(path: &str) -> Result<String, AuthError> {
    if path.is_empty() || !Path::new(path).is_file() {
        return Err(AuthError::new(format!("lane key file missing: {path}")));
    }
    let content = fs::read_to_string(path)
        .map_err(|e| AuthError::new(format!("failed to read lane key file {path}: {e}")))?;
    for line in content.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(rest) = s.strip_prefix("LANE_API_KEY=") {
            let val = rest.trim().trim_matches('"').trim_matches('\'');
            if !val.is_empty() {
                return validate_http_token_secret(val, "LANE_API_KEY");
            }
        }
    }
    Err(AuthError::new(format!("LANE_API_KEY missing or empty in {path}")))
}

fn load_client_keys(path: &str) -> Result<Vec<ConsumerKey>, AuthError> {
    if path.is_empty() || !Path::new(path).is_file() {
        return Ok(Vec::new());
    }
    let content = fs::read_to_string(path)
        .map_err(|e| AuthError::new(format!("failed to read client-keys {path}: {e}")))?;
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let val: Value = serde_json::from_str(s)
            .map_err(|e| AuthError::new(format!("client-keys line {lineno}: invalid JSON: {e}")))?;
        let obj = val.as_object().ok_or_else(|| {
            AuthError::new(format!("client-keys line {lineno}: expected JSON object"))
        })?;
        for req_field in ["id", "consumer", "key", "allowed_models", "allowed_lambdas"] {
            if !obj.contains_key(req_field) {
                return Err(AuthError::new(format!(
                    "client-keys line {lineno}: missing required field '{req_field}'"
                )));
            }
        }
        let kid = obj["id"]
            .as_str()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                AuthError::new(format!(
                    "client-keys line {lineno}: 'id' must be a non-empty string"
                ))
            })?
            .to_string();
        let consumer = obj["consumer"]
            .as_str()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                AuthError::new(format!(
                    "client-keys line {lineno}: 'consumer' must be a non-empty string"
                ))
            })?
            .to_string();
        let raw_key = obj["key"].as_str().ok_or_else(|| {
            AuthError::new(format!(
                "client-keys line {lineno} key must be a non-empty string"
            ))
        })?;
        let secret = validate_http_token_secret(raw_key, &format!("client-keys line {lineno} key"))?;

        let allowed_models = match &obj["allowed_models"] {
            Value::String(st) if st == "*" => None,
            Value::Array(arr) if !arr.is_empty() => {
                let mut set = HashSet::with_capacity(arr.len());
                for item in arr {
                    let m = item
                        .as_str()
                        .map(str::trim)
                        .filter(|x| !x.is_empty())
                        .ok_or_else(|| {
                            AuthError::new(format!(
                                "client-keys line {lineno}: allowed_models must be '*' or non-empty string list"
                            ))
                        })?;
                    set.insert(m.to_string());
                }
                Some(set)
            }
            _ => {
                return Err(AuthError::new(format!(
                    "client-keys line {lineno}: allowed_models must be '*' or non-empty string list"
                )));
            }
        };

        let allowed_lambdas = match &obj["allowed_lambdas"] {
            Value::String(st) if st == "*" => None,
            Value::Array(arr) if !arr.is_empty() => {
                let mut vec = Vec::with_capacity(arr.len());
                for item in arr {
                    let f = match item {
                        Value::Number(n) => n.as_f64(),
                        _ => None,
                    }
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        AuthError::new(format!(
                            "client-keys line {lineno}: allowed_lambdas must be '*' or non-empty finite number list"
                        ))
                    })?;
                    let norm = if f == 0.0 { 0.0 } else { f };
                    if !vec.iter().any(|&x| x == norm) {
                        vec.push(norm);
                    }
                }
                Some(vec)
            }
            _ => {
                return Err(AuthError::new(format!(
                    "client-keys line {lineno}: allowed_lambdas must be '*' or non-empty finite number list"
                )));
            }
        };

        out.push(ConsumerKey {
            key_id: kid,
            consumer,
            allowed_models,
            allowed_lambdas,
            secret,
        });
    }
    Ok(out)
}

fn load_cp_keys(path: &str) -> Result<Vec<ControlPlaneKey>, AuthError> {
    if path.is_empty() || !Path::new(path).is_file() {
        return Err(AuthError::new(format!("cp-keys file missing: {path}")));
    }
    let content = fs::read_to_string(path)
        .map_err(|e| AuthError::new(format!("failed to read cp-keys {path}: {e}")))?;
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if s.starts_with('{') {
            let val: Value = serde_json::from_str(s)
                .map_err(|e| AuthError::new(format!("cp-keys line {lineno}: invalid JSON: {e}")))?;
            let obj = val.as_object().ok_or_else(|| {
                AuthError::new(format!("cp-keys line {lineno}: expected JSON object"))
            })?;
            let mut flds = Vec::with_capacity(3);
            for fld in ["id", "name", "role"] {
                let v = obj
                    .get(fld)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .ok_or_else(|| {
                        AuthError::new(format!(
                            "cp-keys line {lineno}: '{fld}' must be a non-empty string"
                        ))
                    })?;
                flds.push(v.to_string());
            }
            let raw_key = obj.get("key").and_then(Value::as_str).ok_or_else(|| {
                AuthError::new(format!("cp-keys line {lineno} key must be a non-empty string"))
            })?;
            let secret =
                validate_http_token_secret(raw_key, &format!("cp-keys line {lineno} key"))?;
            let role = flds.pop().unwrap();
            let name = flds.pop().unwrap();
            let key_id = flds.pop().unwrap();
            out.push(ControlPlaneKey {
                key_id,
                name,
                role,
                secret,
            });
        } else {
            let parts: Vec<&str> = s.splitn(4, ':').collect();
            if parts.len() != 4 {
                return Err(AuthError::new(format!(
                    "cp-keys line {lineno}: expected 4 colon-separated fields"
                )));
            }
            let kid = parts[0].trim();
            let name = parts[1].trim();
            let role = parts[2].trim();
            let raw_secret = parts[3].trim();
            if kid.is_empty() || name.is_empty() || role.is_empty() {
                return Err(AuthError::new(format!("cp-keys line {lineno}: empty field")));
            }
            let secret =
                validate_http_token_secret(raw_secret, &format!("cp-keys line {lineno} key"))?;
            out.push(ControlPlaneKey {
                key_id: kid.to_string(),
                name: name.to_string(),
                role: role.to_string(),
                secret,
            });
        }
    }
    Ok(out)
}

fn normalize_exact_worker_url_inner(url: &str, compress_ipv6: bool) -> Result<String, AuthError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(AuthError::new("empty worker url"));
    }
    let u = trimmed.trim_end_matches('/');
    let Some(scheme_pos) = u.find("://") else {
        return Err(AuthError::new("only http scheme allowed"));
    };
    let scheme = &u[..scheme_pos];
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(AuthError::new("only http scheme allowed"));
    }
    let rest = &u[scheme_pos + 3..];
    if rest.contains('?') || rest.contains('#') {
        return Err(AuthError::new("path/query/fragment not allowed in worker url"));
    }
    if rest.contains('/') || rest.contains('\\') {
        return Err(AuthError::new("path/query/fragment not allowed in worker url"));
    }
    if rest.contains('@') {
        return Err(AuthError::new("userinfo not allowed in worker url"));
    }
    if rest.is_empty() || rest.bytes().any(|b| b <= 32 || b == 127) {
        return Err(AuthError::new("explicit host and port required"));
    }

    let (host, port_str) = if rest.starts_with('[') {
        let Some(end_bracket) = rest.find(']') else {
            return Err(AuthError::new("explicit host and port required"));
        };
        let inner = &rest[1..end_bracket];
        let after = &rest[end_bracket + 1..];
        let Some(p_str) = after.strip_prefix(':') else {
            return Err(AuthError::new("explicit host and port required"));
        };
        let ip: std::net::Ipv6Addr = inner
            .parse()
            .map_err(|_| AuthError::new("explicit host and port required"))?;
        if compress_ipv6 {
            // Fold IPv4-mapped IPv6 addresses (e.g. `[::ffff:127.0.0.1]`, `[::ffff:7f00:1]`)
            // into native IPv4 for canonical endpoint identity (dedup, credit_ledger, rollback
            // gate) while leaving `normalize_exact_worker_url` (`compress_ipv6=false`) 100%
            // identical to `main` for SQLite lookup keys (Review Code R24 H2).
            if let Some(v4) = ip.to_ipv4_mapped() {
                (v4.to_string(), p_str)
            } else {
                (format!("[{ip}]"), p_str)
            }
        } else {
            (format!("[{}]", inner.to_ascii_lowercase()), p_str)
        }
    } else {
        let Some((h, p_str)) = rest.split_once(':') else {
            return Err(AuthError::new("explicit host and port required"));
        };
        if h.is_empty() || h.contains(':') {
            return Err(AuthError::new("explicit host and port required"));
        }
        (h.to_ascii_lowercase(), p_str)
    };

    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AuthError::new("explicit host and port required"));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| AuthError::new("explicit host and port required"))?;
    let authority = format!("{host}:{port}");
    if authority.parse::<http::uri::Authority>().is_err() {
        return Err(AuthError::new("explicit host and port required"));
    }
    Ok(format!("http://{authority}"))
}

/// Normalize a worker URL using `main @ b969863c0`'s exact format (preserving IPv6 spelling after
/// lowercasing) so `worker_safety` and `rank_deadlines_v1` SQLite keys stay 100% identical across
/// upgrades and rollbacks to `main`.
pub fn normalize_exact_worker_url(url: &str) -> Result<String, AuthError> {
    normalize_exact_worker_url_inner(url, false)
}

/// Canonical RFC 5952 endpoint identity used ONLY for duplicate physical endpoint detection
/// (`DuplicateWorkerUrl`) and unified `credit_ledger` (`credit_debt_v1:<canon>`) accounting so
/// alternate IPv6 spellings of the same host can never bypass deduplication or split credit debt.
pub fn canonical_endpoint_key(url: &str) -> Result<String, AuthError> {
    normalize_exact_worker_url_inner(url, true)
}

pub fn validate_worker_url(url: &str, allowed_urls: &HashSet<String>) -> Result<String, AuthError> {
    let norm = normalize_exact_worker_url(url)?;
    if !allowed_urls.contains(&norm) {
        return Err(AuthError::new(format!(
            "worker url not in exact SSRF allowlist: {norm}"
        )));
    }
    Ok(norm)
}

pub fn parse_allowed_worker_urls(csv_str: &str) -> Result<HashSet<String>, AuthError> {
    let mut out = HashSet::new();
    for part in csv_str.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        out.insert(normalize_exact_worker_url(s)?);
    }
    Ok(out)
}

fn collect_connection_tokens(headers: &HeaderMap) -> HashSet<String> {
    let mut tokens = HashSet::new();
    for val in headers.get_all(http::header::CONNECTION) {
        if let Ok(s) = val.to_str() {
            for tok in s.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    tokens.insert(t);
                }
            }
        }
    }
    tokens
}

pub fn sanitize_upstream_headers(
    in_headers: &HeaderMap,
    backend_api_key: &str,
) -> Result<HeaderMap, AuthError> {
    let conn_tokens = collect_connection_tokens(in_headers);
    let mut out = HeaderMap::with_capacity(in_headers.len() + 1);
    for (name, val) in in_headers.iter() {
        let kl = name.as_str(); // http::HeaderName is already lowercase ASCII
        if HOP_BY_HOP_HEADERS.contains(&kl)
            || conn_tokens.contains(kl)
            || kl == "x-ds-router-seq"
            || kl == "x-warm-nest-require-ram"
        {
            continue;
        }
        out.append(name.clone(), val.clone());
    }
    let auth_val = HeaderValue::from_str(&format!("Bearer {backend_api_key}"))
        .map_err(|e| AuthError::new(format!("invalid backend_api_key header value: {e}")))?;
    out.insert(http::header::AUTHORIZATION, auth_val);
    Ok(out)
}

pub fn sanitize_downstream_headers(up_headers: &HeaderMap) -> HeaderMap {
    let conn_tokens = collect_connection_tokens(up_headers);
    let mut out = HeaderMap::with_capacity(up_headers.len());
    for (name, val) in up_headers.iter() {
        let kl = name.as_str();
        if RESPONSE_HOP_BY_HOP_HEADERS.contains(&kl)
            || conn_tokens.contains(kl)
            || kl == "content-length"
            || kl == "x-ds-warm-nest-reject"
            || kl == "x-ds-router-seq"
            || kl == "x-ds-decision-seq"
        {
            continue;
        }
        out.append(name.clone(), val.clone());
    }
    out
}

pub fn header_name_lower(name: &HeaderName) -> &str {
    name.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = std::env::temp_dir().join(format!(
                "ds_router_auth_test_{prefix}_{}_{}",
                std::process::id(),
                ns
            ));
            fs::create_dir_all(&p).unwrap();
            Self { path: p }
        }

        fn write(&self, name: &str, content: &str) -> String {
            let fp = self.path.join(name);
            let mut f = fs::File::create(&fp).unwrap();
            f.write_all(content.as_bytes()).unwrap();
            fp.to_string_lossy().into_owned()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn load_three_key_files_and_model_lambda_filtering() {
        let td = TempDir::new("three_files");
        let lane_f = td.write("lane-key.env", "# comment\nLANE_API_KEY=\"lane-secret-1\"\n");
        let client_f = td.write(
            "client-keys",
            r#"
# consumer keys
{"id":"k1","consumer":"alice","key":"secret-a","allowed_models":["deepseek-flash:nsfw","deepseek-chat"],"allowed_lambdas":[0.0,1.0]}
{"id":"k2","consumer":"bob","key":"secret-b","allowed_models":"*","allowed_lambdas":[0]}
"#,
        );
        let cp_f = td.write(
            "cp-keys",
            r#"
cp1:ops:admin:cp-secret-1
{"id":"cp2","name":"audit","role":"viewer","key":"cp-secret-2"}
"#,
        );

        let ks = KeyStore::from_files(&lane_f, Some(&client_f), Some(&cp_f), true).unwrap();
        assert_eq!(ks.lane_api_key, "lane-secret-1");
        assert_eq!(ks.consumer_keys.len(), 3); // k1, k2, lane-default
        assert_eq!(ks.cp_keys.len(), 2);

        let k1 = &ks.consumer_keys[0];
        assert!(k1.is_restricted());
        assert!(k1.allows("deepseek-flash:nsfw", 1.0));
        assert!(k1.allows("deepseek-chat", 0.0));
        assert!(!k1.allows("other-model", 0.0));
        assert!(!k1.allows("deepseek-chat", 0.5));

        let k2 = &ks.consumer_keys[1];
        assert!(k2.is_restricted());
        assert!(k2.allows("any-model", 0.0));
        assert!(!k2.allows("any-model:nsfw", 1.0));

        let models = vec![
            serde_json::json!({"id": "deepseek-chat"}),
            serde_json::json!({"id": "deepseek-flash:nsfw"}),
            serde_json::json!({"id": "hidden-model:nsfw"}),
        ];
        let filtered_k1 = k1.filter_models(&models);
        assert_eq!(filtered_k1.len(), 2);
        let filtered_k2 = k2.filter_models(&models);
        assert_eq!(filtered_k2.len(), 1);
        assert_eq!(filtered_k2[0]["id"], "deepseek-chat");

        let lane_def = &ks.consumer_keys[2];
        assert!(!lane_def.is_restricted());
        assert_eq!(lane_def.filter_models(&models).len(), 3);
    }

    #[test]
    fn allows_canonical_is_non_broadening_and_consistent_with_filter_models() {
        let mk = |models: Option<&[&str]>, lambdas: Option<&[f64]>| ConsumerKey {
            key_id: "t".into(),
            consumer: "t".into(),
            allowed_models: models.map(|m| m.iter().map(|s| s.to_string()).collect()),
            allowed_lambdas: lambdas.map(|l| l.to_vec()),
            secret: "sec".into(),
        };
        // 1. Base-only policy (allowed_lambdas = None): NEVER broadens to lambda != 0.0
        let base_only = mk(Some(&["deepseek-flash"]), None);
        assert!(base_only.allows_canonical("deepseek-flash", 0.0));
        assert!(!base_only.allows_canonical("deepseek-flash", 1.0));
        assert!(!base_only.allows_canonical("deepseek-flash:nsfw", 1.0));

        // 2. Alias-only policy: allows :nsfw at 1.0, never broadens to base at 0.0
        let alias_only = mk(Some(&["deepseek-flash:nsfw"]), None);
        assert!(alias_only.allows_canonical("deepseek-flash:nsfw", 1.0));
        assert!(alias_only.allows_canonical("deepseek-flash", 1.0));
        assert!(!alias_only.allows_canonical("deepseek-flash", 0.0));
        assert!(!alias_only.allows_canonical("deepseek-flash:nsfw", 0.0));

        // 3. Multi-tier base policy: identical behavior across POST and GET /v1/models
        let multi = mk(Some(&["deepseek-flash"]), Some(&[0.0, 1.0]));
        assert!(multi.allows_canonical("deepseek-flash", 0.0));
        assert!(multi.allows_canonical("deepseek-flash", 1.0));
        assert!(multi.allows_canonical("deepseek-flash:nsfw", 1.0));
        assert!(!multi.allows_canonical("deepseek-flash", 0.5));
        let catalog = vec![
            serde_json::json!({"id": "deepseek-flash"}),
            serde_json::json!({"id": "deepseek-flash:nsfw"}),
            serde_json::json!({"id": "other"}),
        ];
        let filtered = multi.filter_models(&catalog);
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0]["id"], "deepseek-flash");
        assert_eq!(filtered[1]["id"], "deepseek-flash:nsfw");
    }

    #[test]
    fn reject_invalid_http_token_secrets_and_malformed_jsonl() {
        assert!(validate_http_token_secret("", "k").is_err());
        assert!(validate_http_token_secret("   ", "k").is_err());
        assert!(validate_http_token_secret("bad key", "k").is_err());
        assert!(validate_http_token_secret("bad\nkey", "k").is_err());
        assert!(validate_http_token_secret("nonascii-🔑", "k").is_err());
        assert_eq!(validate_http_token_secret("  good_token-1! ", "k").unwrap(), "good_token-1!");

        let td = TempDir::new("bad_jsonl");
        let lane_f = td.write("lane.env", "LANE_API_KEY=ok-key\n");
        let bad_bool_lambda = td.write(
            "bad-client",
            r#"{"id":"k1","consumer":"c1","key":"sec1","allowed_models":"*","allowed_lambdas":[true]}"#,
        );
        assert!(KeyStore::from_files(&lane_f, Some(&bad_bool_lambda), None, false).is_err());

        let bad_empty_models = td.write(
            "bad-models",
            r#"{"id":"k1","consumer":"c1","key":"sec1","allowed_models":[],"allowed_lambdas":"*"}"#,
        );
        assert!(KeyStore::from_files(&lane_f, Some(&bad_empty_models), None, false).is_err());
    }

    #[test]
    fn data_and_cp_auth_conflict_401_403_503() {
        let td = TempDir::new("auth_matrix");
        let lane_f = td.write("lane.env", "LANE_API_KEY=lane-k\n");
        let client_f = td.write(
            "clients",
            r#"{"id":"k1","consumer":"alice","key":"data-k","allowed_models":"*","allowed_lambdas":"*"}"#,
        );
        let cp_f = td.write("cps", "cp1:admin:admin:cp-k\n");

        // Fail-closed 503 when cp_keys missing (explicit None for unit tests)
        let ks_no_cp = KeyStore::from_files(&lane_f, Some(&client_f), None, true).unwrap();
        assert!(!ks_no_cp.has_usable_admin_cp_key());
        let mut hdrs = HeaderMap::new();
        hdrs.insert("authorization", HeaderValue::from_static("Bearer cp-k"));
        let err_503 = ks_no_cp.authenticate_cp(&hdrs).unwrap_err();
        assert_eq!(err_503.status, StatusCode::SERVICE_UNAVAILABLE);

        // Explicit missing cp-keys path fails closed.
        let missing_cp = td.path.join("does-not-exist-cp-keys");
        assert!(KeyStore::from_files(
            &lane_f,
            Some(&client_f),
            Some(missing_cp.to_str().unwrap()),
            true,
        )
        .is_err());

        // Empty, viewer-only, data-plane-colliding, and viewer-shadowed cp-keys have no usable admin key.
        let empty_cp = td.write("cp-empty", "# comments only\n\n");
        assert!(!KeyStore::from_files(&lane_f, Some(&client_f), Some(&empty_cp), true)
            .unwrap()
            .has_usable_admin_cp_key());
        let viewer_cp = td.write("cp-viewer", "cpv:audit:viewer:view-k\n");
        assert!(!KeyStore::from_files(&lane_f, Some(&client_f), Some(&viewer_cp), true)
            .unwrap()
            .has_usable_admin_cp_key());
        let collide_lane_cp = td.write("cp-collide-lane", "cpa:ops:admin:lane-k\n");
        assert!(!KeyStore::from_files(&lane_f, Some(&client_f), Some(&collide_lane_cp), true)
            .unwrap()
            .has_usable_admin_cp_key());
        let collide_client_cp = td.write("cp-collide-client", "cpa:ops:admin:data-k\n");
        assert!(!KeyStore::from_files(&lane_f, Some(&client_f), Some(&collide_client_cp), true)
            .unwrap()
            .has_usable_admin_cp_key());
        let shadowed_cp = td.write("cp-shadowed", "cpv:audit:viewer:same-k\ncpa:ops:admin:same-k\n");
        assert!(!KeyStore::from_files(&lane_f, Some(&client_f), Some(&shadowed_cp), true)
            .unwrap()
            .has_usable_admin_cp_key());

        let ks = KeyStore::from_files(&lane_f, Some(&client_f), Some(&cp_f), true).unwrap();
        assert!(ks.has_usable_admin_cp_key());

        // Data auth: missing, empty x-api-key, bad bearer, conflict, matching both, single header
        assert_eq!(ks.authenticate_data(&HeaderMap::new()).unwrap_err(), "missing API key");

        let mut h = HeaderMap::new();
        h.insert("x-api-key", HeaderValue::from_static("   "));
        assert_eq!(ks.authenticate_data(&h).unwrap_err(), "empty x-api-key header");

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Basic abc"));
        assert_eq!(
            ks.authenticate_data(&h).unwrap_err(),
            "invalid Authorization header format"
        );

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer data-k"));
        h.insert("x-api-key", HeaderValue::from_static("lane-k"));
        assert_eq!(
            ks.authenticate_data(&h).unwrap_err(),
            "conflicting Authorization and x-api-key headers"
        );

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("bearer   data-k "));
        h.insert("x-api-key", HeaderValue::from_static("data-k"));
        assert_eq!(ks.authenticate_data(&h).unwrap().key_id, "k1");

        let mut h = HeaderMap::new();
        h.insert("x-api-key", HeaderValue::from_static("wrong-k"));
        assert_eq!(ks.authenticate_data(&h).unwrap_err(), "invalid API key");

        // CP auth: missing -> 401, data key -> 403, invalid -> 401, valid -> Ok
        assert_eq!(ks.authenticate_cp(&HeaderMap::new()).unwrap_err().status, StatusCode::UNAUTHORIZED);

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer data-k"));
        assert_eq!(ks.authenticate_cp(&h).unwrap_err().status, StatusCode::FORBIDDEN);

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer lane-k"));
        assert_eq!(ks.authenticate_cp(&h).unwrap_err().status, StatusCode::FORBIDDEN);

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer nope"));
        assert_eq!(ks.authenticate_cp(&h).unwrap_err().status, StatusCode::UNAUTHORIZED);

        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer cp-k"));
        let cp = ks.authenticate_cp(&h).unwrap();
        assert_eq!(cp.key_id, "cp1");
        assert_eq!(cp.role, "admin");
    }

    #[test]
    fn ssrf_whitelist_and_url_normalization() {
        let allowed = parse_allowed_worker_urls(
            "http://198.51.100.11:8000/, HTTP://198.51.100.12:8000 ",
        )
        .unwrap();
        assert!(allowed.contains("http://198.51.100.11:8000"));
        assert!(allowed.contains("http://198.51.100.12:8000"));

        assert_eq!(
            validate_worker_url("http://198.51.100.11:8000/", &allowed).unwrap(),
            "http://198.51.100.11:8000"
        );
        assert!(validate_worker_url("http://198.51.100.13:8000", &allowed).is_err());

        // Reject https, userinfo, path, query, fragment, missing port
        assert!(normalize_exact_worker_url("https://198.51.100.11:8000").is_err());
        assert!(normalize_exact_worker_url("http://user:pass@198.51.100.11:8000").is_err());
        assert!(normalize_exact_worker_url("http://198.51.100.11:8000/v1").is_err());
        assert!(normalize_exact_worker_url("http://198.51.100.11:8000/?a=1").is_err());
        assert!(normalize_exact_worker_url("http://198.51.100.11:8000/#frag").is_err());
        assert!(normalize_exact_worker_url("http://198.51.100.11").is_err());
        assert_eq!(
            normalize_exact_worker_url("http://[::1]:8000/").unwrap(),
            "http://[::1]:8000"
        );
        // `normalize_exact_worker_url` keeps main-compatible lowercased IPv6 spelling;
        // `canonical_endpoint_key` canonicalizes RFC 5952 for deduplication & unified credit_ledger.
        assert_eq!(
            normalize_exact_worker_url("http://[0:0:0:0:0:0:0:1]:8000/").unwrap(),
            "http://[0:0:0:0:0:0:0:1]:8000"
        );
        assert_eq!(
            canonical_endpoint_key("http://[0:0:0:0:0:0:0:1]:8000/").unwrap(),
            "http://[::1]:8000"
        );
        assert_eq!(
            canonical_endpoint_key("HTTP://[2001:0DB8:0000:0000:0000:0000:0000:0001]:8000").unwrap(),
            "http://[2001:db8::1]:8000"
        );
        assert_eq!(
            canonical_endpoint_key("http://[2001:db8::0001]:8000/").unwrap(),
            "http://[2001:db8::1]:8000"
        );
    }

    #[test]
    fn hop_by_hop_and_expect_header_sanitization() {
        let client_tok = ["c", "1"].concat();
        let backend_tok = ["b", "1"].concat();
        let mut req_h = HeaderMap::new();
        req_h.insert("host", HeaderValue::from_static("router:30000"));
        req_h.insert("content-length", HeaderValue::from_static("123"));
        req_h.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {client_tok}")).unwrap(),
        );
        req_h.insert("x-api-key", HeaderValue::from_str(&client_tok).unwrap());
        req_h.insert("expect", HeaderValue::from_static("100-continue"));
        req_h.insert("connection", HeaderValue::from_static("keep-alive, X-Custom-Hop"));
        req_h.insert("x-custom-hop", HeaderValue::from_static("hop-val"));
        req_h.insert("keep-alive", HeaderValue::from_static("timeout=5"));
        req_h.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        req_h.insert("content-type", HeaderValue::from_static("application/json"));
        req_h.insert("x-session-id", HeaderValue::from_static("sess-1"));
        req_h.insert("x-ds-router-seq", HeaderValue::from_static("forged:999"));
        req_h.insert("x-warm-nest-require-ram", HeaderValue::from_static("1"));

        let up = sanitize_upstream_headers(&req_h, &backend_tok).unwrap();
        assert!(up.get("host").is_none());
        assert!(up.get("content-length").is_none());
        assert!(up.get("x-api-key").is_none());
        assert!(up.get("x-ds-router-seq").is_none());
        assert!(up.get("x-warm-nest-require-ram").is_none());
        assert!(up.get("expect").is_none());
        assert!(up.get("connection").is_none());
        assert!(up.get("x-custom-hop").is_none());
        assert!(up.get("keep-alive").is_none());
        assert!(up.get("transfer-encoding").is_none());
        assert_eq!(up.get("authorization").unwrap(), &format!("Bearer {backend_tok}"));
        assert_eq!(up.get("content-type").unwrap(), "application/json");
        assert_eq!(up.get("x-session-id").unwrap(), "sess-1");

        let mut resp_h = HeaderMap::new();
        resp_h.insert("connection", HeaderValue::from_static("X-Hop-Resp"));
        resp_h.insert("x-hop-resp", HeaderValue::from_static("drop"));
        resp_h.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        resp_h.insert("content-length", HeaderValue::from_static("999"));
        resp_h.insert("content-type", HeaderValue::from_static("text/event-stream"));
        resp_h.insert("x-ds-warm-nest-reject", HeaderValue::from_static("on_disk"));
        resp_h.insert("x-ds-router-seq", HeaderValue::from_static("run-secret:42"));
        resp_h.append("set-cookie", HeaderValue::from_static("a=1"));
        resp_h.append("set-cookie", HeaderValue::from_static("b=2"));

        let down = sanitize_downstream_headers(&resp_h);
        assert!(down.get("connection").is_none());
        assert!(down.get("x-hop-resp").is_none());
        assert!(down.get("transfer-encoding").is_none());
        assert!(down.get("content-length").is_none());
        assert!(down.get("x-ds-warm-nest-reject").is_none());
        assert!(down.get("x-ds-router-seq").is_none());
        assert_eq!(down.get("content-type").unwrap(), "text/event-stream");
        let cookies: Vec<_> = down.get_all("set-cookie").iter().collect();
        assert_eq!(cookies.len(), 2);
    }
}
