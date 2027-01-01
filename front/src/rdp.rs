//! `--rdp <file>`: a refusal-ablation direction file, applied per request by the engine. The engine reads and
//! checks the file; this side only hands the switches over in `DS41_RDP`, checks what the engine reports, exits
//! 78 on a configuration error and picks the tier from the model name (`<model>:nsfw`).
use crate::{
    anthropic_invalid_error, ffi, sampling_error, JsonVal, ModelCatalog, ResolvedModel, DEFAULT_ANTHROPIC_MODEL_ID,
    DEFAULT_MODEL_ID,
};
use std::{
    env,
    ffi::{OsStr, OsString},
    fs::{self, Metadata, OpenOptions},
    io,
    os::unix::{
        ffi::OsStrExt,
        fs::{FileExt, MetadataExt, OpenOptionsExt},
    },
    path::Path,
};

pub const EX_CONFIG: i32 = 78;
pub const ALIAS: &str = ":nsfw";
pub const MAX_MODEL_NAME_BYTES: usize = 256;
const BAD_SWITCH: &str = "rdp_config_error err=bad_switch ranks=0 flags=-\n";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cli {
    pub files: Vec<String>,
    pub bad_switch: bool,
    pub parts: Option<String>,
    pub audit: bool,
    pub fatal_file: Option<String>,
}

// Consume only RDP arguments. A missing value must leave the next flag (especially
// --rank or --peers) available so a malformed rank can still join startup.
pub fn parse_cli_arg(arg: &str, next: Option<&str>, cli: &mut Cli) -> usize {
    let (key, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
    match key {
        "--rdp" | "--rdp-parts" | "--fatal-file" => {}
        _ if key.starts_with("--rdp-") => {
            let extra_value = inline.is_none() && next.is_some_and(|v| !v.starts_with("--"));
            cli.bad_switch |= key != "--rdp-audit" || cli.audit || inline.is_some() || extra_value;
            cli.audit |= key == "--rdp-audit";
            return 1 + usize::from(extra_value);
        }
        _ => return 0,
    }
    let Some(value) = inline.or_else(|| next.filter(|v| !v.starts_with("--"))) else {
        cli.bad_switch = true;
        return 1;
    };
    let invalid = value.is_empty() || value.starts_with("--") || value.chars().any(char::is_control);
    cli.bad_switch |= invalid;
    match key {
        "--rdp" => {
            cli.bad_switch |= !cli.files.is_empty() || value.contains(',');
            cli.files.push(value.into());
        }
        "--rdp-parts" => {
            cli.bad_switch |= cli.parts.is_some() || !matches!(value, "attn" | "attn+ffn");
            cli.parts = Some(value.into());
        }
        _ if !invalid => {
            cli.bad_switch |= cli.fatal_file.is_some();
            cli.fatal_file.get_or_insert_with(|| value.into());
        }
        _ => {}
    }
    if inline.is_some() {
        1
    } else {
        2
    }
}

// O_NOFOLLOW differs between Linux arm64, Linux x86-64 and Darwin. The frontend
// builds offline without libc bindings.
#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x100;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x4;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;

fn aliases_input(path: &Path, target: Option<&Metadata>, input: &Path) -> bool {
    input == path
        || target.is_some_and(|t| fs::metadata(input).is_ok_and(|i| (i.dev(), i.ino()) == (t.dev(), t.ino())))
}

fn aliases_env(path: &Path, target: Option<&Metadata>, raw: &OsStr) -> bool {
    raw.as_bytes()
        .split(|&b| b == b',')
        .filter_map(|kv| kv.strip_prefix(b"file="))
        .any(|file| aliases_input(path, target, Path::new(OsStr::from_bytes(file))))
}

const MAX_FATAL_BYTES: usize = 256;

fn is_valid_rdp_fatal_report(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.len() > MAX_FATAL_BYTES || bytes.contains(&0) {
        return false;
    }
    let Some(line) = std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.strip_prefix("rdp_config_error err="))
        .and_then(|s| s.strip_suffix('\n'))
    else {
        return false;
    };
    let Some((err, rest)) = line.split_once(" ranks=") else {
        return false;
    };
    let Some((ranks, flags)) = rest.split_once(" flags=") else {
        return false;
    };
    // Match the non-Ok entries of ds41::rdp::Err. All fields are ASCII only.
    let known_error = matches!(
        err,
        "bad_switch"
            | "file_unreadable"
            | "bad_format"
            | "tail_sha_mismatch"
            | "not_finite"
            | "duplicate_entry"
            | "shared_parts"
            | "no_hooks"
            | "ranks_differ"
            | "conflict"
    );
    let valid_ranks = ranks
        .split(',')
        .all(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    let valid_flags = flags == "-"
        || flags
            .strip_prefix("0x")
            .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()));
    known_error && valid_ranks && valid_flags
}

fn write_bad_switch(path: &Path) -> io::Result<()> {
    let raw = env::var_os("DS41_RDP").unwrap_or_default();
    if aliases_env(path, fs::metadata(path).ok().as_ref(), &raw) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let out = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)?;
    let metadata = out.metadata()?;
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    // On Linux and Darwin try_lock uses flock(LOCK_EX | LOCK_NB). Close releases
    // the lock after the write. Recheck the path and length under the lock.
    out.try_lock()?;
    let mut bytes = [0; MAX_FATAL_BYTES + 1];
    let n = out.read_at(&mut bytes, 0)?;
    let current = fs::symlink_metadata(path)?;
    if (current.dev(), current.ino()) != (metadata.dev(), metadata.ino())
        || current.nlink() != 1
        || current.len() != n as u64
        || aliases_env(path, Some(&current), &raw)
        || !is_valid_rdp_fatal_report(&bytes[..n])
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    out.set_len(0)?;
    out.write_all_at(BAD_SWITCH.as_bytes(), 0)
}

fn bad_switch(rank: u32) -> ! {
    if rank == 0 {
        if let Some(path) = env::var_os("DS41_FATAL_FILE").filter(|v| !v.is_empty()) {
            if write_bad_switch(Path::new(&path)).is_err() {
                eprintln!("rdp: fatal file write failed");
            }
        }
        eprint!("{BAD_SWITCH}");
    }
    std::process::exit(EX_CONFIG);
}

#[derive(Default)]
struct Startup {
    switch: OsString,
    fatal: OsString,
    audit_set: bool,
}

impl Startup {
    // Return false only for a local failure with no collective to join.
    fn apply_cli(&mut self, cfg: &crate::CliConfig) -> bool {
        let cli = &cfg.rdp;
        let mut invalid = cli.bad_switch
            || (!cli.files.is_empty() && !self.switch.is_empty())
            || (cli.fatal_file.is_some() && !self.fatal.is_empty())
            || (cli.audit && self.audit_set)
            || (cli.files.is_empty() && (cli.parts.is_some() || cli.audit));
        if let Some(path) = &cli.fatal_file {
            self.fatal = path.into();
        }
        if !self.fatal.is_empty() {
            let path = Path::new(&self.fatal);
            let target = fs::metadata(path).ok();
            // Protect the inputs even on duplicate or malformed switches.
            if aliases_env(path, target.as_ref(), &self.switch)
                || cli
                    .files
                    .iter()
                    .any(|f| aliases_input(path, target.as_ref(), Path::new(f)))
            {
                self.fatal.clear();
                invalid = true;
            }
        }
        if let Some(path) = cli.files.first() {
            self.switch = format!("file={path}").into();
            if let Some(parts) = &cli.parts {
                self.switch.push(format!(",parts={parts}"));
            }
            if cli.audit {
                self.switch.push(",audit=1");
            }
        }
        let primary = cfg.model_name.as_deref().unwrap_or(crate::DEFAULT_MODEL_ID);
        invalid |= !self.switch.is_empty() && primary.ends_with(ALIAS);
        if invalid {
            if cfg.world_size == 1 || cfg.peers.as_deref().unwrap_or_default().is_empty() {
                return false;
            }
            // A non-key=value field always maps to Err::BadSwitch in rdp::boot.
            // Keep the input name for the engine's independent inode check.
            self.switch.push(",bad_switch");
        }
        true
    }
}

pub fn export_env_or_exit(cfg: &crate::CliConfig) {
    let mut start = Startup {
        switch: env::var_os("DS41_RDP").unwrap_or_default(),
        fatal: env::var_os("DS41_FATAL_FILE").unwrap_or_default(),
        audit_set: env::var_os("DS41_RDP_AUDIT").is_some_and(|v| !v.is_empty()),
    };
    let load = start.apply_cli(cfg);
    if start.fatal.is_empty() {
        env::remove_var("DS41_FATAL_FILE");
    } else {
        env::set_var("DS41_FATAL_FILE", start.fatal);
    }
    if !start.switch.is_empty() {
        env::set_var("DS41_RDP", start.switch);
    }
    if !load {
        bad_switch(cfg.rank);
    }
}

pub fn exit_if_config_error(load_err: &str, rank: u32) {
    if load_err.starts_with(ffi::CONFIG_ERR_PREFIX) {
        if load_err.ends_with(" bad_switch") {
            bad_switch(rank);
        }
        // The engine already wrote its rank-agreed verdict.
        std::process::exit(EX_CONFIG);
    }
}

pub fn check_aliases(base: &str, aliases: &[String]) -> Result<(), String> {
    if base.len() > MAX_MODEL_NAME_BYTES {
        return Err(format!(
            "--model-name is too long ({} bytes, max {MAX_MODEL_NAME_BYTES})",
            base.len()
        ));
    }
    for (i, a) in aliases.iter().enumerate() {
        if a.is_empty() {
            return Err("--model-alias must not be empty".into());
        }
        if a.len() > MAX_MODEL_NAME_BYTES {
            return Err(format!(
                "--model-alias is too long ({} bytes, max {MAX_MODEL_NAME_BYTES})",
                a.len()
            ));
        }
        if a.contains(':') {
            return Err(format!("--model-alias {a:?} must not contain a colon"));
        }
        if a == base {
            return Err(format!("--model-alias {a:?} is the served model name itself"));
        }
        if aliases[..i].contains(a) {
            return Err(format!("--model-alias {a:?} is given twice"));
        }
    }
    Ok(())
}

fn served_names_list(catalog: &ModelCatalog) -> String {
    let mut names = Vec::new();
    for n in std::iter::once(&catalog.primary_id).chain(&catalog.aliases) {
        names.push(format!("{n:?}"));
        if catalog.rdp {
            names.push(format!("{:?}", format!("{n}{ALIAS}")));
        }
    }
    if let Some(g) = &catalog.glp_id {
        names.push(format!("{g:?}"));
    }
    names.join(", ")
}

fn model_error(anthropic: bool, message: &str, code: &str) -> String {
    if anthropic {
        anthropic_invalid_error(message)
    } else {
        sampling_error("model", message, code)
    }
}

/// What an answer of the OpenAI routes says about `--rdp` in its outer key `rdp`: the tier it was written with, and the
/// digest of the file if that steered it. A stream says it in its first chunk and in the one with the finish reason.
/// Nothing without `--rdp`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Echo {
    fields: String,
    admitted: bool,
}

impl Echo {
    fn of(steered: bool, alias_steered: bool, digest: &str) -> Self {
        let digest = if steered { format!("\"{digest}\"") } else { "null".to_string() };
        Self { fields: format!(r#""lambda":{},"alias":{alias_steered},"digest16":{digest}"#, u8::from(steered)), admitted: false }
    }

    fn at(&self, phase: &str) -> String {
        if self.fields.is_empty() {
            return String::new();
        }
        format!(r#","rdp":{{{},"phase":"{phase}"}}"#, self.fields)
    }

    pub fn admitted(&self) -> String {
        self.at("admitted")
    }

    pub fn done(&self) -> String {
        self.at("done")
    }

    /// No chunk of the stream has said it yet.
    pub fn waits(&self) -> bool {
        !self.admitted && !self.fields.is_empty()
    }

    /// `buf` is a chunk of the stream. If it is the first one, it gets the key.
    pub fn admit(&mut self, buf: &mut String) {
        if self.waits() {
            debug_assert!(buf.ends_with("}\n\n"));
            buf.insert_str(buf.len() - 3, &self.admitted());
        }
        self.admitted = true;
    }
}

/// Identical to `router/src/protocol.rs:py_isspace`.
pub fn py_isspace(c: char) -> bool {
    matches!(c, '\u{09}'..='\u{0d}' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// Identical to `router/src/protocol.rs:strip_bracket_suffix` (`[<ascii_alnum>+]`, subsuming `[1m]`).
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

pub(crate) fn parse_openai_rdp_lambda(
    catalog: &ModelCatalog,
    custom_params: Option<&JsonVal>,
) -> Result<Option<f64>, String> {
    let Some(cp) = custom_params else {
        return Ok(None);
    };
    if matches!(cp, JsonVal::Null) {
        return Ok(None);
    }
    let JsonVal::Obj(_) = cp else {
        return Err(sampling_error(
            "custom_params",
            "custom_params must be a JSON object",
            "invalid_parameter",
        ));
    };
    let Some(val) = cp.get("rdp_lambda") else {
        return Ok(None);
    };
    if matches!(val, JsonVal::Null) {
        return Ok(None);
    }
    let Some(raw_f) = val.as_f64().filter(|x| x.is_finite()) else {
        return Err(sampling_error(
            "custom_params.rdp_lambda",
            "custom_params.rdp_lambda must be a finite number",
            "invalid_parameter",
        ));
    };
    let fv = if raw_f == 0.0 { 0.0 } else { raw_f };
    let allowed: &[f64] = if catalog.rdp { &[0.0, 1.0] } else { &[0.0] };
    if allowed.iter().any(|&t| fv == t) {
        Ok(Some(fv))
    } else if !catalog.rdp {
        Err(sampling_error(
            "custom_params.rdp_lambda",
            "RDP is disabled",
            "rdp_disabled",
        ))
    } else {
        Err(sampling_error(
            "custom_params.rdp_lambda",
            &format!("custom_params.rdp_lambda {fv} must exactly match canonical tier [0.0, 1.0]"),
            "invalid_parameter",
        ))
    }
}

/// The model name of a request: only served names, and `<name>:nsfw` (or OpenAI `custom_params.rdp_lambda`) selects `--rdp`.
pub(crate) fn resolve_model(
    catalog: &ModelCatalog,
    raw_model: Option<&JsonVal>,
    custom_params: Option<&JsonVal>,
    anthropic: bool,
) -> Result<ResolvedModel, String> {
    let raw = match raw_model {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(s.as_str()),
        Some(_) => return Err(model_error(anthropic, "model must be a non-empty string", "invalid_parameter")),
    };
    let override_lambda = if !anthropic {
        parse_openai_rdp_lambda(catalog, custom_params)?
    } else {
        None
    };
    let candidate = match raw {
        Some(raw) if anthropic => {
            let trimmed = py_strip(raw);
            Some(strip_bracket_suffix(trimmed))
        }
        Some(raw) => Some(py_strip(raw)),
        None => None,
    };
    if let (Some(raw), Some(candidate)) = (raw, candidate) {
        if candidate.is_empty() {
            return Err(model_error(anthropic, "model must be a non-empty string", "invalid_parameter"));
        }
        let base_check = candidate.strip_suffix(ALIAS).unwrap_or(candidate);
        if !anthropic && candidate.ends_with(ALIAS) && override_lambda == Some(0.0) {
            return Err(sampling_error(
                "custom_params.rdp_lambda",
                "custom_params.rdp_lambda=0 conflicts with :nsfw model suffix",
                "invalid_parameter",
            ));
        }
        if base_check.is_empty() {
            let msg = format!("model: {raw:?} is not served here; models: {}", served_names_list(catalog));
            return Err(model_error(anthropic, &msg, "unknown_model"));
        }
        if base_check.len() > MAX_MODEL_NAME_BYTES {
            let msg = format!("model name is too long ({} bytes, max {MAX_MODEL_NAME_BYTES})", base_check.len());
            return Err(model_error(anthropic, &msg, "unknown_model"));
        }
        if candidate.starts_with("claude-") {
            let msg = format!(
                "model: {raw:?} is not served here; models: {}. Claude Code sends a claude-* name when its model variables are not all set: set ANTHROPIC_MODEL, ANTHROPIC_DEFAULT_OPUS_MODEL, ANTHROPIC_DEFAULT_SONNET_MODEL, ANTHROPIC_DEFAULT_HAIKU_MODEL and CLAUDE_CODE_SUBAGENT_MODEL to a served name",
                served_names_list(catalog)
            );
            return Err(model_error(anthropic, &msg, "unknown_model"));
        }
        let default_anth = anthropic && catalog.primary_id == DEFAULT_MODEL_ID;
        let base_ok = |b: &str| {
            b == catalog.primary_id
                || catalog.aliases.iter().any(|a| b == a.as_str())
                || (default_anth && b == DEFAULT_ANTHROPIC_MODEL_ID)
        };
        if catalog.glp_id.as_deref() == Some(candidate) {
            if override_lambda.is_some_and(|l| l != 0.0) {
                return Err(model_error(anthropic, "custom_params.rdp_lambda conflicts with weightless GLP model", "invalid_parameter"));
            }
            return Ok(ResolvedModel {
                model_id: candidate.to_string(),
                anthropic_model_id: candidate.to_string(),
                glp_flag: ffi::DS41_REQ_FLAG_GLP_ENABLE,
                rdp: Echo::default(),
                effective_lambda_bits: 0.0f64.to_bits(),
            });
        }
        if !base_ok(candidate) && !candidate.strip_suffix(ALIAS).is_some_and(base_ok) {
            let msg = format!("model: {raw:?} is not served here; models: {}", served_names_list(catalog));
            return Err(model_error(anthropic, &msg, "unknown_model"));
        }
    }
    let id = candidate.unwrap_or(&catalog.primary_id);
    let alias_steered = id.ends_with(ALIAS);
    if !anthropic && alias_steered && override_lambda == Some(0.0) {
        return Err(sampling_error(
            "custom_params.rdp_lambda",
            "custom_params.rdp_lambda=0 conflicts with :nsfw model suffix",
            "invalid_parameter",
        ));
    }
    if alias_steered && !catalog.rdp {
        return Err(model_error(anthropic, "RDP is disabled", "rdp_disabled"));
    }
    let effective_lambda = if !anthropic {
        override_lambda.unwrap_or(if alias_steered { 1.0 } else { 0.0 })
    } else if alias_steered {
        1.0
    } else {
        0.0
    };
    let steered = effective_lambda != 0.0;
    if steered && !catalog.rdp {
        return Err(model_error(anthropic, "RDP is disabled", "rdp_disabled"));
    }
    Ok(ResolvedModel {
        model_id: id.into(),
        anthropic_model_id: if candidate.is_none() && id == DEFAULT_MODEL_ID {
            DEFAULT_ANTHROPIC_MODEL_ID.into()
        } else {
            id.into()
        },
        glp_flag: if steered {
            ffi::DS41_REQ_FLAG_GLP_ENABLE
        } else if catalog.rdp || catalog.is_dual() {
            ffi::DS41_REQ_FLAG_GLP_DISABLE
        } else {
            0
        },
        rdp: if catalog.rdp { Echo::of(steered, alias_steered, &catalog.rdp_digest) } else { Echo::default() },
        effective_lambda_bits: if effective_lambda == 0.0 { 0.0f64.to_bits() } else { effective_lambda.to_bits() },
    })
}

/// Whether the loaded engine really serves the direction file it was given: never serve stock in its place.
pub fn engine_ok(info: &ffi::Ds41EngineInfo, rdp: Option<&ffi::Ds41RdpInfo>) -> bool {
    info.capabilities & ffi::DS41_CAP_RDP != 0
        && info.glp_active != 0
        && info.cache_namespace_id != 0
        && matches!(info.glp_hook_point, ffi::DS41_GLP_HOOK_RDP_ATTN | ffi::DS41_GLP_HOOK_RDP_ATTN_FFN)
        && rdp.is_some_and(|i| {
            i.rdp_on == 1 && i.n_allow == 2 && i.allow[..2] == [0., 1.] && matches!(i.parts_mask, 2 | 4 | 6)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_json, resolve_anthropic_model, resolve_openai_model, ModelCatalog};

    #[test]
    fn rdp_cli() {
        let args = [
            "serve",
            "--rdp",
            "file name",
            "--rdp-parts=attn+ffn",
            "--rdp-audit",
            "--fatal-file",
            "fatal",
            "--no-vision",
        ]
        .map(str::to_owned);
        let parsed = crate::parse_cli_with_slots(&args, None).unwrap();
        assert_eq!(
            parsed.rdp,
            Cli {
                files: vec!["file name".into()],
                bad_switch: false,
                parts: Some("attn+ffn".into()),
                audit: true,
                fatal_file: Some("fatal".into())
            }
        );
        assert!(!parsed.vision);
        for bad in [
            "--rdp",
            "--rdp=",
            "--rdp-audit=2",
            "--rdp-unknown=1",
            "--rdp-parts=ffn",
            "--rdp=x,audit=1",
            "--fatal-file",
        ] {
            let mut cli = Cli::default();
            assert_eq!(parse_cli_arg(bad, None, &mut cli), 1);
            assert!(cli.bad_switch);
        }
        for rank in ["0", "2"] {
            for bad in ["--rdp", "--rdp=x", "--rdp-parts=xyz"] {
                let args = ["serve", "--rdp=y", bad, "--rank", rank, "--peers", "hosts"].map(str::to_owned);
                let parsed = crate::parse_cli_with_slots(&args, None).unwrap();
                assert!(parsed.rdp.bad_switch);
                assert_eq!(parsed.rank.to_string(), rank);
                assert_eq!(parsed.peers.as_deref(), Some("hosts"));
            }
        }
    }

    #[test]
    fn rdp_asymmetric_cluster_startup() {
        for bad_rank in [0, 2] {
            for rank in 0..4 {
                let args = [
                    "serve",
                    "--rdp=x",
                    "--rank",
                    &rank.to_string(),
                    "--peers",
                    "hosts",
                    "--fatal-file=fatal",
                ]
                .map(str::to_owned);
                let cfg = crate::parse_cli_with_slots(&args, None).unwrap();
                let mut start = Startup::default();
                if rank == bad_rank {
                    start.switch = "file=old".into();
                }
                assert!(start.apply_cli(&cfg), "rank {rank} skipped the collective");
                let expected = if rank == bad_rank {
                    "file=x,bad_switch"
                } else {
                    "file=x"
                };
                assert_eq!(start.switch, expected);
                assert_eq!(start.fatal, "fatal");
            }
        }
        for flag in [
            "--rdp",
            "--rdp-audit",
            "--rdp-parts=ffn",
            "--rdp-unknown",
            "--fatal-file=f",
            "--model-name=x:nsfw",
        ] {
            let args = ["serve", "--rdp=x", flag, "--peers", "hosts", "--rank=2"].map(str::to_owned);
            let cfg = crate::parse_cli_with_slots(&args, None).unwrap();
            let mut start = Startup {
                fatal: "old".into(),
                audit_set: true,
                ..Default::default()
            };
            assert!(start.apply_cli(&cfg));
            assert!(start.switch.to_str().unwrap().ends_with(",bad_switch"));
        }
        let stock =
            crate::parse_cli_with_slots(&["serve", "--model-name=x:nsfw"].map(str::to_owned), None).unwrap();
        assert!(Startup::default().apply_cli(&stock));
    }

    #[test]
    fn rdp_engine_must_report_the_file() {
        let good = || {
            // Zeroed is a valid value of this plain C struct.
            let mut info: ffi::Ds41EngineInfo = unsafe { std::mem::zeroed() };
            info.capabilities = ffi::DS41_CAP_RDP;
            info.glp_active = 1;
            info.cache_namespace_id = 7;
            info.glp_hook_point = ffi::DS41_GLP_HOOK_RDP_ATTN;
            let rdp = ffi::Ds41RdpInfo { rdp_on: 1, n_allow: 2, allow: [0., 1., 0., 0., 0., 0.], parts_mask: 2, ..Default::default() };
            (info, rdp)
        };
        let (info, rdp) = good();
        assert!(engine_ok(&info, Some(&rdp)));
        assert!(!engine_ok(&info, None));
        for broken in 0..8 {
            let (mut info, mut rdp) = good();
            match broken {
                0 => info.capabilities = 0,
                1 => info.glp_active = 0,
                2 => info.cache_namespace_id = 0,
                3 => info.glp_hook_point = 1,
                4 => rdp.rdp_on = 0,
                5 => rdp.n_allow = 3,
                6 => rdp.allow[1] = 0.5,
                _ => rdp.parts_mask = 1,
            }
            assert!(!engine_ok(&info, Some(&rdp)), "{broken}");
        }
    }

    #[test]
    fn rdp_served_names_only() {
        let mut on = ModelCatalog::single("base");
        on.aliases = vec!["ds".into()];
        on.rdp = true;
        for (req, anthropic, id, flag) in [
            (r#"{}"#, false, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"base"}"#, false, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"base:nsfw"}"#, false, "base:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"ds"}"#, false, "ds", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"ds:nsfw"}"#, false, "ds:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"base","custom_params":{"rdp_lambda":1}}"#, false, "base", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"base:nsfw","custom_params":{"rdp_lambda":1}}"#, false, "base:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"base","custom_params":{"rdp_lambda":0}}"#, false, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"  base  "}"#, false, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"  base:nsfw  "}"#, false, "base:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"base[1m]"}"#, true, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"  base[200k]  "}"#, true, "base", ffi::DS41_REQ_FLAG_GLP_DISABLE),
            (r#"{"model":"ds:nsfw[1m]"}"#, true, "ds:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
            (r#"{"model":"ds:nsfw[200k]"}"#, true, "ds:nsfw", ffi::DS41_REQ_FLAG_GLP_ENABLE),
        ] {
            let root = parse_json(req).unwrap();
            let m = if anthropic { resolve_anthropic_model(&on, &root) } else { resolve_openai_model(&on, &root) }.unwrap();
            assert_eq!((m.model_id.as_str(), m.glp_flag), (id, flag), "{req}");
        }
        // Invalid OpenAI custom_params and :nsfw + rdp_lambda=0 conflict must return 400
        for bad_json in [
            r#"{"model":"base","custom_params":123}"#,
            r#"{"model":"base","custom_params":[]}"#,
            r#"{"model":"base","custom_params":"x"}"#,
            r#"{"model":"base","custom_params":{"rdp_lambda":"1"}}"#,
            r#"{"model":"base","custom_params":{"rdp_lambda":true}}"#,
            r#"{"model":"base","custom_params":{"rdp_lambda":0.5}}"#,
            r#"{"model":"base","custom_params":{"rdp_lambda":2}}"#,
            r#"{"model":"base:nsfw","custom_params":{"rdp_lambda":0}}"#,
            r#"{"model":"base:nsfw","custom_params":{"rdp_lambda":-0.0}}"#,
            r#"{"model":"   "}"#,
        ] {
            let root = parse_json(bad_json).unwrap();
            let err = resolve_openai_model(&on, &root).unwrap_err();
            assert!(err.starts_with("HTTP/1.1 400 Bad Request") && err.contains("invalid_request_error"), "{bad_json}: {err}");
        }
        // Anthropic whitespace-only / bracket-only / >256-byte base_model -> 400
        let too_long_257 = "a".repeat(257);
        let max_256_nsfw = format!("{}:nsfw", "a".repeat(256));
        for bad_anth in ["   ", "[1m]", "  [200k]  ", &too_long_257] {
            let root = parse_json(&format!(r#"{{"model":"{bad_anth}"}}"#)).unwrap();
            let err = resolve_anthropic_model(&on, &root).unwrap_err();
            assert!(err.starts_with("HTTP/1.1 400 Bad Request") && err.contains("invalid_request_error"), "{bad_anth}: {err}");
        }
        let mut long_cat = ModelCatalog::single(&"a".repeat(256));
        long_cat.rdp = true;
        let ok_256 = resolve_anthropic_model(&long_cat, &parse_json(&format!(r#"{{"model":"{max_256_nsfw}[200k]"}}"#)).unwrap()).unwrap();
        assert_eq!(ok_256.glp_flag, ffi::DS41_REQ_FLAG_GLP_ENABLE);
        // OpenAI >256-byte base_model -> 400
        let err_257 = resolve_openai_model(&on, &parse_json(&format!(r#"{{"model":"{too_long_257}"}}"#)).unwrap()).unwrap_err();
        assert!(err_257.starts_with("HTTP/1.1 400 Bad Request") && err_257.contains("invalid_request_error"));
        for bad in [
            "base:NSFW", "base:nsfw2", "base:nsf", "ds:NSFW", "other", "other:nsfw", ":nsfw", "",
            "base[1m]", "claude-opus-4-6",
        ] {
            let root = parse_json(&format!(r#"{{"model":"{bad}"}}"#)).unwrap();
            let err = resolve_openai_model(&on, &root).unwrap_err();
            assert!(err.starts_with("HTTP/1.1 400 Bad Request"), "{bad}: {err}");
        }
        let root = parse_json(r#"{"model":"base:NSFW"}"#).unwrap();
        for err in [resolve_openai_model(&on, &root).unwrap_err(), resolve_anthropic_model(&on, &root).unwrap_err()] {
            assert!(err.starts_with("HTTP/1.1 400") && err.contains("base:nsfw") && err.contains("ds:nsfw"), "{err}");
        }
        assert!(resolve_openai_model(&on, &parse_json(r#"{"model":7}"#).unwrap()).is_err());
        let mut dflt = ModelCatalog::single(crate::DEFAULT_MODEL_ID);
        dflt.rdp = true;
        let m = resolve_anthropic_model(&dflt, &parse_json("{}").unwrap()).unwrap();
        assert_eq!(m.anthropic_model_id, "DeepSeek-V4.1-Flash-1214");
        let root = parse_json(r#"{"model":"DeepSeek-V4.1-Flash-1214:nsfw"}"#).unwrap();
        assert_eq!(resolve_anthropic_model(&dflt, &root).unwrap().glp_flag, ffi::DS41_REQ_FLAG_GLP_ENABLE);
    }

    #[test]
    fn answers_say_which_tier_wrote_them() {
        let engine = std::sync::Arc::new(ffi::LoadedEngine::load(crate::default_lib_path(), 2).unwrap());
        let mut catalog = ModelCatalog::single("base");
        catalog.rdp = true;
        catalog.rdp_digest = "0011223344556677".into();
        // The other tier, whose flag the mock engine refuses without a file.
        let steered = resolve_openai_model(&catalog, &parse_json(r#"{"model":"base:nsfw"}"#).unwrap()).unwrap().rdp;
        assert_eq!(steered.done(), r#","rdp":{"lambda":1,"alias":true,"digest16":"0011223344556677","phase":"done"}"#);
        let mut other = catalog.clone();
        other.rdp = false;

        let driver = crate::EngineDriver::new_with_catalog(std::sync::Arc::clone(&engine), catalog.clone());
        let plain = crate::EngineDriver::new_with_catalog(engine, other);
        let ask = |driver: &crate::EngineDriver, path: &str, body: &str| {
            let req = format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{body}");
            let mut out = Vec::new();
            crate::serve_owned_http_request(driver, crate::default_fallback_tokenizer(), false, req, &mut out, &|| false);
            String::from_utf8(out).unwrap()
        };
        let echo = |phase: &str| format!(r#","rdp":{{"lambda":0,"alias":false,"digest16":null,"phase":"{phase}"}}}}"#);
        for (path, input) in [
            ("/v1/chat/completions", r#""messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3"#),
            ("/v1/completions", r#""prompt":"hi","temperature":0,"max_tokens":3"#),
            ("/v1/completions", r#""prompt":"hi","echo":true,"temperature":0,"max_tokens":3"#),
            ("/v1/completions", r#""prompt":"hello","echo":true,"max_tokens":0,"logprobs":0"#),
        ] {
            let whole = ask(&driver, path, &format!("{{{input}}}"));
            assert!(whole.starts_with("HTTP/1.1 200 ") && whole.ends_with(&echo("done")), "{path}: {whole}");
            assert!(parse_json(whole.split_once("\r\n\r\n").unwrap().1).is_ok(), "{whole}");
            assert!(!ask(&plain, path, &format!("{{{input}}}")).contains("rdp"));
            if input.contains("logprobs") {
                continue;
            }
            let stream = ask(&driver, path, &format!(r#"{{{input},"stream":true}}"#));
            let chunks: Vec<&str> = stream.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|c| *c != "[DONE]").collect();
            assert!(chunks.iter().all(|c| parse_json(c).is_ok()), "{stream}");
            assert!(chunks[0].ends_with(&echo("admitted")), "{stream}");
            let last = chunks.iter().find(|c| c.contains(r#""finish_reason":"length""#)).unwrap_or_else(|| panic!("{stream}"));
            assert!(last.ends_with(&echo("done")), "{stream}");
            assert_eq!(stream.matches(r#""rdp""#).count(), 2, "{stream}");
            assert!(!ask(&plain, path, &format!(r#"{{{input},"stream":true}}"#)).contains("rdp"));
        }
        // OpenAI custom_params.rdp_lambda=1.0 steers without :nsfw alias and echoes alias=false;
        // custom_params.rdp_lambda=0.0 stays unsteered (alias=false) cleanly through live serving.
        let custom_steered = resolve_openai_model(
            &catalog,
            &parse_json(r#"{"model":"base","custom_params":{"rdp_lambda":1}}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(custom_steered.glp_flag, ffi::DS41_REQ_FLAG_GLP_ENABLE);
        assert_eq!(
            custom_steered.rdp.done(),
            r#","rdp":{"lambda":1,"alias":false,"digest16":"0011223344556677","phase":"done"}"#
        );
        let custom_zero = ask(
            &driver,
            "/v1/chat/completions",
            r#"{"model":"base","custom_params":{"rdp_lambda":0},"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3}"#,
        );
        assert!(
            custom_zero.starts_with("HTTP/1.1 200 ")
                && custom_zero.ends_with(&echo("done")),
            "{custom_zero}"
        );
        // Non-zero rdp_lambda when RDP is disabled -> 400
        let disabled_override = ask(&plain, "/v1/chat/completions", r#"{"model":"base","custom_params":{"rdp_lambda":1},"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3}"#);
        assert!(disabled_override.starts_with("HTTP/1.1 400 "), "{disabled_override}");
        // The other two APIs have no such key.
        let messages = ask(&driver, "/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3}"#);
        assert!(messages.starts_with("HTTP/1.1 200 ") && !messages.contains("rdp"), "{messages}");
    }

    #[test]
    fn model_alias_without_rdp() {
        let args = ["serve", "--model-name=base", "--model-alias", "ds", "--model-alias=ds2"].map(str::to_owned);
        let cfg = crate::parse_cli_with_slots(&args, None).unwrap();
        let catalog = ModelCatalog::from_cli(&cfg);
        assert_eq!(catalog.aliases, ["ds", "ds2"]);
        for (req, id) in [(r#"{"model":"ds"}"#, "ds"), (r#"{"model":"base"}"#, "base"), ("{}", "base"), (r#"{"model":null}"#, "base")] {
            let m = resolve_openai_model(&catalog, &parse_json(req).unwrap()).unwrap();
            assert_eq!((m.model_id.as_str(), m.glp_flag), (id, 0), "{req}");
        }
        // Any other name is refused, also one that only --rdp would serve.
        for (bad, code) in [
            ("anything", "unknown_model"), ("base:NSFW", "unknown_model"), ("", "invalid_parameter"),
            ("base:nsfw", "rdp_disabled"), ("ds:nsfw", "rdp_disabled"),
        ] {
            let root = parse_json(&format!(r#"{{"model":"{bad}"}}"#)).unwrap();
            let err = resolve_openai_model(&catalog, &root).unwrap_err();
            assert!(err.starts_with("HTTP/1.1 400 ") && err.contains(code), "{bad}: {err}");
            assert!(!err.contains("ds:nsfw"), "offers what is not served: {err}");
            assert!(resolve_anthropic_model(&catalog, &root).unwrap_err().contains(r#""type":"error""#));
        }
        for bad in [&["--model-alias", "a:b"][..], &["--model-alias", "a", "--model-alias", "a"], &["--model-alias", "base"]] {
            let args: Vec<String> = ["serve", "--model-name=base"].iter().chain(bad).map(|s| s.to_string()).collect();
            assert!(crate::parse_cli_with_slots(&args, None).is_err(), "{bad:?}");
        }
    }
}
