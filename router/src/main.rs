//! `deepseek-router` CLI: drop-in compatible with `deepseek-router.service` (`server.py:main`).
//!
//! Every flag has the same name / environment fallback as the Python entry point. Configuration, key, state-DB and
//! worker-spec errors exit with code `78` (EX_CONFIG) after a short stderr line; secrets are never printed.

use deepseek_router::auth::{parse_allowed_worker_urls, validate_worker_url, KeyStore};
use deepseek_router::diag::{
    sweep_once as diag_sweep_once, DiagCaptureConfig, DEFAULT_DIAG_MAX_MIB, DEFAULT_DIAG_TTL_HOURS,
    MAX_DIAG_MAX_MIB, MAX_DIAG_TTL_HOURS, MIN_DIAG_MAX_MIB, MIN_DIAG_TTL_HOURS,
};
use deepseek_router::engine::{
    validate_mem_thresholds, DEFAULT_MEM_HIGH_OK_GIB, DEFAULT_MEM_LOW_HARD_GIB,
    DEFAULT_PREFIX_SHADOW_CAP, MAX_MEM_THRESHOLD_GIB, MAX_PREFIX_SHADOW_CAP, MIN_MEM_THRESHOLD_GIB,
};
use deepseek_router::host_credit::{resolve_host_credit_config, resolve_shm_env, HostCreditShm};
use deepseek_router::server::{
    log_error, log_info, parse_workers_json, validate_host_credit_floor_alignment, RouterConfig,
    RouterServer, WorkerSpec, MAX_BODY_MIB_RANGE,
};
use std::path::Path;
use std::process::ExitCode;

const EX_CONFIG: u8 = 78;
const EX_USAGE: u8 = 2;
/// The SQLite `active_run='0'` commit failed during shutdown (disk still says dirty).
const EXIT_SHUTDOWN_COMMIT_FAILED: u8 = 1;
const DEFAULT_MAX_WORKER_THREADS: usize = 8;
const WORKER_THREADS_RANGE: std::ops::RangeInclusive<usize> = 1..=64;

const USAGE: &str = "usage: deepseek-router [-h] [--data-host HOST] [--data-port PORT] [--admin-host HOST]
                       [--admin-port PORT] [--lane-key-env PATH] [--client-keys PATH]
                       [--cp-keys PATH] [--allowed-worker-urls CSV] [--workers-json JSON] [--bootstrap-empty]
                       [--state-path PATH] [--allow-ephemeral-state] [--require-existing-safety-store-id HEX32]
                       [--start-topology-frozen-owner OWNER]
                       [--init-safety-store PATH --mode create-fresh --init-op-id UUID]
                       [--inspect-safety-store PATH]
                       [--print-host-credit-protocol] [--print-runtime-deps]
                       [--cost-routing-mode off|shadow|active] [--long-output-scheduling-mode legacy|shadow|active] [--default-effort 1..100] [--start-uncertain] [--rollback-mode] [--max-body-mib MIB]
                       [--shutdown-drain-timeout-secs 1..3600] [--load-stale-secs SECONDS] [--mem-low-hard-gib GIB] [--mem-high-ok-gib GIB]
                       [--allow-legacy-unverified-credit[=true|false]]
                       [--host-credit-shm PATH] [--host-credit-enabled[=true|false]]
                       [--warm-nest-ram-probe-enabled[=true|false]]
                       [--warm-nest-new-images-disk-probe[=true|false]]
                       [--prefix-shadow-cap N]
                       [--max-host-credit-leases N] [--max-per-consumer-host-credit-leases N]
                       [--diag-capture-dir PATH] [--diag-capture-ttl-hours HOURS] [--diag-capture-max-mib MIB]
                       [--diag-events-only] [--diag-sweep-once]";

#[derive(Debug, Default, PartialEq)]
struct Cli {
    data_host: Option<String>,
    data_port: Option<String>,
    admin_host: Option<String>,
    admin_port: Option<String>,
    lane_key_env: Option<String>,
    client_keys: Option<String>,
    cp_keys: Option<String>,
    allowed_worker_urls: Option<String>,
    workers_json: Option<String>,
    state_path: Option<String>,
    require_existing_safety_store_id: Option<String>,
    start_topology_frozen_owner: Option<String>,
    init_safety_store: Option<String>,
    init_mode: Option<String>,
    init_op_id: Option<String>,
    inspect_safety_store: Option<String>,
    print_host_credit_protocol: bool,
    print_runtime_deps: bool,
    max_body_mib: Option<String>,
    cost_routing_mode: Option<String>,
    long_output_scheduling_mode: Option<String>,
    default_effort: Option<String>,
    host_credit_shm: Option<String>,
    host_credit_enabled: Option<bool>,
    warm_nest_ram_probe_enabled: Option<bool>,
    warm_nest_new_images_disk_probe: Option<bool>,
    prefix_shadow_cap: Option<String>,
    allow_unaligned_host_credit_floor: bool,
    max_host_credit_leases: Option<String>,
    max_per_consumer_host_credit_leases: Option<String>,
    diag_capture_dir: Option<String>,
    diag_capture_ttl_hours: Option<String>,
    diag_capture_max_mib: Option<String>,
    diag_events_only: bool,
    diag_sweep_once: bool,
    allow_legacy_unverified_credit: bool,
    shutdown_drain_timeout_secs: Option<String>,
    load_stale_secs: Option<String>,
    mem_low_hard_gib: Option<String>,
    mem_high_ok_gib: Option<String>,
    allow_ephemeral_state: bool,
    bootstrap_empty: bool,
    start_uncertain: bool,
    rollback_mode: bool,
    help: bool,
}

/// argparse-compatible subset: `--opt value`, `--opt=value`, store_true flags.
fn parse_cli(argv: &[String]) -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut i = 0;
    while i < argv.len() {
        let raw = &argv[i];
        i += 1;
        let (name, inline) = match raw.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(v.to_string())),
            _ => (raw.clone(), None),
        };
        if matches!(
            name.as_str(),
            "--host-credit-enabled"
                | "--allow-legacy-unverified-credit"
                | "--warm-nest-ram-probe-enabled"
                | "--warm-nest-new-images-disk-probe"
        ) {
            let value = inline.as_deref().unwrap_or("true").parse::<bool>()
                .map_err(|_| format!("{name} expects true or false"))?;
            if name == "--host-credit-enabled" {
                cli.host_credit_enabled = Some(value);
            } else if name == "--warm-nest-new-images-disk-probe" {
                cli.warm_nest_new_images_disk_probe = Some(value);
            } else if name == "--warm-nest-ram-probe-enabled" {
                cli.warm_nest_ram_probe_enabled = Some(value);
            } else {
                cli.allow_legacy_unverified_credit = value;
            }
            continue;
        }
        let is_flag = matches!(
            name.as_str(),
            "-h" | "--help" | "--allow-ephemeral-state" | "--bootstrap-empty" | "--start-uncertain" | "--rollback-mode" | "--allow-unaligned-host-credit-floor" | "--diag-events-only" | "--diag-sweep-once" | "--print-host-credit-protocol" | "--print-runtime-deps"
        );
        if is_flag && inline.is_some() {
            return Err(format!("argument {name}: ignored explicit argument"));
        }
        let target: Option<&mut Option<String>> = match name.as_str() {
            "--shutdown-drain-timeout-secs" => Some(&mut cli.shutdown_drain_timeout_secs),
            "--load-stale-secs" => Some(&mut cli.load_stale_secs),
            "--mem-low-hard-gib" => Some(&mut cli.mem_low_hard_gib),
            "--mem-high-ok-gib" => Some(&mut cli.mem_high_ok_gib),
            "--host-credit-shm" => Some(&mut cli.host_credit_shm),
            "--max-host-credit-leases" => Some(&mut cli.max_host_credit_leases),
            "--max-per-consumer-host-credit-leases" => Some(&mut cli.max_per_consumer_host_credit_leases),
            "--diag-capture-dir" => Some(&mut cli.diag_capture_dir),
            "--diag-capture-ttl-hours" => Some(&mut cli.diag_capture_ttl_hours),
            "--diag-capture-max-mib" => Some(&mut cli.diag_capture_max_mib),
            "--data-host" => Some(&mut cli.data_host),
            "--data-port" => Some(&mut cli.data_port),
            "--admin-host" => Some(&mut cli.admin_host),
            "--admin-port" => Some(&mut cli.admin_port),
            "--lane-key-env" => Some(&mut cli.lane_key_env),
            "--client-keys" => Some(&mut cli.client_keys),
            "--cp-keys" => Some(&mut cli.cp_keys),
            "--allowed-worker-urls" => Some(&mut cli.allowed_worker_urls),
            "--workers-json" => Some(&mut cli.workers_json),
            "--state-path" => Some(&mut cli.state_path),
            "--require-existing-safety-store-id" => Some(&mut cli.require_existing_safety_store_id),
            "--start-topology-frozen-owner" => Some(&mut cli.start_topology_frozen_owner),
            "--init-safety-store" => Some(&mut cli.init_safety_store),
            "--mode" => Some(&mut cli.init_mode),
            "--init-op-id" => Some(&mut cli.init_op_id),
            "--inspect-safety-store" => Some(&mut cli.inspect_safety_store),
            "--long-output-scheduling-mode" => Some(&mut cli.long_output_scheduling_mode),
            "--cost-routing-mode" => Some(&mut cli.cost_routing_mode),
            "--default-effort" => Some(&mut cli.default_effort),
            "--max-body-mib" => Some(&mut cli.max_body_mib),
            "--prefix-shadow-cap" => Some(&mut cli.prefix_shadow_cap),
            _ => None,
        };
        if let Some(slot) = target {
            let v = match inline {
                Some(v) => v,
                None => {
                    // argparse parity: a following option-looking token is NOT a value (it would silently
                    // swallow safety switches such as `--state-path --start-uncertain`). Literal values that
                    // start with '-' must be spelled `--opt=value`.
                    match argv.get(i) {
                        Some(next) if next.len() > 1 && next.starts_with('-') => {
                            return Err(format!("argument {name}: expected one argument"));
                        }
                        Some(next) => {
                            i += 1;
                            next.clone()
                        }
                        None => return Err(format!("argument {name}: expected one argument")),
                    }
                }
            };
            *slot = Some(v);
            continue;
        }
        match name.as_str() {
            "-h" | "--help" => cli.help = true,
            "--allow-ephemeral-state" => cli.allow_ephemeral_state = true,
            "--bootstrap-empty" => cli.bootstrap_empty = true,
            "--start-uncertain" => cli.start_uncertain = true,
            "--rollback-mode" => cli.rollback_mode = true,
            "--allow-unaligned-host-credit-floor" => cli.allow_unaligned_host_credit_floor = true,
            "--diag-events-only" => cli.diag_events_only = true,
            "--diag-sweep-once" => cli.diag_sweep_once = true,
            "--print-host-credit-protocol" => cli.print_host_credit_protocol = true,
            "--print-runtime-deps" => cli.print_runtime_deps = true,
            other => return Err(format!("unrecognized arguments: {other}")),
        }
    }
    Ok(cli)
}

fn resolve_startup_worker_config(
    allowed_raw: Option<String>,
    workers_raw: Option<String>,
    bootstrap_empty: bool,
) -> Result<(std::collections::HashSet<String>, Vec<WorkerSpec>), String> {
    let allowed_str = allowed_raw
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            "fatal configuration error: --allowed-worker-urls / ALLOWED_WORKER_URLS is required (no compiled-in default)"
                .to_string()
        })?;
    let allowed_urls = parse_allowed_worker_urls(&allowed_str)
        .map_err(|e| format!("fatal configuration error: allowed worker urls: {e}"))?;

    let w_raw = match workers_raw.filter(|s| !s.trim().is_empty()) {
        Some(v) => v,
        None if bootstrap_empty => "[]".into(),
        None => {
            return Err(
                "fatal workers configuration error: --workers-json / WORKERS_JSON is required (or pass --bootstrap-empty for management-only startup)"
                    .into(),
            );
        }
    };
    let specs = parse_workers_json(&w_raw)
        .map_err(|e| format!("fatal workers configuration error: {e}"))?;
    if specs.is_empty() && !bootstrap_empty {
        return Err(
            "fatal workers configuration error: empty worker list requires explicit --bootstrap-empty"
                .into(),
        );
    }
    let mut seen_ids = std::collections::HashSet::with_capacity(specs.len());
    let mut seen_urls = std::collections::HashSet::with_capacity(specs.len());
    for s in &specs {
        let norm_url = validate_worker_url(&s.url, &allowed_urls)
            .map_err(|e| format!("fatal workers configuration error: {e}"))?;
        let canon_ep = deepseek_router::auth::canonical_endpoint_key(&norm_url).unwrap_or(norm_url);
        if !seen_ids.insert(s.id.as_str()) {
            return Err(format!("fatal workers configuration error: duplicate worker id '{}'", s.id));
        }
        if !seen_urls.insert(canon_ep) {
            return Err(format!("fatal workers configuration error: duplicate worker url '{}'", s.url));
        }
    }
    Ok((allowed_urls, specs))
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn env_flag(name: &str) -> bool {
    env_str(name)
        .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn parse_bool_option(
    label: &str,
    cli: Option<bool>,
    env_val: Option<&str>,
    default: bool,
) -> Result<bool, String> {
    if let Some(v) = cli {
        return Ok(v);
    }
    let Some(raw) = env_val else {
        return Ok(default);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        _ => Err(format!("{label} expects true/false/1/0/yes/no")),
    }
}

fn parse_disk_probe(cli: Option<bool>, env: impl Fn(&str) -> Option<String>) -> Result<bool, String> {
    let value = env("DS_ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE")
        .or_else(|| env("ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE"));
    parse_bool_option(
        "--warm-nest-new-images-disk-probe / DS_ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE / ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE",
        cli, value.as_deref(), false,
    )
}

fn parse_prefix_shadow_cap(cli: &Option<String>, env_val: Option<&str>) -> Result<usize, String> {
    let raw = match cli {
        Some(v) => v.as_str(),
        None => match env_val {
            Some(v) => v,
            None => return Ok(DEFAULT_PREFIX_SHADOW_CAP),
        },
    };
    let n = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| {
            format!(
                "--prefix-shadow-cap / ROUTER_PREFIX_SHADOW_CAP must be an integer (0 or 4..={MAX_PREFIX_SHADOW_CAP})"
            )
        })?;
    if n == 0 {
        return Ok(0);
    }
    if !(4..=MAX_PREFIX_SHADOW_CAP).contains(&n) {
        return Err(format!(
            "--prefix-shadow-cap / ROUTER_PREFIX_SHADOW_CAP out of range (expected 0 or 4..={MAX_PREFIX_SHADOW_CAP})"
        ));
    }
    Ok(n & !3)
}

fn parse_port(label: &str, cli: &Option<String>, env_name: &str, default: u16) -> Result<u16, String> {
    let raw = match cli {
        Some(v) => v.clone(),
        None => match env_str(env_name) {
            Some(v) => v,
            None => return Ok(default),
        },
    };
    raw.trim().parse::<u16>().map_err(|_| format!("invalid {label} value (expected 0..=65535)"))
}

/// `ROUTER_MAX_BODY_MIB` / `--max-body-mib`: integer in `1..=384` (default 384).
fn parse_max_body_mib(cli: &Option<String>) -> Result<usize, String> {
    let raw = match cli {
        Some(v) => v.clone(),
        None => match env_str("ROUTER_MAX_BODY_MIB") {
            Some(v) => v,
            None => return Ok(*MAX_BODY_MIB_RANGE.end()),
        },
    };
    let n = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| "ROUTER_MAX_BODY_MIB / --max-body-mib must be an integer".to_string())?;
    if !MAX_BODY_MIB_RANGE.contains(&n) {
        return Err(format!(
            "ROUTER_MAX_BODY_MIB / --max-body-mib out of range {}..={}",
            MAX_BODY_MIB_RANGE.start(),
            MAX_BODY_MIB_RANGE.end()
        ));
    }
    Ok(n)
}

fn parse_mem_threshold_gib(
    label: &str,
    cli: Option<&str>,
    env_val: Option<std::ffi::OsString>,
    default: f64,
) -> Result<f64, String> {
    let raw_owned: String;
    let raw = match cli {
        Some(v) => v,
        None => match env_val {
            Some(os) => {
                raw_owned = os
                    .into_string()
                    .map_err(|_| format!("{label} must be valid UTF-8"))?;
                &raw_owned
            }
            None => return Ok(default),
        },
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| {
            format!(
                "{label} must be a normal finite number in [{MIN_MEM_THRESHOLD_GIB}, {MAX_MEM_THRESHOLD_GIB}]"
            )
        })?;
    if !val.is_finite()
        || !val.is_normal()
        || !(MIN_MEM_THRESHOLD_GIB..=MAX_MEM_THRESHOLD_GIB).contains(&val)
    {
        return Err(format!(
            "{label} must be a normal finite number in [{MIN_MEM_THRESHOLD_GIB}, {MAX_MEM_THRESHOLD_GIB}]"
        ));
    }
    Ok(val)
}

/// `ROUTER_WORKER_THREADS`: integer in `1..=64`; when unset, caps `available_parallelism()` at 8
/// to limit per-thread glibc malloc arena proliferation on high-core hosts.
fn parse_worker_threads(raw: Option<&str>, avail: usize) -> Result<usize, String> {
    let Some(raw) = raw else {
        return Ok(avail.clamp(*WORKER_THREADS_RANGE.start(), DEFAULT_MAX_WORKER_THREADS));
    };
    let n = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| "ROUTER_WORKER_THREADS must be an integer".to_string())?;
    if !WORKER_THREADS_RANGE.contains(&n) {
        return Err(format!(
            "ROUTER_WORKER_THREADS out of range {}..={}",
            WORKER_THREADS_RANGE.start(),
            WORKER_THREADS_RANGE.end()
        ));
    }
    Ok(n)
}


fn run(argv: Vec<String>) -> u8 {
    let cli = match parse_cli(&argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{USAGE}\ndeepseek-router: error: {e}");
            return EX_USAGE;
        }
    };
    if cli.help {
        println!("{USAGE}");
        return 0;
    }
    if cli.print_host_credit_protocol {
        println!("2");
        return 0;
    }
    if cli.print_runtime_deps {
        match deepseek_router::store::runtime_sqlite_dep_info() {
            Ok(info) => {
                println!("{info}");
                return 0;
            }
            Err(e) => {
                log_error(&format!("failed to inspect runtime deps: {e}"));
                return 1;
            }
        }
    }
    if let Some(ref init_path) = cli.init_safety_store {
        if cli.inspect_safety_store.is_some() {
            log_error("--init-safety-store cannot be combined with --inspect-safety-store");
            return EX_USAGE;
        }
        if cli.init_mode.as_deref() != Some("create-fresh") {
            log_error("--init-safety-store strictly requires --mode create-fresh");
            return EX_USAGE;
        }
        let Some(ref init_op_id) = cli.init_op_id else {
            log_error("--init-safety-store requires --init-op-id <uuid>");
            return EX_USAGE;
        };
        match deepseek_router::store::init_safety_store_create_fresh(init_path, init_op_id) {
            Ok(v) => {
                println!("{v}");
                return 0;
            }
            Err(e) => {
                log_error(&format!("init-safety-store failed: {e}"));
                return EX_CONFIG;
            }
        }
    }
    if cli.init_mode.is_some() || cli.init_op_id.is_some() {
        log_error("--mode and --init-op-id are only valid with --init-safety-store");
        return EX_USAGE;
    }
    if let Some(ref inspect_path) = cli.inspect_safety_store {
        match deepseek_router::store::inspect_safety_store(inspect_path) {
            Ok(v) => {
                println!("{v}");
                return 0;
            }
            Err(e) => {
                log_error(&format!("inspect-safety-store failed: {e}"));
                return EX_CONFIG;
            }
        }
    }
    if cli.diag_sweep_once {
        let Some(dir_raw) = cli
            .diag_capture_dir
            .clone()
            .or_else(|| env_str("ROUTER_DIAG_EXPIRE_DIR"))
            .or_else(|| env_str("ROUTER_DIAG_CAPTURE_DIR"))
            .filter(|s| !s.trim().is_empty())
        else {
            log_error("diag sweep requires --diag-capture-dir / ROUTER_DIAG_EXPIRE_DIR / ROUTER_DIAG_CAPTURE_DIR");
            return EX_CONFIG;
        };
        let ttl_hours = match cli
            .diag_capture_ttl_hours
            .clone()
            .or_else(|| env_str("ROUTER_DIAG_EXPIRE_TTL_HOURS"))
            .or_else(|| env_str("ROUTER_DIAG_CAPTURE_TTL_HOURS"))
        {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(h) if (MIN_DIAG_TTL_HOURS..=MAX_DIAG_TTL_HOURS).contains(&h) => h,
                _ => {
                    log_error(&format!(
                        "--diag-capture-ttl-hours / ROUTER_DIAG_EXPIRE_TTL_HOURS must be in {MIN_DIAG_TTL_HOURS}..={MAX_DIAG_TTL_HOURS}"
                    ));
                    return EX_CONFIG;
                }
            },
            None => DEFAULT_DIAG_TTL_HOURS,
        };
        match diag_sweep_once(Path::new(dir_raw.trim()), ttl_hours, std::time::SystemTime::now()) {
            Ok(_) => return 0,
            Err(e) => {
                log_error(&format!("diag sweep failed: {e}"));
                return 1;
            }
        }
    }
    if cli.allow_ephemeral_state && cli.state_path.is_some() {
        log_error("fatal safety state error: --allow-ephemeral-state conflicts with --state-path");
        return EX_CONFIG;
    }

    let mut cfg = RouterConfig::default();
    if let Some(raw) = cli.shutdown_drain_timeout_secs.as_deref().map(str::to_owned)
        .or_else(|| env_str("ROUTER_SHUTDOWN_DRAIN_TIMEOUT_SECS"))
    {
        let Some(timeout) = parse_shutdown_drain_timeout(&raw) else {
            log_error("--shutdown-drain-timeout-secs / ROUTER_SHUTDOWN_DRAIN_TIMEOUT_SECS must be in 1..=3600");
            return EX_CONFIG;
        };
        cfg.shutdown_drain_timeout = timeout;
    }
    if let Some(raw) = cli.cost_routing_mode.clone().or_else(|| env_str("ROUTER_COST_ROUTING_MODE")) {
        match raw.parse() {
            Ok(mode) => cfg.cost_routing_mode = mode,
            Err(message) => { log_error(message); return EX_CONFIG; }
        }
    }
    if let Some(raw) = cli.long_output_scheduling_mode.clone().or_else(|| env_str("ROUTER_LONG_OUTPUT_SCHEDULING_MODE")) {
        match raw.parse() {
            Ok(mode) => cfg.long_output_scheduling_mode = mode,
            Err(message) => { log_error(message); return EX_CONFIG; }
        }
    }
    cfg.warm_nest_new_images_disk_probe = match parse_disk_probe(cli.warm_nest_new_images_disk_probe, env_str) {
        Ok(on) => on,
        Err(e) => { log_error(&e); return EX_CONFIG; }
    };
    cfg.prefix_shadow_cap = match parse_prefix_shadow_cap(
        &cli.prefix_shadow_cap,
        env_str("ROUTER_PREFIX_SHADOW_CAP").as_deref(),
    ) {
        Ok(cap) => cap,
        Err(e) => { log_error(&e); return EX_CONFIG; }
    };
    cfg.allow_legacy_unverified_credit = cli.allow_legacy_unverified_credit;
    match parse_bool_option(
        "--warm-nest-ram-probe-enabled / DS_ROUTER_WARM_NEST_RAM_PROBE_ENABLED",
        cli.warm_nest_ram_probe_enabled,
        env_str("DS_ROUTER_WARM_NEST_RAM_PROBE_ENABLED").as_deref(),
        true,
    ) {
        Ok(on) => cfg.warm_nest_ram_probe_enabled = on,
        Err(e) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    }
    let (host_credit_enabled, host_credit_shm) = resolve_host_credit_config(
        cli.host_credit_enabled,
        cli.host_credit_shm.as_deref(),
        resolve_shm_env(),
        cfg.host_credit_enabled,
    );
    cfg.host_credit_enabled = host_credit_enabled;
    cfg.host_credit_shm = host_credit_shm;
    if let Some(raw) = cli.max_host_credit_leases.clone().or_else(|| env_str("ROUTER_MAX_HOST_CREDIT_LEASES")) {
        match raw.trim().parse::<usize>() {
            Ok(n) if (1..=48).contains(&n) => cfg.max_host_credit_leases = n,
            _ => {
                log_error("--max-host-credit-leases / ROUTER_MAX_HOST_CREDIT_LEASES must be in 1..=48");
                return EX_CONFIG;
            }
        }
    }
    if let Some(raw) = cli.max_per_consumer_host_credit_leases.clone().or_else(|| env_str("ROUTER_MAX_PER_CONSUMER_HOST_CREDIT_LEASES")) {
        match raw.trim().parse::<usize>() {
            Ok(n) if (1..=48).contains(&n) => cfg.max_per_consumer_host_credit_leases = n,
            _ => {
                log_error("--max-per-consumer-host-credit-leases / ROUTER_MAX_PER_CONSUMER_HOST_CREDIT_LEASES must be in 1..=48");
                return EX_CONFIG;
            }
        }
    }
    if let Some(raw) = &cli.load_stale_secs {
        match raw.parse::<f64>() {
            Ok(s) if s.is_finite() && s > 0.0 => cfg.load_stale_secs = s,
            _ => {
                log_error("--load-stale-secs requires a positive finite number");
                return EX_CONFIG;
            }
        }
    }
    let mem_low = match parse_mem_threshold_gib(
        "--mem-low-hard-gib / ROUTER_MEM_LOW_HARD_GIB",
        cli.mem_low_hard_gib.as_deref(),
        std::env::var_os("ROUTER_MEM_LOW_HARD_GIB"),
        DEFAULT_MEM_LOW_HARD_GIB,
    ) {
        Ok(v) => v,
        Err(e) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    };
    let mem_high = match parse_mem_threshold_gib(
        "--mem-high-ok-gib / ROUTER_MEM_HIGH_OK_GIB",
        cli.mem_high_ok_gib.as_deref(),
        std::env::var_os("ROUTER_MEM_HIGH_OK_GIB"),
        DEFAULT_MEM_HIGH_OK_GIB,
    ) {
        Ok(v) => v,
        Err(e) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    };
    if let Err(e) = validate_mem_thresholds(mem_low, mem_high) {
        log_error(&format!("fatal configuration error: {e}"));
        return EX_CONFIG;
    }
    cfg.mem_low_hard_gib = mem_low;
    cfg.mem_high_ok_gib = mem_high;
    cfg.allow_unaligned_host_credit_floor = cli.allow_unaligned_host_credit_floor;
    let host_credit_floor_bytes = if cfg.host_credit_enabled {
        let floor_bytes = match HostCreditShm::configured_floor_bytes() {
            Ok(b) => b,
            Err(e) => {
                log_error(&format!("fatal configuration error: host credit floor: {e}"));
                return EX_CONFIG;
            }
        };
        if let Err(e) = validate_host_credit_floor_alignment(
            floor_bytes,
            cfg.mem_low_hard_gib,
            cfg.allow_unaligned_host_credit_floor,
        ) {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
        Some(floor_bytes)
    } else {
        None
    };
    let ports = (
        parse_port("--data-port / DATA_PORT", &cli.data_port, "DATA_PORT", 30000),
        parse_port("--admin-port / ADMIN_PORT", &cli.admin_port, "ADMIN_PORT", 29000),
    );
    let (data_port, admin_port) = match ports {
        (Ok(d), Ok(a)) => (d, a),
        (Err(e), _) | (_, Err(e)) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    };
    cfg.data_host = cli.data_host.clone().or_else(|| env_str("DATA_HOST")).unwrap_or_else(|| "0.0.0.0".into());
    cfg.data_port = data_port;
    cfg.admin_host = cli.admin_host.clone().or_else(|| env_str("ADMIN_HOST")).unwrap_or_else(|| "127.0.0.1".into());
    cfg.admin_port = admin_port;
    cfg.rollback_mode = cli.rollback_mode || env_flag("ROLLBACK_MODE");
    match parse_max_body_mib(&cli.max_body_mib) {
        Ok(mib) => cfg.max_body_bytes = mib * 1024 * 1024,
        Err(e) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    }
    if let Some(dir_raw) = cli
        .diag_capture_dir
        .clone()
        .or_else(|| env_str("ROUTER_DIAG_CAPTURE_DIR"))
        .filter(|s| !s.trim().is_empty())
    {
        let ttl_hours = match cli
            .diag_capture_ttl_hours
            .clone()
            .or_else(|| env_str("ROUTER_DIAG_CAPTURE_TTL_HOURS"))
        {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(h) if (MIN_DIAG_TTL_HOURS..=MAX_DIAG_TTL_HOURS).contains(&h) => h,
                _ => {
                    log_error(&format!(
                        "--diag-capture-ttl-hours / ROUTER_DIAG_CAPTURE_TTL_HOURS must be in {MIN_DIAG_TTL_HOURS}..={MAX_DIAG_TTL_HOURS}"
                    ));
                    return EX_CONFIG;
                }
            },
            None => DEFAULT_DIAG_TTL_HOURS,
        };
        let max_mib = match cli
            .diag_capture_max_mib
            .clone()
            .or_else(|| env_str("ROUTER_DIAG_CAPTURE_MAX_MIB"))
        {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(m) if (MIN_DIAG_MAX_MIB..=MAX_DIAG_MAX_MIB).contains(&m) => m,
                _ => {
                    log_error(&format!(
                        "--diag-capture-max-mib / ROUTER_DIAG_CAPTURE_MAX_MIB must be in {MIN_DIAG_MAX_MIB}..={MAX_DIAG_MAX_MIB}"
                    ));
                    return EX_CONFIG;
                }
            },
            None => DEFAULT_DIAG_MAX_MIB,
        };
        let dcfg = DiagCaptureConfig {
            dir: std::path::PathBuf::from(dir_raw.trim()),
            ttl_hours,
            max_mib,
        };
        if let Err(e) = dcfg.validate() {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
        cfg.diag_events_only = cli.diag_events_only || env_flag("ROUTER_DIAG_EVENTS_ONLY");
        cfg.diag_capture = Some(dcfg);
    }
    if let Some(raw_eff) = cli.default_effort.clone().or_else(|| env_str("ROUTER_DEFAULT_EFFORT")) {
        match raw_eff.trim().parse::<i64>() {
            Ok(n) if (1..=100).contains(&n) => cfg.default_effort = Some(n),
            _ => {
                log_error("--default-effort / ROUTER_DEFAULT_EFFORT must be an integer in 1..=100");
                return EX_CONFIG;
            }
        }
    }
    let avail_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let worker_threads = match parse_worker_threads(env_str("ROUTER_WORKER_THREADS").as_deref(), avail_cpus) {
        Ok(n) => n,
        Err(e) => {
            log_error(&format!("fatal configuration error: {e}"));
            return EX_CONFIG;
        }
    };

    let lane_key_env =
        cli.lane_key_env.clone().or_else(|| env_str("LANE_KEY_ENV")).unwrap_or_else(|| "/run/lane-key.env".into());
    let client_keys =
        cli.client_keys.clone().or_else(|| env_str("CLIENT_KEYS_FILE")).unwrap_or_else(|| "/run/client-keys".into());
    let cp_keys = cli.cp_keys.clone().or_else(|| env_str("CP_KEYS_FILE")).unwrap_or_else(|| "/run/cp-keys".into());
    let keystore = match load_startup_keystore(&lane_key_env, &client_keys, &cp_keys) {
        Ok(k) => k,
        Err(e) => {
            log_error(&format!("fatal key configuration error: {e}"));
            return EX_CONFIG;
        }
    };

    let (allowed_urls, specs) = match resolve_startup_worker_config(
        cli.allowed_worker_urls.clone().or_else(|| env_str("ALLOWED_WORKER_URLS")),
        cli.workers_json.clone().or_else(|| env_str("WORKERS_JSON")),
        cli.bootstrap_empty,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            log_error(&e);
            return EX_CONFIG;
        }
    };

    let raw_state_path = cli
        .state_path
        .clone()
        .or_else(|| env_str("DEEPSEEK_ROUTER_STATE_PATH"))
        .unwrap_or_else(|| "/var/lib/deepseek-router/router-state.db".into());
    let effective_state_path: Option<String> = if cli.allow_ephemeral_state {
        None
    } else {
        let t = raw_state_path.trim();
        if t.is_empty() {
            log_error(
                "fatal safety state error: --state-path / DEEPSEEK_ROUTER_STATE_PATH required unless --allow-ephemeral-state",
            );
            return EX_CONFIG;
        }
        Some(t.to_string())
    };
    if cli.allow_ephemeral_state && cli.require_existing_safety_store_id.is_some() {
        log_error("fatal safety state error: --allow-ephemeral-state conflicts with --require-existing-safety-store-id");
        return EX_CONFIG;
    }
    if let Some(ref req_id) = cli.require_existing_safety_store_id {
        if !deepseek_router::store::is_valid_hex_32(req_id) {
            log_error("fatal safety state error: --require-existing-safety-store-id must be 32 lowercase hex chars");
            return EX_CONFIG;
        }
        cfg.require_existing_safety_store_id = Some(req_id.clone());
    }
    if let Some(owner_tok) = cli
        .start_topology_frozen_owner
        .clone()
        .or_else(|| env_str("DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER"))
        .filter(|s| !s.trim().is_empty())
    {
        let tok = owner_tok.trim().to_string();
        if !deepseek_router::store::is_valid_op_token(&tok) {
            log_error("fatal configuration error: --start-topology-frozen-owner / DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER must match ^[A-Za-z0-9._:-]{1,64}$");
            return EX_CONFIG;
        }
        cfg.start_topology_frozen_owner = Some(tok);
    }
    cfg.prefix_snapshot_path = effective_state_path
        .as_ref()
        .map(|p| std::path::PathBuf::from(format!("{p}.prefix-cache.v2")));
    // Rev 66 Option A: pre-v1 R10 JSON migration is removed; always false.
    let allow_r10 = false;
    let start_uncertain = cli.start_uncertain || env_flag("DEEPSEEK_ROUTER_START_UNCERTAIN");

    // Validate any existing shared host credit ledger BEFORE opening SQLite (`active_run=1`),
    // without creating an absent ledger yet — an absent ledger is initialized only after
    // SQLite and both TCP listeners succeed inside RouterServer::start, so a failed launch can
    // never leave behind a new ledger file that blocks rolling back to the previous floor.
    if let Some(floor_bytes) = host_credit_floor_bytes {
        if let Err(e) = HostCreditShm::preflight_existing(&cfg.host_credit_shm, floor_bytes) {
            log_error(&format!("failed to open host credit ledger: {e}"));
            return 1;
        }
    }

    let mut engine = match cfg.build_engine(allowed_urls, effective_state_path.as_deref(), allow_r10, start_uncertain) {
        Ok(e) => e,
        Err(e) => {
            log_error(&format!("fatal safety state error: {e}"));
            return EX_CONFIG;
        }
    };

    let clean_shutdown_before_serve = |store: &deepseek_router::store::SafetyStoreHandle, fallback_code: u8| -> u8 {
        // Only commit active_run=0 when this launch opened an already-clean DB; if we inherited
        // an unclean active_run=1 marker from a prior crash/failed flush, preserve active_run=1
        // across pre-serve startup failures (e.g. port-bind conflict; Review Code R7 H1).
        let allow_clean = !store.unclean_startup();
        match store.clean_shutdown(allow_clean) {
            deepseek_router::store::CleanShutdownOutcome::CleanedZero => fallback_code,
            deepseek_router::store::CleanShutdownOutcome::KeptActiveByGate => {
                log_error("startup failure cleanup kept active_run=1 by gate; next launch will enter unclean recovery");
                fallback_code
            }
            deepseek_router::store::CleanShutdownOutcome::CommitFailed(ce) => {
                log_error(&format!("clean shutdown after startup failure failed, state db keeps active_run=1: {ce}"));
                EXIT_SHUTDOWN_COMMIT_FAILED
            }
            deepseek_router::store::CleanShutdownOutcome::CommitOutcomeUnknown(ce) => {
                log_error(&format!("clean shutdown after startup failure timed out with unknown COMMIT outcome: {ce}"));
                EXIT_SHUTDOWN_COMMIT_FAILED
            }
        }
    };

    let ttl = cfg.models_ttl_s();
    for s in specs {
        match engine.add_worker_startup(&s.id, &s.url, s.expected_hosts, s.verified_rdp_tiers, ttl) {
            Ok(Some(w)) => w.attested_image_chunk_rows = s.image_chunk_cap,
            Ok(None) => {
                log_info(&format!(
                    "startup quarantined worker {} ({}) pending operator recovery or reconciliation",
                    s.id, s.url
                ));
            }
            Err(e) => {
                log_error(&format!("fatal workers configuration error: {e}"));
                return clean_shutdown_before_serve(&engine.safety_store, EX_CONFIG);
            }
        }
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            log_error(&format!("fatal runtime error: {e}"));
            return clean_shutdown_before_serve(&engine.safety_store, 1);
        }
    };
    let exit_code = rt.block_on(async move {
        use tokio::signal::unix::{signal, SignalKind};
        let store = engine.safety_store.clone();
        let (mut term, mut int) = match (signal(SignalKind::terminate()), signal(SignalKind::interrupt())) {
            (Ok(t), Ok(i)) => (t, i),
            _ => {
                log_error("fatal runtime error: cannot install signal handlers");
                return clean_shutdown_before_serve(&store, 1u8);
            }
        };
        let server = match RouterServer::start(cfg, keystore, engine).await {
            Ok(s) => s,
            Err(e) => {
                log_error(&format!("failed to start servers: {e}"));
                return clean_shutdown_before_serve(&store, 1u8);
            }
        };
        // `KeptActiveByGate` (allow_clean_zero == false) is not a process failure: the DB intentionally keeps
        // active_run='1'. A failed clean-zero COMMIT is: the disk marker is stale, so exit non-zero.
        let report = server
            .run_until(async {
                tokio::select! {
                    _ = term.recv() => {}
                    _ = int.recv() => {}
                }
                log_info("signal received, shutting down");
            })
            .await;
        match report.clean {
            deepseek_router::store::CleanShutdownOutcome::CleanedZero
            | deepseek_router::store::CleanShutdownOutcome::KeptActiveByGate => 0u8,
            deepseek_router::store::CleanShutdownOutcome::CommitFailed(e) => {
                log_error(&format!("clean shutdown failed, state db keeps active_run=1: {e}"));
                EXIT_SHUTDOWN_COMMIT_FAILED
            }
            deepseek_router::store::CleanShutdownOutcome::CommitOutcomeUnknown(e) => {
                log_error(&format!("clean shutdown timed out with unknown SQLite COMMIT outcome: {e}"));
                EXIT_SHUTDOWN_COMMIT_FAILED
            }
        }
    });
    if exit_code == EXIT_SHUTDOWN_COMMIT_FAILED {
        // Do not let `Drop for Runtime` wait indefinitely on detached `spawn_blocking` tasks
        // wedged behind SQLite lock contention after `CommitFailed` (Review Code R19 H1).
        rt.shutdown_timeout(std::time::Duration::from_millis(50));
    }
    exit_code
}

fn load_startup_keystore(
    lane_key_env: &str,
    client_keys: &str,
    cp_keys: &str,
) -> Result<KeyStore, String> {
    if cp_keys.trim().is_empty() || !Path::new(cp_keys).is_file() {
        return Err(format!("control-plane keys file missing: {cp_keys}"));
    }
    let keystore = KeyStore::from_files(
        lane_key_env,
        Path::new(client_keys).is_file().then_some(client_keys),
        Some(cp_keys),
        true,
    )
    .map_err(|e| e.to_string())?;
    if !keystore.has_usable_admin_cp_key() {
        return Err(format!(
            "control-plane keys file {cp_keys} must contain at least one usable admin role key"
        ));
    }
    Ok(keystore)
}

fn parse_shutdown_drain_timeout(raw: &str) -> Option<std::time::Duration> {
    raw.parse::<u64>().ok().filter(|n| (1..=3600).contains(n)).map(std::time::Duration::from_secs)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    ExitCode::from(run(argv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepseek_router::engine::AttestedImageChunkCap;

    fn a(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn drain_timeout_accepts_only_bounded_whole_seconds() {
        assert_eq!(RouterConfig::default().shutdown_drain_timeout.as_secs(), 30);
        for secs in [1, 600, 3600] {
            let cli = parse_cli(&a(&["--shutdown-drain-timeout-secs", &secs.to_string()])).unwrap();
            assert_eq!(parse_shutdown_drain_timeout(cli.shutdown_drain_timeout_secs.as_ref().unwrap()).unwrap().as_secs(), secs);
        }
        for invalid in ["", "0", "3601", "-1", "1.5", "NaN"] {
            assert!(parse_shutdown_drain_timeout(invalid).is_none());
        }
    }

    #[test]
    fn cli_parses_service_flags_and_inline_values() {
        let c = parse_cli(&a(&[
            "--data-port",
            "31000",
            "--admin-host=127.0.0.1",
            "--allow-ephemeral-state",
            "--rollback-mode",
            "--cost-routing-mode=active",
            "--max-body-mib",
            "384",
        ]))
        .unwrap();
        assert_eq!(c.data_port.as_deref(), Some("31000"));
        assert_eq!(c.admin_host.as_deref(), Some("127.0.0.1"));
        assert!(c.allow_ephemeral_state && c.rollback_mode && !c.start_uncertain);
        assert_eq!(c.max_body_mib.as_deref(), Some("384"));
        assert_eq!(c.cost_routing_mode.as_deref(), Some("active"));
        assert!(parse_cli(&a(&["--bogus"])).is_err());
        assert!(parse_cli(&a(&["--data-port"])).is_err());
        assert!(parse_cli(&a(&["--rollback-mode=1"])).is_err());
    }

    #[test]
    fn credit_cli_is_strict_by_default_and_accepts_explicit_overrides() {
        let defaults = parse_cli(&[]).unwrap();
        assert!(!defaults.allow_legacy_unverified_credit);
        let cli = parse_cli(&a(&["--allow-legacy-unverified-credit=true", "--host-credit-enabled=false",
            "--host-credit-shm", "/tmp/sample-credit", "--load-stale-secs=3"])).unwrap();
        assert!(cli.allow_legacy_unverified_credit);
        assert_eq!(cli.host_credit_enabled, Some(false));
        assert_eq!(cli.host_credit_shm.as_deref(), Some("/tmp/sample-credit"));
        assert_eq!(cli.load_stale_secs.as_deref(), Some("3"));
        assert!(parse_cli(&a(&["--allow-legacy-unverified-credit=yes"])).is_err());
        assert!(parse_cli(&a(&["--host-credit-shm"])).is_err());

        // Verify unified DS41_HOST_CREDIT_SHM / DSGB10_HOST_CREDIT_SHM + CLI resolution.
        use deepseek_router::host_credit::{resolve_shm_env_values, DEFAULT_PATH};
        use std::ffi::OsString;
        use std::path::PathBuf;
        let cli_enable = parse_cli(&a(&["--host-credit-enabled=true"])).unwrap();
        assert_eq!(
            resolve_host_credit_config(
                cli_enable.host_credit_enabled,
                cli_enable.host_credit_shm.as_deref(),
                resolve_shm_env_values(Some(OsString::from("off")), None),
                true,
            ),
            (true, PathBuf::from(DEFAULT_PATH))
        );
        assert_eq!(
            resolve_host_credit_config(
                defaults.host_credit_enabled,
                defaults.host_credit_shm.as_deref(),
                resolve_shm_env_values(
                    Some(OsString::from("/dev/shm/ds41-custom.shm")),
                    Some(OsString::from("/dev/shm/legacy.shm")),
                ),
                true,
            ),
            (true, PathBuf::from("/dev/shm/ds41-custom.shm"))
        );
        assert_eq!(
            resolve_host_credit_config(
                defaults.host_credit_enabled,
                defaults.host_credit_shm.as_deref(),
                resolve_shm_env_values(Some(OsString::from("0")), Some(OsString::from("/dev/shm/legacy.shm"))),
                true,
            ),
            (false, PathBuf::from(DEFAULT_PATH))
        );
    }

    #[test]
    fn missing_option_value_never_swallows_the_next_flag() {
        // M5: `--state-path --start-uncertain` must be a usage error, not state_path="--start-uncertain"
        for argv in [
            &["--state-path", "--start-uncertain"][..],
            &["--state-path", "--allow-ephemeral-state"],
            &["--data-port", "-h"],
            &["--workers-json", "--rollback-mode", "--start-uncertain"],
            &["--max-body-mib", "-1"],
            &["--client-keys", "--cp-keys", "/x"],
        ] {
            let e = parse_cli(&a(argv)).expect_err(&format!("{argv:?} must fail"));
            assert!(e.contains("expected one argument"), "{e}");
        }
        // `--opt=value` keeps working for literal values that start with '-'
        let c = parse_cli(&a(&["--state-path=-weird.db", "--start-uncertain"])).unwrap();
        assert_eq!(c.state_path.as_deref(), Some("-weird.db"));
        assert!(c.start_uncertain);
        // ordinary values and a lone "-" are still values
        let c = parse_cli(&a(&["--state-path", "/tmp/x.db", "--lane-key-env", "-"])).unwrap();
        assert_eq!((c.state_path.as_deref(), c.lane_key_env.as_deref()), (Some("/tmp/x.db"), Some("-")));
        // exit code of the whole entry point is 2 and happens before any file work
        assert_eq!(run(a(&["--state-path", "--start-uncertain"])), EX_USAGE);
    }

    #[test]
    fn max_body_mib_range_is_enforced() {
        assert_eq!(parse_max_body_mib(&Some("1".into())).unwrap(), 1);
        assert_eq!(parse_max_body_mib(&Some("384".into())).unwrap(), 384);
        for bad in ["0", "385", "-1", "abc", "", "64.5"] {
            assert!(parse_max_body_mib(&Some(bad.into())).is_err(), "{bad}");
        }
    }

    #[test]
    fn startup_worker_config_matrix_and_readme_cli_parse() {
        let allow = Some("http://198.51.100.11:8199,http://198.51.100.21:8199".to_string());
        let valid_w = Some(r#"[{"id":"ring-a","url":"http://198.51.100.11:8199"},{"id":"ring-b","url":"http://198.51.100.21:8199"}]"#.to_string());
        let empty_w = Some("[]".to_string());

        // Row 1: Missing allowlist -> always rejected (with or without --bootstrap-empty)
        assert!(resolve_startup_worker_config(None, valid_w.clone(), false).is_err());
        assert!(resolve_startup_worker_config(None, None, true).is_err());
        assert!(resolve_startup_worker_config(Some("   ".into()), empty_w.clone(), true).is_err());
        // Row 2: Allowlist present, workers missing, bootstrap_empty=false -> rejected
        assert!(resolve_startup_worker_config(allow.clone(), None, false).is_err());
        // Row 3: Allowlist present, workers empty, bootstrap_empty=false -> rejected
        assert!(resolve_startup_worker_config(allow.clone(), empty_w.clone(), false).is_err());
        // Row 4: Allowlist present, workers missing or empty, bootstrap_empty=true -> accepted
        let (a4, w4) = resolve_startup_worker_config(allow.clone(), None, true).unwrap();
        assert_eq!(a4.len(), 2);
        assert!(w4.is_empty());
        let (_, w4b) = resolve_startup_worker_config(allow.clone(), empty_w, true).unwrap();
        assert!(w4b.is_empty());
        // Row 5: Allowlist present, valid non-empty workers, bootstrap_empty=false -> accepted
        let (_, w5) = resolve_startup_worker_config(allow, valid_w.clone(), false).unwrap();
        assert_eq!(w5.len(), 2);

        // Exact command documented in router/README.md must parse cleanly.
        let argv: Vec<String> = [
            "--data-host", "127.0.0.1", "--data-port", "8080",
            "--admin-host", "127.0.0.1", "--admin-port", "18080",
            "--allowed-worker-urls", "http://198.51.100.11:8199,http://198.51.100.21:8199",
            "--workers-json", valid_w.as_deref().unwrap(),
        ].into_iter().map(String::from).collect();
        let cli = parse_cli(&argv).unwrap();
        assert_eq!(cli.data_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(cli.data_port.as_deref(), Some("8080"));
        assert_eq!(cli.admin_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(cli.admin_port.as_deref(), Some("18080"));
    }

    #[test]
    fn example_workers_json_parses_and_missing_defaults_fail_closed() {
        let sample = r#"[{"id": "ring-a", "url": "http://198.51.100.11:8000", "expected_hosts": ["n1", "n2", "n3", "n4"], "verified_rdp_tiers": [0.0, 1.0]}, {"id": "ring-b", "url": "http://198.51.100.21:8000", "expected_hosts": ["n5", "n6", "n7", "n8"], "verified_rdp_tiers": [0.0, 1.0]}]"#;
        let w = parse_workers_json(sample).unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].id, "ring-a");
        assert_eq!(w[1].expected_hosts, vec!["n5", "n6", "n7", "n8"]);
        assert_eq!(w[0].verified_rdp_tiers, Some(vec![0.0, 1.0]));
        assert!(parse_workers_json("{}").is_err());
        assert!(parse_workers_json(r#"[{"id":"a"}]"#).is_err());
        assert!(parse_workers_json(r#"[{"id":"a","url":"u","verified_rdp_tiers":[true]}]"#).is_err());
        let with_cap = parse_workers_json(
            r#"[{"id":"a","url":"u","image_chunk_cap":{"engine_gen":"deadbeefcafebabe","rows":17600}}]"#,
        ).unwrap();
        assert_eq!(
            with_cap[0].image_chunk_cap,
            Some(AttestedImageChunkCap { engine_gen: 0xdeadbeefcafebabe, max_rows: 17600 }),
        );
        assert!(parse_workers_json(r#"[{"id":"a","url":"u","image_chunk_cap":{"engine_gen":"0","rows":17600}}]"#).is_err());
        assert!(parse_workers_json(r#"[{"id":"a","url":"u","image_chunk_cap":{"engine_gen":"1","rows":0}}]"#).is_err());
    }

    #[test]
    fn worker_threads_defaults_and_env_override_enforced() {
        assert_eq!(parse_worker_threads(None, 20).unwrap(), 8);
        assert_eq!(parse_worker_threads(None, 8).unwrap(), 8);
        assert_eq!(parse_worker_threads(None, 4).unwrap(), 4);
        assert_eq!(parse_worker_threads(None, 0).unwrap(), 1);
        assert_eq!(parse_worker_threads(Some("1"), 20).unwrap(), 1);
        assert_eq!(parse_worker_threads(Some("16"), 20).unwrap(), 16);
        assert_eq!(parse_worker_threads(Some("64"), 20).unwrap(), 64);
        for bad in ["0", "65", "-1", "abc", "", "8.5"] {
            assert!(parse_worker_threads(Some(bad), 20).is_err(), "{bad}");
        }
    }

    #[test]
    fn mem_threshold_cli_and_env_validation_enforced() {
        use std::ffi::OsString;
        #[cfg(unix)]
        use std::os::unix::ffi::OsStringExt;

        // Defaults unified with frontend (4.0 / 5.0 GiB)
        assert_eq!(
            parse_mem_threshold_gib("low", None, None, DEFAULT_MEM_LOW_HARD_GIB).unwrap(),
            4.0
        );
        assert_eq!(
            parse_mem_threshold_gib("high", None, None, DEFAULT_MEM_HIGH_OK_GIB).unwrap(),
            5.0
        );

        // CLI parsing (space, inline, duplicate last-wins)
        let c = parse_cli(&a(&[
            "--mem-low-hard-gib", "4.5",
            "--mem-low-hard-gib=4.0",
            "--mem-high-ok-gib", "5.0",
        ]))
        .unwrap();
        assert_eq!(c.mem_low_hard_gib.as_deref(), Some("4.0"));
        assert_eq!(c.mem_high_ok_gib.as_deref(), Some("5.0"));

        // Missing value & space-separated negative fail parse_cli (EX_USAGE = 2)
        for bad_cli in [
            &["--mem-low-hard-gib"][..],
            &["--mem-high-ok-gib"],
            &["--mem-low-hard-gib", "-1"],
            &["--mem-high-ok-gib", "--rollback-mode"],
        ] {
            assert!(parse_cli(&a(bad_cli)).is_err(), "{bad_cli:?}");
            assert_eq!(run(a(bad_cli)), EX_USAGE, "{bad_cli:?}");
        }

        // CLI overrides even invalid env; valid env works; boundary 1024.0 accepted
        assert_eq!(
            parse_mem_threshold_gib("low", Some("4.0"), Some(OsString::from("bad")), 5.0).unwrap(),
            4.0
        );
        assert_eq!(
            parse_mem_threshold_gib("low", None, Some(OsString::from("4.25")), 5.0).unwrap(),
            4.25
        );
        assert_eq!(
            parse_mem_threshold_gib("high", Some("128"), None, 6.0).unwrap(),
            128.0
        );

        // Invalid numeric strings (including NaN, inf, signed zero, subnormal, <0.1, >128 / MiB typos, empty)
        for bad in [
            "", "   ", "0", "0.0", "-0.0", "-1", "-4.0", "0.05", "NaN", "inf", "-inf",
            "1e-320", "128.01", "512", "4096", "abc",
        ] {
            assert!(
                parse_mem_threshold_gib("low", Some(bad), None, 5.0).is_err(),
                "CLI must reject {bad:?}"
            );
            assert!(
                parse_mem_threshold_gib("low", None, Some(OsString::from(bad)), 5.0).is_err(),
                "ENV must reject {bad:?}"
            );
        }

        #[cfg(unix)]
        {
            let non_utf8 = OsString::from_vec(vec![0xff, 0xfe]);
            assert!(
                parse_mem_threshold_gib("low", None, Some(non_utf8), 5.0).is_err(),
                "non-UTF-8 env must fail closed, not silently fall back to default"
            );
        }

        // Inline negative, inverted pair, and low > default high all fail EX_CONFIG (78) BEFORE opening SQLite
        let tmp_state = std::env::temp_dir().join(format!(
            "ds-router-bad-mem-thresh-{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_state);
        let state_str = tmp_state.to_string_lossy().to_string();
        for bad_run in [
            vec!["--mem-low-hard-gib=-1".into(), "--state-path".into(), state_str.clone()],
            vec!["--mem-low-hard-gib=NaN".into(), "--state-path".into(), state_str.clone()],
            vec![
                "--mem-low-hard-gib=6.0".into(),
                "--mem-high-ok-gib=5.0".into(),
                "--state-path".into(),
                state_str.clone(),
            ],
            vec!["--mem-low-hard-gib=7.0".into(), "--state-path".into(), state_str.clone()],
            vec![
                "--diag-capture-dir".into(),
                "/tmp/ds-diag-test".into(),
                "--diag-capture-ttl-hours".into(),
                "73".into(),
                "--state-path".into(),
                state_str.clone(),
            ],
            vec![
                "--diag-capture-dir".into(),
                "/tmp/ds-diag-test".into(),
                "--diag-capture-ttl-hours".into(),
                "0".into(),
                "--state-path".into(),
                state_str.clone(),
            ],
            vec![
                "--diag-capture-dir".into(),
                "/tmp/ds-diag-test".into(),
                "--diag-capture-max-mib".into(),
                "16".into(),
                "--state-path".into(),
                state_str.clone(),
            ],
        ] {
            assert_eq!(run(bad_run.clone()), EX_CONFIG, "{bad_run:?}");
            assert!(!tmp_state.exists(), "SQLite state file must not be created on config error");
        }
    }

    #[test]
    fn warm_nest_disk_probe_cli_and_env_precedence() {
        for (args, ds, alias, expected) in [
            (vec![], None, None, Some(false)),
            (vec![], None, Some("yes"), Some(true)),
            (vec![], Some("0"), Some("1"), Some(false)),
            (vec![], Some("invalid"), None, None),
            (vec!["--warm-nest-new-images-disk-probe"], Some("0"), None, Some(true)),
            (vec!["--warm-nest-new-images-disk-probe=false"], None, Some("1"), Some(false)),
        ] {
            let cli = parse_cli(&args.into_iter().map(str::to_owned).collect::<Vec<_>>()).unwrap();
            let result = parse_disk_probe(cli.warm_nest_new_images_disk_probe, |name| match name {
                "DS_ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE" => ds.map(str::to_owned),
                "ROUTER_WARM_NEST_NEW_IMAGES_DISK_PROBE" => alias.map(str::to_owned),
                _ => panic!("unexpected probe flag"),
            });
            assert_eq!(result.ok(), expected);
        }
    }

    #[test]
    fn warm_nest_ram_probe_cli_and_env_parsing() {
        let a = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_cli(&a(&[])).unwrap().warm_nest_ram_probe_enabled, None);
        assert_eq!(
            parse_cli(&a(&["--warm-nest-ram-probe-enabled"])).unwrap().warm_nest_ram_probe_enabled,
            Some(true)
        );
        assert_eq!(
            parse_cli(&a(&["--warm-nest-ram-probe-enabled=false"])).unwrap().warm_nest_ram_probe_enabled,
            Some(false)
        );
        assert!(parse_cli(&a(&["--warm-nest-ram-probe-enabled=maybe"])).is_err());

        assert_eq!(parse_bool_option("k", None, None, true).unwrap(), true);
        assert_eq!(parse_bool_option("k", None, Some("false"), true).unwrap(), false);
        assert_eq!(parse_bool_option("k", None, Some("0"), true).unwrap(), false);
        assert_eq!(parse_bool_option("k", None, Some("no"), true).unwrap(), false);
        assert_eq!(parse_bool_option("k", None, Some("1"), false).unwrap(), true);
        assert_eq!(parse_bool_option("k", Some(false), Some("invalid"), true).unwrap(), false);
        assert!(parse_bool_option("k", None, Some("invalid"), true).is_err());
    }

    #[test]
    fn prefix_shadow_cap_cli_and_env_parsing_and_alignment() {
        let a = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Default 100_000, `0` disables, `4..=100_000` aligns down to multiple of 4.
        assert_eq!(parse_prefix_shadow_cap(&None, None).unwrap(), 100_000);
        assert_eq!(parse_prefix_shadow_cap(&Some("0".into()), Some("16")).unwrap(), 0);
        assert_eq!(parse_prefix_shadow_cap(&None, Some("0")).unwrap(), 0);
        assert_eq!(parse_prefix_shadow_cap(&Some("7".into()), None).unwrap(), 4);
        assert_eq!(parse_prefix_shadow_cap(&Some("15".into()), None).unwrap(), 12);
        assert_eq!(parse_prefix_shadow_cap(&None, Some(" 99999 ")).unwrap(), 99_996);
        assert_eq!(parse_prefix_shadow_cap(&Some("100000".into()), None).unwrap(), 100_000);
        // Bounds / invalid inputs rejected cleanly.
        for bad in ["1", "2", "3", "100001", "-4", "abc", ""] {
            assert!(parse_prefix_shadow_cap(&Some(bad.into()), None).is_err(), "bad={bad}");
        }
        // CLI parser + EX_CONFIG without SQLite creation.
        let cli = parse_cli(&a(&["--prefix-shadow-cap=42"])).unwrap();
        assert_eq!(cli.prefix_shadow_cap.as_deref(), Some("42"));
        assert_eq!(parse_prefix_shadow_cap(&cli.prefix_shadow_cap, None).unwrap(), 40);

        let tmp_state = std::env::temp_dir().join(format!(
            "ds-router-bad-prefix-shadow-{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_state);
        for bad in ["3", "100001", "notanumber"] {
            let argv = vec![
                format!("--prefix-shadow-cap={bad}"),
                "--state-path".into(),
                tmp_state.to_string_lossy().into_owned(),
            ];
            assert_eq!(run(argv), EX_CONFIG);
            assert!(!tmp_state.exists());
        }
    }

    #[test]
    fn startup_cp_keys_gate_requires_readable_file_with_admin_role() {
        use std::time::{SystemTime, UNIX_EPOCH};

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let td = TempDir(std::env::temp_dir().join(format!(
            "ds-router-cp-keys-gate-{}-{}",
            std::process::id(),
            ns
        )));
        std::fs::create_dir_all(&td.0).unwrap();

        let write = |name: &str, content: &str| -> String {
            let p = td.0.join(name);
            std::fs::write(&p, content).unwrap();
            p.to_string_lossy().into_owned()
        };

        let lane = write("lane.env", "LANE_API_KEY=lane-startup-secret\n");
        let missing_client = td.0.join("missing-client-keys").to_string_lossy().into_owned();
        let missing_cp = td.0.join("missing-cp-keys").to_string_lossy().into_owned();
        let empty_cp = write("empty-cp-keys", "# comments only\n\n");
        let viewer_only_cp = write(
            "viewer-cp-keys",
            r#"{"id":"v1","name":"audit","role":"viewer","key":"viewer-only-secret"}
"#,
        );
        let colliding_admin_cp = write(
            "colliding-admin-cp-keys",
            "a1:ops:admin:lane-startup-secret\n",
        );
        let valid_admin_cp = write(
            "valid-admin-cp-keys",
            "v1:audit:viewer:viewer-secret\na1:ops:admin:admin-startup-secret\n",
        );

        // Missing, empty, viewer-only, and data-plane-colliding cp-keys files MUST fail closed.
        assert!(load_startup_keystore(&lane, &missing_client, &missing_cp).is_err());
        assert!(load_startup_keystore(&lane, &missing_client, &empty_cp).is_err());
        assert!(load_startup_keystore(&lane, &missing_client, &viewer_only_cp).is_err());
        assert!(load_startup_keystore(&lane, &missing_client, &colliding_admin_cp).is_err());

        // Valid admin key is accepted (even when optional client-keys file is absent).
        let ks = load_startup_keystore(&lane, &missing_client, &valid_admin_cp).unwrap();
        assert!(ks.has_usable_admin_cp_key());

        // End-to-end CLI startup returns EX_CONFIG (78) without creating SQLite, including --bootstrap-empty.
        let tmp_state = td.0.join("should-not-exist.db");
        let state_str = tmp_state.to_string_lossy().into_owned();
        for (cp_path, bootstrap_empty) in [
            (&missing_cp, false),
            (&missing_cp, true),
            (&empty_cp, false),
            (&empty_cp, true),
            (&viewer_only_cp, false),
            (&viewer_only_cp, true),
            (&colliding_admin_cp, true),
        ] {
            let mut argv = vec![
                "--lane-key-env".into(),
                lane.clone(),
                "--client-keys".into(),
                missing_client.clone(),
                "--cp-keys".into(),
                cp_path.clone(),
                "--allowed-worker-urls".into(),
                "http://127.0.0.1:8199".into(),
                "--host-credit-enabled=false".into(),
                "--state-path".into(),
                state_str.clone(),
            ];
            if bootstrap_empty {
                argv.push("--bootstrap-empty".into());
            } else {
                argv.push("--workers-json".into());
                argv.push(r#"[{"id":"w0","url":"http://127.0.0.1:8199"}]"#.into());
            }
            assert_eq!(
                run(argv),
                EX_CONFIG,
                "cp_path={cp_path} bootstrap_empty={bootstrap_empty}"
            );
            assert!(
                !tmp_state.exists(),
                "SQLite state file must not be created on cp-keys startup error"
            );
        }
    }
}
