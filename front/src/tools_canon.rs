//! `--sort-tool-keys` / `DS41_SORT_TOOL_KEYS=1`: the keys in the parameters of all tools in alphabetical order.
//!
//! Off by default: DeepSeek's encoder writes a tool as the client sent it (`json.dumps(tool, ensure_ascii=False)`, `to_json` and
//! `render_tools` in the `encoding/encoding.py` of the checkpoint), and the model knows `"type"` before `"enum"`. With the sorted
//! table it wrote `>="` for `>=` in 10 of 13 tool calls, and none wrong with the table as sent.
//!
//! The production frontend always sorts, because one client sent the keys of the same table in another order from turn to turn,
//! and the engine then finds only the prefix up to the first difference. For such a client the switch trades the one for the other.

#![allow(dead_code)]

use crate::json::JsonVal;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CanonStats {
    pub canonicalized_requests: u64,
    pub reordered_objects: u64,
}

static TOOLS_JSON_CANONICALIZED_TOTAL: AtomicU64 = AtomicU64::new(0);
static TOOLS_JSON_CANONICALIZED_OBJS: AtomicU64 = AtomicU64::new(0);

static SORTS: AtomicBool = AtomicBool::new(false);

/// At startup. `flag` is `--sort-tool-keys`.
pub fn set(flag: bool) {
    SORTS.store(flag || std::env::var("DS41_SORT_TOOL_KEYS").as_deref() == Ok("1"), Ordering::Relaxed);
}

pub fn sorts() -> bool {
    #[cfg(test)]
    if SORTS_IN_THIS_TEST.get() {
        return true;
    }
    SORTS.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    pub static SORTS_IN_THIS_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn record_request_canonicalized(reordered_objs: u64) {
    if reordered_objs > 0 {
        TOOLS_JSON_CANONICALIZED_TOTAL.fetch_add(1, Ordering::Relaxed);
        TOOLS_JSON_CANONICALIZED_OBJS.fetch_add(reordered_objs, Ordering::Relaxed);
    }
}

pub fn snapshot() -> CanonStats {
    CanonStats {
        canonicalized_requests: TOOLS_JSON_CANONICALIZED_TOTAL.load(Ordering::Relaxed),
        reordered_objects: TOOLS_JSON_CANONICALIZED_OBJS.load(Ordering::Relaxed),
    }
}

pub fn prometheus() -> String {
    let s = snapshot();
    format!(
        "# TYPE tools_json_canonicalized_total counter\ntools_json_canonicalized_total {}\n\
         # TYPE tools_json_canonicalized_objs counter\ntools_json_canonicalized_objs {}\n",
        s.canonicalized_requests, s.reordered_objects
    )
}

pub(crate) fn canonicalize_value(val: &JsonVal) -> (JsonVal, u64) {
    canonicalize_inner(val, 0)
}

fn canonicalize_inner(val: &JsonVal, depth: usize) -> (JsonVal, u64) {
    if depth > 256 {
        return (val.clone(), 0);
    }
    match val {
        JsonVal::Null | JsonVal::Bool(_) | JsonVal::Num(_) | JsonVal::Str(_) | JsonVal::IntArr(_) => (val.clone(), 0),
        JsonVal::Arr(items) => {
            let mut total_reordered = 0u64;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let (canon, r) = canonicalize_inner(item, depth + 1);
                total_reordered = total_reordered.saturating_add(r);
                out.push(canon);
            }
            (JsonVal::Arr(out), total_reordered)
        }
        JsonVal::Obj(entries) => {
            // Resolve Python dict duplicate-key semantics (first position, last value) BEFORE
            // recursing so overwritten values do not inflate canonicalization counters (`L2`).
            let mut pos: HashMap<&str, usize> = HashMap::with_capacity(entries.len());
            let mut surviving: Vec<(&str, &JsonVal)> = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                if let Some(&idx) = pos.get(k.as_str()) {
                    surviving[idx].1 = v;
                } else {
                    pos.insert(k.as_str(), surviving.len());
                    surviving.push((k.as_str(), v));
                }
            }
            let mut total_reordered = 0u64;
            let mut dedup: Vec<(String, JsonVal)> = Vec::with_capacity(surviving.len());
            for (k, v) in surviving {
                let (canon_v, r) = canonicalize_inner(v, depth + 1);
                total_reordered = total_reordered.saturating_add(r);
                dedup.push((k.to_string(), canon_v));
            }
            let already_sorted = dedup.windows(2).all(|w| w[0].0 <= w[1].0);
            if !already_sorted {
                dedup.sort_by(|a, b| a.0.cmp(&b.0));
                total_reordered = total_reordered.saturating_add(1);
            }
            (JsonVal::Obj(dedup), total_reordered)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn canonicalizes_nested_schemas_preserves_arrays_and_types() {
        let a = parse_json(
            r#"{"type":"object","required":["z_field","a_field"],"properties":{"window":{"type":"string"},"count":{"type":"integer","default":1,"max":12345678901234567890123,"ratio":1.50,"neg_zero":-0,"zero_f":-0.0,"flag":true,"nil":null},"nested_arr":[{"z":1,"a":2},{"y":3,"b":4}]}}"#,
        )
        .unwrap();
        let b = parse_json(
            r#"{"properties":{"nested_arr":[{"a":2,"z":1},{"b":4,"y":3}],"count":{"nil":null,"flag":true,"zero_f":-0.0,"neg_zero":-0,"ratio":1.5,"max":12345678901234567890123,"default":1,"type":"integer"},"window":{"type":"string"}},"required":["z_field","a_field"],"type":"object"}"#,
        )
        .unwrap();
        let (ca, ra) = canonicalize_value(&a);
        let (cb, rb) = canonicalize_value(&b);
        assert!(ra > 0 && rb > 0);
        let sa = ca.to_python_json();
        let sb = cb.to_python_json();
        assert_eq!(sa, sb);
        // Array element order preserved!
        assert!(sa.contains(r#""required": ["z_field", "a_field"]"#), "{sa}");
        // Types & exact large integer preserved!
        assert!(sa.contains("12345678901234567890123"), "{sa}");
        assert!(sa.contains(r#""flag": true"#), "{sa}");
        assert!(sa.contains(r#""nil": null"#), "{sa}");
        assert!(sa.contains(r#""neg_zero": 0"#), "{sa}");
        assert!(sa.contains(r#""zero_f": -0.0"#), "{sa}");

        // Already-sorted input reports 0 reordered objects.
        let sorted = parse_json(&sa).unwrap();
        let (cc, rc) = canonicalize_value(&sorted);
        assert_eq!(rc, 0);
        assert_eq!(cc.to_python_json(), sa);

        // L2: overwritten duplicate-key nested object must NOT increment reordered count.
        let dup_overwritten = parse_json(r#"{"a":{"z":1,"a":2},"a":{"a":3,"z":4}}"#).unwrap();
        let (cd, rd) = canonicalize_value(&dup_overwritten);
        assert_eq!(rd, 0);
        assert_eq!(cd.to_python_json(), r#"{"a": {"a": 3, "z": 4}}"#);
    }
}
