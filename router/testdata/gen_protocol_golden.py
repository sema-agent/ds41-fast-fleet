#!/usr/bin/env python3
"""Historical Phase-1 golden generator (`tools/deepseek-router/protocol.py` + orjson).

NOTE: `tools/deepseek-router-rs/src/protocol.rs` later became the active source of truth and added
Anthropic canonical system/tool normalization (`ant_system_empty_str`, `ant_basic`, ...), OpenAI
`developer` lowering, assistant block separator parity, `tool_choice: none` skipping, `MAX_DEPTH=64`,
2 MiB preamble budgets, protocol-neutral image summaries, and sampled 64-anchor prefixes.
The oracle adapters below align the OpenAI input field and the dyadic sampling grid. Other legacy
canonicalization differences remain.
Accordingly, this script refuses to run unless `--allow-legacy-divergence` is passed, and supports
atomic `--output <path>` instead of shell redirection so refused runs never truncate existing fixtures.

Usage:
    PYTHONPATH=/tmp/orjson-lib python3 gen_protocol_golden.py --allow-legacy-divergence --output /tmp/protocol_golden.json
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

_ap = argparse.ArgumentParser(add_help=True)
_ap.add_argument(
    "--allow-legacy-divergence",
    action="store_true",
    help="Emit legacy Python oracle output (diverges from Rust canonical Anthropic/developer handling).",
)
_ap.add_argument(
    "--output",
    default="-",
    help="Destination path (atomically written via temp file + rename; default '-' writes stdout).",
)
_args, _ = _ap.parse_known_args()
if not _args.allow_legacy_divergence:
    sys.stderr.write(
        "Refusing to regenerate protocol_golden.json from legacy protocol.py: "
        "tools/deepseek-router/protocol.py predates Rust canonical Anthropic/developer rules.\n"
        "Pass --allow-legacy-divergence (and --output <path>) only if you intentionally want legacy Python output.\n"
    )
    sys.exit(2)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "deepseek-router"))
import orjson  # noqa: E402
import protocol as P  # noqa: E402

# Rust `src/protocol.rs` raised MAX_DEPTH (8 -> 64) and large preamble budgets (16384 / 1 MiB -> 65536 / 2 MiB).
# Pin the same limits on the imported Python oracle module without modifying legacy `tools/deepseek-router/protocol.py`.
P.MAX_DEPTH = 64
P.PREAMBLE_NODES_LARGE = 65536
P.PREAMBLE_BYTES_LARGE = 2_097_152


def sample_anchor_indices(length, *, lookup=False):
    if length <= 64:
        return list(range(length))
    lo, hi = 16, length - 32
    stride = 1
    while (hi - 1) // stride - (lo - 1) // stride > 16:
        stride *= 2
    middle = list(range((lo + stride - 1) // stride * stride, hi, stride))
    half = stride // 2
    finer = [i for i in range((lo + half - 1) // half * half, hi, half) if i % stride]
    slots = 16 - len(middle) + (16 if lookup else 0)
    if slots:
        middle = sorted(middle + finer[-slots:])
    return list(range(lo)) + middle + list(range(hi, length))


def finish_sampled(builder):
    # Golden anchors model writes. The router probes up to 16 additional read-only checkpoints.
    builder._flush_buf()
    return [builder.anchors[i] for i in sample_anchor_indices(len(builder.anchors))]


# The old tail and both query grids must share the same deepest checkpoint.
old_tail_sample = set(sample_anchor_indices(1000))
for appended_length in (1056, 1057):
    assert max(old_tail_sample.intersection(sample_anchor_indices(appended_length, lookup=True))) == 992


def openai_content(msg, _role):
    content = msg.get("content")
    return content if isinstance(content, list) else None


P._StreamingAnchorBuilder.finish = finish_sampled
P._openai_effective_blocks = openai_content


def expand(t):
    if isinstance(t, dict):
        if set(t.keys()) == {"$rep"}:
            unit, n = t["$rep"]
            return unit * n
        return {k: expand(v) for k, v in t.items()}
    if isinstance(t, list):
        return [expand(v) for v in t]
    return t


def b16(b):
    return hashlib.blake2b(b, digest_size=16).hexdigest()


def rep(unit, n):
    return {"$rep": [unit, n]}


B64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVphYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkrLw"  # 86 chars, coprime-ish
UNI = "héllo😀wörld中文/路径?q=1&x=é"  # non-ASCII, includes astral plane
ASCII_URL = "https://example.com/images/a/b/c/%s.png?sig=" % ("x" * 17)

cases = []


def case(name, endpoint, body=None, raw=None, sk=None, default_thinking=True, auth_only=False, tiers=None, force_large=False):
    cases.append(dict(name=name, endpoint=endpoint, body=body, raw=raw, sk=sk, default_thinking=default_thinking,
                      auth_only=auth_only, tiers=tiers, force_large=force_large))


OAI = "/v1/chat/completions"
ANT = "/v1/messages"
ANT2 = "/anthropic/v1/messages"
CNT = "/v1/messages/count_tokens"

# ---- OpenAI basics ----
case("oai_basic", OAI, {"model": "ds-v4", "stream": True, "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "hello 世界"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "again"}]})
case("oai_tools_multi_turn", OAI, {"model": "ds-v4:nsfw", "prompt_cache_key": "sess-1", "messages": [
    {"role": "user", "content": [{"type": "text", "text": "q1"}]},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}],
     "reasoning_content": "thinking..."},
    {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "result"},
    {"role": "assistant", "content": "done", "reasoning_content": "more thought"},
    {"role": "user", "content": "q2"}],
    "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "integer", "minimum": -3, "maximum": 9007199254740993}, "b": {"type": "number"}}, "required": ["a"]}}}]})
case("oai_tool_ids_nonstring", OAI, {"model": "m", "messages": [
    {"role": "tool", "tool_call_id": 5, "name": None, "content": "x"},
    {"role": "tool", "tool_call_id": None, "content": "y"},
    {"role": "tool", "name": ["a", {"b": 1}], "content": "z"},
    {"role": "user", "content": "u"}]})
case("oai_images_small", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "look"},
    {"type": "image_url", "image_url": {"url": ASCII_URL, "detail": "high" * 20}, "image_key": "k1"},
    {"type": "image_url", "image_url": ASCII_URL + "2", "fingerprint": "fp"},
    {"type": "image_url", "image_url": None},
    {"type": "image_url", "image_url": {"url": 12}},
    {"type": "image", "url": "http://a/b.png"},
    {"type": "image", "url": "data:image/png;base64,AAAA", "data": "AAAA"},
    {"type": "image", "source": {"url": "http://s/u.png"}},
    {"type": "image", "source": {"data": "ZZZZ", "media_type": "image/png" + "x" * 80}},
    {"type": "image", "source": {"url": "http://s/u2.png", "data": "QQ"}, "key": "kk"},
    {"type": "image", "data": "RAWDATA"},
    {"type": "image", "url": "data:image/png;base64,AAAA"},
    {"type": "image"},
    {"type": "image", "source": "str"},
    {"type": "image_url", "image_url": {"url": UNI * 3}}]}]})
case("oai_content_blocks", OAI, {"model": "m", "messages": [
    {"role": "user", "content": "plain", "content_blocks": [{"type": "text", "text": "from blocks"}]},
    {"role": "user", "content": "plain2", "content_blocks": []},
    {"role": "assistant", "content": "a", "content_blocks": [{"type": "text", "text": "ab"}]},
    {"role": "user", "content": [], "content_blocks": []},
    {"role": "user", "content": "last"}]})
case("oai_tool_result_block", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "t", "content": [
        {"type": "text", "text": "r"}, {"type": "image", "url": "http://x/y.png"},
        {"type": "image_url", "image_url": {"url": "http://x/z.png"}}, {"foo": [1, 2.5, None, True]}, "s", 3], "is_error": False},
    {"type": "tool_result", "content": "not list"},
    {"type": "mystery", "a": {"b": {"c": [1, 2, 3]}}}]}]})
case("oai_non_dict_messages", OAI, {"model": "m", "messages": ["str-msg", 5, None, {"role": "user", "content": "ok"}, [1, 2]]})
case("oai_content_weird", OAI, {"model": "m", "messages": [
    {"role": "user", "content": {"a": 1}}, {"role": "user", "content": 7}, {"role": "user"}, {"role": 5, "content": "x"},
    {"content": "no role"}, {"role": "user", "content": [1, "s", None, {"type": "text", "text": 5}]}]})
case("oai_messages_not_list", OAI, {"model": "m", "messages": "hello"})
case("oai_no_messages", OAI, {"model": "m"})
case("oai_unicode_keys", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "mystery", "键": 1, "é": 2, "zz": 3, "k" * 1500: 4, "ü" * 600: 5, "ü" * 2000: 6}]}]})

# ---- model / rdp ----
case("oai_model_whitespace_nsfw", OAI, {"model": "  ds:nsfw \n", "messages": [{"role": "user", "content": "x"}]})
case("oai_long_model", OAI, {"model": "m" * 400 + ":nsfw", "messages": [{"role": "user", "content": "x"}]})
for nm, v in [("int1", "1"), ("float1", "1.0"), ("int0", "0"), ("float0", "0.0"), ("neg0", "-0.0"), ("bool", "true"), ("null", "null"),
              ("str", '"1"'), ("half", "0.5"), ("two", "2"), ("tiny", "1e-7"), ("big", "1e20"), ("bigint", "123456789012345678901234"),
              ("near", "1.0000001"), ("arr", "[1]"), ("e5", "0.00001"), ("neg", "-1")]:
    case("oai_rdp_" + nm, OAI, raw='{"model":"m:nsfw","custom_params":{"rdp_lambda":%s},"messages":[{"role":"user","content":"x"}]}' % v)
case("oai_rdp_tiers_custom", OAI, raw='{"model":"m","custom_params":{"rdp_lambda":0.5},"messages":[]}', tiers=[0.0, 0.5, 1.0])
case("oai_rdp_tiers_custom_miss", OAI, raw='{"model":"m","custom_params":{"rdp_lambda":0.75},"messages":[]}', tiers=[0.0, 0.5, 1.0])
case("oai_custom_params_not_dict", OAI, {"model": "m:nsfw", "custom_params": [1], "messages": []})
case("ant_bracket_nsfw", ANT, {"model": "claude-x[1m]:nsfw", "messages": [{"role": "user", "content": "x"}]})
case("ant_bracket_after_nsfw", ANT, {"model": "claude-x:nsfw[1m]", "messages": [{"role": "user", "content": "x"}]})
case("ant_bracket_bad", ANT, {"model": "claude-x[1 m]:nsfw", "messages": []})
case("ant_bracket_empty", ANT, {"model": "claude-x[]:nsfw", "messages": []})
case("ant_ignores_custom_params", ANT2, {"model": "claude-x", "custom_params": {"rdp_lambda": 1}, "messages": []})

# ---- thinking / effort ----
for i, extra in enumerate([
    {"chat_template_kwargs": {"thinking": False}},
    {"chat_template_kwargs": {"thinking": "off"}},
    {"chat_template_kwargs": {"thinking": "  No "}},
    {"chat_template_kwargs": {"thinking": "yes"}},
    {"chat_template_kwargs": {"thinking": 0}},
    {"chat_template_kwargs": {"thinking": []}},
    {"chat_template_kwargs": {"thinking": [0]}},
    {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}},
    {"chat_template_kwargs": "notdict", "thinking": {"type": "disabled"}},
    {"thinking": {"type": "enabled"}, "reasoning_effort": "none"},
    {"thinking": {"type": "adaptive"}},
    {"reasoning_effort": "none"},
    {"reasoning_effort": "high"},
    {"reasoning_effort": 5},
    {"reasoning_effort": 1.5},
    {"reasoning_effort": True},
    {"reasoning_effort": ["a", "b'c", {"k": None, "z": [1, 2.5]}]},
    {"reasoning_effort": "x" * 100},
    {"reasoning": {"effort": "none"}},
    {"reasoning": {"effort": "medium", "reasoning_effort": "q"}},
    {"reasoning": {"reasoning_effort": "q2"}},
    {"reasoning": {"enabled": False}},
    {"reasoning": {"enabled": "0"}},
    {"reasoning": {"enabled": True, "effort": None}},
    {"chat_template_kwargs": {"reasoning_effort": "max"}, "reasoning_effort": "low"},
]):
    b = {"model": "m", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y", "reasoning_content": "rc"}]}
    b.update(extra)
    case("oai_think_%02d" % i, OAI, b)
case("oai_default_thinking_false", OAI, {"model": "m", "messages": [{"role": "user", "content": "x"}]}, default_thinking=False)
for i, extra in enumerate([
    {"thinking": {"type": "enabled"}}, {"thinking": {"type": "adaptive"}}, {"thinking": {"type": "disabled"}},
    {"thinking": {"type": "between_tools"}}, {"thinking": {"type": "weird"}}, {"thinking": "enabled"},
    {"output_config": {"effort": "xhigh"}}, {"output_config": {"effort": "bogus"}}, {"output_config": {"effort": 5}},
    {"output_config": "x"},
]):
    b = {"model": "claude", "messages": [{"role": "user", "content": "x"}]}
    b.update(extra)
    case("ant_think_%02d" % i, ANT, b, default_thinking=(i % 2 == 0))

# ---- session key ----
case("sk_header", OAI, {"model": "m", "prompt_cache_key": "body-key", "messages": []}, sk="hdr-key")
case("sk_body", OAI, {"model": "m", "prompt_cache_key": "body-key", "messages": []})
case("sk_none", OAI, {"model": "m", "messages": []})
case("sk_empty_header_falls_back", OAI, {"model": "m", "prompt_cache_key": "bk", "messages": []}, sk="")
case("sk_long", OAI, {"model": "m", "prompt_cache_key": "k" * 257, "messages": []})
case("sk_256", OAI, {"model": "m", "prompt_cache_key": "k" * 256, "messages": []})
case("sk_unicode_bytes_over", OAI, {"model": "m", "prompt_cache_key": "é" * 129, "messages": []})
case("sk_unicode_ok", OAI, {"model": "m", "prompt_cache_key": "é" * 128, "messages": []})
case("sk_nonstr", OAI, {"model": "m", "prompt_cache_key": 5, "messages": []})
case("sk_header_nsfw_family", OAI, {"model": "m:nsfw", "messages": []}, sk="h")

# ---- endpoints / errors ----
case("count_tokens", CNT, {"model": "claude[1m]", "messages": [{"role": "user", "content": "x"}], "tools": [{"name": "t"}]})
case("auth_only", OAI, {"model": "m:nsfw", "messages": [{"role": "user", "content": "x"}]}, auth_only=True)
case("invalid_json", OAI, raw='{"model": "m", ')
case("invalid_json_anthropic", ANT, raw='{"a":1,}')
case("not_object", OAI, raw='[1,2,3]')
case("trailing_garbage", OAI, raw='{"model":"m"} x')
case("lone_surrogate", OAI, raw='{"model":"\\ud800"}')
case("empty_body", OAI, raw='')
case("dup_keys", OAI, raw='{"model":"a","messages":[{"role":"user","content":"first"}],"model":"b:nsfw","messages":[{"role":"user","content":"second","content":"third"}],"stream":false,"stream":true}')
case("dup_keys_nested", ANT, raw='{"model":"m","system":{"a":1,"b":2,"a":3},"messages":[{"role":"user","content":[{"type":"text","text":"x","type":"text"}]}]}')
case("numbers_in_tools", OAI, raw='{"model":"m","tools":[{"n":[0,-0,1,-1,1.0,-0.0,1e2,1E2,1.5e-7,1e-5,1e-6,0.00001234,123456789012345678,18446744073709551615,18446744073709551616,-9223372036854775808,-9223372036854775809,1e15,1e16,1.2345678901234567e16,0.1,100.0,5e-324,1.7976931348623157e308]}],"messages":[{"role":"user","content":"x"}]}')
case("escapes_in_strings", OAI, raw='{"model":"m","messages":[{"role":"user","content":"a\\n\\t\\"\\\\\\/\\u0000\\u001f\\u007f\\u00e9\\ud83d\\ude00\\u2028 \\b\\f\\r"},{"role":"user","content":[{"type":"mystery","k\\u00e9y":"v\\ud83d\\ude00","x\\u0000":null}]}]}')

# ---- anthropic structure ----
case("ant_basic", ANT, {"model": "claude", "system": "sys prompt", "messages": [
    {"role": "user", "content": "hi"}, {"role": "assistant", "content": [{"type": "text", "text": "yo"}]},
    {"role": "user", "content": [{"type": "text", "text": "again", "cache_control": {"type": "ephemeral"}}]}]})
case("ant_system_blocks_cc", ANT2, {"model": "claude", "cache_control": {"x": 1}, "system": [
    {"type": "text", "text": "s1", "cache_control": {"type": "ephemeral"}, "extra": {"cache_control": {"keep": 1}}},
    {"type": "text", "text": "s2"}], "tools": [{"name": "t", "description": "d", "input_schema": {"type": "object", "cache_control": {"depth": 2}},
                                              "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]})
case("ant_blocks_all", ANT, {"model": "claude", "thinking": {"type": "enabled"}, "messages": [
    {"role": "user", "content": [{"type": "text", "text": "q1"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo"}},
                                 {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}},
                                 {"type": "document", "source": {"type": "url", "url": "http://d/x.pdf"}}]},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "sig"}, {"type": "redacted_thinking", "data": "red"},
                                      {"type": "tool_use", "id": "tu1", "name": "f", "input": {"x": [1, 2]}, "cache_control": {"type": "ephemeral"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "cache_control": {"type": "ephemeral"}, "content": [
        {"type": "text", "text": "res", "cache_control": {"type": "ephemeral"}}, {"type": "image", "source": {"type": "url", "url": "http://i/x.png"}},
        {"type": "image", "source": {"type": "file", "file_id": "f1"}}, {"type": "image", "source": 5}, {"type": "image"}]}]},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "late"}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu2", "content": "plain string content"}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu3", "content": [{"type": "text", "text": "a"}]}]}]})
case("ant_last_user_logic", ANT, {"model": "claude", "thinking": {"type": "enabled"}, "messages": [
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "x"}]},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "t1"}]},
    {"role": "system", "content": [{"type": "text", "text": "mid system"}]},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "t2"}, {"type": "text", "text": "ans"}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": "y"}]}]})
case("oai_last_user_logic", OAI, {"model": "m", "messages": [
    {"role": "system", "content": "sys0"},
    {"role": "user", "content": "u1"},
    {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
    {"role": "system", "content": "mid sys"},
    {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    {"role": "tool", "tool_call_id": "t", "content": "tr"}]})
case("oai_no_user_at_all", OAI, {"model": "m", "messages": [
    {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "assistant", "content": "a2", "reasoning_content": "r2"}]})

# ---- deep structure (MAX_DEPTH 64; 12-level fixture stays within MAX_DEPTH) ----
deep = {"k": "v"}
for _ in range(12):
    deep = {"n": [deep, 1]}
case("oai_deep_tools_lossy", OAI, {"model": "m", "tools": [deep], "messages": [{"role": "user", "content": "x"}]})
case("oai_deep_message_body", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "mystery", "deep": deep}]}]})
case("oai_long_key_tools_lossy", OAI, {"model": "m", "tools": [{"k" * 2000: 1}], "messages": [{"role": "user", "content": "x"}]})
case("oai_cache_control_openai_not_stripped", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "mystery", "cache_control": {"a": 1}}]}]})

# ---- sizes / budgets / anchors ----
case("anchors_multi_block", OAI, {"model": "m", "messages": [{"role": "user", "content": rep(B64, 300)}, {"role": "assistant", "content": rep("é中", 3000)},
                                                         {"role": "user", "content": rep(B64, 100)}]})
case("anchors_over_64", OAI, {"model": "m", "messages": [{"role": "user", "content": rep(B64, 4000)}]})
case("anchors_over_64_many_msgs", ANT, {"model": "claude", "messages": [{"role": "user" if i % 2 == 0 else "assistant", "content": rep("abcdefghij" * 30, 4)} for i in range(200)]})
case("small_budget_trunc", OAI, {"model": "m", "messages": [{"role": "user", "content": rep("0123456789", 30000)}]})  # >256 KiB inline bytes, body > 64K => large budget
case("inline_budget_trunc_bytes", OAI, {"model": "m", "messages": [{"role": "user", "content": rep("0123456789", 6000)}]})  # ~60 KB body => inline 256 KiB not hit
case("inline_budget_trunc_nodes", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "mystery", "a": [i for i in range(5000)]}]}]})
# R1b M1: dense <= 64 KiB tools request (4,100 short enum strings, 31,903 B). The inline 4096-node budget is exhausted
# in the preamble partition; the Python production path (parse_pool.parse -> offload) then recomputes the anchors
# with the large budgets (17 anchors). Rust must do the same on the SAME parsed AST.
case("dense_small_tools_enum_inline_exhausted_recompute", OAI, {"model": "ds-v4", "tools": [{"type": "function", "function": {
    "name": "pick", "description": "d", "parameters": {"type": "object", "properties": {"c": {"type": "string", "enum": ["e%d" % i for i in range(4100)]}}}}}],
    "messages": [{"role": "user", "content": "hi"}]})
case("dense_small_messages_nodes_inline_exhausted_recompute", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "mystery", "a": ["s%d" % i for i in range(4100)]}]},
                                                                                     {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]})
case("large_body_force_flag", OAI, {"model": "m", "messages": [{"role": "user", "content": "short"}]}, force_large=True)
case("large_budget_node_trunc", OAI, {"model": "m", "messages": [{"role": "user", "content": "tail"}] + [{"role": "user", "content": "m%d" % i} for i in range(1200)],
                                      "pad": rep("p", 70000)})
case("large_budget_bytes_trunc", OAI, {"model": "m", "messages": [{"role": "user", "content": rep("0123456789abcdef", 300000)}]})  # 4.8 MB > 4 MiB body budget
case("large_budget_preamble_trunc_no_anchors", OAI, {"model": "m", "tools": [{"description": rep("t" * 100, 12000)}], "messages": [{"role": "user", "content": "x"}]})
case("ant_system_big_preamble_trunc", ANT, {"model": "claude", "system": rep("s" * 100, 12000), "messages": [{"role": "user", "content": "x"}]})
case("ant_system_str_and_tools", ANT, {"model": "claude", "system": "plain", "tools": [{"name": "a"}, {"name": "b", "cache_control": {"x": 1}}],
                                       "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "k"}]}]})
case("ant_system_null_tools_empty", ANT, {"model": "claude", "system": None, "tools": [], "messages": [{"role": "user", "content": "x"}]})
case("ant_system_empty_str", ANT, {"model": "claude", "system": "", "messages": [{"role": "user", "content": "x"}]})

# ---- folded long strings (>32 KiB raw) ----
LONGB64 = rep(B64, 700)          # ~60 KB ASCII
LONGUNI = rep(UNI, 2500)         # >32 KiB raw, non-ASCII
LONGURL = rep(ASCII_URL, 1000)
case("fold_oai_image_url_ascii", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "t"}, {"type": "image_url", "image_url": {"url": LONGB64, "detail": "low"}, "image_key": "kk"}]}]})
case("fold_oai_image_url_str", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": LONGURL}]}]})
case("fold_oai_image_url_unicode", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": LONGUNI}}]}]})
case("fold_oai_image_data_before_type", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"data": LONGB64, "type": "image"}]}]})
case("fold_oai_image_url_key_order", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"url": LONGURL, "key": "k", "type": "image"}]}]})
case("fold_oai_image_data_url_prefix", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "url": "data:image/png;base64," + "A" * 40000, "data": "x" * 40000}]}]})
case("fold_oai_image_url_data_prefix_only", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "url": rep("data:image/png;base64,AAAA", 2000)}]}]})
case("fold_oai_source_url", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "source": {"url": LONGURL}}]}]})
case("fold_oai_source_data", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "source": {"data": LONGB64, "media_type": "image/jpeg"}}]}]})
case("fold_oai_source_data_and_url", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "source": {"url": LONGURL, "data": LONGB64}}]}]})
case("fold_oai_tool_result_images", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "tool_result", "content": [
    {"type": "image", "url": LONGURL}, {"type": "image_url", "image_url": {"url": LONGUNI}}, {"type": "text", "text": "after"}]}]}]})
case("fold_oai_generic_block_data_literal", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "mystery", "data": "data:image/png;base64," + "Q" * 40000, "x": 1}]}]})
case("fold_oai_tool_result_text_data_image_prefix", OAI, {"model": "m", "messages": [{"role": "user", "content": [{"type": "tool_result", "content": [
    {"type": "text", "text": "x", "data": "data:image/png;base64," + "R" * 50000}, {"data": "data:image/jpeg;base64," + "S" * 50000, "type": "text"}]}]}]})
case("fold_oai_duplicate_literals_around", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "A" * 40000}}, {"type": "image_url", "image_url": {"url": "A" * 40000}},
    {"type": "text", "text": "A" * 40000}, {"type": "image_url", "image_url": {"url": "A" * 32768}}, {"type": "image_url", "image_url": {"url": "A" * 32769}}]}]})
case("fold_oai_top_level_url_not_folded", OAI, {"model": "m", "url": "U" * 40000, "data": "D" * 40000, "messages": [{"role": "user", "content": "x"}]})
case("fold_oai_tools_url_not_folded", OAI, {"model": "m", "tools": [{"url": "U" * 40000, "data": "D" * 40000}], "messages": [{"role": "user", "content": "x"}]})
case("fold_oai_assistant_tool_calls_url", OAI, {"model": "m", "messages": [{"role": "assistant", "content": None, "tool_calls": [{"url": rep("z", 40000), "data": rep("y", 40000)}]}, {"role": "user", "content": "x"}]})
case("fold_ant_b64", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": LONGB64}}, {"type": "text", "text": "what"}]}]})
case("fold_ant_url", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": LONGURL}}]}]})
case("fold_ant_document", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": LONGB64}}]}]})
case("fold_ant_tool_result_image", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": LONGB64}}, {"type": "text", "text": "z"}]}]}]})
case("fold_ant_generic_block", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "mystery", "data": LONGB64, "cache_control": {"a": 1}}]}]})
case("fold_ant_unicode_b64_like", ANT, {"model": "claude", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": LONGUNI}}]}]})
SENTINELS = ["\u0000FOLD:0", "__FOLDED__:0", "\u0001F\u0001:0", "FOLDED_SLOT_0", "<<fold:0>>", "\ufffcFOLD0"]
case("fold_sentinel_literals_around_slots", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "text", "text": SENTINELS[0]}, {"type": "image_url", "image_url": {"url": SENTINELS[1]}},
    {"type": "image_url", "image_url": {"url": LONGB64}}, {"type": "text", "text": SENTINELS[2]},
    {"type": "image_url", "image_url": {"url": SENTINELS[3] + "x" * 40000}},
    {"type": "mystery", "data": SENTINELS[4], "url": SENTINELS[5], "image_url": SENTINELS[0]},
    {"type": "tool_result", "content": [{"type": "text", "data": "data:image/png;base64," + "Z" * 40000}, {"type": "text", "text": "data:image/png;base64,AAAA"}]},
    {"type": "image", "url": SENTINELS[0], "data": LONGB64}]}]})
case("fold_sentinel_literals_ant", ANT, {"model": "claude", "messages": [{"role": "user", "content": [
    {"type": "text", "text": SENTINELS[0]}, {"type": "image", "source": {"type": "base64", "data": SENTINELS[1]}},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": LONGB64}}, {"type": "text", "text": SENTINELS[3]}]}]})
case("fold_many_images_large_body", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": rep(B64 + "%d" % i, 600)}} for i in range(12)] + [{"type": "text", "text": "describe"}]}]})
case("fold_trailing_user_after_images", OAI, {"model": "m", "messages": [
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": LONGB64}}]}, {"role": "assistant", "content": "ok", "reasoning_content": "r"},
    {"role": "user", "content": "next"}]})

case("fold_generic_trunc_mid_string", OAI, {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "mystery", "data": rep(B64 + str(i), 523), "n": i} for i in range(110)]}]})
case("fold_generic_unicode_trunc_mid_string", ANT, {"model": "claude", "messages": [{"role": "user", "content": [
    {"type": "mystery", "data": rep(UNI + str(i), 1500)} for i in range(70)]}]})


# ---- randomized structure fuzz (seeded) ----
import random as _random
_rnd = _random.Random(20261201)
_TXT = ["hello", "世界", "é😀", "a" * 300, "", " ", "tool_result", "data:image/png;base64,AAAA", "x\ny", "\u2028", rep("q", 5000)]
_ROLES = ["user", "assistant", "system", "tool", "developer", None, 5, "User"]


def _s():
    return _rnd.choice(_TXT)


def _long():
    return rep(_rnd.choice([B64, UNI, ASCII_URL, "data:image/png;base64,AAAA"]), _rnd.randint(450, 900))


def _lng_or_short():
    return _long() if _rnd.random() < 0.12 else _rnd.choice([ASCII_URL, "data:image/png;base64,QQ==", "", UNI, 7, None, ["x"]])


def _junk(d=0):
    k = _rnd.random()
    if d > 3 or k < 0.4:
        return _rnd.choice([_s(), 1, -2, 3.5, True, False, None, 2**63])
    if k < 0.7:
        return [_junk(d + 1) for _ in range(_rnd.randint(0, 3))]
    return {_rnd.choice(["a", "b", "cache_control", "type", "é", "k" * 10]): _junk(d + 1) for _ in range(_rnd.randint(0, 3))}


def _block(proto):
    k = _rnd.random()
    cc = {"cache_control": {"type": "ephemeral"}} if _rnd.random() < 0.2 else {}
    if k < 0.2:
        return dict({"type": "text", "text": _s()}, **cc)
    if k < 0.35:
        d = {"type": "image_url", "image_url": _rnd.choice([{"url": _lng_or_short(), "detail": _rnd.choice(["low", "high", None, "x" * 50])}, _lng_or_short(), None])}
        if _rnd.random() < 0.3:
            d["image_key"] = _rnd.choice(["k", "", None, 5])
        return d
    if k < 0.5:
        d = {"type": "image"}
        for key in _rnd.sample(["url", "data", "key", "fingerprint"], _rnd.randint(0, 3)):
            d[key] = _lng_or_short() if key in ("url", "data") else _s()
        if _rnd.random() < 0.6:
            d["source"] = _rnd.choice([{"type": _rnd.choice(["base64", "url", "file", "x"]), "data": _lng_or_short(), "url": _lng_or_short(), "media_type": _rnd.choice(["image/png", None, "m" * 90, 5])}, "s", None, {}])
        return d
    if k < 0.62:
        return {"type": "document", "source": _rnd.choice([{"type": "base64", "media_type": "application/pdf", "data": _lng_or_short()}, {"type": "url", "url": _s()}, None, {"data": 5}])}
    if k < 0.75:
        return dict({"type": "tool_result", "tool_use_id": "t", "content": _rnd.choice([[_block(proto) for _ in range(_rnd.randint(0, 3))], _s(), None, [_junk()]])}, **cc)
    if k < 0.82:
        return {"type": _rnd.choice(["thinking", "redacted_thinking"]), "thinking": _s(), "data": _s()}
    if k < 0.9:
        return {"type": "tool_use", "id": "i", "name": "n", "input": _junk()}
    if k < 0.95:
        return {"type": "mystery", "data": _lng_or_short(), "url": _lng_or_short(), "image_url": _lng_or_short(), "x": _junk()}
    return _junk()


def _message(proto):
    m = {}
    if _rnd.random() < 0.95:
        m["role"] = _rnd.choice(_ROLES)
    k = _rnd.random()
    if k < 0.3:
        m["content"] = _s()
    elif k < 0.85:
        m["content"] = [_block(proto) for _ in range(_rnd.randint(0, 4))]
    elif k < 0.9:
        m["content"] = None
    else:
        m["content"] = _junk()
    if _rnd.random() < 0.15:
        m["content_blocks"] = [_block(proto) for _ in range(_rnd.randint(0, 2))]
    if _rnd.random() < 0.2:
        m["tool_calls"] = _junk()
    if _rnd.random() < 0.2:
        m["reasoning_content"] = _rnd.choice([_s(), "", None, 5])
    for key in ("tool_call_id", "name"):
        if _rnd.random() < 0.15:
            m[key] = _rnd.choice([_s(), None, 5, ["z"]])
    return m


for i in range(260):
    proto = _rnd.choice(["openai", "anthropic"])
    body = {"model": _rnd.choice(["m", "m:nsfw", "claude[1m]", "claude:nsfw[x9]", " sp ", None, 5]),
            "messages": [_message(proto) if _rnd.random() < 0.93 else _junk() for _ in range(_rnd.randint(0, 8))]}
    if _rnd.random() < 0.4:
        body["tools"] = [_junk() if _rnd.random() < 0.5 else {"name": "t", "cache_control": {"a": 1}, "input_schema": _junk()} for _ in range(_rnd.randint(0, 3))]
    if proto == "anthropic" and _rnd.random() < 0.6:
        body["system"] = _rnd.choice([_s(), [_block(proto) for _ in range(2)], None, {"a": 1}, ""])
    if _rnd.random() < 0.3:
        body["stream"] = _rnd.choice([True, False, 1, "x"])
    if _rnd.random() < 0.25:
        body["thinking"] = {"type": _rnd.choice(["enabled", "disabled", "adaptive", "between_tools", "x"])}
    if _rnd.random() < 0.2:
        body["reasoning_effort"] = _rnd.choice(["low", "none", 5, None, ["a"]])
    if _rnd.random() < 0.15:
        body["output_config"] = {"effort": _rnd.choice(["high", "max", "bogus", 5])}
    if _rnd.random() < 0.15:
        body["prompt_cache_key"] = _rnd.choice(["pk", "", None, "é" * 100, "z" * 300])
    ep = _rnd.choice(["/v1/messages", "/anthropic/v1/messages"]) if proto == "anthropic" else "/v1/chat/completions"
    case("fuzz_%03d" % i, ep, body, default_thinking=_rnd.random() < 0.8, sk=_rnd.choice([None, None, "hdr"]))

# ---------------------------------------------------------------------------------------------

HMT_TEXT = []
for name, s in [
    ("empty", ""), ("a1", "a"), ("ascii_3072", "a" * 3072), ("ascii_3073", "".join(chr(97 + i % 26) for i in range(3073))),
    ("ascii_9999", "".join(chr(33 + (i * 7) % 90) for i in range(9999))),
    ("uni_767", "é" * 767), ("uni_768", "é" * 768), ("uni_769", "".join(chr(0xe0 + i % 30) for i in range(769))),
    ("uni_astral_2000", "".join("😀中éa"[i % 4] for i in range(2000))),
    ("uni_mixed_5001", "".join(("a", "é", "中", "😀", "z")[(i * 3) % 5] for i in range(5001))),
    ("ascii_with_one_uni_long", "a" * 5000 + "é" + "b" * 5000),
]:
    r = P._hmt_str("t", s)
    HMT_TEXT.append({"name": name, "text": s, "e": r.get("e"), "n": r.get("n"), "h": r.get("h")})

HMT_FOLDED = []
for name, unit, n in [
    ("ascii_plain", B64, 700),
    ("ascii_via_escapes", "\\u0041\\u0062\\u0043\\n", 8000),
    ("uni_raw", UNI, 2500),
    ("uni_escapes", "\\u00e9\\ud83d\\ude00\\u4e2d\\/x\\\\", 5000),
    ("uni_mixed_escape_raw", "é\\ud83d\\ude00z\\u00e9", 6000),
    ("ascii_url", ASCII_URL, 1000),
]:
    s = orjson.loads(('"' + unit * n + '"').encode())
    r = P._hmt_str("t", s)
    HMT_FOLDED.append({"name": name, "unit": unit, "n_rep": n, "e": r["e"], "n": r["n"], "h": r["h"]})

out_cases = []
for c in cases:
    if c["raw"] is not None:
        body_bytes = c["raw"].encode("utf-8")
    else:
        body_bytes = orjson.dumps(expand(c["body"]))
    tiers = tuple(c["tiers"]) if c["tiers"] else P.DEFAULT_ALLOWED_RDP_TIERS
    # Python PRODUCTION flow (parse_pool.parse): <= 64 KiB bodies are parsed inline with the 4096-node budget and,
    # if either partition is exhausted, recomputed by the parse worker with the large budgets (force_large_budget).
    meta = P.normalize_request_meta(
        c["endpoint"], body_bytes, header_session_key=c["sk"], default_thinking=c["default_thinking"],
        auth_only=c["auth_only"], allowed_rdp_tiers=tiers, force_large_budget=c["force_large"],
        inline_offload_on_trunc=not c["force_large"])
    if meta.inline_budget_exceeded:
        meta = P.normalize_request_meta(
            c["endpoint"], body_bytes, header_session_key=c["sk"], default_thinking=c["default_thinking"],
            auth_only=c["auth_only"], allowed_rdp_tiers=tiers, force_large_budget=True)
    out_cases.append({
        "name": c["name"], "endpoint": c["endpoint"], "body": c["body"], "raw": c["raw"], "sk": c["sk"],
        "default_thinking": c["default_thinking"], "auth_only": c["auth_only"], "tiers": c["tiers"], "force_large": c["force_large"],
        "body_len": len(body_bytes), "body_sha16": b16(body_bytes),
        "expect": {
            "model": meta.model, "effective_lambda": meta.effective_lambda, "rdp_invalid": meta.rdp_invalid,
            "rdp_error_msg": meta.rdp_error_msg, "model_family": meta.model_family, "thinking_mode": meta.thinking_mode,
            "effort_budget": meta.effort_budget, "is_stream": meta.is_stream,
            "session_hash": meta.session_hash.hex() if meta.session_hash else None,
            "anchors": [[h.hex(), n] for h, n in meta.anchors],
            "parse_error": meta.parse_error, "bad_request_code": meta.bad_request_code,
        },
    })

payload = {"cases": out_cases, "hmt_text": HMT_TEXT, "hmt_folded": HMT_FOLDED}
if _args.output == "-":
    json.dump(payload, sys.stdout, ensure_ascii=False, separators=(",", ":"))
else:
    dest = os.path.abspath(_args.output)
    fd, tmp_path = tempfile.mkstemp(prefix=".gen_golden_", suffix=".tmp", dir=os.path.dirname(dest))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, dest)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
