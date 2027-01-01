#!/usr/bin/env python3
"""Differential corpus for `stream_fold::parse_chunked_body` vs `orjson.loads` (accept/reject + canonical re-dump).

    PYTHONPATH=/tmp/orjson-lib python3 gen_fold_fuzz.py > fold_fuzz_corpus.json
"""
import json
import random
import sys

import orjson

random.seed(20261201)

SEEDS = [
    b'{"a":1,"b":[true,false,null],"c":{"d":"e"}}',
    b'[1,-2,3.5,-0.0,1e2,1E-2,1.5e+3,0,-0,123456789012345678901234567890]',
    b'{"s":"h\\u00e9llo \\ud83d\\ude00 \\n\\t\\"\\\\\\/ \xc3\xa9 \xf0\x9f\x98\x80 \xe4\xb8\xad"}',
    b'{"a":1,"a":2,"b":{"x":1,"x":[1],"y":null},"a":3}',
    b'  [ {"k" : [ [ ] , { } ] } ]  ',
    b'"plain string"',
    b'{"n":18446744073709551615,"m":-9223372036854775808,"o":18446744073709551616,"p":-9223372036854775809}',
    b'{"deep":[[[[[[[[[["x"]]]]]]]]]]}',
    b'{"emoji":"\xf0\x9f\x98\x80\xf0\x9f\x91\x8d","cjk":"\xe4\xb8\xad\xe6\x96\x87","z":"\\u0000\\u001f\\u007f"}',
    b'[0.1,0.2,100.0,1e15,1e16,1e-5,1e-6,5e-324,1.7976931348623157e308,9007199254740993]',
    b'true', b'false', b'null', b'0', b'-1.5e10', b'""', b'[]', b'{}',
]

INTERESTING = [b'"', b'\\', b'{', b'}', b'[', b']', b',', b':', b'\x00', b'\x1f', b'\x7f', b'\x80', b'\xc0', b'\xc2', b'\xe0', b'\xed',
               b'\xf0', b'\xf4', b'\xf5', b'\xff', b'u', b'0', b'1', b'9', b'e', b'E', b'.', b'-', b'+', b' ', b'\n', b'\t', b'\r', b'n', b't',
               b'f', b'd', b'8', b'a', b'/', b'\\u', b'\\ud800', b'\\udc00', b'\\ud83d\\ude00', b'\xef\xbb\xbf']


def mutate(b):
    b = bytearray(b)
    for _ in range(random.randint(1, 3)):
        op = random.choice(["del", "ins", "rep", "trunc", "dup"])
        if op == "del" and len(b) > 0:
            del b[random.randrange(len(b))]
        elif op == "ins":
            i = random.randint(0, len(b))
            b[i:i] = random.choice(INTERESTING)
        elif op == "rep" and len(b) > 0:
            i = random.randrange(len(b))
            b[i:i + 1] = random.choice(INTERESTING)
        elif op == "trunc" and len(b) > 1:
            del b[random.randrange(1, len(b)):]
        elif op == "dup" and len(b) > 2:
            i = random.randrange(len(b) - 1)
            j = random.randint(i + 1, min(len(b), i + 8))
            b[j:j] = b[i:j]
    return bytes(b)


cases = []
seen = set()


def add(b):
    if b in seen or len(b) > 400:
        return
    seen.add(b)
    try:
        v = orjson.loads(b)
        cases.append({"in": b.hex(), "ok": True, "out": orjson.dumps(v).hex()})
    except Exception:
        cases.append({"in": b.hex(), "ok": False})


for s in SEEDS:
    add(s)
HAND = [b'01', b'-', b'1.', b'.5', b'+1', b'1e', b'1e+', b'--1', b'1e999', b'-1e999', b'1e-999', b'0e0', b'-0e-0', b'0.0e0',
        b'[1e5,2E5,3e+5,4e-5]', b'1.0', b'12345678901234567890', b'-12345678901234567890', b'1' * 400, b'0.' + b'1' * 400,
        b'"\\ud83d"', b'"\\ud83d\\u0041"', b'"\\ude00\\ud83d"', b'"\\uD83D\\uDE00"', b'"\\u00E9"', b'"\\u00e"', b'"\\x"', b'"\\"',
        b'"\xed\xa0\x80"', b'"\xf4\x90\x80\x80"', b'"\xf4\x8f\xbf\xbf"', b'"\xe0\x9f\xbf"', b'"\xc1\xbf"', b'"\x80"', b'"a\xe2\x82"',
        b'{"a":1,}', b'[,1]', b'[1,,2]', b'{"a" 1}', b'{,}', b'{"a":1 "b":2}', b'{"a":}', b'[1]]', b'{}}', b'[', b']', b'{', b'}',
        b' \n\t\r[1]\r\n', b'\x0b[1]', b'\x0c1', b'\xa0[1]', b'[1]\x00', b'[1] //c', b'{"a":NaN}', b'[Infinity]', b'[-Infinity]',
        b'tru', b'truee', b'nulll', b'True', b'NULL', b'{"k":01}', b'{"k":1.e1}', b'{"k":.1}', b'[0x10]', b"['a']",
        b'{"a":{"a":{"a":1}},"a":2}', b'{"":1,"":2}', b'{"\\u0061":1,"a":2}', b'{"a\\n":1,"a\\u000a":2}']
for h in HAND:
    add(h)
while len(cases) < 900:
    add(mutate(random.choice(SEEDS + HAND)))


CH = ["a", "Z", "0", " ", "/", "é", "ß", "中", "😀", "\u00a0", "\u2028", "\x7f", "\x01", '"', "\\", "\n", "\t", "\u0000", "\ud7ff", "\ue000", "\uffff", "\U0010ffff"]


def rstr():
    out = ['"']
    for _ in range(random.randint(0, 12)):
        c = random.choice(CH)
        r = random.random()
        cp = ord(c[0]) if len(c) == 1 else ord(c)
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif cp < 0x20:
            out.append("\\u%04x" % cp if r < 0.5 else "\\u%04X" % cp)
        elif r < 0.3:
            if cp >= 0x10000:
                v = cp - 0x10000
                out.append("\\u%04x\\u%04x" % (0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF)))
            else:
                out.append("\\u%04x" % cp)
        elif c == "/" and r < 0.6:
            out.append("\\/")
        else:
            out.append(c)
    out.append('"')
    return "".join(out)


def rnum():
    k = random.random()
    if k < 0.3:
        return str(random.choice([0, -0, 1, -1, 7, 255, 2**31, 2**53 + 1, 2**63 - 1, 2**63, -(2**63), 2**64 - 1, 2**64, 10**30, -10**25]))
    if k < 0.6:
        return random.choice(["0.0", "-0.0", "1.5", "0.1", "100.0", "123.456", "1e5", "1E5", "1e+5", "1e-5", "2.5e-10", "1.7976931348623157e308", "5e-324", "1e-999", "9.999999999999999e22", "4.35", "0.30000000000000004", "1e16", "1e15", "123456789012345678.0"])
    return "%s%d.%de%s%d" % (random.choice(["", "-"]), random.randint(0, 999), random.randint(0, 999), random.choice(["", "+", "-"]), random.randint(0, 30))


def rws():
    return random.choice(["", "", "", " ", "\n", "\t ", "\r\n"])


def rval(d):
    k = random.random()
    if d > 5 or k < 0.35:
        return random.choice([rstr(), rstr(), rnum(), "true", "false", "null"])
    if k < 0.65:
        return "[" + rws() + ("," + rws()).join(rval(d + 1) for _ in range(random.randint(0, 5))) + rws() + "]"
    keys = [rstr() for _ in range(random.randint(0, 5))]
    if keys and random.random() < 0.5:
        keys.append(random.choice(keys))
    return "{" + rws() + ("," + rws()).join(k + rws() + ":" + rws() + rval(d + 1) for k in keys) + rws() + "}"


for _ in range(3000):
    if len(cases) >= 1500:
        break
    add((rws() + rval(0) + rws()).encode("utf-8"))

json.dump(cases, sys.stdout, separators=(",", ":"))
