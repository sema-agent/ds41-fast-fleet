#!/usr/bin/env python3
"""Images through an external encoder (pico-vision), against a running ds41-serve. About two minutes, standard library only.

What it checks: one image, twenty images in one request, the same images in the next turn (nothing is encoded or computed
again), an image on /v1/messages, and an encoder that goes away: text and known images go on, new images get a 503 with
Retry-After, and all of it comes back. Every image is drawn here: a number in large digits, a new one in every run.

How to start the server for it (four machines):
  - all ranks:  --vision  in the place of --no-vision. All four alike, or they do not agree at startup.
  - rank 0:     --external-vision-url tcp://127.0.0.1:18951
The port is the relay in this script, and it hands on to the encoder (--encoder, default 127.0.0.1:18950). So the encoder
"goes away" when the relay is closed, and the service itself is never touched. In production the URL is that of the encoder.
The server starts without the relay, too: it looks for the encoder every five seconds.

Memory: the engine reserves 211 MiB for its own encoder on rank 0 (it says so in its log: "reserved vision encoder
workspace"), whether it is used or not. While images are read in, a request needs 40 KiB for each image token and 64 MiB
on top of DS41_MIN_FREE_MIB: about 310 MiB for the twenty images here. The frontend keeps rows of images in at most
DS41_VISION_CACHE_MIB (256) on rank 0, and only while 1 GiB more than the floor is free.

  vision_external_probe.py --out result.json [--url http://127.0.0.1:8000] [--key-file ...] [--model ...]
Exit code: 0 all right, 1 something is wrong, 2 not ready to be tested.
"""
import argparse, base64, http.client, json, random, re, socket, struct, sys, threading, time, urllib.parse, zlib

FONT = {  # 5 x 7
    "0": "01110 10001 10001 10001 10001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
}
# Short prompts without thinking can go wrong with this model whatever the server does, so there is some text before.
SYSTEM = ("You are a careful assistant. Read the whole request before you answer, and follow every formatting rule exactly as it is "
          "written. When a request asks for a fixed output format, produce that format and nothing else: no introduction, no "
          "explanation, no summary, no code fence. Do not invent facts that are not in the request, and do not repeat the request. "
          "The images of a request are numbered in the order in which they appear, starting with one. Each of them shows a "
          "number in large dark digits on a light background. Read the digits exactly, from left to right, and do not guess. "
          "If an image cannot be read, write a question mark in its place, and go on with the next one. ") * 2


def png(number, width=800, height=600, cell=36):
    """The number in the middle, dark on light. 317 image tokens: twenty of them are more than the engine needs to keep a prefix."""
    ink, paper = b"\x18\x28\x50", b"\xf4\xf0\xe6"
    columns = len(number) * 6 - 1
    left, top = (width - columns * cell) // 2, (height - 7 * cell) // 2
    rows = []
    for y in range(height):
        line = [False] * columns
        if 0 <= y - top < 7 * cell:
            for i, digit in enumerate(number):
                for x, bit in enumerate(FONT[digit].split()[(y - top) // cell]):
                    line[i * 6 + x] = bit == "1"
        middle = b"".join((ink if on else paper) * cell for on in line)
        rows.append(b"\0" + paper * left + middle + paper * (width - left - columns * cell))
    chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")


class Relay:
    """Hands connections on to the encoder, until it is closed."""

    def __init__(self, port, encoder):
        self.port, self.encoder, self.listener, self.open = port, encoder, None, set()

    def start(self):
        self.listener = socket.create_server(("127.0.0.1", self.port))
        threading.Thread(target=self.accept, args=(self.listener,), daemon=True).start()

    def accept(self, listener):
        while True:
            try:
                near = listener.accept()[0]
            except OSError:
                return
            try:
                far = socket.create_connection(self.encoder, 5)
                far.settimeout(None)
            except OSError:
                near.close()
                continue
            self.open |= {near, far}
            for a, b in ((near, far), (far, near)):
                threading.Thread(target=self.copy, args=(a, b), daemon=True).start()

    @staticmethod
    def copy(a, b):
        try:
            while data := a.recv(1 << 16):
                b.sendall(data)
            b.shutdown(socket.SHUT_WR)
        except OSError:
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def stop(self):
        # A listener that another thread waits on goes away only with a shutdown.
        for s in {self.listener, *self.open} - {None}:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        self.listener, self.open = None, set()


class Probe:
    def __init__(self, o):
        self.o, self.rows, self.bad = o, [], 0
        try:
            self.key = open(o.key_file).read().strip()
        except OSError:
            self.key = ""

    def http(self, method, path, body=None, timeout=90):
        u = urllib.parse.urlparse(self.o.url)
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        t = time.monotonic()
        try:
            c.request(method, path, None if body is None else json.dumps(body).encode(), headers)
            r = c.getresponse()
            return {"status": r.status, "retry": r.getheader("Retry-After"), "body": r.read().decode("utf-8", "replace"),
                    "s": round(time.monotonic() - t, 2)}
        except OSError as e:
            return {"status": 0, "retry": None, "body": type(e).__name__, "s": round(time.monotonic() - t, 2)}
        finally:
            c.close()

    def ask(self, messages, max_tokens=160, path="/v1/chat/completions"):
        body = {"model": self.o.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if path.endswith("completions"):
            body |= {"thinking": {"type": "disabled"}, "chat_template_kwargs": {"enable_thinking": False}}
            body["messages"] = [{"role": "system", "content": SYSTEM}, *messages]
        else:
            body |= {"system": SYSTEM, "thinking": {"type": "disabled"}}
        r = self.http("POST", path, body)
        try:
            j = json.loads(r["body"])
        except ValueError:
            j = {}
        if r["status"] == 200 and "choices" in j:
            u = j["usage"]
            r |= {"text": j["choices"][0]["message"]["content"] or "", "prompt": u["prompt_tokens"], "cached": u["prompt_cache_hit_tokens"]}
        elif r["status"] == 200:
            r["text"] = "".join(b.get("text", "") for b in j.get("content", []))
        r["error"] = j.get("error")
        return r

    def encoded(self):
        """How many images the server has sent to the encoder so far."""
        m = re.search(r"^ds41_external_vision_images_total (\d+)$", self.http("GET", "/metrics")["body"], re.M)
        return int(m[1]) if m else -1

    def check(self, name, ok, **facts):
        self.bad += not ok
        self.rows.append({"name": name, "ok": bool(ok), **facts})
        print(("  ok   " if ok else "  BAD  ") + name + "  " + " ".join(f"{k}={v}" for k, v in facts.items()), flush=True)
        return ok

    def reads(self, r, numbers):
        """Does the answer have these numbers, in this order and no others?"""
        return self.o.any_answer or re.findall(r"\d{3}", r.get("text", "")) == numbers

    def vision(self, ready, seconds):
        """Waits until /health/vision says so."""
        end = time.monotonic() + seconds
        while True:
            r = self.http("GET", "/health/vision")
            if r["status"] == (200 if ready else 503) and (r["status"] != 200 or '"external_vision":true' in r["body"]):
                return r
            if time.monotonic() > end:
                return None
            time.sleep(0.5)


def block(number):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(number)).decode()}}


def user(text, numbers=()):
    return {"role": "user", "content": [*map(block, numbers), {"type": "text", "text": text}]}


def run(p, relay):
    if p.http("GET", "/health")["status"] != 200:
        print("the server is not ready")
        return 2
    relay.start()
    if not (r := p.vision(True, 25)):
        print("/health/vision:", p.http("GET", "/health/vision")["body"][:300])
        print("is the server started with --vision and --external-vision-url tcp://127.0.0.1:%d ?" % relay.port)
        return 2
    p.check("the encoder is there", True, generation=json.loads(r["body"])["generation"])
    fresh = [str(n) for n in random.SystemRandom().sample(range(100, 1000), 24)]
    one, twenty, (b, c, d) = fresh[0], fresh[1:21], fresh[21:]

    n = p.encoded()
    r = p.ask([user("Which number does the image show? Write only the number.", [one])], 20)
    p.check("one image", r["status"] == 200 and p.reads(r, [one]) and p.encoded() == n + 1, status=r["status"], seconds=r["s"],
            shown=one, answer=repr(r.get("text", r["error"]))[:60], prompt=r.get("prompt"), sent=p.encoded() - n)

    n = p.encoded()
    turn = user("Write the numbers of all images in their order, one per line, and nothing else.", twenty)
    r = p.ask([turn])
    p.check("twenty images", r["status"] == 200 and p.reads(r, twenty) and p.encoded() == n + 20, status=r["status"], seconds=r["s"],
            right=sum(a == b for a, b in zip(re.findall(r"\d{3}", r.get("text", "")), twenty)), prompt=r.get("prompt"), sent=p.encoded() - n)
    before = r.get("prompt") or 0

    n = p.encoded()
    answer = {"role": "assistant", "content": r.get("text") or "\n".join(twenty)}
    r = p.ask([turn, answer, user("Which number did the last image show? Write only the number.")], 20)
    p.check("the same images in the next turn", r["status"] == 200 and p.reads(r, twenty[-1:]) and p.encoded() == n and r.get("cached", 0) >= before * 0.8,
            status=r["status"], seconds=r["s"], answer=repr(r.get("text", r["error"]))[:60], cached=f"{r.get('cached')}/{r.get('prompt')}", sent=p.encoded() - n)

    source = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png(b)).decode()}}
    r = p.ask([{"role": "user", "content": [source, {"type": "text", "text": "Which number does the image show? Write only the number."}]}], 20, "/v1/messages")
    p.check("an image on /v1/messages", r["status"] == 200 and p.reads(r, [b]), status=r["status"], seconds=r["s"], shown=b, answer=repr(r.get("text", r["error"]))[:60])

    print("the encoder goes away", flush=True)
    relay.stop()
    p.check("/health/vision says so", p.vision(False, 20))
    p.check("/health does not mind", p.http("GET", "/health")["status"] == 200)
    r = p.ask([{"role": "user", "content": "Write the word pump, and nothing else."}], 10)
    p.check("text goes on", r["status"] == 200 and (p.o.any_answer or "pump" in r["text"].lower()), status=r["status"], seconds=r["s"], answer=repr(r.get("text", r["error"]))[:40])
    r = p.ask([turn, answer, user("Which number did the first image show? Write only the number.")], 20)
    p.check("a conversation with known images goes on", r["status"] == 200 and p.reads(r, twenty[:1]), status=r["status"], seconds=r["s"], answer=repr(r.get("text", r["error"]))[:60])
    for path, content, kind in (
        ("/v1/chat/completions", user("Which number?", [c])["content"], ("code", "vision_unavailable")),
        ("/v1/messages", [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png(c)).decode()}}], ("type", "overloaded_error")),
    ):
        r = p.ask([{"role": "user", "content": content}], 20, path)
        p.check(f"a new image on {path} gets a 503", r["status"] == 503 and r["retry"] is not None and (r["error"] or {}).get(kind[0]) == kind[1],
                status=r["status"], retry_after=r["retry"], seconds=r["s"])
    relay.start()
    p.check("the encoder is back", p.vision(True, 25))
    r = p.ask([user("Which number does the image show? Write only the number.", [d])], 20)
    p.check("a new image after that", r["status"] == 200 and p.reads(r, [d]), status=r["status"], seconds=r["s"], shown=d, answer=repr(r.get("text", r["error"]))[:60])
    return 1 if p.bad else 0


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--url", default="http://127.0.0.1:8000")
    a.add_argument("--model", default="deepseek-v4.1-flash")
    a.add_argument("--key-file", default="")
    a.add_argument("--encoder", default="127.0.0.1:18950")
    a.add_argument("--relay-port", type=int, default=18951)
    a.add_argument("--label", default="vision")
    a.add_argument("--out")
    a.add_argument("--any-answer", action="store_true", help="do not look at what the model says (mock engine)")
    o = a.parse_args()
    host, port = o.encoder.rsplit(":", 1)
    p, relay, t = Probe(o), Relay(o.relay_port, (host, int(port))), time.monotonic()
    watchdog = threading.Timer(240, lambda: (print("took too long", flush=True), __import__("os")._exit(9)))
    watchdog.daemon = True
    watchdog.start()
    try:
        code = run(p, relay)
    finally:
        relay.stop()
    print(f"{len(p.rows) - p.bad} of {len(p.rows)} right, {time.monotonic() - t:.0f} s, exit {code}", flush=True)
    if o.out:
        with open(o.out, "w") as f:
            json.dump({"label": o.label, "exit": code, "checks": p.rows}, f, ensure_ascii=False, indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main())
