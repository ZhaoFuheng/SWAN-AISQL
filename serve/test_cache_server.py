#!/usr/bin/env python3
"""Self-test for ai_cache_server.py: schema migration, recording with recorded_at, and replay.

Starts a fake upstream and a proxy on a throwaway store created with the PRE-recorded_at schema
(the shape of a real cache that predates the column), then checks that
  1. the store is migrated in place and its legacy row keeps recorded_at NULL (unknown, never invented);
  2. a fresh call is recorded with a recorded_at close to now (UTC);
  3. the identical call replays from the store (no second upstream hit, no duplicate row).
No network beyond localhost, no real LLM.   run:  python3 serve/test_cache_server.py
"""
import json, os, subprocess, sys, tempfile, threading, time, urllib.request, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
UP_PORT, PROXY_PORT = 4098, 4097
upstream_hits = []

class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        upstream_hits.append(self.path)
        asked = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["messages"][0]["content"]
        chunk = 'data: {"choices":[{"delta":{"content":"OK"}}],"usage":null}\n\n'
        if asked == "a stream":      # a keep-alive comment before the first event: as valid a start as `data:`
            body = (": keep-alive\n\n" + chunk + 'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":40}}\n\n'
                    "data: [DONE]\n\n").encode()
        elif asked == "a stream cut short":   # it ends before the event that carries the usage
            body = chunk.encode()
        else:
            body = json.dumps({"choices": [{"message": {"content": "OK"}}],
                               "usage": {"prompt_tokens": 1200, "completion_tokens": 1, "total_tokens": 1201,
                                         "prompt_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 1024}}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json" if asked == "hi" else "text/event-stream")
        self.send_header("x-litellm-response-cost", "0.000123")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

def main():
    tmp = tempfile.mkdtemp(); db = os.path.join(tmp, "legacy.duckdb")
    con = duckdb.connect(db)
    con.execute("""CREATE TABLE cache(key VARCHAR PRIMARY KEY, request VARCHAR, output VARCHAR, status INTEGER,
                   headers VARCHAR, latency DOUBLE, cost DOUBLE)""")
    con.execute("INSERT INTO cache VALUES ('legacy','{}','{}',200,'{}',1.5,0.001)"); con.close()

    up = ThreadingHTTPServer(("127.0.0.1", UP_PORT), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    env = {**os.environ, "CACHE_PROXY_PORT": str(PROXY_PORT), "CACHE_DB": db,
           "CACHE_UPSTREAM": f"http://127.0.0.1:{UP_PORT}", "CACHE_SIMULATE_LATENCY": "0"}
    proxy = subprocess.Popen([sys.executable, os.path.join(HERE, "ai_cache_server.py")], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(50):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/cache/stats", timeout=1); break
            except Exception: time.sleep(0.1)
        req = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        def call():
            r = urllib.request.Request(f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions", data=req,
                                       headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=10))["choices"][0]["message"]["content"]
        before = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
        assert call() == "OK" and call() == "OK"
        assert len(upstream_hits) == 1, f"replay hit the upstream: {upstream_hits}"
        # the answers returned are counted by price class, the recorded one and its replay alike
        s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/cache/stats", timeout=10))
        counted = {k: s[k] for k in ("hits", "misses", "prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens", "no_usage")}
        assert counted == {"hits": 1, "misses": 1, "prompt_tokens": 2400, "cached_tokens": 200,
                           "cache_write_tokens": 2048, "completion_tokens": 2, "no_usage": 0}, counted
        # streamed answers: one that begins with a comment is counted like any other; one with no usage is in
        # none of the token counts and is counted apart, recorded and replayed alike
        def stream(text):
            r = urllib.request.Request(f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions", headers={"Content-Type": "application/json"},
                                       data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": text}]}).encode())
            return urllib.request.urlopen(r, timeout=10).read().decode()
        assert stream("a stream") == stream("a stream") and stream("a stream").startswith(": keep-alive")
        assert stream("a stream cut short") == stream("a stream cut short") and "usage\":{" not in stream("a stream cut short")
        assert len(upstream_hits) == 3, upstream_hits
        s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/cache/stats", timeout=10))
        counted = {k: s[k] for k in ("hits", "misses", "prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens", "no_usage")}
        assert counted == {"hits": 5, "misses": 3, "prompt_tokens": 2400 + 3 * 1000, "cached_tokens": 200,
                           "cache_write_tokens": 2048, "completion_tokens": 2 + 3 * 40, "no_usage": 3}, counted
    finally:
        proxy.terminate(); proxy.wait(timeout=10); up.shutdown()
    c = duckdb.connect(db, read_only=True)
    cols = [r[0] for r in c.execute("SELECT column_name FROM information_schema.columns WHERE table_name='cache' ORDER BY ordinal_position").fetchall()]
    assert cols[-2:] == ["recorded_at", "canon_key"], cols
    rows = {k: (rec, lat) for k, rec, lat in c.execute("SELECT key, recorded_at, latency FROM cache").fetchall()}
    assert len(rows) == 4, rows                                  # legacy + exactly one new row per request
    assert rows["legacy"][0] is None, "legacy row must keep recorded_at NULL"
    for new_rec, _ in [v for k, v in rows.items() if k != "legacy"]:
        assert new_rec is not None and abs((new_rec - before).total_seconds()) < 60, new_rec
    print("cache server self-test: migration, recorded_at stamping, replay, token counts -- OK")

if __name__ == "__main__":
    main()
