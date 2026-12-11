"""A fake Ollama server for tests only: same endpoints and timing fields, rule-based answers."""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

LOADED = set()
MODELS = ["llama3.2:3b", "qwen2.5:7b"]


def classify(text, rng, noise):
    t = text.lower()
    cat = "other"
    for words, c in ((("charge", "invoice", "refund", "discount"), "billing"), (("password", "email address", "cancel", "team member", "logged into", "credentials"), "account"),
                     (("503", "502", "crash", "timing out", "429", "search bar", "down"), "technical")):
        if any(w in t for w in words):
            cat = c; break
    pri = "P1" if any(w in t for w in ("503", "502", "crash", "logged into", "credentials")) else ("P3" if cat == "other" else "P2")
    human = pri == "P1" or any(w in t for w in ("lawyer", "chargeback", "court"))
    if rng.random() < noise:
        cat = rng.choice(["billing", "technical", "account", "other"])
    return {"category": cat, "priority": pri, "needs_human": human}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"name": m} for m in MODELS]})
        elif self.path == "/api/ps":
            self._json({"models": [{"name": m} for m in LOADED]})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/api/generate":
            if body.get("keep_alive") == 0:
                LOADED.discard(body["model"])
            return self._json({"done": True})
        msgs, opts = body["messages"], body.get("options", {})
        sysm = " ".join(m["content"] for m in msgs if m["role"] == "system")
        user = msgs[-1]["content"]
        rng = random.Random(opts.get("seed", random.random()))
        noise = 0.0 if opts.get("temperature", 0.8) == 0 else min(0.6, opts.get("temperature", 0.8) * 0.3)
        if "ONLY a JSON" in sysm or "Return ONLY" in sysm:
            text = json.dumps(classify(user, rng, noise))
        elif "JSON" in user:
            text = "Sure! Here is the result:\n```json\n" + json.dumps(classify(user, rng, noise)) + "\n```"
        else:
            text = "This looks like a customer issue. " * 6 + "Priority seems moderate."
        text = (text.split("Tell me")[0] if "word" in user and "OK" in user else text)
        cap = opts.get("num_predict", 1000) * 4
        done_reason = "length" if len(text) > cap else "stop"
        text = text[:cap]
        first = body["model"] not in LOADED
        LOADED.add(body["model"])
        n_out = max(1, len(text) // 4)
        stats = {"done": True, "done_reason": done_reason, "load_duration": int(0.5e9) if first else 2_000_000,
                 "prompt_eval_count": len(" ".join(m["content"] for m in msgs)) // 4, "prompt_eval_duration": int(0.2e9),
                 "eval_count": n_out, "eval_duration": int(n_out * 0.02e9)}
        if body.get("stream"):
            self.send_response(200); self.end_headers()
            for w in text.split(" "):
                self.wfile.write((json.dumps({"message": {"content": w + " "}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({**stats, "message": {"content": ""}}) + "\n").encode())
        else:
            self._json({**stats, "message": {"role": "assistant", "content": text}})


def start():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


if __name__ == "__main__":
    srv, url = start(); print(url, flush=True); threading.Event().wait()
