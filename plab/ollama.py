"""A tiny Ollama client using only the standard library.

Ollama exposes a local HTTP server (default http://localhost:11434). We use its native API because the
response carries timing fields (in nanoseconds) that let us see where time goes:
  load_duration         time to load the model into memory (cold start)
  prompt_eval_duration  time to read the prompt (grows with input tokens)
  eval_duration         time to generate the answer (grows with output tokens)
"""
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

NS = 1e9


class OllamaError(RuntimeError):
    pass


def host():
    h = os.environ.get("OLLAMA_HOST", "http://localhost:11434").replace("0.0.0.0", "localhost")
    return (h if h.startswith("http") else "http://" + h).rstrip("/")


def _open(path, body=None, timeout=600):
    # ProxyHandler({}) = never route local calls through a corporate proxy
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(host() + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"}, method="GET" if body is None else "POST")
    try:
        return opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise OllamaError(f"Ollama returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    except urllib.error.URLError as e:
        raise OllamaError(f"Cannot reach Ollama at {host()} ({e.reason}). Start the Ollama app, then run `ollama list` in a terminal.") from None


def list_models():
    with _open("/api/tags") as r:
        return [m["name"] for m in json.loads(r.read()).get("models", [])]


def running():
    """Names of models currently loaded in memory."""
    with _open("/api/ps") as r:
        return [m["name"] for m in json.loads(r.read()).get("models", [])]


def require(models):
    have = list_models()
    missing = [m for m in models if not any(h == m or h == m + ":latest" for h in have)]
    if missing:
        raise OllamaError("Model(s) not installed: " + ", ".join(missing) + "\nInstalled: " + (", ".join(have) or "none") +
                          "\nFix: run `ollama pull <name>` or edit MODELS in plab/settings.py to match `ollama list`.")
    return have


def unload(model):
    """Evict a model from memory so the next call is a cold start."""
    with _open("/api/generate", {"model": model, "keep_alive": 0}) as r:
        r.read()


def nonce(text):
    """Prefix text with a random tag. Ollama caches the start of a prompt, which would hide input cost on repeats."""
    return f"[{uuid.uuid4().hex[:8]}] {text}"


@dataclass
class Reply:
    model: str
    text: str
    in_tokens: int
    out_tokens: int
    wall_s: float            # stopwatch time as the caller experiences it
    load_s: float            # model load (cold start)
    prompt_s: float          # reading the prompt
    gen_s: float             # writing the answer
    ttft_s: float | None = None   # time to first token (streaming only)
    truncated: bool = False       # stopped because num_predict was reached
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def tok_per_s(self):
        return self.out_tokens / self.gen_s if self.gen_s else 0.0

    @property
    def prompt_tok_per_s(self):
        return self.in_tokens / self.prompt_s if self.prompt_s else 0.0

    def summary(self):
        t = f" ttft={self.ttft_s:.2f}s" if self.ttft_s is not None else ""
        return (f"{self.model}: in={self.in_tokens} out={self.out_tokens} tokens | wall={self.wall_s:.2f}s "
                f"(load {self.load_s:.2f} + read {self.prompt_s:.2f} + write {self.gen_s:.2f}){t} | {self.tok_per_s:.1f} tok/s")


def _messages(user, system, messages):
    if messages:
        return messages
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


def _reply(model, text, d, wall, ttft=None):
    stats = {k: v for k, v in d.items() if k.endswith("_duration") or k.endswith("_count") or k == "done_reason"}
    return Reply(model, text, d.get("prompt_eval_count", 0), d.get("eval_count", 0), wall,
                 d.get("load_duration", 0) / NS, d.get("prompt_eval_duration", 0) / NS, d.get("eval_duration", 0) / NS,
                 ttft, d.get("done_reason") == "length", stats)


def chat(model, user=None, system=None, messages=None, options=None, keep_alive=None, timeout=600):
    body = {"model": model, "messages": _messages(user, system, messages), "stream": False, "options": options or {}}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    t0 = time.perf_counter()
    with _open("/api/chat", body, timeout) as r:
        d = json.loads(r.read())
    return _reply(model, d.get("message", {}).get("content", ""), d, time.perf_counter() - t0)


def stream(model, user=None, system=None, messages=None, options=None, timeout=600):
    """Like chat() but reads tokens as they arrive, so ttft_s (time to first token) is real."""
    body = {"model": model, "messages": _messages(user, system, messages), "stream": True, "options": options or {}}
    t0, ttft, parts, last = time.perf_counter(), None, [], {}
    with _open("/api/chat", body, timeout) as r:
        for line in r:
            if not line.strip():
                continue
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            parts.append(piece)
            if d.get("done"):
                last = d
    return _reply(model, "".join(parts), last, time.perf_counter() - t0, ttft)
