"""
Local-LLM controller using Ollama (http://localhost:11434): memory / validation / cache /
fallback logic comes from llm_base.py; this file only implements the model call. No extra Python packages needed.

Setup:  install Ollama, then  `ollama pull qwen3:8b`  (make sure the Ollama app/service is running).
        For the 14B runs: `ollama pull qwen3:14b` and pass --config config_14b.yaml.
Run:    python run_sim.py --scenario tight_sla --controllers static price_rule ollama
Check:  python test_ollama.py      (JSON validity + latency, thinking off vs on)

"""
import json, re, urllib.request, urllib.error
import numpy as np
from .llm_base import BaseLLMController, SYSTEM


class OllamaError(Exception):
    """code 404 = permanent (server down / model missing): the base class stops calling after it."""
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


def extract_json(text):
    """Return the first JSON object found in a model reply (handles <think> blocks and ``` fences)."""
    if text is None:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        json.loads(t)
        return t
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += (t[i] == "{") - (t[i] == "}")
            if depth == 0:
                cand = t[start:i + 1]
                try:
                    json.loads(cand)
                    return cand
                except Exception:
                    break
        start = t.find("{", start + 1)
    return None


class OllamaController(BaseLLMController):
    name = "ollama"
    cfg_section = "ollama"

    def __init__(self, env):
        c = env.cfg.get(self.cfg_section, {})
        self.host = c.get("host", "http://localhost:11434").rstrip("/")
        self.think = c.get("think", False)
        self.num_ctx = int(c.get("num_ctx", 4096))
        self.keep_alive = c.get("keep_alive", "30m")
        self.timeout = float(c.get("timeout_s", 300))
        super().__init__(env)
        self.model = c.get("model", "qwen3:8b")
        self.seed = c.get("seed", 0)
        self.stats["tokens_out"] = 0
        self.stats["think"] = self.think

    # --------------------------------------------------------------- plumbing
    def _http(self, path, payload=None):
        req = urllib.request.Request(
            self.host + path, data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300]
            raise OllamaError(f"HTTP {e.code}: {body}", code=404 if e.code in (400, 404) else None)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise OllamaError(f"cannot reach Ollama at {self.host} ({e}). Is the Ollama app running?", code=404)

    def _startup_check(self):
        try:
            tags = self._http("/api/tags")
            names = [m.get("name", "") for m in tags.get("models", [])]
            want = self.model if hasattr(self, "model") else self.env.cfg[self.cfg_section].get("model", "qwen3:8b")
            if not any(n == want or n.split(":")[0] == want for n in names):
                print(f"[ollama] WARNING: model '{want}' not found locally. Installed: {names}. "
                      f"Run: ollama pull {want}")
        except OllamaError as e:
            print(f"[ollama] WARNING: {e}")

    def _schema(self):
        names = self.env.names
        obj = {"type": "object", "properties": {n: {"type": "number"} for n in names}, "required": names}
        return {"type": "object",
                "properties": {"weights": obj, "compute_budget": {"type": "number"}, "compute_share": obj,
                            "admit_frac": obj, "mode": {"type": "string", "enum": ["price", "static"]},
                            "note": {"type": "string"}},
                "required": ["weights", "compute_budget", "compute_share", "admit_frac", "mode", "note"]}

    def _key(self, prompt):
        return super()._key(f"think={self.think}|{prompt}")

    def _call_model(self, prompt):
        opts = {"temperature": self.temperature if self.temperature is not None else 0.0,
                "num_ctx": self.num_ctx}
        if self.seed is not None:
            opts["seed"] = self.seed
        payload = {"model": self.model, "stream": False, "format": self._schema(),
                   "think": self.think, "options": opts, "keep_alive": self.keep_alive,
                   "messages": [{"role": "system", "content": self.system},
                                {"role": "user", "content": prompt}]}
        resp = self._http("/api/chat", payload)
        self.stats["tokens_out"] = self.stats.get("tokens_out", 0) + int(resp.get("eval_count", 0) or 0)
        content = resp.get("message", {}).get("content", "")
        return content

    def _validate(self, text):
        # models sometimes wrap JSON in prose / <think> blocks even with a schema: extract before checking
        raw = extract_json(text)
        if raw is None:
            return None
        try:
            d = json.loads(raw)
            for key in ("weights", "compute_share", "admit_frac"):
                        if isinstance(d.get(key), dict):
                            d[key] = [d[key][n] for n in self.env.names]
        except Exception:  # missing slice name, bad JSON, etc.
            return None
        return super()._validate(json.dumps(d))


