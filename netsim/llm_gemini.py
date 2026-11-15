"""Gemini-backed slow-timescale controller (memory + reflection + safety layer).

Setup:  pip install google-genai      and      export GEMINI_API_KEY=...   (never hard-code it)
The LLM only sets slow-timescale parameters (class weights, compute shares, allocation mode).
Per-slot bandwidth is still computed by the price-based allocator in the environment.
"""
import hashlib, json, math, os, time
import numpy as np
from .controllers import Controller, PriceRuleController
from .env import describe


def get_api_key():
    """Key from env var GEMINI_API_KEY / GOOGLE_API_KEY, else from a .env file (cwd or project folder)."""
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    clean = lambda v: v.strip().strip('"').strip("'")
    for n in names:
        if os.environ.get(n, "").strip():
            return clean(os.environ[n])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for d in (os.getcwd(), here):
        path = os.path.join(d, ".env")
        if os.path.exists(path):
            for line in open(path, encoding="utf-8-sig"):
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.replace("export ", "").strip() in names and clean(v):
                    return clean(v)
    return None


SYSTEM = """You are a 5G/6G network slicing controller for one base station and one edge server.
Three service classes, in this order: urllc, embb, mmtc.
Operator intent: keep the URLLC delay-violation rate at or below 1% (delay target d_max is given
each epoch and can change), maximize aggregate throughput, and limit energy and reconfiguration
cost (do not change settings without a reason).
You choose, once per epoch:
- weights: priority weight per class (higher = more bandwidth under contention), each in [0.1, 20].
- compute_share: fraction of edge compute per class; non-negative, sum <= 1. URLLC processing time
  in ms = task Mcycles / allocated GHz per user, and it counts toward the URLLC delay.
- mode: "price" (weighted allocation, default) or "static" (fixed slices).
- note: one short sentence on what you learned from the history (stored in memory).
Use the history of past settings and outcomes. Prefer small changes unless the SLA is violated."""


class GeminiController(Controller):
    name = "gemini"

    def __init__(self, env, client=None):
        super().__init__(env)
        c = env.cfg.get("llm", {})
        self.model = c.get("model", "gemini-2.5-flash")
        self.temperature = c.get("temperature", 0.0)
        self.seed = c.get("seed", None)
        self.call_every = int(c.get("call_every_n_epochs", 1))
        self.min_interval = float(c.get("min_interval_s", 6.0))     # stay under free-tier RPM
        self.max_retries = int(c.get("max_retries", 3))
        self.use_memory = bool(c.get("use_memory", True))           # ablation switch
        self.mem_size = int(c.get("memory_size", 6))
        self.cache_path = c.get("cache_path", "results/llm_cache.jsonl")
        self._client = client
        self.fallback = PriceRuleController(env)
        self.memory, self.pending, self.last_action = [], None, None
        self.last_call_t = 0.0
        self.stats = dict(calls=0, cache_hits=0, errors=0, invalid=0, fallbacks=0, last_error="")
        self.disabled = False        # set True after a permanent error (bad key / model name)
        self.cache = self._load_cache()
        if client is None and get_api_key() is None:
            print("[gemini] WARNING: no API key found (env var or .env file); this run will use the fallback.")

    # ----------------------------------------------------------- model access
    def _client_or_create(self):
        if self._client is None:
            from google import genai                  # lazy import
            key = get_api_key()
            if key is None:
                raise ValueError("No API key found. Set GEMINI_API_KEY in THIS terminal, or put "
                                 "GEMINI_API_KEY=your_key in a file named .env next to run_sim.py.")
            self._client = genai.Client(api_key=key)
        return self._client

    def _call_model(self, prompt):
        """Returns the raw JSON text. Override or inject `client` for tests."""
        from google.genai import types
        from pydantic import BaseModel
        from typing import List, Literal

        class ActionSchema(BaseModel):
            weights: List[float]
            compute_share: List[float]
            mode: Literal["price", "static"]
            note: str

        kw = dict(system_instruction=SYSTEM, response_mime_type="application/json",
                  response_schema=ActionSchema)
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.seed is not None:
            kw["seed"] = self.seed
        resp = self._client_or_create().models.generate_content(
            model=self.model, contents=prompt, config=types.GenerateContentConfig(**kw))
        return resp.text

    # ----------------------------------------------------------------- cache
    def _key(self, prompt):
        return hashlib.sha256(f"{self.model}|{self.temperature}|{prompt}".encode()).hexdigest()

    def _load_cache(self):
        cache = {}
        if self.cache_path and os.path.exists(self.cache_path):
            for line in open(self.cache_path):
                try:
                    d = json.loads(line); cache[d["key"]] = d["text"]
                except Exception:
                    pass
        return cache

    def _save_cache(self, key, text):
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "a") as f:
                f.write(json.dumps({"key": key, "text": text}) + "\n")

    # ---------------------------------------------------------------- prompt
    def _prompt(self, obs):
        cur = self.last_action or self._default_action()
        lines = [describe(obs),
                 f"Current settings: weights={np.round(cur['weights'], 2).tolist()}, "
                 f"compute_share={np.round(cur['compute_share'], 2).tolist()}, mode={cur['mode']}"]
        if self.use_memory and self.memory:
            lines.append("History (oldest first):")
            lines += [f"- {m}" for m in self.memory[-self.mem_size:]]
        lines.append("Choose the settings for the next epoch.")
        return "\n".join(lines)

    def _default_action(self):
        return dict(mode="price", weights=self.env.default_weights.copy(),
                    compute_share=np.ones(self.env.K) / self.env.K)

    # ------------------------------------------------------------ validation
    def _validate(self, text):
        """Parse + check the model output. Returns an action dict, or None if unusable."""
        try:
            d = json.loads(text)
            w = np.asarray(d["weights"], float); s = np.asarray(d["compute_share"], float)
            if w.shape != (self.env.K,) or s.shape != (self.env.K,):
                return None
            if not (np.isfinite(w).all() and np.isfinite(s).all()):
                return None
            mode = d.get("mode", "price")
            if mode not in ("price", "static"):
                return None
        except Exception:
            return None
        w = np.clip(w, 0.1, 20.0)                      # safety layer (guardrails)
        s = np.clip(s, 0.05, 1.0)                      # never starve a class completely
        if s.sum() > 1:
            s = s / s.sum()
        return dict(mode=mode, weights=w, compute_share=s, note=str(d.get("note", ""))[:200])

    # ------------------------------------------------------------- main loop
    def _reflect(self, obs):
        """Write the outcome of the previous action into memory (after-action reflection)."""
        if self.pending is None or not obs["last"]:
            return
        u = obs["last"][self.env.names[0]]; e = obs["last"][self.env.names[1]]
        self.memory.append(f"epoch {self.pending['epoch']}: set weights={self.pending['w']} "
                           f"compute={self.pending['s']} -> urllc viol={u['violation_rate']:.3f} "
                           f"(target {u['d_max_ms']:.0f} ms, proc {u['proc_ms']:.1f} ms), "
                           f"embb served_ratio={e['served_ratio']:.2f}; note: {self.pending['note']}")

    def act(self, obs):
        self._reflect(obs)
        if self.last_action is not None and obs["epoch"] % self.call_every != 0:
            return self.last_action
        prompt = self._prompt(obs)
        key = self._key(prompt)
        text = self.cache.get(key)
        if text is not None:
            self.stats["cache_hits"] += 1
        else:
            for attempt in range(self.max_retries):
                if self.disabled:
                    break
                wait = self.min_interval - (time.time() - self.last_call_t)
                if wait > 0:
                    time.sleep(wait)
                try:
                    self.last_call_t = time.time(); self.stats["calls"] += 1
                    text = self._call_model(prompt)
                    break
                except Exception as ex:                                   # 429, network, bad key ...
                    self.stats["errors"] += 1
                    msg = f"{type(ex).__name__}: {str(ex)[:300]}"
                    if msg != self.stats["last_error"]:
                        print(f"[gemini] epoch {obs['epoch']} error: {msg}")
                    self.stats["last_error"] = msg
                    code = getattr(ex, "code", None)
                    permanent = code in (400, 401, 403, 404) or isinstance(ex, (ValueError, ImportError))
                    if permanent:                       # retrying cannot help: stop calling the API
                        self.disabled = True
                        print("[gemini] permanent error -> using the rule-based fallback for the rest of this run")
                        break
                    time.sleep(min(2 ** attempt * 2, 30))
            if text is not None:
                self.cache[key] = text; self._save_cache(key, text)
        action = self._validate(text) if text is not None else None
        if action is None:                                                # invalid or no answer
            self.stats["invalid" if text is not None else "fallbacks"] += 1
            self.stats["fallbacks"] += (text is not None)
            action = self.fallback.act(obs)
            action.setdefault("note", "fallback")
        self.pending = dict(epoch=obs["epoch"], w=np.round(action["weights"], 2).tolist(),
                            s=np.round(action["compute_share"], 2).tolist(),
                            note=action.get("note", ""))
        self.last_action = action
        return action
