"""Shared logic for LLM-driven slow-timescale controllers (memory + reflection + safety layer + cache).

Subclasses only implement _call_model(prompt) -> reply text (see llm_ollama.py).
The LLM only sets slow-timescale parameters (class weights, compute shares, admission fractions, allocation mode).
Per-slot bandwidth is still computed by the price-based allocator in the environment.
"""
import hashlib, json, os, time
import numpy as np
from .controllers import Controller, PriceRuleController
from .env import describe
from .lessons import LessonStore, signature, is_bad, approx_utility


SYSTEM = """You are a 5G/6G network slicing controller for one base station and one edge server.
Three service classes, in this order: urllc, embb, mmtc.
Operator intent: keep the URLLC delay-violation rate at or below 1% (delay target d_max is given
each epoch and can change), maximize aggregate throughput, and limit energy and reconfiguration
cost (do not change settings without a reason).
You choose, once per epoch. Give weights, compute_share and admit_frac as JSON objects keyed by class name,
e.g. {"urllc": 3.0, "embb": 1.0, "mmtc": 0.5} (never as lists):
- weights: priority weight per class (higher = more bandwidth under contention), each in [0.1, 20].
- compute_budget: fraction of the edge CPU that is powered on, in [0.2, 1.0]. Normal operation is 1.0. Edge CPU energy
  per epoch is proportional to it (about 10 J at 1.0, 5 J at 0.5). Moving share between classes or rejecting users does
  NOT change energy; only compute_budget does.
- compute_share: how that budget is split between the classes (relative numbers, normalised to sum 1). The compute a class
  really gets is compute_budget x its normalised share. URLLC processing time
  in ms = task Mcycles / allocated GHz per user, and it counts toward the URLLC delay.
- admit_frac: fraction of users admitted per class, each in [0, 1]. URLLC is
  always admitted (1.0). Rejected users get no service: their traffic counts as NOT served and there is an
  extra rejection penalty, so a rejected user usually costs more than an admitted user whose delay target is
  sometimes missed. Keep everyone admitted unless a class's violations are severe and persistent AND rejecting
  clearly helps; raise admission again as soon as possible.
- mode: "price" (weighted allocation, default) or "static" (fixed slices).
- note: one short sentence on what you learned from the history (stored in memory).
Prefer giving URLLC more compute/weight over rejecting eMBB/mMTC users: reject only a class that is itself
violating its delay target, and re-admit as soon as it is healthy again.
If a line "Operator instruction" is shown, it replaces the default objective for as long as it is shown: follow
it, but keep the URLLC violation rate at or below 1% and do not let eMBB/mMTC violate their targets.
Use the history of past settings and outcomes. Prefer small changes unless the SLA is violated."""


class BaseLLMController(Controller):
    name = "llm_base"
    cfg_section = "ollama"

    def __init__(self, env):
        super().__init__(env)
        c = env.cfg.get(self.cfg_section, {})
        self.model = c.get("model", "qwen3:8b")
        self.temperature = c.get("temperature", 0.0)
        self.seed = c.get("seed", None)
        self.call_every = int(c.get("call_every_n_epochs", 1))
        self.min_interval = float(c.get("min_interval_s", 0.0))     # stay under free-tier RPM
        self.max_retries = int(c.get("max_retries", 3))
        self.use_memory = bool(c.get("use_memory", True))           # ablation switch
        self.mem_size = int(c.get("memory_size", 6))
        self.cache_path = c.get("cache_path", "results/llm_cache.jsonl")
        self.fallback = PriceRuleController(env)
        self.memory, self.pending, self.last_action = [], None, None
        self.last_call_t = 0.0
        self.stats = dict(calls=0, cache_hits=0, errors=0, invalid=0, fallbacks=0, overrides=0, last_error="")
        self.disabled = False        # set True after a permanent error (bad key / model name)
        self.cache = self._load_cache()
        self.sla_hints = bool(c.get("sla_hints", True))              # ablation switch: SLA status lines in prompt
        self.knowledge = bool(c.get("knowledge_table", True))        # ablation switch: compute-sizing table
        self.system = SYSTEM + (self._knowledge() if self.knowledge else "")
        self.safety_admission = bool(c.get("safety_admission", True))   # ablation switch: admission guard
        self.safe_n = int(c.get("safety_healthy_epochs", 3))
        self.min_admit = float(c.get("min_admit", 0.5))               # guard: never admit fewer than this share of eMBB/mMTC users
        self.system += (f"\nHard limit: admit_frac for embb and mmtc can never be below {self.min_admit:.2f} "
                        f"(lower values are raised to it). Rejecting users is a last resort.")
        self.healthy = np.zeros(env.K, int)
        self.safety_compute = bool(c.get("safety_compute", True))      # ablation switch: URLLC compute floor
        self.compute_proactive = bool(c.get("safety_compute_proactive", True))   # URLLC compute floor always on (not only after violations)
        self.u_viol = 0
        self.floor_on = False
        lc = c.get("lessons", {}) or {}
        self.use_lessons = bool(lc.get("enabled", False))               # ablation switch: cross-episode memory
        self.lessons = (LessonStore(lc.get("path"), lc.get("k", 2), lc.get("max_dist", 0.6), lc.get("merge_dist", 0.3), lc.get("min_epochs", 3))
                        if self.use_lessons else None)
        self.traj, self.ep_lessons_used = [], 0
        self._e_normal = []                      # total energy per epoch before any operator instruction
        self.verbose = bool(c.get("verbose", False))
        self.log_path = c.get("log_path")
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            open(self.log_path, "w").close()                      # fresh log for this run
        if self.use_lessons:
            print(f"[{self.name}] cross-episode lessons ON: {len(self.lessons)} loaded from {lc.get('path')}")
        print(f"[{self.name}] model={self.model}  cache: {len(self.cache)} replies loaded from "
              f"{os.path.abspath(self.cache_path) if self.cache_path else 'nowhere (cache off)'}")
        self._startup_check()

    def _startup_check(self):
        """Override: print warnings if the backend is not ready."""

    # ----------------------------------------------------------- model access
    def _call_model(self, prompt):
        """Override in a subclass: return the model's raw reply text for this prompt."""
        raise NotImplementedError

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
    def _knowledge(self):
        """Domain knowledge (like the paper's knowledge base): processing time vs compute share."""
        env, lines = self.env, ["", "Reference (processing time per task = Mcycles / (share * edge GHz / users in class)):"]
        for k, n in enumerate(env.names):
            cyc, users = float(env.cycles[env.idx[k][0]]), len(env.idx[k])
            row = ", ".join(f"actual share {sh:.2f} -> {cyc / (sh * env.edge_ghz / users):.1f} ms" for sh in (0.1, 0.2, 0.33, 0.5, 0.7))
            lines.append(f"- {n} ({cyc:.0f} Mcycles, {users} users): {row}")
        return "\n".join(lines)

    def _sla_status(self, obs):
        last = obs["last"]
        if not last:
            return None
        out = ["SLA status for the last epoch:"]
        for k, n in enumerate(self.env.names):
            m = last[n]
            bad = m["mean_delay_ms"] > m["d_max_ms"] or (k == 0 and m["violation_rate"] > 0.01)
            out.append(f"- {n}: delay {m['mean_delay_ms']:.1f} ms vs target {m['d_max_ms']:.0f} ms, "
                       f"violation rate {m['violation_rate']:.1%}, processing {m['proc_ms']:.1f} ms -> "
                       f"{'VIOLATED' if bad else 'ok'}")
            if k == 0 and bad and m["proc_ms"] >= 0.8 * m["d_max_ms"]:
                out.append(f"  -> urllc processing time alone ({m['proc_ms']:.1f} ms) is at/above the target "
                           f"({m['d_max_ms']:.0f} ms): bandwidth weights cannot fix this, raise the urllc compute_share "
                           f"(see the reference table). Rejecting eMBB users does not help unless it frees compute.")
            elif k > 0 and bad and m["proc_ms"] >= 0.8 * m["d_max_ms"]:
                out.append(f"  -> {n} processing time alone ({m['proc_ms']:.1f} ms) is at/above its target "
                           f"({m['d_max_ms']:.0f} ms): this class needs MORE compute_share, never less (see the reference table).")
            elif k > 0 and bad and m["proc_ms"] < 0.5 * m["d_max_ms"]:
                out.append(f"  -> {n} processing time ({m['proc_ms']:.1f} ms) is far below its target, so the violation comes from "
                           f"radio bandwidth and queueing (backlog {m['backlog_mbit']:.1f} Mbit): more compute_share will NOT help. "
                           f"A higher {n} weight gives it more bandwidth. Rejected users' traffic counts as not served, so "
                           f"rejecting users usually costs more throughput than the violations it avoids.")
        return "\n".join(out)

    def _prompt(self, obs):
        cur = self.last_action or self._default_action()
        status = self._sla_status(obs) if self.sla_hints else None
        lines = [describe(obs)] + ([status] if status else []) + (
                [self._energy_line(obs)]
                if obs.get("energy_cpu_j") is not None else []) + (
                [f"Operator instruction: {obs['intent']}"] if obs.get("intent") else []) + [
                 f"Current settings: weights={json.dumps(self._named(cur['weights']))}, "
                 f"compute_budget={float(np.sum(cur['compute_share'])):.2f}, "
                 f"compute_share={json.dumps(self._named(np.asarray(cur['compute_share'], float) / max(float(np.sum(cur['compute_share'])), 1e-9)))}, "
                 f"admit_frac={json.dumps(self._named(cur['admit_frac']))}, mode={cur['mode']}"]
        if self.use_lessons and obs["last"]:
            found = self.lessons.retrieve(signature(obs["last"], self.env.names))
            if found:
                self.ep_lessons_used += 1
                lines.append("Lessons from earlier episodes (similar situations; reuse what worked, avoid what did not):")
                lines += [f"- {LessonStore.text(l)}" for l in found]
        if self.use_memory and self.memory:
            lines.append("History (oldest first):")
            lines += [f"- {m}" for m in self.memory[-self.mem_size:]]
        lines.append("Choose the settings for the next epoch.")
        return "\n".join(lines)




    def _named(self, arr):
        return {n: round(float(v), 2) for n, v in zip(self.env.names, arr)}

    def _energy_line(self, obs):
        """Total energy (edge CPU + radio) and its share of normal operation: the same quantity the intent check uses."""
        cpu = float(obs["energy_cpu_j"])
        tot = cpu + sum(float(m.get("energy_tx_j", 0.0)) for m in obs["last"].values())
        if not obs.get("intent"):
            self._e_normal.append(tot)
        budget = float(np.sum((self.last_action or self._default_action())["compute_share"]))
        line = (f"Total energy last epoch: {tot:.2f} J (edge CPU {cpu:.2f} J at compute_budget {budget:.2f}, "
                f"radio {tot - cpu:.2f} J)")
        if self._e_normal:
            line += f" = {100 * tot / np.mean(self._e_normal):.0f}% of normal operation"
        return line
    
    def _default_action(self):
        return dict(mode="price", weights=self.env.default_weights.copy(),
                    compute_share=np.ones(self.env.K) / self.env.K, admit_frac=np.ones(self.env.K))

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
            budget = float(d.get("compute_budget", 1.0))
            if not np.isfinite(budget) or s.sum() <= 0:
                return None
            mode = d.get("mode", "price")
            if mode not in ("price", "static"):
                return None
            a = np.asarray(d.get("admit_frac", np.ones(self.env.K)), float)   # optional: default admit all
            if a.shape != (self.env.K,) or not np.isfinite(a).all():
                return None
        except Exception:
            return None
        a = np.clip(a, 0.0, 1.0); a[0] = 1.0           # URLLC is never rejected
        w = np.clip(w, 0.1, 20.0)                      # safety layer (guardrails)
        budget = float(np.clip(budget, 0.2, 1.0))
        s = np.clip(s / s.sum(), 0.05, 1.0)            # relative split, never starve a class completely
        s = s / s.sum() * budget                       # absolute share of the edge CPU actually allocated
        return dict(mode=mode, weights=w, compute_share=s, admit_frac=a, note=str(d.get("note", ""))[:200])

    # ---------------------------------------------------------- safety guard
    def _guard_admission(self, action, obs):
        """Admission safety rules applied on top of the LLM's answer (counted in stats['overrides']):
        1) never lower admission of a class that is healthy (no violations, everything served);
        2) after safety_healthy_epochs healthy epochs in a row, step admission back up by 0.2."""
        last = obs["last"]
        if not (self.safety_admission or self.safety_compute) or not last:
            return action
        prev = np.asarray((self.last_action or {}).get("admit_frac", np.ones(self.env.K)), float)
        req = np.asarray(action.get("admit_frac", np.ones(self.env.K)), float).copy()
        new = req.copy()
        for k in range(1, self.env.K if self.safety_admission else 1):
            m = last[self.env.names[k]]
            healthy = m["violation_rate"] < 0.05 and m["served_ratio"] >= 0.99
            self.healthy[k] = self.healthy[k] + 1 if healthy else 0
            if healthy and new[k] < prev[k]:
                new[k] = prev[k]
            if self.healthy[k] >= self.safe_n and new[k] < 1.0:
                new[k] = min(1.0, max(new[k], prev[k] + 0.2))
        if self.safety_admission and self.min_admit > 0:             # floor on rejection (violation rates are vacuous at 0 admitted)
            floor = np.array([1.0] + [self.min_admit] * (self.env.K - 1))
            new = np.maximum(new, floor)
        notes = []
        if not np.allclose(new, req):
            notes.append("guard changed embb/mmtc admission (healthy class kept, or minimum admission applied)")
        share = np.asarray(action["compute_share"], float).copy()
        # compute floor: once URLLC has been violated N epochs in a row because of its processing time, keep a
        # minimum URLLC compute share (recomputed from the CURRENT delay target, so it relaxes when the target does)
        u = last[self.env.names[0]]
        self.u_viol = self.u_viol + 1 if u["violation_rate"] > 0.01 else 0
        if self.safety_compute and self.u_viol >= self.safe_n and u["proc_ms"] >= 0.8 * u["d_max_ms"]:
            self.floor_on = True
        if self.safety_compute and (self.floor_on or self.compute_proactive):
            # Processing-time floor for EVERY class: a class never gets less compute than the share at which its processing
            # time alone is 80% of its CURRENT delay target (admitted users only). The raise is paid for by classes that have
            # slack above their own floor; the total (energy) is kept unless the floors themselves need more.
            K, env = self.env.K, self.env
            d_now = obs.get("d_max_ms") or [last[n]["d_max_ms"] for n in env.names]
            floors = np.zeros(K)
            for k in range(K):
                n_k = len(env.idx[k]) if k == 0 else max(1, int(np.ceil(len(env.idx[k]) * float(new[k]) - 1e-9)))
                floors[k] = min(float(env.cycles[env.idx[k][0]]) * n_k / (0.8 * float(d_now[k]) * env.edge_ghz), 0.8)
            floors = np.maximum(floors, 0.05)
            low = share < floors - 1e-9
            if low.any():
                total = max(share.sum(), floors.sum())
                share = np.where(low, floors, share)
                excess = share.sum() - total
                slack = np.where(~low, share - floors, 0.0)
                if excess > 1e-12 and slack.sum() > 0:
                    share = share - slack * min(1.0, excess / slack.sum())
                notes.append("guard raised compute_share of " + ", ".join(env.names[k] for k in np.where(low)[0])
                             + " to its processing-time minimum")
        if notes:
            self.stats["overrides"] += 1
            action = dict(action, admit_frac=new, compute_share=share,
                          note=(action.get("note", "") + " [" + "; ".join(notes) + "]")[:300])
        return action

    # ------------------------------------------------- episodes (cross-episode memory)
    def new_episode(self, env):
        """Start a new episode with the same controller: per-episode state is reset (short-term history,
        guard counters); only the lesson store carries over."""
        self.env = env
        self.fallback = PriceRuleController(env)
        self.memory, self.pending, self.last_action = [], None, None
        self.healthy = np.zeros(env.K, int)
        self.u_viol, self.floor_on = 0, False
        self.traj, self.ep_lessons_used = [], 0
        self._e_normal = []

    def end_episode(self):
        """Turn this episode's trajectory into lessons. Returns the number of lessons written."""
        if not self.use_lessons:
            return 0
        return self.lessons.extract(self.traj, self.env.names)

    # ------------------------------------------------------------- main loop
    def _reflect(self, obs):
        """Write the outcome of the previous action into memory (after-action reflection)."""
        if self.pending is None or not obs["last"]:
            return
        u = obs["last"][self.env.names[0]]; e = obs["last"][self.env.names[1]]
        self.memory.append(f"epoch {self.pending['epoch']}: set weights={json.dumps(self._named(self.pending['w']))} "
                           f"compute={json.dumps(self._named(self.pending['s']))} admit={json.dumps(self._named(self.pending['a']))} -> urllc viol={u['violation_rate']:.3f} "
                           f"(target {u['d_max_ms']:.0f} ms, proc {u['proc_ms']:.1f} ms), "
                           f"embb admitted={e['n_admitted']}/{e['n_users']} served_ratio={e['served_ratio']:.2f} embb viol={e['violation_rate']:.2f} (of admitted users); note: {self.pending['note']}")

    def act(self, obs):
        self._reflect(obs)
        t0 = time.perf_counter()
        if self.last_action is not None and obs["epoch"] % self.call_every != 0:
            self._log(obs, "held", None, None, self.last_action, t0)
            return self.last_action
        source = "model"
        prompt = self._prompt(obs)
        key = self._key(prompt)
        text = self.cache.get(key)
        if text is not None:
            self.stats["cache_hits"] += 1
            source = "cache"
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
                        print(f"[{self.name}] epoch {obs['epoch']} error: {msg}")
                    self.stats["last_error"] = msg
                    code = getattr(ex, "code", None)
                    permanent = code in (400, 401, 403, 404) or isinstance(ex, (ValueError, ImportError))
                    if permanent:                       # retrying cannot help: stop calling the API
                        self.disabled = True
                        print(f"[{self.name}] permanent error -> using the rule-based fallback for the rest of this run")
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
            source = "fallback"
        action = self._guard_admission(action, obs)
        if obs["last"]:                                                   # trajectory for lesson extraction
            if self.traj:                                                 # outcome of the previous action
                u, e = obs["last"][self.env.names[0]], obs["last"][self.env.names[1]]
                self.traj[-1]["result"] = dict(u=float(u["violation_rate"]), e=float(e["violation_rate"]),
                                               adm=float(e["n_admitted"]) / max(float(e["n_users"]), 1.0),
                                               util=approx_utility(obs["last"], self.env.names, obs.get("energy_cpu_j"), self.env.cfg))
            self.traj.append(dict(epoch=obs["epoch"], sig=signature(obs["last"], self.env.names),
                                  bad=is_bad(obs["last"], self.env.names),
                                  action=dict(weights=np.round(np.asarray(action["weights"], float), 2).tolist(),
                                              compute_share=np.round(np.asarray(action["compute_share"], float), 2).tolist(),
                                              admit_frac=np.round(np.asarray(action.get("admit_frac", np.ones(self.env.K)), float), 2).tolist())))
        self.pending = dict(epoch=obs["epoch"], w=np.round(action["weights"], 2).tolist(),
                            s=np.round(action["compute_share"], 2).tolist(),
                            a=np.round(action.get("admit_frac", np.ones(self.env.K)), 2).tolist(),
                            note=action.get("note", ""))
        self.last_action = action
        self._log(obs, source, prompt, text, action, t0)
        return action

    def _log(self, obs, source, prompt, reply, action, t0):
        """Per-epoch record: where the decision came from, what the model said, what was applied."""
        ms = (time.perf_counter() - t0) * 1000
        w = np.round(np.asarray(action["weights"], float), 2).tolist()
        sh = np.round(np.asarray(action["compute_share"], float), 2).tolist()
        if self.verbose:
            print(f"[{self.name}] epoch {obs['epoch']:3d} {source:8s} {ms:9.1f} ms  weights={w} "
                  f"compute={sh} admit={np.round(action.get('admit_frac', np.ones(self.env.K)), 2).tolist()} mode={action.get('mode')}  note: {str(action.get('note', ''))[:80]}")
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(epoch=obs["epoch"], source=source, ms=round(ms, 2), weights=w,
                                        compute_share=sh, admit_frac=np.round(np.asarray(action.get("admit_frac", np.ones(self.env.K)), float), 2).tolist(), mode=action.get("mode"), note=action.get("note", ""),
                                        prompt=prompt, reply=reply)) + "\n")