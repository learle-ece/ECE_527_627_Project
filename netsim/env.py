"""Discrete-time network simulator: 1 base station + 1 edge server, 3 service classes.

Fast timescale (every slot): bandwidth allocation to backlogged users.
Slow timescale (every epoch): the controller's action = admission, compute shares,
class weights (and the allocation mode). Per-class metrics are returned every epoch.
"""
import numpy as np


class NetworkEnv:
    def __init__(self, cfg, scenario="baseline"):
        self.cfg = cfg
        self.scenario = scenario
        self.events = cfg.get("scenarios", {}).get(scenario, {}).get("events", [])
        self.tau = cfg["slot_ms"] / 1000.0
        self.slots = int(cfg["slots_per_epoch"])
        self.B = float(cfg["bandwidth_mhz"])
        self.alpha = float(cfg["rate_alpha"])
        self.edge_ghz = float(cfg["edge"]["total_ghz"])
        self.cpu_w = float(cfg["edge"]["cpu_power_w_per_ghz"])
        self.names = list(cfg["classes"].keys())
        self.K = len(self.names)
        self.ccfg = [cfg["classes"][n] for n in self.names]
        self.cls = np.concatenate([[k] * c["n_users"] for k, c in enumerate(self.ccfg)]).astype(int)
        self.N = len(self.cls)
        self.idx = [np.where(self.cls == k)[0] for k in range(self.K)]
        pu = lambda key: np.array([self.ccfg[k][key] for k in self.cls], float)
        self.bw_min, self.bw_max = pu("bw_min_mhz"), pu("bw_max_mhz")
        self.tx_power, self.cycles = pu("tx_power_w"), pu("cycles_mc_per_task")
        self.default_weights = np.array([c["weight"] for c in self.ccfg], float)
        self.slice_bw = np.array([c["slice_bw_mhz"] for c in self.ccfg], float)
        self.reset(cfg.get("seed", 0))

    # ------------------------------------------------------------------ setup
    def reset(self, seed=None):
        self.rng = np.random.default_rng(self.cfg.get("seed", 0) if seed is None else seed)
        self.epoch = 0
        self.Q = np.zeros(self.N)                                  # backlog (Mbit)
        self.cqi_mu = np.array([c["cqi_mean"] for c in self.ccfg], float)
        self.cqi_f = self.cqi_mu[self.cls] + self.rng.normal(0, 1, self.N)
        self.scale = np.ones(self.K)                               # traffic scale per class
        self.d_max = np.array([c["d_max_ms"] for c in self.ccfg], float)
        self.on = self.rng.random(self.N) < 0.5                    # eMBB on/off state
        self.phase = self.rng.integers(0, 10_000, self.N)          # mMTC phase
        self.intent = None                                         # written operator instruction (text) or None
        self.t = 0
        self.prev = None
        self.last_obs = None
        return self.observe(None)

    def _apply_events(self):
        for ev in self.events:
            if ev["epoch"] != self.epoch:
                continue
            if ev["type"] == "intent":                      # text instruction; no numeric effect on the dynamics
                self.intent = ev.get("text") or None
                continue
            k = self.names.index(ev["cls"])
            if ev["type"] == "traffic_scale":
                self.scale[k] = ev["factor"]
            elif ev["type"] == "cqi_shift":
                self.cqi_mu[k] = self.ccfg[k]["cqi_mean"] + ev["delta"]
            elif ev["type"] == "set_dmax":
                self.d_max[k] = ev["value"]

    # -------------------------------------------------------------- dynamics
    def _arrivals(self):
        arr, npk = np.zeros(self.N), np.zeros(self.N)
        for k, c in enumerate(self.ccfg):
            i, tr = self.idx[k], c["traffic"]
            if tr["type"] == "poisson":
                n = self.rng.poisson(tr["pkts_per_s"] * self.scale[k] * self.tau, len(i))
                arr[i], npk[i] = n * tr["pkt_mbit"], n
            elif tr["type"] == "onoff":
                u = self.rng.random(len(i))
                on = self.on[i]
                self.on[i] = np.where(on, u >= tr["p_on_off"], u < tr["p_off_on"])
                arr[i] = self.on[i] * tr["rate_on_mbps"] * self.scale[k] * self.tau
                npk[i] = (arr[i] > 0)
            else:  # periodic
                hit = ((self.t + self.phase[i]) % tr["period_slots"]) == 0
                arr[i] = hit * tr["msg_mbit"] * self.scale[k]
                npk[i] = hit
        return arr, npk

    def _update_cqi(self):
        mu = self.cqi_mu[self.cls]
        self.cqi_f += 0.02 * (mu - self.cqi_f) + 0.15 * self.rng.normal(0, 1, self.N)
        self.cqi_f = np.clip(self.cqi_f, 1, 15)
        return np.round(self.cqi_f)

    def _allocate(self, active, act):
        """Fast-timescale bandwidth allocation (MHz per user)."""
        bw = np.zeros(self.N)
        if not active.any():
            return bw
        if act["mode"] == "static":     # fixed slices, equal share among active users of a class
            for k in range(self.K):
                a = active & (self.cls == k)
                if a.any():
                    bw[a] = np.minimum(self.bw_max[a], self.slice_bw[k] / a.sum())
            return bw
        # price mode: max sum w_i ln B_i  s.t. sum B_i <= B, bounds  ->  B_i = clip(w_i/lambda)
        w = act["weights"][self.cls][active]
        lo, hi = act["bw_min"][active], act["bw_max"][active]
        if lo.sum() >= self.B:
            bw[active] = lo * self.B / lo.sum()
        elif hi.sum() <= self.B:
            bw[active] = hi
        else:
            a, b = -12.0, 12.0
            for _ in range(60):          # bisection on log(lambda)
                m = 0.5 * (a + b)
                s = np.clip(w / np.exp(m), lo, hi).sum()
                a, b = (m, b) if s > self.B else (a, m)
            bw[active] = np.clip(w / np.exp(0.5 * (a + b)), lo, hi)
        return bw

    # ---------------------------------------------------------------- action
    def _sanitize(self, action):
        """Clamp whatever the controller (or an LLM later) returns into a feasible action."""
        a = dict(action or {})
        # admission: per-class fraction of users admitted (first round(frac*n) users of the class).
        # The first class (URLLC) is never rejected - safety rule enforced here, whatever the controller says.
        frac = np.asarray(a.get("admit_frac", np.ones(self.K)), float)
        frac = np.clip(np.nan_to_num(frac, nan=1.0), 0, 1) if frac.shape == (self.K,) else np.ones(self.K)
        frac[0] = 1.0
        admit = np.zeros(self.N, bool)
        for k in range(self.K):
            n = len(self.idx[k])
            admit[self.idx[k][: int(round(frac[k] * n))]] = True
        share = np.asarray(a.get("compute_share", np.ones(self.K) / self.K), float)
        share = np.clip(share if share.shape == (self.K,) else np.ones(self.K) / self.K, 0, 1)
        if share.sum() > 1:
            share = share / share.sum()
        w = np.asarray(a.get("weights", self.default_weights), float)
        w = np.clip(w if w.shape == (self.K,) else self.default_weights, 1e-3, 1e3)
        mode = a.get("mode", "price") if a.get("mode") in ("price", "static") else "price"
        bw_min, bw_max = self.bw_min.copy(), self.bw_max.copy()
        for name, b in (a.get("bw_bounds") or {}).items():
            if name in self.names:
                k = self.names.index(name)
                lo = float(np.clip(b.get("min", bw_min[self.idx[k][0]]), 0, self.B))
                hi = float(np.clip(b.get("max", bw_max[self.idx[k][0]]), lo, self.B))
                bw_min[self.idx[k]], bw_max[self.idx[k]] = lo, hi
        return dict(admit=admit, admit_frac=frac, compute_share=share, weights=w, mode=mode,
                    bw_min=bw_min, bw_max=bw_max)

    def _reconfig(self, act):
        if self.prev is None:
            return 0.0
        p = self.prev
        return float(np.abs(act["compute_share"] - p["compute_share"]).sum()
                     + np.abs(act["admit"].astype(float) - p["admit"].astype(float)).sum() / self.N
                     + np.abs(act["weights"] - p["weights"]).sum() / p["weights"].sum())

    # ------------------------------------------------------------------ step
    def step_epoch(self, action=None):
        """Run one slow-timescale epoch. Returns (observation, metrics)."""
        self._apply_events()
        act = self._sanitize(action)
        reconfig = self._reconfig(act)
        self.Q[~act["admit"]] = 0.0                                   # rejected users' queues are dropped
        n_adm = np.array([max(act["admit"][i].sum(), 1) for i in self.idx])
        f_ghz = np.maximum(act["compute_share"] * self.edge_ghz / n_adm, 1e-6)[self.cls]
        proc_ms = np.minimum(self.cycles / f_ghz, 1e6)               # Mcycles / GHz = ms

        K = self.K
        served = np.zeros(K); arrived = np.zeros(K); rejected = np.zeros(K)
        e_tx = np.zeros(K); bw_sum = np.zeros(K); bw_n = np.zeros(K)
        viol = np.zeros(K); viol_n = np.zeros(K); delays = [[] for _ in range(K)]
        cqi_acc = np.zeros(K)

        for _ in range(self.slots):
            arr, npk = self._arrivals()
            adm = act["admit"]
            for k in range(K):
                rejected[k] += arr[self.idx[k]][~adm[self.idx[k]]].sum()
                arrived[k] += arr[self.idx[k]][adm[self.idx[k]]].sum()
            arr = arr * adm
            self.Q += arr
            cqi = self._update_cqi()
            active = adm & (self.Q > 1e-12)
            bw = self._allocate(active, act)
            rate = self.alpha * bw * np.log10(1 + 10 ** (cqi / 10))   # Mbps
            q_before = self.Q.copy()
            s = np.minimum(self.Q, rate * self.tau)
            self.Q -= s
            frac = s / np.maximum(rate * self.tau, 1e-12)
            d_ms = q_before / np.maximum(rate, 1e-9) * 1000.0 + proc_ms
            for k in range(K):
                i = self.idx[k]
                served[k] += s[i].sum()
                e_tx[k] += (self.tx_power[i] * frac[i] * self.tau).sum()
                bw_sum[k] += bw[i].sum(); bw_n[k] += active[i].sum()
                cqi_acc[k] += cqi[i].mean()
                m = (arr[i] > 0) & active[i]
                if m.any():
                    d = d_ms[i][m]; wgt = np.maximum(npk[i][m], 1)
                    delays[k].append(d)
                    viol[k] += (wgt * (d > self.d_max[k])).sum(); viol_n[k] += wgt.sum()
            self.t += 1

        T = self.slots * self.tau
        e_cpu = self.cpu_w * act["compute_share"].sum() * self.edge_ghz * T
        per_class = {}
        for k, n in enumerate(self.names):
            dl = np.concatenate(delays[k]) if delays[k] else np.array([0.0])
            per_class[n] = dict(
                throughput_mbps=served[k] / T, offered_mbps=(arrived[k] + rejected[k]) / T,
                rejected_mbps=rejected[k] / T, backlog_mbit=float(self.Q[self.idx[k]].sum()),
                mean_delay_ms=float(dl.mean()), p95_delay_ms=float(np.percentile(dl, 95)),
                violation_rate=float(viol[k] / viol_n[k]) if viol_n[k] > 0 else 0.0,
                served_ratio=float(served[k] / arrived[k]) if arrived[k] > 0 else 1.0,
                bw_per_active_user_mhz=float(bw_sum[k] / bw_n[k]) if bw_n[k] > 0 else 0.0,
                energy_tx_j=float(e_tx[k]), cqi_mean=float(cqi_acc[k] / self.slots),
                proc_ms=float(proc_ms[self.idx[k][0]]), d_max_ms=float(self.d_max[k]),
                n_admitted=int(act["admit"][self.idx[k]].sum()),
                n_users=len(self.idx[k]))
        metrics = dict(epoch=self.epoch, per_class=per_class, energy_cpu_j=float(e_cpu),
                       energy_total_j=float(e_cpu + e_tx.sum()), reconfig_cost=reconfig,
                       total_throughput_mbps=float(served.sum() / T))
        self.prev = act
        self.epoch += 1
        self.last_obs = self.observe(metrics)
        return self.last_obs, metrics

    def observe(self, metrics):
        """What a controller sees at the start of an epoch (also the future LLM prompt input)."""
        obs = dict(epoch=self.epoch, classes=self.names, n_users=self.N,
                   d_max_ms=self.d_max.tolist(), bandwidth_mhz=self.B,
                   edge_ghz=self.edge_ghz, last=None, intent=self.intent)
        if metrics is not None:
            obs["last"] = metrics["per_class"]
            obs["energy_cpu_j"] = metrics["energy_cpu_j"]
        return obs


def describe(obs):
    """Compact text view of an observation (handy as LLM input later)."""
    lines = [f"epoch {obs['epoch']}, total bandwidth {obs['bandwidth_mhz']} MHz, edge {obs['edge_ghz']} GHz"]
    if obs["last"]:
        for n, m in obs["last"].items():
            lines.append(f"{n}: thr={m['throughput_mbps']:.1f} Mbps offered={m['offered_mbps']:.1f} "
                         f"viol={m['violation_rate']:.3f} delay={m['mean_delay_ms']:.2f} ms "
                         f"(target {m['d_max_ms']:.0f}) backlog={m['backlog_mbit']:.2f} Mbit "
                         f"cqi={m['cqi_mean']:.1f} proc={m['proc_ms']:.2f} ms admitted={m['n_admitted']}")
    return "\n".join(lines)