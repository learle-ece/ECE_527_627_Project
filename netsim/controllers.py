"""Controllers: anything with act(obs) -> slow-timescale action dict.

Action keys (all optional, sanitized by the environment):
  mode:          "price" (water-filling by weights) or "static" (fixed slices)
  admit_frac:    array(K), fraction of users admitted per class (URLLC always 1.0)
  compute_share: array(K), fraction of edge compute per class (sum <= 1)
  weights:       array(K), class priority weights for the price allocator
  bw_bounds:     {"urllc": {"min": .., "max": ..}, ...}  per-user MHz bounds
"""
import numpy as np


class Controller:
    name = "base"

    def __init__(self, env):
        self.env = env

    def act(self, obs):
        raise NotImplementedError


class StaticController(Controller):
    """Baseline 1: fixed bandwidth slices, equal compute split, admit everyone."""
    name = "static"

    def act(self, obs):
        K = self.env.K
        return dict(mode="static", compute_share=np.ones(K) / K)


class PriceRuleController(Controller):
    """Baseline 2: price-based allocator + simple reactive rule on URLLC violations.
    Raises the URLLC weight and compute share when URLLC misses its target, and relaxes
    them back when it is comfortably met."""
    name = "price_rule"

    def __init__(self, env, eps=0.01):
        super().__init__(env)
        self.eps = eps
        self.admission = bool(env.cfg.get("rule_admission", True))
        self.admit = np.ones(env.K)
        self.w = env.default_weights.copy()
        self.share = np.array([0.4, 0.4, 0.2])[: env.K]

    def act(self, obs):
        last = obs["last"]
        if last:
            v = last[self.env.names[0]]["violation_rate"]
            if v > self.eps:
                self.w[0] = min(self.w[0] * 1.5, 20.0)
                self.share[0] = min(self.share[0] + 0.1, 0.8)
            elif v == 0:
                self.w[0] = max(self.w[0] / 1.2, self.env.default_weights[0])
                self.share[0] = max(self.share[0] - 0.02, 0.4)
            rest = 1 - self.share[0]
            self.share[1:] = rest * np.array([0.8, 0.2])[: self.env.K - 1]
            if self.admission:      # reject eMBB/mMTC users when they cannot be served in time, restore when healthy
                for k in range(1, self.env.K):
                    m = last[self.env.names[k]]
                    if m["violation_rate"] > 0.5 or m["served_ratio"] < 0.9:
                        self.admit[k] = max(self.admit[k] - 0.1, 0.3)
                    elif m["violation_rate"] < 0.05 and m["served_ratio"] >= 0.99:
                        self.admit[k] = min(self.admit[k] + 0.1, 1.0)
        return dict(mode="price", weights=self.w.copy(), compute_share=self.share.copy(),
                    admit_frac=self.admit.copy())


class DRLController(Controller):
    """Trained Stable-Baselines3 policy (PPO by default) used as a controller. No LLM, no API."""
    name = "drl"

    def __init__(self, env, model_path):
        super().__init__(env)
        from stable_baselines3 import PPO
        from .drl_common import obs_vector, vec_to_action
        self._ov, self._va = obs_vector, vec_to_action
        self.model = PPO.load(model_path, device="cpu")
        from .drl_common import act_dim
        self.prev = np.zeros(act_dim(env), np.float32)

    def act(self, obs):
        o = self._ov(self.env, obs["last"], self.prev)
        a, _ = self.model.predict(o, deterministic=True)
        self.prev = np.asarray(a, np.float32)
        return self._va(a, self.env)

class CornerController(Controller):
    """Fixed policy equal to what both PPO models converged to."""
    name = "corner"

    def act(self, obs):
        return dict(mode="price", weights=self.env.default_weights.copy(),
                    compute_share=np.array([1.05, 1.05, 0.05]) / 2.15,
                    admit_frac=np.ones(self.env.K))