"""Controllers: anything with act(obs) -> slow-timescale action dict.

Action keys (all optional, sanitized by the environment):
  mode:          "price" (water-filling by weights) or "static" (fixed slices)
  admit:         array(N) of 0/1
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
        return dict(mode="price", weights=self.w.copy(), compute_share=self.share.copy())


class LLMController(Controller):
    """PLACEHOLDER for the Ollama agent. Implement act() so that it:
       1. turns obs into a prompt (see netsim.env.describe),
       2. asks the model for JSON with the action keys above,
       3. validates the JSON, and falls back to self.fallback on any error.
    The environment already clamps out-of-range values (a safety layer)."""
    name = "llm"

    def __init__(self, env):
        super().__init__(env)
        self.fallback = PriceRuleController(env)

    def act(self, obs):
        return self.fallback.act(obs)      # TODO: replace with the LLM call
