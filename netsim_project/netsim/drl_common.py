"""Observation features and action mapping shared by the Gymnasium env and the DRL controller."""
import numpy as np

N_FEAT = 8


def obs_vector(env, last, prev_vec):
    """last = obs['last'] (per-class metrics of the previous epoch) or None."""
    f = np.zeros((env.K, N_FEAT), np.float32)
    for k, n in enumerate(env.names):
        d = float(env.d_max[k])
        if last is not None:
            m = last[n]
            f[k] = [m["violation_rate"], min(m["mean_delay_ms"] / d, 5.0), m["served_ratio"],
                    np.log1p(m["backlog_mbit"]) / 10.0, m["cqi_mean"] / 15.0,
                    min(m["proc_ms"] / d, 5.0), np.log1p(m["offered_mbps"]) / 7.0, d / 100.0]
        else:
            f[k, 7] = d / 100.0
    return np.concatenate([f.ravel(), prev_vec]).astype(np.float32)


def obs_dim(env):
    return env.K * N_FEAT + 2 * env.K


def vec_to_action(vec, env):
    """vec in [-1,1]^(2K) -> slow-timescale action. First K: log-scale weights, next K: compute shares."""
    v = np.clip(np.asarray(vec, float), -1, 1)
    lo, hi = np.log(0.1), np.log(20.0)
    weights = np.exp(lo + (v[: env.K] + 1) / 2 * (hi - lo))
    raw = (v[env.K:] + 1) / 2 + 0.05                 # strictly positive
    return dict(mode="price", weights=weights, compute_share=raw / raw.sum())
