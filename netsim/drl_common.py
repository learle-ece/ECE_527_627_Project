"""Observation features and action mapping shared by the Gymnasium env and the DRL controller."""
import numpy as np

N_FEAT = 9


def act_dim(env):
    """K weights + K compute shares + (K-1) admission fractions (URLLC is always admitted)."""
    return 3 * env.K - 1


def obs_vector(env, last, prev_vec):
    """last = obs['last'] (per-class metrics of the previous epoch) or None."""
    f = np.zeros((env.K, N_FEAT), np.float32)
    for k, n in enumerate(env.names):
        d = float(env.d_max[k])
        if last is not None:
            m = last[n]
            f[k] = [m["violation_rate"], min(m["mean_delay_ms"] / d, 5.0), m["served_ratio"],
                    np.log1p(m["backlog_mbit"]) / 10.0, m["cqi_mean"] / 15.0,
                    min(m["proc_ms"] / d, 5.0), np.log1p(m["offered_mbps"]) / 7.0, d / 100.0,
                    m["n_admitted"] / max(m["n_users"], 1)]
        else:
            f[k, 7] = d / 100.0; f[k, 8] = 1.0
    return np.concatenate([f.ravel(), prev_vec]).astype(np.float32)


def obs_dim(env):
    return env.K * N_FEAT + act_dim(env)


def vec_to_action(vec, env):
    """vec in [-1,1]^(3K-1) -> slow-timescale action. First K: log-scale weights, next K: compute shares."""
    v = np.clip(np.asarray(vec, float), -1, 1)
    lo, hi = np.log(0.1), np.log(20.0)
    weights = np.exp(lo + (v[: env.K] + 1) / 2 * (hi - lo))
    raw = (v[env.K: 2 * env.K] + 1) / 2 + 0.05                 # strictly positive
    frac = np.ones(env.K)
    frac[1:] = np.clip(1.0 + v[2 * env.K:], 0, 1)    # v in [-1,0] -> reject up to everyone; v>=0 -> admit all
    return dict(mode="price", weights=weights, compute_share=raw / raw.sum(), admit_frac=frac)
