"""One utility function used for DRL training AND for scoring every controller.

utility = served fraction of offered traffic
          - w_viol * max(0, URLLC violation rate - eps)     (URLLC SLA penalty)
          - w_viol_other * mean eMBB/mMTC violation rate    (their delay targets)
          - w_reject * mean rejected-user fraction (eMBB/mMTC)
          - w_energy * energy / energy_ref                  (energy)
          - w_reconf * reconfiguration cost                 (stability)
Weights are assumptions (config.yaml -> reward); report them.
"""


def utility(metrics, cfg):
    r = cfg.get("reward", {})
    pc = metrics["per_class"]
    first = next(iter(pc))
    offered = sum(m["offered_mbps"] for m in pc.values())
    served = metrics["total_throughput_mbps"] / max(offered, 1e-9)
    excess = max(0.0, pc[first]["violation_rate"] - r.get("eps", 0.01))
    others = [m["violation_rate"] for n, m in pc.items() if n != first]
    other = sum(others) / max(len(others), 1)
    rej = [1 - m["n_admitted"] / max(m.get("n_users", m["n_admitted"]), 1) for n, m in pc.items() if n != first]
    reject = sum(rej) / max(len(rej), 1)
    return float(served
                 - r.get("w_reject", 0.5) * reject
                 - r.get("w_viol", 20.0) * excess
                 - r.get("w_viol_other", 2.0) * other
                 - r.get("w_energy", 0.2) * metrics["energy_total_j"] / r.get("energy_ref_j", 10.0)
                 - r.get("w_reconf", 0.1) * metrics["reconfig_cost"])
