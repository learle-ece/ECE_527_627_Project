"""One utility function used for DRL training AND for scoring every controller.

utility = served fraction of offered traffic
          - w_viol * max(0, URLLC violation rate - eps)     (SLA penalty)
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
    return float(served
                 - r.get("w_viol", 20.0) * excess
                 - r.get("w_energy", 0.2) * metrics["energy_total_j"] / r.get("energy_ref_j", 10.0)
                 - r.get("w_reconf", 0.1) * metrics["reconfig_cost"])
