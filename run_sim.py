"""Run controllers on a scenario, save per-epoch per-class metrics (CSV) and plots (PNG).

Example:
  python run_sim.py --scenario surge --controllers static price_rule --out results
"""
import argparse, csv, os, time
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netsim import NetworkEnv, StaticController, PriceRuleController, DRLController, OllamaController, CornerController
from netsim.reward import utility

CONTROLLERS = {"static": StaticController, "price_rule": PriceRuleController, "ollama": OllamaController, "corner": CornerController}
CLS_COLOR = {"urllc": "tab:red", "embb": "tab:blue", "mmtc": "tab:green"}
STYLES = ["-", "--", ":", "-."]


def run(cfg, scenario, ctrl_name, seed):
    env = NetworkEnv(cfg, scenario)
    obs = env.reset(seed)
    if ctrl_name.startswith("drl:"):                          # e.g. drl:models/ppo_baseline.zip
        ctrl = DRLController(env, ctrl_name[4:])
        ctrl_name = "drl_" + os.path.splitext(os.path.basename(ctrl_name[4:]))[0]
    else:
        ctrl = CONTROLLERS[ctrl_name](env)
    rows, lat = [], []
    for _ in range(cfg["epochs"]):
        t0 = time.perf_counter()
        action = ctrl.act(obs)
        lat.append((time.perf_counter() - t0) * 1000)            # decision latency (ms)
        obs, m = env.step_epoch(action)
        for cname, cm in m["per_class"].items():
            rows.append(dict(controller=ctrl_name, scenario=scenario, seed=seed, epoch=m["epoch"],
                             cls=cname, decision_ms=lat[-1], energy_total_j=m["energy_total_j"],
                             reconfig_cost=m["reconfig_cost"], utility=utility(m, cfg), **cm))
    if hasattr(ctrl, 'stats'):
        print(f'[{ctrl_name}] LLM stats:', ctrl.stats)
    return rows


def plot(all_rows, cfg, scenario, out):
    ctrls = sorted({r["controller"] for r in all_rows})
    classes = list(cfg["classes"].keys())
    panels = [("throughput_mbps", "Throughput (Mbps)"), ("violation_rate", "SLA violation rate"),
              ("mean_delay_ms", "Mean delay (ms)"), ("backlog_mbit", "Backlog (Mbit)"),
              ("bw_per_active_user_mhz", "Bandwidth per active user (MHz)"),
              ("energy_total_j", "Total energy per epoch (J)"),
              ("utility", "Utility per epoch (reward)"),
              ("n_admitted", "Admitted users (admission control)")]
    fig, axs = plt.subplots(2, 4, figsize=(21, 8))
    axs[1, 3].axis('off') if False else None
    events = cfg["scenarios"][scenario]["events"]
    for ax, (key, title) in zip(axs.ravel(), panels):
        for ci, c in enumerate(ctrls):
            for cl in (["all"] if key in ("energy_total_j", "utility") else classes):
                rs = [r for r in all_rows if r["controller"] == c and (cl == "all" or r["cls"] == cl)]
                if cl == "all":
                    rs = [r for r in rs if r["cls"] == classes[0]]
                ax.plot([r["epoch"] for r in rs], [r[key] for r in rs], STYLES[ci % 4],
                        color=CLS_COLOR.get(cl, "k"), label=f"{cl} / {c}")
        for e in {ev["epoch"] for ev in events}:
            ax.axvline(e, color="gray", ls=":", lw=1)
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axs[0, 1].axhline(0.01, color="k", lw=.8)
    for ax in axs.ravel()[len(panels):]:
        ax.axis('off')
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Scenario: {scenario}  (dotted lines = events)")
    fig.tight_layout()
    path = os.path.join(out, f"metrics_{scenario}.png")
    fig.savefig(path, dpi=120)
    return path


def summary(all_rows, cfg, scenario):
    events = cfg["scenarios"][scenario]["events"]
    e0 = min([ev["epoch"] for ev in events], default=None)
    print(f"\nScenario '{scenario}' -- mean per class (before | after first event)")
    for c in sorted({r["controller"] for r in all_rows}):
        for cl in cfg["classes"]:
            rs = [r for r in all_rows if r["controller"] == c and r["cls"] == cl]
            def avg(sel, k): return np.mean([r[k] for r in sel]) if sel else float("nan")
            pre = [r for r in rs if e0 is None or r["epoch"] < e0]
            post = [r for r in rs if e0 is not None and r["epoch"] >= e0]
            print(f"  {c:11s} {cl:6s} thr {avg(pre,'throughput_mbps'):7.1f}|{avg(post,'throughput_mbps'):7.1f} Mbps  "
                  f"viol {avg(pre,'violation_rate'):.3f}|{avg(post,'violation_rate'):.3f}  "
                  f"delay {avg(pre,'mean_delay_ms'):6.2f}|{avg(post,'mean_delay_ms'):6.2f} ms  "
                  f"admitted {avg(pre,'n_admitted'):.1f}|{avg(post,'n_admitted'):.1f}/{rs[0]['n_users']}")
        print(f"  {c:11s} decision latency {np.mean([r['decision_ms'] for r in rs]):.3f} ms/epoch, "
              f"energy {np.mean([r['energy_total_j'] for r in rs]):.2f} J/epoch, "
              f"utility {np.mean([r['utility'] for r in rs]):.3f}/epoch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--scenario", default="surge")
    p.add_argument("--controllers", nargs="+", default=["static", "price_rule"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--no-cache", action="store_true", help="ignore/skip the LLM reply cache (forces live calls)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.no_cache and "ollama" in cfg:
        cfg["ollama"]["cache_path"] = None
    seed = cfg["seed"] if a.seed is None else a.seed
    os.makedirs(a.out, exist_ok=True)
    rows = [r for c in a.controllers for r in run(cfg, a.scenario, c, seed)]
    csv_path = os.path.join(a.out, f"metrics_{a.scenario}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summary(rows, cfg, a.scenario)
    print("\nsaved:", csv_path, plot(rows, cfg, a.scenario, a.out))
