"""Run a SEQUENCE of (scenario, seed) episodes with one persistent LLM controller, to test cross-episode memory.

Example (tight -> surge -> tight -> surge, each with a different held-out seed):
  python run_sequence.py --sequence tight_sla:1000 surge:1001 tight_sla:1002 surge:1003 \\
      --conditions lessons no_lessons --baselines static price_rule drl:models/ppo_baseline.zip \\
      --out results_seq --no-cache

LLM conditions (all use the same sequence):
  lessons             cross-episode lessons ON,  safety guard ON      <- the full method
  no_lessons          lessons OFF,               safety guard ON      <- control for memory
  lessons_noguard     lessons ON,                guard OFF            <- is it the LLM or the guard?
  no_lessons_noguard  lessons OFF,               guard OFF

Only the lesson store carries over between episodes. The short-term history and the guard counters are reset at
the start of every episode. Baselines (static, price_rule, DRL) have no memory and are re-created every episode,
so their per-episode results should not depend on the order.
"""
import argparse, copy, csv, os, time
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netsim import NetworkEnv, OllamaController
from netsim.reward import utility
from run_sim import run as run_baseline

CONDITIONS = {
    "lessons":            dict(lessons=True,  guard=True),
    "no_lessons":         dict(lessons=False, guard=True),
    "lessons_noguard":    dict(lessons=True,  guard=False),
    "no_lessons_noguard": dict(lessons=False, guard=False),
}


def run_llm_condition(cfg0, cond, seq, out, quiet, keep_lessons):
    flags = CONDITIONS[cond]
    cfg = copy.deepcopy(cfg0)
    o = cfg["ollama"]
    o.setdefault("lessons", {})
    o["lessons"]["enabled"] = flags["lessons"]
    o["lessons"]["path"] = os.path.join(out, f"lessons_{cond}.jsonl")
    o["safety_admission"] = o["safety_compute"] = flags["guard"]
    o["log_path"] = os.path.join(out, f"llm_log_{cond}.jsonl")
    if quiet:
        o["verbose"] = False
    if flags["lessons"] and not keep_lessons and os.path.exists(o["lessons"]["path"]):
        os.remove(o["lessons"]["path"])
    name, ctrl, rows, extra = f"ollama_{cond}", None, [], {}
    for idx, (sc, seed) in enumerate(seq):
        env = NetworkEnv(cfg, sc)
        obs = env.reset(seed)
        if ctrl is None:
            ctrl = OllamaController(env)
        else:
            ctrl.new_episode(env)
        ov0, calls0 = ctrl.stats["overrides"], ctrl.stats["calls"]
        ep_rows = []
        for _ in range(cfg["epochs"]):
            t0 = time.perf_counter()
            action = ctrl.act(obs)
            lat = (time.perf_counter() - t0) * 1000
            obs, m = env.step_epoch(action)
            for cname, cm in m["per_class"].items():
                ep_rows.append(dict(controller=name, episode=idx, scenario=sc, seed=seed, epoch=m["epoch"], cls=cname,
                                    decision_ms=lat, energy_total_j=m["energy_total_j"],
                                    reconfig_cost=m["reconfig_cost"], utility=utility(m, cfg), **cm))
        stored = ctrl.end_episode()
        extra[idx] = dict(overrides=ctrl.stats["overrides"] - ov0, llm_calls=ctrl.stats["calls"] - calls0,
                          lessons_used_epochs=ctrl.ep_lessons_used, lessons_written=stored,
                          lessons_in_store=len(ctrl.lessons) if ctrl.lessons is not None else 0)
        rows += ep_rows
        print(f"[{name}] episode {idx} ({sc}, seed {seed}) done: {extra[idx]}")
    print(f"[{name}] LLM stats:", ctrl.stats)
    return rows, extra


def _recover_epochs(u, e0):
    """Epochs after the event until URLLC stays <= 1% violation for 3 epochs in a row (0 = never violated;
    None = never recovered)."""
    v = [r["violation_rate"] for r in u]
    ep = [r["epoch"] for r in u]
    for i in range(len(v) - 2):
        if ep[i] >= e0 and all(x <= 0.01 for x in v[i:i + 3]):
            return ep[i] - e0
    return None


def _readmit_epochs(e, e_last):
    """Epochs after the LAST event (e.g. the end of a surge) until every eMBB user is admitted again."""
    for r in e:
        if r["epoch"] >= e_last and r["n_admitted"] >= r["n_users"]:
            return r["epoch"] - e_last
    return None


def episode_table(rows, cfg, extra):
    """One summary row per (controller, episode)."""
    out = []
    keys = sorted({(r["controller"], r["episode"]) for r in rows}, key=lambda t: (t[0], t[1]))
    for c, ep in keys:
        rs = [r for r in rows if r["controller"] == c and r["episode"] == ep]
        sc, seed = rs[0]["scenario"], rs[0]["seed"]
        events = cfg["scenarios"][sc]["events"]
        e0 = min([ev["epoch"] for ev in events], default=0)
        u = sorted([r for r in rs if r["cls"] == "urllc"], key=lambda r: r["epoch"])
        e = sorted([r for r in rs if r["cls"] == "embb"], key=lambda r: r["epoch"])
        up, ep_ = [r for r in u if r["epoch"] >= e0], [r for r in e if r["epoch"] >= e0]
        e_last = max([ev["epoch"] for ev in events], default=0)
        row = dict(controller=c, episode=ep, scenario=sc, seed=seed,
                   urllc_recover_epochs=_recover_epochs(u, e0),
                   embb_readmit_epochs_after_last_event=_readmit_epochs(e, e_last) if len(events) > 1 else None,
                   urllc_violated_epochs_after_event=sum(r["violation_rate"] > 0.01 for r in up),
                   embb_violation_mean_after_event=round(float(np.mean([r["violation_rate"] for r in ep_])), 3),
                   embb_throughput_mbps_after_event=round(float(np.mean([r["throughput_mbps"] for r in ep_])), 1),
                   embb_users_ok_frac_after_event=round(float(np.mean(
                       [r["n_admitted"] * (1 - r["violation_rate"]) / r["n_users"] for r in ep_])), 3),
                   embb_admitted_min=int(min(r["n_admitted"] for r in ep_)),
                   embb_admitted_mean_after_event=round(float(np.mean([r["n_admitted"] for r in ep_])), 2),
                   utility_mean=round(float(np.mean([r["utility"] for r in u])), 3),
                   decision_ms_mean=round(float(np.mean([r["decision_ms"] for r in u])), 2))
        chk = cfg["scenarios"][sc].get("intent_check")
        if chk:
            iv = [ev["epoch"] for ev in events if ev["type"] == "intent"]
            a, b = iv[0], (iv[1] if len(iv) > 1 else 10 ** 9)
            pre = float(np.mean([r["energy_total_j"] for r in u if r["epoch"] < a]))
            win = [(ru, re) for ru, re in zip(u, e) if a <= ru["epoch"] < b]
            en = float(np.mean([ru["energy_total_j"] for ru, _ in win]))
            ok = [ru["violation_rate"] <= chk["urllc_max_viol"] and re["violation_rate"] <= chk["embb_max_viol"]
                  and ru["energy_total_j"] <= chk["energy_max_frac"] * pre for ru, re in win]
            after = [r["energy_total_j"] for r in u if r["epoch"] >= b]
            row.update(intent_energy_saving_pct=round(100 * (1 - en / pre), 1),
                       intent_ok_epochs=f"{sum(ok)}/{len(ok)}",
                       intent_first_ok_epoch=next((ru["epoch"] - a for (ru, _), k in zip(win, ok) if k), None),
                       energy_back_to_normal_epochs=next((r["epoch"] - b for r in u if r["epoch"] >= b
                                                           and r["energy_total_j"] >= 0.9 * pre), None) if after else None)
        row.update(extra.get(c, {}).get(ep, {}))
        out.append(row)
    return out


def print_table(table):
    cols = [("controller", 24), ("episode", 3), ("scenario", 11), ("seed", 5),
            ("urllc_recover_epochs", 6), ("embb_readmit_epochs_after_last_event", 6),
            ("urllc_violated_epochs_after_event", 6), ("embb_violation_mean_after_event", 6),
            ("embb_users_ok_frac_after_event", 6), ("embb_admitted_min", 5), ("embb_throughput_mbps_after_event", 7), ("utility_mean", 8),
            ("intent_energy_saving_pct", 6), ("intent_ok_epochs", 7), ("intent_first_ok_epoch", 5),
            ("energy_back_to_normal_epochs", 5), ("overrides", 5), ("lessons_used_epochs", 6), ("lessons_in_store", 6)]
    short = {"urllc_recover_epochs": "uRec", "embb_readmit_epochs_after_last_event": "eRe",
             "urllc_violated_epochs_after_event": "uViol", "embb_violation_mean_after_event": "eViol",
             "embb_admitted_min": "eMin", "embb_users_ok_frac_after_event": "eOK", "embb_throughput_mbps_after_event": "eThr", "utility_mean": "util",
             "overrides": "ovr", "intent_energy_saving_pct": "eSav%", "intent_ok_epochs": "intOK", "intent_first_ok_epoch": "1stOK", "energy_back_to_normal_epochs": "back", "lessons_used_epochs": "lsnUse", "lessons_in_store": "lsnN", "episode": "ep"}
    print("\n" + " ".join(f"{short.get(k, k):>{w}}"[-max(w, len(short.get(k, k))):] for k, w in cols))
    for r in table:
        print(" ".join(f"{str(r.get(k, '')):>{w}}" for k, w in cols))
    print("\nuRec = epochs after the event until URLLC stays <=1% for 3 epochs (None = never); eRe = epochs after the last"
          "\nevent until all eMBB users are admitted again (blank for single-event scenarios, None = never)."
          "\nuViol = epochs after the event with URLLC violation > 1%; eViol = mean eMBB violation after the event;"
          "\neOK = share of ALL eMBB users that were admitted AND met their delay target (rejected users count as failed; eViol"
          "\nis computed over admitted users only and is 0 when nobody is admitted); eMin = fewest eMBB users admitted; eThr = eMBB Mbps after the event; ovr = guard overrides;"
          "\nIntent scenario: eSav% = energy saved vs before the instruction; intOK = epochs in the instruction window that"
          "\nmeet ALL of: energy <= 70% of normal, URLLC viol <= 1%, eMBB viol <= 10%; 1stOK = epochs until the first such"
          "\nepoch; back = epochs after the instruction is withdrawn until energy is back to >= 90% of normal."
          "\nlsnUse = epochs in which a lesson was shown to the model; lsnN = lessons in the store.")


def plot(rows, table, seq, out):
    ctrls = sorted({r["controller"] for r in rows})
    fig, axs = plt.subplots(2, len(seq), figsize=(4.6 * len(seq), 7), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ci, c in enumerate(ctrls):
        for ep, (sc, seed) in enumerate(seq):
            for row, (cls, key, scale) in enumerate([("urllc", "violation_rate", 100), ("embb", "n_admitted", 1)]):
                rs = sorted([r for r in rows if r["controller"] == c and r["episode"] == ep and r["cls"] == cls],
                            key=lambda r: r["epoch"])
                axs[row, ep].plot([r["epoch"] for r in rs], [r[key] * scale for r in rs],
                                  color=cmap(ci), lw=1.8, ls=["-", "--", ":", "-."][ci % 4], label=c)
    for ep, (sc, seed) in enumerate(seq):
        axs[0, ep].set_title(f"episode {ep}: {sc} (seed {seed})")
        axs[0, ep].axhline(1, color="k", lw=.7)
        axs[0, ep].set_ylabel("URLLC violation (%)" if ep == 0 else "")
        axs[1, ep].set_ylabel("eMBB users admitted" if ep == 0 else "")
        axs[1, ep].set_xlabel("epoch")
        for a in axs[:, ep]:
            a.grid(alpha=.3)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    p1 = os.path.join(out, "sequence_epochs.png")
    fig.savefig(p1, dpi=120)
    fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4))
    for ci, c in enumerate(ctrls):
        t = sorted([r for r in table if r["controller"] == c], key=lambda r: r["episode"])
        for a, key in zip(ax2, ["urllc_violated_epochs_after_event", "embb_admitted_min", "utility_mean"]):
            a.plot([r["episode"] for r in t], [r[key] for r in t], marker="o", color=cmap(ci), label=c)
    for a, ttl in zip(ax2, ["URLLC violated epochs after the event", "fewest eMBB users admitted", "mean utility per epoch"]):
        a.set_title(ttl); a.set_xlabel("episode (order in the sequence)"); a.grid(alpha=.3)
        a.set_xticks(range(len(seq)))
        a.set_xticklabels([f"{i}\n{s}" for i, (s, _) in enumerate(seq)], fontsize=7)
    ax2[0].legend(fontsize=7)
    fig2.tight_layout()
    p2 = os.path.join(out, "sequence_summary.png")
    fig2.savefig(p2, dpi=120)
    return p1, p2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--sequence", nargs="+", default=["tight_sla:1000", "surge:1001", "tight_sla:1002", "surge:1003"],
                   help="scenario:seed pairs, run in this order by ONE controller")
    p.add_argument("--conditions", nargs="+", default=["lessons", "no_lessons"], choices=list(CONDITIONS))
    p.add_argument("--baselines", nargs="*", default=["static", "price_rule"],
                   help="memoryless controllers, re-created every episode (e.g. drl:models/ppo_baseline.zip)")
    p.add_argument("--out", default="results_seq")
    p.add_argument("--no-cache", action="store_true", help="skip the LLM reply cache (forces live calls)")
    p.add_argument("--quiet", action="store_true", help="no per-epoch LLM lines")
    p.add_argument("--keep-lessons", action="store_true", help="start from the lesson files already in --out")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.no_cache:
        cfg["ollama"]["cache_path"] = None
    seq = [(s.split(":")[0], int(s.split(":")[1])) for s in a.sequence]
    os.makedirs(a.out, exist_ok=True)
    rows, extra = [], {}
    for b in a.baselines:                                                     # memoryless controls
        for ep, (sc, seed) in enumerate(seq):
            for r in run_baseline(cfg, sc, b, seed):
                r["episode"] = ep
                rows.append(r)
    for cond in a.conditions:
        r_, ex = run_llm_condition(cfg, cond, seq, a.out, a.quiet, a.keep_lessons)
        rows += r_
        extra[f"ollama_{cond}"] = ex
    table = episode_table(rows, cfg, extra)
    with open(os.path.join(a.out, "sequence_epochs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "sequence_episodes.csv"), "w", newline="") as f:
        keys = []
        for t in table:
            keys += [k for k in t if k not in keys]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(table)
    print_table(table)
    print("\nsaved:", os.path.join(a.out, "sequence_episodes.csv"), *plot(rows, table, seq, a.out))
