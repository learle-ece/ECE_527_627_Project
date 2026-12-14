"""Event-timeline figures from sequence_epochs.csv of the main run.
Usage: python make_figures.py MAIN_EPOCHS_CSV [OUT_DIR]
Writes fig_tight_sla.png, fig_surge.png, fig_intent.png (each: before/after the event, all controllers)."""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"static": "Static", "price_rule": "Rule-based", "corner": "Corner (fixed)", "drl_ppo_baseline": "PPO (baseline)",
         "drl_ppo_all": "PPO (all)", "ollama_no_lessons": "LLM (qwen3:8b)"}
STYLE = {"static": ("#7f7f7f", "-"), "price_rule": ("#9467bd", "-"), "corner": ("#2ca02c", ":"), "drl_ppo_baseline": ("#ff7f0e", "--"),
         "drl_ppo_all": ("#d4a017", "-."), "ollama_no_lessons": ("#d62728", "-")}


def series(e, sc, cls, key, how="mean"):
    d = e[(e.scenario == sc) & (e.cls == cls)]
    return {c: g.groupby("epoch")[key].mean() for c, g in d.groupby("controller")}


def panel(ax, data, ylabel, events, title):
    for c, s in data.items():
        col, ls = STYLE.get(c, ("k", "-"))
        ax.plot(s.index, s.values, color=col, ls=ls, lw=2.2 if c == "ollama_no_lessons" else 1.5, label=NAMES.get(c, c))
    for ev in events:
        ax.axvline(ev, color="k", lw=.8, ls=":")
    ax.set_title(title, fontsize=10); ax.set_xlabel("epoch"); ax.set_ylabel(ylabel); ax.grid(alpha=.3)


def main(path, out="."):
    e = pd.read_csv(path)
    # tight SLA: URLLC violation rate per epoch (mean of episodes)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    panel(ax[0], series(e, "tight_sla", "urllc", "violation_rate"), "URLLC violation rate", [20], "Tight SLA: URLLC violation (target 10 -> 4 ms at epoch 20)")
    panel(ax[1], series(e, "tight_sla", "urllc", "utility"), "utility per epoch", [20], "Tight SLA: utility per epoch")
    ax[1].set_ylim(-1.5, 1.0); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_tight_sla.png"), dpi=150); plt.close(fig)
    # surge: eMBB throughput and utility per epoch
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    panel(ax[0], series(e, "surge", "embb", "throughput_mbps"), "eMBB throughput (Mbps)", [20, 40], "Surge: eMBB throughput (mean of 4 episodes)")
    panel(ax[1], series(e, "surge", "urllc", "utility"), "utility per epoch", [20, 40], "Surge: utility per epoch (mean of 4 episodes)")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_surge.png"), dpi=150); plt.close(fig)
    # intent: edge + transmit energy per epoch
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    panel(ax[0], series(e, "intent_energy", "urllc", "energy_total_j"), "energy per epoch (J)", [20, 40], "Intent: energy per epoch (mean of 2 episodes)")
    panel(ax[1], series(e, "intent_energy", "urllc", "proc_ms"), "URLLC processing time (ms)", [20, 40], "Intent: URLLC processing time (target 10 ms)")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_intent.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
