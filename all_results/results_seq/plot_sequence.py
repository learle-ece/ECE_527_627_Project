"""Clearer plots for run_sequence.py results: python plot_sequence.py results_seq

Reads sequence_epochs.csv and sequence_episodes.csv from the folder and writes
  compare_llm_epochs.png  per-epoch curves of the LLM conditions (identical curves are labelled, not hidden)
  compare_llm_bars.png    grouped bars per episode (bars never overlap)
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else "results_seq"
ep = pd.read_csv(os.path.join(folder, "sequence_epochs.csv"))
tb = pd.read_csv(os.path.join(folder, "sequence_episodes.csv"))
L = {"ollama_lessons": ("lessons + guard", "#1b9e5a"),
     "ollama_no_lessons": ("no lessons + guard", "#7b4fa3"),
     "ollama_lessons_noguard": ("lessons, no guard", "#d1462f")}
L = {k: v for k, v in L.items() if k in set(ep.controller)}
REF = {"drl_ppo_baseline": ("PPO", "#9bb7d4"), "price_rule": ("rule-based", "#999999")}
episodes = sorted(ep.episode.unique())
names = {e: (ep[ep.episode == e].scenario.iloc[0], int(ep[ep.episode == e].seed.iloc[0])) for e in episodes}


def series(c, e, cls, key):
    x = ep[(ep.controller == c) & (ep.episode == e) & (ep.cls == cls)].sort_values("epoch")
    return x.epoch.values, x[key].values


rows = [("urllc", "violation_rate", 100, "URLLC violation (%)"),
        ("embb", "n_admitted", 1, "eMBB users admitted"),
        ("embb", "violation_rate", 100, "eMBB violation (%)")]
fig, axs = plt.subplots(3, len(episodes), figsize=(4.8 * len(episodes), 10), squeeze=False)
for r, (cls, key, sc, ylab) in enumerate(rows):
    for j, e in enumerate(episodes):
        ax = axs[r, j]
        for c, (lab, col) in REF.items():
            if c in set(ep.controller):
                x, y = series(c, e, cls, key); ax.plot(x, y * sc, color=col, lw=1.2, ls="--", label=lab, zorder=1)
        draw = [("ollama_no_lessons", dict(lw=9, alpha=.35, zorder=2)),                    # wide, translucent underlay
                ("ollama_lessons_noguard", dict(lw=2.4, ls="-.", zorder=3)),
                ("ollama_lessons", dict(lw=1.8, marker="o", markevery=4, ms=5, mfc="white", zorder=4))]
        for c, style in draw:
            if c in L:
                x, y = series(c, e, cls, key); ax.plot(x, y * sc, color=L[c][1], label=L[c][0], **style)
        ax.grid(alpha=.3)
        if r == 0:
            ax.set_title(f"episode {e}: {names[e][0]} (seed {names[e][1]})")
        if j == 0:
            ax.set_ylabel(ylab)
        if r == 2:
            ax.set_xlabel("epoch")
        if "ollama_lessons" in L and "ollama_no_lessons" in L:       # say it when curves coincide
            a = series("ollama_lessons", e, cls, key)[1]; b = series("ollama_no_lessons", e, cls, key)[1]
            same = np.allclose(a, b)
            ax.text(0.02, 0.96, "lessons = no lessons (identical)" if same else f"lessons differ in {int((~np.isclose(a, b)).sum())} epochs",
                    transform=ax.transAxes, va="top", fontsize=8, color="#444",
                    bbox=dict(fc="white", ec="none", alpha=.8))
axs[0, 0].legend(fontsize=7, loc="center right")
fig.suptitle("LLM conditions per episode (thick translucent line = no lessons, white-dot line = lessons + guard)", y=0.995)
fig.tight_layout()
p1 = os.path.join(folder, "compare_llm_epochs.png"); fig.savefig(p1, dpi=130)

metrics = [("utility_mean", "mean utility per epoch"), ("embb_violation_mean_after_event", "eMBB violation after the event"),
           ("embb_throughput_mbps_after_event", "eMBB throughput after the event (Mbps)"),
           ("embb_admitted_min", "fewest eMBB users admitted")]
fig2, ax2 = plt.subplots(1, 4, figsize=(18, 4.2))
w = 0.8 / len(L)
for a, (key, title) in zip(ax2, metrics):
    for i, (c, (lab, col)) in enumerate(L.items()):
        t = tb[tb.controller == c].sort_values("episode")
        a.bar(t.episode.values + (i - (len(L) - 1) / 2) * w, t[key].values, w * 0.95, color=col, label=lab)
    a.set_title(title, fontsize=10); a.set_xticks(episodes)
    a.set_xticklabels([f"{e}\n{names[e][0]}" for e in episodes], fontsize=8); a.grid(axis="y", alpha=.3)
ax2[0].legend(fontsize=7)
fig2.tight_layout()
p2 = os.path.join(folder, "compare_llm_bars.png"); fig2.savefig(p2, dpi=130)
print("saved:", p1, p2)
