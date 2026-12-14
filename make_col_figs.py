import sys, os
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,"legend.fontsize":6,"xtick.labelsize":6.5,"ytick.labelsize":6.5})
NAMES={"static":"Static","price_rule":"Rule-based","corner":"Corner","drl_ppo_baseline":"PPO (baseline)","drl_ppo_all":"PPO (all)","ollama_no_lessons":"LLM"}
STYLE={"static":("#7f7f7f","-"),"price_rule":("#9467bd","-"),"corner":("#2ca02c",":"),"drl_ppo_baseline":("#ff7f0e","--"),"drl_ppo_all":("#d4a017","-."),"ollama_no_lessons":("#d62728","-")}
W,H=3.45,4.3
def series(e,sc,cls,key):
    d=e[(e.scenario==sc)&(e.cls==cls)]
    return {c:g.groupby("epoch")[key].mean() for c,g in d.groupby("controller")}
def panel(ax,data,ylabel,events,title,ylim=None):
    for c,s in data.items():
        col,ls=STYLE.get(c,("k","-"))
        ax.plot(s.index,s.values,color=col,ls=ls,lw=1.6 if c=="ollama_no_lessons" else 1.1,label=NAMES.get(c,c))
    for ev in events: ax.axvline(ev,color="k",lw=.7,ls=":")
    ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(alpha=.3)
    if ylim: ax.set_ylim(*ylim)
def two(path,out,spec):
    e=pd.read_csv(path)
    fig,ax=plt.subplots(2,1,figsize=(W,H),sharex=True)
    for a,(sc,cls,key,yl,ev,tt,ylim) in zip(ax,spec):
        panel(a,series(e,sc,cls,key),yl,ev,tt,ylim)
    ax[1].set_xlabel("epoch")
    h,l=ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0,0.08,1,1]); fig.legend(h,l,loc="lower center",ncol=3,frameon=False)
    fig.savefig(out,dpi=300); plt.close(fig)
main=sys.argv[1]; outd=sys.argv[2]
two(main,f"{outd}/fig_tight_sla_col.png",[("tight_sla","urllc","violation_rate","URLLC violation rate",[20],"URLLC violation (target 10 to 4 ms at epoch 20)",None),
    ("tight_sla","urllc","utility","utility per epoch",[20],"Utility per epoch",(-1.5,1.0))])
two(main,f"{outd}/fig_surge_col.png",[("surge","embb","throughput_mbps","eMBB throughput (Mbps)",[20,40],"eMBB throughput (mean of 4 episodes)",None),
    ("surge","urllc","utility","utility per epoch",[20,40],"Utility per epoch (mean of 4 episodes)",None)])
two(main,f"{outd}/fig_intent_col.png",[("intent_energy","urllc","energy_total_j","energy per epoch (J)",[20,40],"Energy per epoch (mean of 2 episodes)",None),
    ("intent_energy","urllc","proc_ms","URLLC processing time (ms)",[20,40],"URLLC processing time (target 10 ms)",None)])
# held-out per-episode summary from the two episode CSVs
e8=pd.read_csv(sys.argv[3]); e14=pd.read_csv(sys.argv[4])
l14=e14[e14.controller=="ollama_no_lessons"].copy(); l14["controller"]="llm14"
l8=e8[e8.controller=="ollama_no_lessons"].copy(); l8["controller"]="llm8"
base=e8[e8.controller!="ollama_no_lessons"]
d=pd.concat([base,l8,l14])
d=d.sort_values(["seed"])
seeds=sorted(d.seed.unique()); x=np.arange(len(seeds))
labels=[f"{s}\n{d[d.seed==s].scenario.iloc[0].replace('_energy','').replace('_sla',' SLA')}" for s in seeds]
ST={**STYLE,"llm8":("#d62728","-"),"llm14":("#1f77b4","-")}
NM={**NAMES,"llm8":"LLM 8B","llm14":"LLM 14B"}
order=["static","price_rule","corner","drl_ppo_baseline","drl_ppo_all","llm8","llm14"]
fig,ax=plt.subplots(2,1,figsize=(W,H),sharex=True)
for c in order:
    g=d[d.controller==c].set_index("seed").reindex(seeds)
    col,ls=ST[c]; mk="o"
    ax[0].plot(x,g.utility_mean.values,color=col,ls=ls,marker=mk,ms=3,lw=1.2,label=NM[c])
    ax[1].plot(x,g.embb_admitted_min.values,color=col,ls=ls,marker=mk,ms=3,lw=1.2)
ax[0].set_ylim(-1.0,1.8); ax[0].set_ylabel("mean utility"); ax[0].set_title("Utility per held-out episode")
ax[0].grid(alpha=.3)
ax[1].set_ylabel("fewest eMBB users admitted"); ax[1].set_title("Fewest eMBB users admitted"); ax[1].grid(alpha=.3)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels,fontsize=5.8); ax[1].set_xlabel("episode (seed, scenario)")
h,l=ax[0].get_legend_handles_labels()
fig.tight_layout(rect=[0,0.08,1,1]); fig.legend(h,l,loc="lower center",ncol=4,frameon=False)
fig.savefig(f"{outd}/heldout_summary_col.png",dpi=300); plt.close(fig)
