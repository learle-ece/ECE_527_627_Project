# 6G network simulator (LLM-ready)

One base station + one edge server, 3 service classes (URLLC / eMBB / mMTC), two timescales.

    pip install -r requirements.txt
    python run_sim.py --scenario surge --controllers static price_rule --out results
    # scenarios: baseline | surge | tight_sla | link_degradation  (edit config.yaml for more)

Outputs: `results/metrics_<scenario>.csv` (per epoch, per class) and `.png` (throughput,
SLA violation, delay, backlog, bandwidth, energy; colour = class, line style = controller,
dotted vertical lines = events). A summary table with before/after-event means is printed.

## Model (what is simulated)
- **Fast timescale (1 ms slot):** bandwidth goes only to *backlogged, admitted* users.
  `static` = fixed slices split equally; `price` = max sum w_k ln B_i s.t. sum B_i <= B and
  per-user bounds, solved by bisection on the price lambda (B_i = clip(w_k / lambda)).
- **Slow timescale (100-slot epoch):** controller action = admission, compute share per class,
  class weights, allocation mode, optional bandwidth bounds. Cost of changing them = `reconfig_cost`.
- **Rate:** alpha * B * log10(1 + 10^(CQI/10)) Mbps, alpha = 10 (reference paper). CQI follows a
  mean-reverting random walk per user (mean per class, shifted by events).
- **Traffic:** URLLC Poisson packets, eMBB on/off bursts, mMTC periodic messages.
- **Delay (fluid approximation):** (backlog incl. new arrival) / rate + processing time.
  Processing ms = task Mcycles / allocated GHz per user. URLLC violation = delay > d_max
  (packet-weighted). eMBB/mMTC use their own d_max (100 ms / 1000 ms).
- **Energy:** transmit (power x airtime fraction) + compute (W per allocated GHz).

## Assumptions that are NOT from the paper or lectures (document or change them)
Edge capacity (20 GHz), cycles per task, transmit powers, compute-energy model, traffic
parameters, the 3-way slice split (30/70/20 MHz), CQI dynamics, fluid delay approximation,
class weights. Power is fixed per class for now (power control is not yet a decision).

## Local LLM (Ollama) controller (netsim/llm_ollama.py + llm_base.py)
    1. Install Ollama (ollama.com), start it, then:  ollama pull qwen3:8b
    2. python test_ollama.py                     # JSON validity + latency, thinking off vs on
    3. python run_sim.py --scenario tight_sla --controllers static price_rule ollama
Memory/validation/cache/fallback logic lives in `netsim/llm_base.py`; settings in the `ollama:` block of
config.yaml (`think`, `use_memory`, `call_every_n_epochs`, model tag, ...). It asks Ollama for JSON that matches
a schema and also extracts JSON from replies wrapped in prose / <think> blocks. Reports show counters
(calls, errors, invalid, fallbacks, tokens_out): if `fallbacks` is high the model is NOT deciding.
Prompt ablations: `ollama.use_memory`, `ollama.sla_hints` (per-class ok/VIOLATED lines), `ollama.knowledge_table` (compute-share -> processing-time table). Debug: `verbose`, `log_path`, `--no-cache`.
Memory ablation: set `ollama.use_memory: false`. Thinking ablation: `ollama.think: true/false`.
Tested against a mock Ollama server only (good, wrapped-JSON, prose, wrong model, server down); not yet
against a real Ollama install.

## DRL baseline (PPO via Stable-Baselines3)
    python train_drl.py --train-scenarios baseline --name ppo_baseline        # ~8 min for 30k steps (1 CPU)
    python train_drl.py --train-scenarios tight_sla --name ppo_tight          # 'retrained' DRL
    python run_sim.py --scenario tight_sla --controllers static price_rule drl:models/ppo_baseline.zip drl:models/ppo_tight.zip
`netsim/gym_env.py` wraps the simulator (1 Gym step = 1 epoch, 30-dim observation, 6-dim continuous action =
class weights + compute shares, same slow-timescale action as the LLM). `netsim/reward.py` defines the utility
(served fraction - URLLC SLA penalty - eMBB/mMTC violation penalty - energy - reconfiguration); the same utility is logged for every controller.
Learning curve (utility per episode) is saved to `models/<name>_learning.png`.
Caveat: a policy trained only on `baseline` never needs to move compute to URLLC, so failing on `tight_sla`
is expected; for a fair comparison also train on a varied distribution (several scenarios) or retrain on the change.

## Known limits
Single seed per run by default (use `--seed`, average several for results). The
`link_degradation` scenario mainly hurts eMBB, not URLLC, with the current numbers; retune
`config.yaml` to get the stress you want. Reward weights are assumptions; PPO uses one seed unless you rerun with --seed.

**Reward changed (v2):** utility now also penalizes eMBB/mMTC delay-target violations (`reward.w_viol_other`). Earlier utilities and DRL models (trained with the old reward) are not comparable: retrain the PPO models and rerun all controllers.


## Admission control (third slow-timescale decision)
- Action key `admit_frac` (per class, 0-1). URLLC is always admitted (forced in `env._sanitize`, so no controller can break it).
  The first round(frac*n) users of a class are admitted; rejected users get no service and their queues are dropped.
- `price_rule` baseline rejects eMBB/mMTC users in steps of 0.1 (floor 0.3) when violation > 50% or served ratio < 90%,
  and restores them when healthy (`rule_admission` in config.yaml). The LLM outputs `admit_frac` in its JSON; PPO has
  3K-1 actions (weights, compute shares, admit fractions for non-URLLC classes).
- Reward: new `w_reject` term (0.5 x mean rejected-user fraction). **Old PPO models are incompatible - retrain:**
  `python train_drl.py --name ppo_baseline` and `--train-scenarios surge tight_sla link_degradation --name ppo_all`.

## Admission safety guard (LLM)
`netsim/llm_base.py::_guard_admission` runs after validation: it never lowers admission of a class that is healthy
(violation < 5% and served ratio >= 99%) and re-admits (+0.2/epoch) after `safety_healthy_epochs` healthy epochs.
Each correction increments `stats["overrides"]`. Switch off with `ollama.safety_admission: false` for the ablation.
The system prompt also now says to prefer giving URLLC compute over rejecting eMBB/mMTC users.
