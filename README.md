# Agentic LLM-based Controller for 6G Network Orchestration (ECE 527/627, Project 1, Group 13)
**Name:** Liam Earle, Phu Nguyen <br>
**Github:**  https://github.com/learle-ece/ECE_527_627_Project<br>

A two-timescale simulator (one base station, one edge server, URLLC/eMBB/mMTC users) and five kinds of controller scored with the same reward: static slicing, a rule-based controller, a fixed "corner" policy, PPO agents, and a local LLM (qwen3:8b / qwen3:14b through Ollama).

## Main files
| File | What it does |
|---|---|
| `config.yaml` | All parameters, scenarios and reward weights. `config_14b.yaml` is identical except `ollama.model: qwen3:14b`. |
| `netsim/env.py` | The simulator (fast per-slot bandwidth allocator, slow per-epoch actions, scenario events). |
| `netsim/controllers.py` | Static, rule-based, corner and PPO-wrapper controllers. |
| `netsim/llm_base.py`, `netsim/llm_ollama.py` | LLM controller: prompt, JSON schema, validation, cache, fallback, safety guards. |
| `netsim/lessons.py` | Cross-episode lesson memory. |
| `netsim/gym_env.py`, `netsim/drl_common.py`, `netsim/reward.py` | Gym wrapper, observation/action mapping and reward used to train and score every controller. |
| `train_drl.py` | Trains PPO (30,000 steps, seed 0). Trained models are in `models/` (`ppo_baseline.zip`, `ppo_all.zip`); the learning curve is saved to `models/<name>_learning.png`. |
| `run_sim.py` | One scenario, several controllers. |
| `run_sequence.py` | A sequence of `scenario:seed` episodes; writes per-epoch and per-episode CSVs, the LLM log and summary plots. |
| `test_ollama.py` | Checks that Ollama answers with valid JSON and measures latency. |
| `make_tables_final.py` | Builds every results table from the saved `sequence_episodes.csv` files. |
| `make_figures.py` | Builds the event-timeline figures from `sequence_epochs.csv`. |

## Setup
```
python -m venv .venv && .venv\Scripts\activate      # Python 3.12
pip install -r requirements.txt
ollama pull qwen3:8b                                # and qwen3:14b for the larger model
```
Ollama must be running. Run everything from the repository root.
On Windows, use `py` instead of `python` if `python` is not found.

## Run
Check Ollama, then (optionally) retrain the PPO models (about 8 min each; the trained models are already in `models/`):
```
python test_ollama.py --config config.yaml --n 4
python train_drl.py --train-scenarios baseline --name ppo_baseline
python train_drl.py --train-scenarios surge tight_sla link_degradation --name ppo_all
```
Main run (8B), tight SLA, written intent and surge:
```
python run_sequence.py --sequence tight_sla:1081 tight_sla:1083 intent_energy:1085 intent_energy:1087 surge:1091 surge:1093 surge:1095 surge:1097 --conditions no_lessons --baselines static price_rule corner drl:models/ppo_baseline.zip drl:models/ppo_all.zip --out results_seq_8b --no-cache --quiet
```
Memory ablation and link degradation:
```
python run_sequence.py --sequence surge:1091 surge:1093 surge:1095 surge:1097 --conditions lessons no_lessons --baselines static --out results_seq_8b_memory --quiet
python run_sequence.py --sequence link_degradation:1101 link_degradation:1103 --conditions no_lessons --baselines static price_rule corner drl:models/ppo_baseline.zip drl:models/ppo_all.zip --out results_seq_8b_link --no-cache --quiet
```
Held-out seeds (never used for tuning):
```
python run_sequence.py --sequence surge:2001 surge:2003 surge:2005 tight_sla:2007 intent_energy:2009 surge:2011 --conditions no_lessons --baselines static price_rule corner drl:models/ppo_baseline.zip drl:models/ppo_all.zip --out results_heldout_8b --no-cache --quiet
```

qwen3:14b (main run with the guard ablation, then held-out seeds):
```
python run_sequence.py --config config_14b.yaml --sequence tight_sla:1081 tight_sla:1083 intent_energy:1085 intent_energy:1087 surge:1091 surge:1093 surge:1095 surge:1097 --conditions no_lessons lessons no_lessons_noguard --baselines static price_rule corner drl:models/ppo_baseline.zip drl:models/ppo_all.zip --out results_final --no-cache --quiet
python run_sequence.py --config config_14b.yaml --sequence surge:2001 surge:2003 surge:2005 tight_sla:2007 intent_energy:2009 surge:2011 --conditions no_lessons --baselines static price_rule corner --out results_heldout --no-cache --quiet
```
Use `--no-cache` after any prompt change (the cache key does not include the system message). The LLM runs take about 4-5 s per decision.

## Reproduce the tables and figures
```
python make_tables_final.py results_seq_8b/sequence_episodes.csv results_seq_8b_memory/sequence_episodes.csv results_seq_8b_link/sequence_episodes.csv
python make_figures.py results_seq_8b/sequence_epochs.csv figures
```
This writes the CSV tables and `fig_tight_sla.png`, `fig_surge.png` and `fig_intent.png` (the paper uses the same plots stacked into one column). The held-out figure is `sequence_summary.png` written by the held-out run.

The qwen3:14b numbers in the report come from `results_final/sequence_episodes.csv` (main run and guard ablation) and `results_heldout/sequence_episodes.csv` (held-out seeds); each folder also contains the run's `sequence_epochs.png` and `sequence_summary.png`.

## Simulator model
- **Fast timescale (1 ms slot):** bandwidth goes only to backlogged, admitted users. `price` allocation maximises the weighted sum of log bandwidth subject to the total and per-user bounds, solved by bisection on the price lambda (B_i = clip(w_k / lambda)).
- **Slow timescale (100-slot epoch):** the controller picks admission, compute share per class, class weights, allocation mode (and a compute budget for the LLM). Changing them costs `reconfig_cost`.
- **Rate:** alpha * B * log10(1 + 10^(CQI/10)) Mbps with alpha = 10 (Tong et al.). CQI follows a mean-reverting random walk per user.
- **Traffic:** URLLC Poisson packets, eMBB on/off bursts, mMTC periodic messages.
- **Delay (fluid approximation):** (backlog including new arrivals) / rate + processing time, with processing ms = task Mcycles / allocated GHz per user.
- **Energy:** transmit (power x airtime) + compute (W per allocated GHz).
- **Assumptions that are not from the paper:** edge capacity (20 GHz), cycles per task, transmit powers, compute-energy model, traffic parameters, the 30/70/20 MHz static split, CQI dynamics, fluid delay, class weights and reward weights.

## External code, models and software
- **Task setting and parameter values:** Tong et al., "WirelessAgent: Large language model agents for intelligent wireless networks," *China Communications*, 2026 (arXiv:2505.01074). We follow their setting; no code from the paper was used. The simulator and all controllers are our own code.
- **LLM weights:** Qwen3 (qwen3:8b, qwen3:14b), Qwen Team, arXiv:2505.09388, downloaded through **Ollama** (https://ollama.com), used for local inference. No fine-tuning.
- **PPO:** Schulman et al., arXiv:1707.06347, as implemented in **Stable-Baselines3** (Raffin et al., JMLR 22(268), 2021) on **PyTorch**, with **Gymnasium** environments.
- **Python libraries:** NumPy, pandas, Matplotlib, PyYAML.
- **Datasets:** none. All traffic and channel conditions are generated by the simulator.