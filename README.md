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

## Local LLM controller (run_sim.py)
Same scenario as basic 6G network simulator (LLM-ready) setup, with additional detail of how to produced w/ LLM controller.

    python run_sim.py --scenario surge --controllers static price_rule llm --out results_local_llm
    # scenarios: baseline | surge | tight_sla | link_degradation  (edit config.yaml for more)

With `--out results_local_llm`, the simulation saves:

Outputs: `results_local_llm/metrics_<scenario>.csv` (per epoch, per class) and `.png` (throughput,
SLA violation, delay, backlog, bandwidth, energy; colour = class, line style = controller,
dotted vertical lines = events). A summary table with before/after-event means is printed.   

## Gemini controller (netsim/llm_gemini.py)
    pip install -r requirements.txt            # includes google-genai
    export GEMINI_API_KEY=your_key             # from Google AI Studio; never commit it
    python run_sim.py --scenario tight_sla --controllers static price_rule gemini
The LLM sets only slow-timescale parameters (class weights, compute shares, mode) once per epoch; the
price allocator still does per-slot bandwidth. Built in: structured JSON output, output validation +
clamping (safety layer), memory of past settings/outcomes with a one-line reflection note per epoch
(`llm.use_memory: false` = ablation), retry with backoff, fallback to `PriceRuleController`, request
throttling for free-tier limits, and a replay cache (`results/llm_cache.jsonl`) so identical prompts are
not re-sent and reruns are reproducible. Settings are in the `llm:` block of config.yaml.
Counters (calls, cache hits, errors, invalid outputs, fallbacks) are printed after each run; report them.
**Not yet tested against the live API** (only with a mock model): check the model ID in Google AI Studio.

## Known limits
Single seed per run by default (use `--seed`, average several for results). The
`link_degradation` scenario mainly hurts eMBB, not URLLC, with the current numbers; retune
`config.yaml` to get the stress you want. No DRL baseline yet.
