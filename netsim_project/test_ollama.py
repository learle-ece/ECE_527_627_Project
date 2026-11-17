"""Check that Ollama works with this project: connectivity, model, JSON validity, latency.
  python test_ollama.py [--n 8]
Runs real simulator prompts through the model with thinking OFF and ON and compares them."""
import argparse, time, yaml, numpy as np
from netsim import NetworkEnv, PriceRuleController, OllamaController
from netsim.llm_ollama import OllamaError

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--config", default="config.yaml")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
cfg["ollama"]["cache_path"] = None
env = NetworkEnv(cfg, "tight_sla")
obs = env.reset(0)
rule = PriceRuleController(env)
ctrl = OllamaController(env)                       # prints a warning if Ollama / the model is missing
prompts = []
for epoch in range(a.n * 3):                       # prompts from before and after the SLA change (epoch 20)
    if epoch % 3 == 0 or epoch >= 19:
        prompts.append(ctrl._prompt(obs))
    obs, _ = env.step_epoch(rule.act(obs))
prompts = prompts[: a.n]
for think in (False, True):
    ctrl.think = think
    ok, lat, toks0 = 0, [], ctrl.stats.get("tokens_out", 0)
    for i, p in enumerate(prompts):
        t = time.time()
        try:
            text = ctrl._call_model(p)
        except OllamaError as e:
            print("ERROR:", e)
            raise SystemExit(1)
        lat.append(time.time() - t)
        ok += ctrl._validate(text) is not None
        if i == 0:
            print(f"[think={think}] first reply: {text[:200]!r}")
    print(f"[think={think}] valid {ok}/{len(prompts)}  latency mean {np.mean(lat):.1f}s max {np.max(lat):.1f}s "
          f"(first call includes model loading)  output tokens {ctrl.stats['tokens_out'] - toks0}")
print("Use think=False if valid >= ~95% (faster). If it is low, set ollama.think: true in config.yaml.")
