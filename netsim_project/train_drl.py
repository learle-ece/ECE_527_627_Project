"""Train a PPO controller on the simulator.

  python train_drl.py --train-scenarios baseline --name ppo_baseline
  python train_drl.py --train-scenarios tight_sla --name ppo_tight          # 'retrained' DRL
  python train_drl.py --train-scenarios baseline tight_sla surge --name ppo_mixed

Then evaluate with run_sim.py:  --controllers static price_rule drl:models/ppo_baseline.zip
"""
import argparse, os, time
import numpy as np, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from netsim.gym_env import SlicingGymEnv

p = argparse.ArgumentParser()
p.add_argument("--config", default="config.yaml")
p.add_argument("--train-scenarios", nargs="+", default=["baseline"])
p.add_argument("--timesteps", type=int, default=None)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--name", default="ppo_baseline")
p.add_argument("--out", default="models")
a = p.parse_args()

cfg = yaml.safe_load(open(a.config)); d = cfg["drl"]
seed = d["seed"] if a.seed is None else a.seed
steps = a.timesteps or d["timesteps"]
os.makedirs(a.out, exist_ok=True)
log = os.path.join(a.out, f"{a.name}_monitor")
env = Monitor(SlicingGymEnv(cfg, a.train_scenarios, seed), log)
model = PPO("MlpPolicy", env, n_steps=d["n_steps"], batch_size=d["batch_size"],
            learning_rate=d["learning_rate"], gamma=d["gamma"], seed=seed, device="cpu", verbose=0)
t0 = time.time()
model.learn(total_timesteps=steps)
model.save(os.path.join(a.out, a.name))
print(f"trained {steps} steps ({steps // cfg['epochs']} episodes) in {time.time() - t0:.0f}s "
      f"-> {os.path.join(a.out, a.name)}.zip")

# learning curve = utility per episode (required plot)
r = np.loadtxt(log + ".monitor.csv", delimiter=",", skiprows=2, usecols=0)
k = min(10, len(r))
plt.figure(figsize=(7, 4))
plt.plot(r, alpha=.35, label="episode return")
plt.plot(np.convolve(r, np.ones(k) / k, mode="valid"), label=f"moving avg ({k})")
plt.xlabel("episode"); plt.ylabel("sum of utility over episode"); plt.grid(alpha=.3); plt.legend()
plt.title(f"PPO learning curve: {a.name} (train: {', '.join(a.train_scenarios)})")
plt.tight_layout(); plt.savefig(os.path.join(a.out, f"{a.name}_learning.png"), dpi=120)
print("learning curve:", os.path.join(a.out, f"{a.name}_learning.png"))
