"""Gymnasium wrapper so Stable-Baselines3 (PPO/DQN-style agents) can train on the simulator.
One Gym step = one slow-timescale epoch. Episode length = cfg['epochs']."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .env import NetworkEnv
from .drl_common import obs_vector, obs_dim, vec_to_action, act_dim
from .reward import utility


class SlicingGymEnv(gym.Env):
    def __init__(self, cfg, scenarios=("baseline",), seed=0):
        super().__init__()
        self.cfg, self.scenarios, self.base_seed = cfg, list(scenarios), seed
        self.sim = NetworkEnv(cfg, self.scenarios[0])
        self.observation_space = spaces.Box(-10.0, 10.0, (obs_dim(self.sim),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (act_dim(self.sim),), np.float32)
        self.episode = 0
        self.rng = np.random.default_rng(seed)
        self.prev_vec = np.zeros(act_dim(self.sim), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        sc = self.scenarios[self.rng.integers(len(self.scenarios))]
        self.sim.events = self.cfg["scenarios"][sc]["events"]
        self.sim.reset(self.base_seed * 100003 + self.episode)      # new randomness every episode
        self.episode += 1
        self.t, self.prev_vec = 0, np.zeros(act_dim(self.sim), np.float32)
        return obs_vector(self.sim, None, self.prev_vec), {}

    def step(self, action):
        self.prev_vec = np.asarray(action, np.float32)
        obs, m = self.sim.step_epoch(vec_to_action(action, self.sim))
        self.t += 1
        reward = utility(m, self.cfg)
        done = self.t >= self.cfg["epochs"]
        return obs_vector(self.sim, obs["last"], self.prev_vec), reward, False, done, {}
