"""Shared pieces for the W3b learning study (MAPPO vs centralised PPO vs BC).

Scenario sets -- fixed before any run (REVISION_PLAN_RiE.md, W3b protocol):

* TEST:        episode seeds 3000..3099  -- E6/E10 final evaluation ONLY.
* VALIDATION:  episode seeds 900000..900199 -- learning curves + hyper-parameter
               selection. Never used for training.
* TRAINING:    each trainer seeds its own env RNG stream once and lets it run
               (SB3: env seed = trainer seed; MAPPO: 1_000_000 + 1000*seed + env
               index). Tuning runs use trainer seeds >= 100, final runs 0..4.

Evaluation here mirrors ``e6_policy_comparison.run_policy`` exactly (reset with
the episode seed, roll 40 steps, hit = any drone within r at the last step).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from omegaconf import OmegaConf  # noqa: E402

from dronesim.core.config import load_config  # noqa: E402

TEST_SEED0, N_TEST = 3000, 100
VAL_SEED0, N_VAL = 900_000, 200


def make_env(env_config: str = "ml/swarm_intercept"):
    from dronesim.ml.swarm.swarm_env import (SwarmInterceptEnv, SwarmRewardConfig,
                                             SwarmSceneConfig)
    cfg = load_config(env_config)
    scene = OmegaConf.to_container(cfg.scene, resolve=True)
    scene["target_speed_range_mps"] = tuple(scene["target_speed_range_mps"])
    scene["target_start_distance_range_m"] = tuple(scene["target_start_distance_range_m"])
    reward = OmegaConf.to_container(cfg.reward, resolve=True)
    return SwarmInterceptEnv(scene_cfg=SwarmSceneConfig(**scene),
                             reward_cfg=SwarmRewardConfig(**reward))


def evaluate(env, act, seed0: int = VAL_SEED0, n: int = N_VAL, reset=None) -> dict:
    """Deterministic roll-outs over episode seeds seed0..seed0+n-1."""
    hits, colls, rews = [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        if reset is not None:
            reset()
        done, total, info, coll = False, 0.0, {}, 0
        while not done:
            obs, r, done, _t, info = env.step(act(obs))
            total += r
        hits.append(info["hits"] > 0)
        colls.append(info["collision_pairs"])   # final-step pairs, as e6 reports
        rews.append(total)
    return {"hit_rate": float(np.mean(hits)), "collision_rate": float(np.mean([c > 0 for c in colls])),
            "mean_reward": float(np.mean(rews)), "hit_flags": [int(h) for h in hits]}


def analytic_policy(env, repulsion_gain: float = 0.0):
    """(act, reset) pair for the analytic hex policy, as e6 builds it."""
    from dronesim.ml.swarm.analytic_policy import AnalyticPlacementPolicy
    s = env.scene
    pol = AnalyticPlacementPolicy(s.n_drones, s.hit_radius_m, s.min_separation_m,
                                  s.max_speed_mps, s.max_accel_mps2, repulsion_gain=repulsion_gain)
    return (lambda o: pol.act(env._positions)), (lambda: pol.reset(env._predicted_point))


class BatchEvaluator:
    """Same roll-outs as ``evaluate`` but all episodes stepped in lock-step,
    so a batched policy is called once per time step (episodes have a fixed
    40-step horizon). Each episode has its own env instance reset with its own
    seed, hence results are identical to the sequential version."""

    def __init__(self, seed0: int = VAL_SEED0, n: int = N_VAL, env_config: str = "ml/swarm_intercept"):
        self.seeds = list(range(seed0, seed0 + n))
        self.envs = [make_env(env_config) for _ in self.seeds]

    def __call__(self, act_batch) -> dict:
        obs = np.stack([e.reset(seed=s)[0] for e, s in zip(self.envs, self.seeds)])
        n = len(self.envs)
        done = np.zeros(n, bool)
        tot = np.zeros(n)
        infos = [None] * n
        while not done.all():
            acts = act_batch(obs)
            for i, e in enumerate(self.envs):
                if done[i]:
                    continue
                o, r, d, _t, info = e.step(acts[i])
                obs[i] = o
                tot[i] += r
                if d:
                    done[i], infos[i] = True, info
        hits = [inf["hits"] > 0 for inf in infos]
        return {"hit_rate": float(np.mean(hits)),
                "collision_rate": float(np.mean([inf["collision_pairs"] > 0 for inf in infos])),
                "mean_reward": float(tot.mean()), "hit_flags": [int(h) for h in hits]}
