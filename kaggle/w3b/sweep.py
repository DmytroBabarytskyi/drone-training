"""W3b hyper-parameter sweep definition -- identical points for both architectures.

Fixed before any run. 14 random points from the grid (rng seed 20261205) plus
two fixed points: P00 = original centralised-PPO config (width 128) and
P01 = the W3a MAPPO default (width 64). Every point is run for BOTH
architectures, stage 1 at trainer seed 100, 1M env steps, validation every 100k.

Selection score = mean validation hit rate over the last three evaluations
(~0.8M, 0.9M, 1.0M steps). Stage 2: top 3 per architecture re-run at seeds
101, 102; winner = best mean score over seeds 100-102.

Notes on mapping to each learner:
* rollout = env steps per update. PPO: n_steps (single env). MAPPO: 16 envs x
  rollout/16 steps.
* batch = env steps per minibatch (MAPPO: x 25 agent samples).
* width = both hidden layers of actor and critic (PPO: net_arch [w, w];
  MAPPO: actor [w, w], critic encoder/head [w, w]).
* ent_coef multiplies the entropy of the policy's action distribution as each
  learner defines its loss: SB3 sums entropy over all 50 joint action dims,
  MAPPO uses per-agent (2-dim) entropy averaged over agents, matching its
  per-agent surrogate. Same numbers, so the relative weight is not identical.
"""
from __future__ import annotations

import itertools
import json
import random
import sys

GRID = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "ent_coef": [0.0, 0.001, 0.01],
    "clip_range": [0.1, 0.2, 0.3],
    "rollout_batch": [(1024, 64), (1024, 256), (2048, 64), (2048, 256), (2048, 1024),
                      (4096, 256), (4096, 1024)],
    "width": [64, 128, 256],
}
FIXED = [
    dict(learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, rollout_batch=(2048, 256), width=128),
    dict(learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, rollout_batch=(2048, 256), width=64),
]
N_RANDOM = 14
SWEEP_STEPS = 1_000_000
VAL_EVERY = 100_000


def points() -> list[dict]:
    allp = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rng = random.Random(20261205)
    rng.shuffle(allp)
    out = [dict(p) for p in FIXED]
    for p in allp:
        if p not in out:
            out.append(p)
        if len(out) == len(FIXED) + N_RANDOM:
            break
    return [{"id": f"P{i:02d}", **p} for i, p in enumerate(out)]


def job(arch: str, p: dict, seed: int, steps: int, save_at=(), val_every=VAL_EVERY,
        tag: str = "sweep") -> dict:
    roll, batch = p["rollout_batch"]
    name = f"{arch}_{p['id']}_s{seed}" if tag == "sweep" else f"{arch}_{tag}_s{seed}"
    if arch == "ppo":
        argv = ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", f"OUT/{name}/model.zip",
                "--set", f"learning_rate={p['learning_rate']}", f"ent_coef={p['ent_coef']}",
                f"clip_range={p['clip_range']}", f"n_steps={roll}", f"batch_size={batch}",
                f"width={p['width']}", f"seed={seed}", f"total_timesteps={steps}",
                "--val-every", str(val_every)]
        if save_at:
            argv += ["--save-at", *map(str, save_at)]
        est_fps = {64: 900, 128: 800, 256: 600}[p["width"]]
    else:
        w = p["width"]
        argv = ["scripts/train_swarm_intercept_mappo.py", "--config",
                "ml/mappo_swarm_intercept_seed0", "--out", f"OUT/{name}/model.pt",
                "--val-every", str(val_every), "--set",
                f"learning_rate={p['learning_rate']}", f"ent_coef={p['ent_coef']}",
                f"clip_range={p['clip_range']}", f"n_steps_per_env={roll // 16}",
                f"batch_size={batch}", f"policy.actor_hidden=[{w},{w}]",
                f"policy.critic_hidden=[{w},{w}]", f"seed={seed}", f"total_timesteps={steps}",
                f"save_at_timesteps=[{','.join(map(str, save_at))}]"]
        est_fps = {64: 750, 128: 300, 256: 150}[w]
    return {"name": name, "arch": arch, "point": p, "seed": seed, "steps": steps,
            "argv": argv, "est_h": round(steps / est_fps / 3600, 2)}


if __name__ == "__main__":
    pts = points()
    jobs = [job(a, p, 100, SWEEP_STEPS) for p in pts for a in ("ppo", "mappo")]
    json.dump({"points": pts, "jobs": jobs}, open(sys.argv[1], "w"), indent=1)
    for p in pts:
        print(p)
    print(len(jobs), "jobs, est total", round(sum(j["est_h"] for j in jobs), 1), "process-hours")
