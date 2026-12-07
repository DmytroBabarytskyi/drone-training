"""Behaviour cloning (DAgger) of the analytic hex policy into the RL actor networks.

Representation check for W3b: can the *same* actor network the RL learners use
express the analytic policy? If BC reaches the analytic hit rate, RL's failure
is an optimisation problem, not a capacity problem.

Expert: ``AnalyticPlacementPolicy`` (repulsion_gain 0 = the "analytic hex" row
of E6). It is a pure function of the observation (Hungarian assignment of the
current positions to hex slots around the predicted point, recomputed every
step), so any visited state can be labelled -- DAgger applies cleanly.

Networks (exactly the RL actors, deterministic mean):
* ``--arch mappo``: shared decentralised actor on the 38-dim local view
  (``MAPPOPolicy``; saved in the MAPPO checkpoint format, loads with
  ``load_mappo_policy``).
* ``--arch mlp``: SB3 ``MlpPolicy`` actor, 104 -> [w, w] tanh -> 50, raw obs
  (saved as an SB3 PPO zip whose policy net / action net carry the BC weights,
  loads with ``PPO.load``; its critic is untrained and unused).

Episode seeds for BC data: 2_000_000 + ...; validation on the W3b validation set.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from w3b_common import BatchEvaluator, make_env  # noqa: E402

BC_SEED0 = 2_000_000


class Expert:
    def __init__(self, scene):
        from dronesim.ml.swarm.analytic_policy import AnalyticPlacementPolicy
        self.pol = AnalyticPlacementPolicy(scene.n_drones, scene.hit_radius_m,
                                           scene.min_separation_m, scene.max_speed_mps,
                                           scene.max_accel_mps2, repulsion_gain=0.0)
        self.n = scene.n_drones

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, np.float64)
        self.pol.reset(o[:2])
        pos = o[4:].reshape(self.n, 4)[:, :2]
        return self.pol.act(pos).astype(np.float32)


def build(arch: str, width: int, env):
    if arch == "mappo":
        from omegaconf import OmegaConf
        from train_swarm_intercept_mappo import build_policy, load_config
        cfg = load_config("ml/mappo_swarm_intercept_seed0",
                          [f"policy.actor_hidden=[{width},{width}]",
                           f"policy.critic_hidden=[{width},{width}]"])
        pol = build_policy(cfg, env.scene)

        def mean(x):  # x: obs batch
            return pol.actor(pol.feat(x)[0]).reshape(x.shape[0], -1)
        return pol, list(pol.actor.parameters()), mean, cfg
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": [width, width]}, seed=0, verbose=0)
    p = model.policy

    def mean(x):
        return p.action_net(p.mlp_extractor.forward_actor(x))
    params = list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())
    return model, params, mean, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mappo", "mlp"], required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = make_env()
    expert = Expert(env.scene)
    net, params, mean_fn, cfg = build(a.arch, a.width, env)
    opt = torch.optim.Adam(params, lr=a.lr)
    val = BatchEvaluator()

    def act_learner(o):
        with torch.no_grad():
            return mean_fn(torch.as_tensor(np.asarray(o, np.float32)[None]))[0].clamp(-1, 1).numpy()

    X, Y = [], []
    log = csv.writer(open(out.with_suffix(".bc.csv"), "w", newline=""))
    log.writerow(["iter", "beta", "n_samples", "train_mse", "val_hit_rate", "val_collision_rate",
                  "elapsed_s"])
    best, t0, ep_seed = (-1.0, None), time.time(), BC_SEED0 + 100_000 * a.seed
    for it in range(a.iters + 1):
        beta = 1.0 if it == 0 else 0.5 ** it      # prob. an episode is driven by the expert
        for _ in range(a.episodes):
            obs, _ = env.reset(seed=ep_seed)
            ep_seed += 1
            use_expert = rng.random() < beta
            done = False
            while not done:
                y = expert(obs)
                X.append(obs.copy()); Y.append(y)
                obs, _r, done, _t, _i = env.step(y if use_expert else act_learner(obs))
        Xt = torch.as_tensor(np.stack(X)); Yt = torch.as_tensor(np.stack(Y))
        losses = []
        for _ in range(a.epochs):
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), a.batch):
                j = perm[s:s + a.batch]
                loss = ((mean_fn(Xt[j]) - Yt[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(float(loss))
        with torch.no_grad():
            r = val(lambda o: mean_fn(torch.as_tensor(o)).clamp(-1, 1).numpy())
        log.writerow([it, beta, len(Xt), float(np.mean(losses[-50:])), r["hit_rate"],
                      r["collision_rate"], round(time.time() - t0, 1)])
        print(f"BC it {it} beta {beta:.3f} n {len(Xt)} mse {np.mean(losses[-50:]):.4f} "
              f"VAL hit {r['hit_rate']:.3f} coll {r['collision_rate']:.2f} t {time.time()-t0:.0f}s",
              flush=True)
        if r["hit_rate"] > best[0]:
            best = (r["hit_rate"], it)
            if a.arch == "mappo":
                from omegaconf import OmegaConf
                from train_swarm_intercept_mappo import CKPT_FORMAT
                torch.save({"format": CKPT_FORMAT, "config": OmegaConf.to_container(cfg, resolve=True),
                            "n_agents": env.scene.n_drones, "obs_dim": int(Xt.shape[1]),
                            "feat_kwargs": dict(k_neighbours=net.feat.k, length_scale_m=net.feat.L,
                                                max_speed_mps=net.feat.v, half_extent_m=net.feat.E),
                            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                            "bc": {"iter": it, "val_hit_rate": r["hit_rate"]}}, out)
            else:
                net.save(str(out))
    json.dump({"best_val_hit_rate": best[0], "best_iter": best[1], "args": vars(a),
               "wall_s": round(time.time() - t0, 1)},
              open(out.with_suffix(".bc.json"), "w"), indent=1)
    print("best", best, "saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
