"""Train a decentralised, parameter-shared MAPPO policy on ``SwarmInterceptEnv``.

Second learning architecture for the placement comparison (E6). The centralised
SB3 PPO baseline (``train_swarm_intercept.py``) maps the 104-dim joint
observation to a 50-dim joint action with one MLP. This script keeps the
environment, its observation/action spaces, its reward and the PPO
hyper-parameters identical, and changes only the *learner structure*:

* **Shared decentralised actor.** Every drone runs the same small MLP on a
  local, egocentric view: its own position relative to the predicted crossing
  point, its own velocity, its distance to the walls, the cue (confidence
  radius, time remaining) and its ``k`` nearest neighbours (relative position,
  relative velocity, distance). The joint Gaussian policy factorises over
  drones, so the policy is permutation-equivariant and size-agnostic.
* **Centralised critic.** ``V(s)`` sees every drone through a DeepSets encoder
  (shared per-drone encoder, mean+max pooling) plus the global cue -- CTDE,
  as in MAPPO (Yu et al., 2022).
* **Per-agent clipped surrogate.** Each drone's likelihood ratio is clipped
  separately against the shared team advantage (MAPPO), instead of clipping
  the product of 25 ratios as single-agent PPO on the joint action does.
* **Value normalisation** (running mean/std of returns), as MAPPO recommends.

The per-drone features are computed inside the network from the env's joint
observation, so the trained policy is a drop-in ``obs -> action`` function for
``experiments/e6_policy_comparison.py`` -- see ``load_mappo_policy`` below.

Usage::

    python scripts/train_swarm_intercept_mappo.py --config ml/mappo_swarm_intercept_seed0
    python scripts/train_swarm_intercept_mappo.py --config ml/mappo_swarm_intercept_seed0 \
        --total-timesteps 2048 --out /tmp/smoke.pt          # smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from dronesim.core.config import REPO_ROOT, load_config  # noqa: E402

CKPT_FORMAT = "mappo_swarm_intercept/v1"


# --------------------------------------------------------------------------- #
# Feature construction: joint obs -> per-agent local views
# --------------------------------------------------------------------------- #
class AgentFeatures(nn.Module):
    """Split the env's joint observation into per-drone egocentric features.

    obs layout (``SwarmInterceptEnv._make_obs``):
        [pred_y, pred_z, conf_radius, time_frac, (pos_y, pos_z, vel_y, vel_z) * N]
    """

    def __init__(self, n_agents: int, k_neighbours: int, length_scale_m: float,
                 max_speed_mps: float, half_extent_m: float):
        super().__init__()
        self.n = n_agents
        self.k = min(k_neighbours, n_agents - 1)
        self.L = float(length_scale_m)
        self.v = float(max_speed_mps)
        self.E = float(half_extent_m)
        self.own_dim = 8
        self.nbr_dim = 5 * self.k
        self.dim = self.own_dim + self.nbr_dim
        self.global_dim = 2  # conf radius, time fraction

    def forward(self, obs: torch.Tensor):
        B = obs.shape[0]
        head = obs[:, :4]
        body = obs[:, 4:].reshape(B, self.n, 4)
        pred, conf, tfrac = head[:, None, 0:2], head[:, 2:3], head[:, 3:4]
        pos, vel = body[..., 0:2], body[..., 2:4]

        rel = (pos - pred) / self.L
        own = torch.cat([
            rel,
            vel / self.v,
            pos / self.E,
            (conf / self.L)[:, None, :].expand(B, self.n, 1),
            tfrac[:, None, :].expand(B, self.n, 1),
        ], dim=-1)

        dpos = pos[:, None, :, :] - pos[:, :, None, :]          # (B, i, j, 2): j relative to i
        dist = dpos.norm(dim=-1)
        eye = torch.eye(self.n, device=obs.device, dtype=torch.bool)[None]
        dist = dist.masked_fill(eye, float("inf"))
        nd, idx = torch.topk(dist, self.k, dim=-1, largest=False)  # (B, N, k)
        gidx = idx[..., None].expand(B, self.n, self.k, 2)
        npos = torch.gather(dpos, 2, gidx) / self.L
        dvel = vel[:, None, :, :] - vel[:, :, None, :]
        nvel = torch.gather(dvel, 2, gidx) / self.v
        nbr = torch.cat([npos, nvel, (nd / self.L)[..., None]], dim=-1).reshape(B, self.n, -1)

        glob = torch.cat([conf / self.L, tfrac], dim=-1)
        return torch.cat([own, nbr], dim=-1), glob


def _mlp(inp: int, hidden: list[int], out: int, out_gain: float) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = h
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain); nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class MAPPOPolicy(nn.Module):
    """Shared decentralised actor + centralised DeepSets critic."""

    def __init__(self, n_agents: int, feat_kwargs: dict, actor_hidden: list[int],
                 critic_hidden: list[int], log_std_init: float):
        super().__init__()
        self.feat = AgentFeatures(n_agents, **feat_kwargs)
        F = self.feat.dim
        self.actor = _mlp(F, actor_hidden, 2, 0.01)
        self.log_std = nn.Parameter(torch.full((2,), float(log_std_init)))
        self.phi = _mlp(F, critic_hidden[:1], critic_hidden[0], np.sqrt(2))
        self.rho = _mlp(2 * critic_hidden[0] + self.feat.global_dim, critic_hidden[1:], 1, 1.0)

    # The feature map has no parameters, so the trainer computes it once per
    # rollout and calls the *_f variants during the PPO epochs.
    def dist_f(self, x: torch.Tensor):
        mean = self.actor(x)                                     # (B, N, 2)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value_f(self, x: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.phi(x))
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, glob], dim=-1)
        return self.rho(pooled).squeeze(-1)

    def dist(self, obs: torch.Tensor):
        return self.dist_f(self.feat(obs)[0])

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        x, glob = self.feat(obs)
        h = torch.tanh(self.phi(x))
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, glob], dim=-1)
        return self.rho(pooled).squeeze(-1)                      # normalised value

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        x, _ = self.feat(obs)
        return self.actor(x).clamp(-1.0, 1.0).reshape(obs.shape[0], -1)


class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray):
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta**2 * self.count * bc / tot
        self.var, self.count = m2 / tot, tot

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var) + 1e-8)


# --------------------------------------------------------------------------- #
# Env construction -- identical to train_swarm_intercept.py / e6
# --------------------------------------------------------------------------- #
def make_env(env_config: str):
    from dronesim.ml.swarm.swarm_env import (SwarmInterceptEnv, SwarmRewardConfig,
                                             SwarmSceneConfig)
    cfg = load_config(env_config)
    scene = OmegaConf.to_container(cfg.scene, resolve=True)
    scene["target_speed_range_mps"] = tuple(scene["target_speed_range_mps"])
    scene["target_start_distance_range_m"] = tuple(scene["target_start_distance_range_m"])
    reward = OmegaConf.to_container(cfg.reward, resolve=True)
    return SwarmInterceptEnv(scene_cfg=SwarmSceneConfig(**scene),
                             reward_cfg=SwarmRewardConfig(**reward))


def build_policy(cfg, scene) -> MAPPOPolicy:
    feat_kwargs = dict(k_neighbours=int(cfg.policy.k_neighbours),
                       length_scale_m=float(cfg.policy.length_scale_m),
                       max_speed_mps=float(scene.max_speed_mps),
                       half_extent_m=float(scene.coverage_half_extent_m))
    return MAPPOPolicy(scene.n_drones, feat_kwargs, list(cfg.policy.actor_hidden),
                       list(cfg.policy.critic_hidden), float(cfg.policy.log_std_init))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(config_name: str, total_timesteps: int | None = None, out: str | None = None,
          device: str = "cpu", threads: int = 1, overrides: list[str] | None = None,
          val_every: int = 0, resume: str | None = None, max_hours: float = 0.0) -> str:
    """``max_hours`` > 0: after the iteration that crosses it, write a full
    resume state (``<out>.resume.pt``: policy, optimiser, return normaliser,
    pickled envs incl. their RNG streams, torch/numpy RNG, counters) and exit
    with code 3; ``resume`` continues bit-for-bit from such a file."""
    t_proc = time.time()
    torch.set_num_threads(threads)
    cfg = load_config(config_name, overrides)
    seed = int(cfg.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    total = int(total_timesteps if total_timesteps is not None else cfg.total_timesteps)

    n_envs, n_steps = int(cfg.n_envs), int(cfg.n_steps_per_env)
    envs = [make_env(str(cfg.env_config)) for _ in range(n_envs)]
    scene = envs[0].scene
    N = scene.n_drones
    # Training episode seeds live far from E6's evaluation seeds (3000..3099):
    # each env is seeded once, then its own RNG stream carries on.
    obs = np.stack([e.reset(seed=int(cfg.env_seed_base) + 1000 * seed + i)[0]
                    for i, e in enumerate(envs)])

    dev = torch.device(device)
    pol = build_policy(cfg, scene).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=float(cfg.learning_rate), eps=1e-5)
    ret_rms = RunningMeanStd()

    gamma, lam = float(cfg.gamma), float(cfg.gae_lambda)
    clip, n_epochs, mb = float(cfg.clip_range), int(cfg.n_epochs), int(cfg.batch_size)
    vf_coef, ent_coef, max_gn = float(cfg.vf_coef), float(cfg.ent_coef), float(cfg.max_grad_norm)

    ckpt = Path(out) if out else REPO_ROOT / str(cfg.checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    log_path = ckpt.with_suffix(".progress.csv")
    log_f = open(log_path, "a" if resume else "w", newline="")
    log = csv.writer(log_f)
    if not resume:
      log.writerow(["iter", "timesteps", "elapsed_s", "fps", "ep_rew_mean", "hit_rate",
                  "collision_rate", "explained_variance", "approx_kl", "clip_fraction",
                  "std", "value_loss", "policy_loss"])

    ep_ret = np.zeros(n_envs)
    ep_coll = np.zeros(n_envs, dtype=bool)
    done_rets, done_hits, done_coll = [], [], []
    steps_done, it, t0 = 0, 0, time.time()
    n_iters = max(1, int(np.ceil(total / (n_envs * n_steps))))
    print(f"MAPPO seed={seed} N={N} envs={n_envs}x{n_steps} iters={n_iters} "
          f"(~{n_iters * n_envs * n_steps} env steps) device={device}", flush=True)

    def save(path: Path) -> None:
        torch.save({
            "format": CKPT_FORMAT,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "n_agents": N,
            "obs_dim": int(obs.shape[1]),
            "feat_kwargs": dict(k_neighbours=int(cfg.policy.k_neighbours),
                                length_scale_m=float(cfg.policy.length_scale_m),
                                max_speed_mps=float(scene.max_speed_mps),
                                half_extent_m=float(scene.coverage_half_extent_m)),
            "state_dict": {k: v.detach().cpu() for k, v in pol.state_dict().items()},
            "ret_rms": [ret_rms.mean, ret_rms.var, ret_rms.count],
            "timesteps": steps_done,
            "wall_time_s": time.time() - t0,
            "torch_version": torch.__version__,
        }, path)
        print(f"Saved checkpoint: {path} ({steps_done} env steps, {time.time() - t0:.0f} s)",
              flush=True)

    # Intermediate snapshots, e.g. the 400k-step one that matches the
    # centralised PPO budget, taken from a longer run.
    save_at = sorted(int(x) for x in cfg.get("save_at_timesteps", []) or [])

    # Validation curve on the held-out validation scenarios (never the E6 test
    # seeds), on a separate env instance so the training RNG stream is untouched.
    val_env, val_f, next_val = None, None, val_every
    if val_every > 0:
        from w3b_common import BatchEvaluator
        val_env = BatchEvaluator(env_config=str(cfg.env_config))
        val_f = open(ckpt.with_suffix(".val.csv"), "a" if resume else "w", newline="")
        val_w = csv.writer(val_f)
        if not resume:
          val_w.writerow(["timesteps", "elapsed_s", "val_hit_rate", "val_collision_rate",
                        "val_mean_reward"])

        def run_val():
            r = val_env(lambda o: pol.act_deterministic(torch.as_tensor(o, device=dev)).cpu().numpy())
            val_w.writerow([steps_done, round(time.time() - t0, 1), r["hit_rate"],
                            r["collision_rate"], r["mean_reward"]])
            val_f.flush()
            print(f"VAL ts {steps_done} hit {r['hit_rate']:.3f} coll {r['collision_rate']:.2f}",
                  flush=True)

    if resume:
        st = torch.load(resume, map_location=dev, weights_only=False)
        pol.load_state_dict(st["policy"]); opt.load_state_dict(st["opt"])
        ret_rms.mean, ret_rms.var, ret_rms.count = st["ret_rms"]
        envs, obs = st["envs"], st["obs"]
        ep_ret, ep_coll = st["ep_ret"], st["ep_coll"]
        done_rets, done_hits, done_coll = st["done_rets"], st["done_hits"], st["done_coll"]
        steps_done, it, next_val, save_at = st["steps_done"], st["it"], st["next_val"], st["save_at"]
        t0 = time.time() - st["elapsed"]
        torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"])
        print(f"RESUMED from {resume} at {steps_done} steps, it {it}", flush=True)

    while it < n_iters:
        if max_hours > 0 and time.time() - t_proc > max_hours * 3600:
            torch.save({"policy": pol.state_dict(), "opt": opt.state_dict(),
                        "ret_rms": [ret_rms.mean, ret_rms.var, ret_rms.count],
                        "envs": envs, "obs": obs, "ep_ret": ep_ret, "ep_coll": ep_coll,
                        "done_rets": done_rets[-200:], "done_hits": done_hits[-200:],
                        "done_coll": done_coll[-200:], "steps_done": steps_done, "it": it,
                        "next_val": next_val, "save_at": save_at, "elapsed": time.time() - t0,
                        "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()},
                       ckpt.with_suffix(".resume.pt"))
            log_f.close()
            if val_f is not None:
                val_f.close()
            print(f"TIME LIMIT: resume state written at {steps_done} steps", flush=True)
            raise SystemExit(3)
        it += 1
        b_obs = np.zeros((n_steps, n_envs, obs.shape[1]), np.float32)
        b_act = np.zeros((n_steps, n_envs, N, 2), np.float32)
        b_logp = np.zeros((n_steps, n_envs, N), np.float32)
        b_rew = np.zeros((n_steps, n_envs), np.float32)
        b_done = np.zeros((n_steps, n_envs), np.float32)
        b_val = np.zeros((n_steps, n_envs), np.float32)

        for t in range(n_steps):
            with torch.no_grad():
                ot = torch.as_tensor(obs, device=dev)
                x, g = pol.feat(ot)
                d = pol.dist_f(x)
                a = d.sample()
                logp = d.log_prob(a).sum(-1)
                v = pol.value_f(x, g) * ret_rms.std + ret_rms.mean
            a_np = a.cpu().numpy()
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a_np, logp.cpu().numpy(), v.cpu().numpy()
            for i, e in enumerate(envs):
                o, r, term, trunc, info = e.step(a_np[i].reshape(-1))
                ep_ret[i] += r
                ep_coll[i] |= info["collision_pairs"] > 0
                b_rew[t, i] = r
                if term or trunc:
                    b_done[t, i] = 1.0
                    done_rets.append(ep_ret[i]); done_hits.append(info["hits"] > 0)
                    done_coll.append(bool(ep_coll[i]))
                    ep_ret[i], ep_coll[i] = 0.0, False
                    o, _ = e.reset()
                obs[i] = o
        steps_done += n_steps * n_envs

        # GAE. Episodes have a fixed horizon and always end in `terminated`,
        # so no bootstrapping across truncation is needed.
        with torch.no_grad():
            last_v = (pol.value(torch.as_tensor(obs, device=dev)) * ret_rms.std
                      + ret_rms.mean).cpu().numpy()
        adv = np.zeros_like(b_rew)
        gae = np.zeros(n_envs, np.float32)
        for t in reversed(range(n_steps)):
            nv = last_v if t == n_steps - 1 else b_val[t + 1]
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + gamma * nv * nonterm - b_val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + b_val
        ret_rms.update(ret)

        f = lambda x: torch.as_tensor(x.reshape(n_steps * n_envs, *x.shape[2:]), device=dev)  # noqa: E731
        T_obs, T_act, T_logp, T_adv = f(b_obs), f(b_act), f(b_logp), f(adv)
        T_ret_n = (f(ret) - ret_rms.mean) / ret_rms.std
        with torch.no_grad():
            T_x, T_g = pol.feat(T_obs)
        M = n_steps * n_envs
        kls, cfs, vls, pls = [], [], [], []
        for _ in range(n_epochs):
            perm = torch.randperm(M, device=dev)
            for s in range(0, M, mb):
                j = perm[s:s + mb]
                d = pol.dist_f(T_x[j])
                logp = d.log_prob(T_act[j]).sum(-1)               # (mb, N)
                ratio = torch.exp(logp - T_logp[j])
                A = T_adv[j]
                A = ((A - A.mean()) / (A.std() + 1e-8))[:, None]  # team advantage, per agent
                pl = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = ((pol.value_f(T_x[j], T_g[j]) - T_ret_n[j]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + vf_coef * vl - ent_coef * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), max_gn)
                opt.step()
                with torch.no_grad():
                    lr_ = logp - T_logp[j]
                    kls.append(float(((lr_.exp() - 1) - lr_).mean()))
                    cfs.append(float(((ratio - 1).abs() > clip).float().mean()))
                    vls.append(float(vl)); pls.append(float(pl))

        ev = 1.0 - np.var(ret - b_val) / (np.var(ret) + 1e-8)
        el = time.time() - t0
        recent = slice(-100, None)
        row = [it, steps_done, round(el, 1), round(steps_done / el, 1),
               float(np.mean(done_rets[recent])) if done_rets else float("nan"),
               float(np.mean(done_hits[recent])) if done_hits else float("nan"),
               float(np.mean(done_coll[recent])) if done_coll else float("nan"),
               float(ev), float(np.mean(kls)), float(np.mean(cfs)),
               float(pol.log_std.detach().exp().mean()), float(np.mean(vls)), float(np.mean(pls))]
        log.writerow(row); log_f.flush()
        print("it {:4d} ts {:7d} t {:6.0f}s fps {:6.0f} rew {:7.1f} hit {:.2f} coll {:.2f} "
              "ev {:+.2f} kl {:.4f} cf {:.2f} std {:.3f}".format(*row[:12]), flush=True)
        if val_env is not None and steps_done >= next_val:
            run_val()
            while next_val <= steps_done:
                next_val += val_every
        while save_at and steps_done >= save_at[0]:
            save(ckpt.with_name(f"{ckpt.stem}_{save_at.pop(0) // 1000}k{ckpt.suffix}"))

    log_f.close()
    if val_env is not None:
        val_f.close()
    save(ckpt)
    return str(ckpt)


# --------------------------------------------------------------------------- #
# Evaluation adapter for experiments/e6_policy_comparison.py
# --------------------------------------------------------------------------- #
def load_mappo_policy(path: str | os.PathLike):
    """Return ``act(obs) -> action`` (deterministic: per-drone Gaussian mean,
    clipped to the action box) -- the same contract e6 uses for SB3's
    ``model.predict(obs, deterministic=True)[0]``."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"not a {CKPT_FORMAT} checkpoint: {path}")
    p = ck["config"]["policy"]
    pol = MAPPOPolicy(ck["n_agents"], ck["feat_kwargs"], list(p["actor_hidden"]),
                      list(p["critic_hidden"]), float(p["log_std_init"]))
    pol.load_state_dict(ck["state_dict"])
    pol.eval()

    def act(obs: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32)[None])
        return pol.act_deterministic(o)[0].numpy()

    return act


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train MAPPO (shared actor, central critic)")
    ap.add_argument("--config", default="ml/mappo_swarm_intercept_seed0")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--out", default=None, help="checkpoint path override (.pt)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[], help="OmegaConf dotlist overrides")
    ap.add_argument("--val-every", type=int, default=0, help="env steps between validation evals")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-hours", type=float, default=0.0)
    a = ap.parse_args(argv)
    path = train(a.config, a.total_timesteps, a.out, a.device, a.threads, a.set, a.val_every,
                 a.resume, a.max_hours)
    print(json.dumps({"checkpoint": path}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
