"""Centralised SB3 PPO on ``SwarmInterceptEnv`` for the W3b sweep / final runs.

Same construction as ``train_swarm_intercept.py`` (single env, ``MlpPolicy``,
``PPO(...)`` with the same arguments, SB3 env seed = trainer seed) so that the
original configuration is reproduced exactly when it is selected; adds only
(a) hyper-parameter overrides (lr, ent_coef, clip_range, n_steps, batch_size,
net width), (b) snapshots at fixed step counts, and (c) a validation curve on
the held-out validation scenarios, computed on a separate env instance so the
training RNG stream is untouched.

    python scripts/train_swarm_intercept_ppo_w3b.py --out runs/x/model.zip \
        --set learning_rate=1e-3 ent_coef=0.01 clip_range=0.2 n_steps=2048 \
              batch_size=256 width=128 seed=100 total_timesteps=1000000 \
        --save-at 401408 2000000 --val-every 100000
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from w3b_common import BatchEvaluator, make_env  # noqa: E402

DEFAULTS = dict(learning_rate=3e-4, n_steps=2048, batch_size=256, gamma=0.995, seed=0,
                total_timesteps=400_000, ent_coef=0.0, clip_range=0.2, width=128)


def train(out: str, overrides: dict, save_at: list[int], val_every: int, threads: int = 1) -> str:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(threads)
    hp = {**DEFAULTS, **overrides}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.with_suffix(".hparams.json")).write_text(json.dumps(hp, indent=1))

    env = make_env()
    val_env = BatchEvaluator() if val_every else None
    t0 = time.time()

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.save_at = sorted(save_at)
            self.next_val = val_every
            self.f = open(out.with_suffix(".val.csv"), "w", newline="") if val_every else None
            if self.f:
                self.w = csv.writer(self.f)
                self.w.writerow(["timesteps", "elapsed_s", "val_hit_rate", "val_collision_rate",
                                 "val_mean_reward"])

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            # Called after each rollout is collected, before the gradient
            # update on it -- so the policy evaluated / saved here is the one
            # produced by all *previous* updates. To snapshot after the update
            # we act at the start of the next rollout instead.
            pass

        def _on_rollout_start(self) -> None:
            ts = self.num_timesteps
            if self.f and ts >= self.next_val:
                r = val_env(lambda o: self.model.predict(o, deterministic=True)[0])
                self.w.writerow([ts, round(time.time() - t0, 1), r["hit_rate"],
                                 r["collision_rate"], r["mean_reward"]])
                self.f.flush()
                print(f"VAL ts {ts} hit {r['hit_rate']:.3f} coll {r['collision_rate']:.2f} "
                      f"t {time.time() - t0:.0f}s", flush=True)
                while self.next_val <= ts:
                    self.next_val += val_every
            while self.save_at and ts >= self.save_at[0]:
                self.save_at.pop(0)
                p = out.with_name(f"{out.stem}_{ts // 1000}k.zip")
                self.model.save(str(p))
                print(f"Saved snapshot {p} at {ts} steps", flush=True)

    model = PPO(
        "MlpPolicy", env,
        learning_rate=float(hp["learning_rate"]), n_steps=int(hp["n_steps"]),
        batch_size=int(hp["batch_size"]), gamma=float(hp["gamma"]), seed=int(hp["seed"]),
        ent_coef=float(hp["ent_coef"]), clip_range=float(hp["clip_range"]),
        policy_kwargs={"net_arch": [int(hp["width"]), int(hp["width"])]}, verbose=0,
    )
    cb = Cb()
    model.learn(total_timesteps=int(hp["total_timesteps"]), callback=cb)
    # final policy (after the last update): validation point + optional snapshot
    cb._on_rollout_start()
    model.save(str(out))
    if cb.f:
        cb.f.close()
    print(f"Saved final {out} ({model.num_timesteps} steps, {time.time() - t0:.0f} s)", flush=True)
    return str(out)


def _parse_set(items: list[str]) -> dict:
    d = {}
    for it in items:
        k, v = it.split("=", 1)
        d[k] = json.loads(v) if v[:1] in "[{" else (int(v) if v.lstrip("-").isdigit() else float(v))
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--save-at", nargs="*", type=int, default=[])
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    train(a.out, _parse_set(a.set), a.save_at, a.val_every, a.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
