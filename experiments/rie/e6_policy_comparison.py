"""E6 - the four-way placement comparison, made reproducible.

The research notes report this table from runs whose checkpoint was not
retained. This script retrains nothing but evaluates every policy through the
identical environment code path over the identical seeds, and reports bootstrap
confidence intervals alongside the point estimates, so the comparison can be
re-executed.

Run the trainer first for any checkpoint that is missing:

    python scripts/train_swarm_intercept.py --config ml/ppo_swarm_intercept
    python scripts/train_swarm_intercept.py --config ml/ppo_swarm_intercept_seed1
    python scripts/train_swarm_intercept.py --config ml/ppo_swarm_intercept_seed2

Policies compared:
  null      - hold the resting lattice, zero control input
  ppo       - centralised PPO, at several trainer seeds
  hex       - analytic hexagonal packing with Hungarian assignment
  hex+rep   - the same, plus a short-range transit repulsion term
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from common import OUT, REPO, dump
from e2_sizing_law import (coverage_closed_form, coverage_closed_form_covering,
                           ETA)

sys.path.insert(0, str(REPO / "scripts"))

from dronesim.core.config import load_config
from dronesim.ml.swarm.analytic_policy import AnalyticPlacementPolicy
from dronesim.ml.swarm.swarm_env import (
    SwarmInterceptEnv,
    SwarmRewardConfig,
    SwarmSceneConfig,
)

# Four PPO checkpoints, serving two different purposes.
#
# `orig` is the run behind the numbers in the research notes; `rerun` is that
# same configuration re-executed on 2026-09-21. Because the trainer seed is
# pinned in the YAML the two are a *determinism* check, not independent
# evidence -- their training logs agree to eight decimal places. Reporting them
# separately makes that explicit rather than passing a rerun off as a replicate.
#
# `seed1` and `seed2` are the genuine replicates: same configuration, different
# trainer seed. If the negative result holds across them it is a property of the
# method and the task, not of one lucky or unlucky initialisation.
def _ckpt(archived: str, working: str) -> Path:
    """Archived copy under experiments/checkpoints/ if present, else the working runs/ dir."""
    a = REPO / "experiments" / "checkpoints" / archived
    return a if a.exists() else REPO / "runs/rl/ppo_swarm_intercept" / working


CHECKPOINTS = [
    ("PPO (orig., seed 0)", _ckpt("ppo_swarm_intercept_seed0_original.zip", "model_original_2026-09-03.zip")),
    ("PPO (rerun, seed 0)", _ckpt("ppo_swarm_intercept_seed0_determinism_retrain.zip", "model_retrain_2026-09-21.zip")),
    ("PPO (seed 1)", _ckpt("ppo_swarm_intercept_seed1.zip", "model_seed1.zip")),
    ("PPO (seed 2)", _ckpt("ppo_swarm_intercept_seed2.zip", "model_seed2.zip")),
]
N_EPISODES = 100
SEED0 = 3000
N_BOOTSTRAP = 10_000
RNG = np.random.default_rng(20260925)


def build_env() -> SwarmInterceptEnv:
    """Scene and reward from the YAML, never the dataclass defaults.

    Evaluating against the defaults while training read the YAML would silently
    compare two different scenarios.
    """
    cfg = load_config("ml/swarm_intercept")
    scene = OmegaConf.to_container(cfg.scene, resolve=True)
    scene["target_speed_range_mps"] = tuple(scene["target_speed_range_mps"])
    scene["target_start_distance_range_m"] = tuple(scene["target_start_distance_range_m"])
    reward = OmegaConf.to_container(cfg.reward, resolve=True)
    return SwarmInterceptEnv(
        scene_cfg=SwarmSceneConfig(**scene), reward_cfg=SwarmRewardConfig(**reward)
    )


def bootstrap_ci(flags: np.ndarray, n: int = N_BOOTSTRAP) -> tuple[float, float]:
    """Percentile bootstrap CI for a proportion over episodes."""
    draws = RNG.integers(0, len(flags), size=(n, len(flags)))
    means = flags[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = N_BOOTSTRAP) -> dict:
    """Bootstrap the PER-EPISODE difference a - b.

    Both policies are run on the same episode seeds, so the episode is a
    matched unit and the difference is the quantity the design licenses us to
    test. Note that pairing is not automatically tighter: it narrows the
    interval only when the two policies are positively correlated across
    episodes. Here that correlation is near zero, so the paired interval comes
    out slightly wider than either marginal - the test is still the right one,
    but it buys correctness rather than precision. Also reports the sign
    breakdown, which an interval alone hides.
    """
    d = a - b
    idx = RNG.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {
        "mean_difference": float(d.mean()),
        "ci95": [lo, hi],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "episodes_a_only": int(np.sum((a > 0) & (b == 0))),
        "episodes_b_only": int(np.sum((b > 0) & (a == 0))),
        "episodes_both": int(np.sum((a > 0) & (b > 0))),
        "episodes_neither": int(np.sum((a == 0) & (b == 0))),
    }


def run_policy(env: SwarmInterceptEnv, name: str, act, reset=None) -> dict:
    hits, collisions, rewards, sigmas, inside = [], [], [], [], []
    for i in range(N_EPISODES):
        obs, _ = env.reset(seed=SEED0 + i)
        if reset is not None:
            reset()
        sigmas.append(env._confidence_radius / np.sqrt(2.0))
        # Was this episode winnable at all? The crossing point has to fall
        # inside the sector the swarm is allowed to occupy.
        inside.append(
            bool(np.max(np.abs(env._true_crossing_point)) <= env.scene.coverage_half_extent_m)
        )
        done, total = False, 0.0
        info = {}
        while not done:
            obs, r, done, _trunc, info = env.step(act(obs))
            total += r
        hits.append(info["hits"])
        collisions.append(info["collision_pairs"])
        rewards.append(total)

    hit_flags = np.array([h > 0 for h in hits], dtype=float)
    lo, hi = bootstrap_ci(hit_flags)
    result = {
        "policy": name,
        # Kept per episode so that policies can be compared PAIRED. Every
        # policy sees the same episode seeds, so the episode is a matched unit
        # and a paired test is both valid and more powerful than comparing two
        # independent intervals.
        "hit_flags": hit_flags.tolist(),
        "episodes": N_EPISODES,
        "hit_rate": float(hit_flags.mean()),
        "hit_rate_ci95": [lo, hi],
        "mean_hits": float(np.mean(hits)),
        "collision_rate": float(np.mean([c > 0 for c in collisions])),
        "mean_reward": float(np.mean(rewards)),
        "mean_sigma_m": float(np.mean(sigmas)),
        "reachable_fraction": float(np.mean(inside)),
    }
    print(f"  {name:22s} hit={result['hit_rate']:.2f} "
          f"[{lo:.2f}, {hi:.2f}]  coll={result['collision_rate']:.2f}  "
          f"reward={result['mean_reward']:8.1f}")
    return result


def main() -> None:
    print("E6: placement policy comparison")
    env = build_env()
    s = env.scene
    print(f"  {s.n_drones} drones, sector +/-{s.coverage_half_extent_m} m, "
          f"crossing +/-{s.crossing_area_half_extent_m} m, r={s.hit_radius_m} m, "
          f"v={s.max_speed_mps} a={s.max_accel_mps2}")
    print(f"  {N_EPISODES} episodes, seeds {SEED0}..{SEED0 + N_EPISODES - 1}\n")

    rows = []
    rows.append(run_policy(env, "null (static lattice)",
                           lambda o: np.zeros(env.action_space.shape)))

    for label, path in CHECKPOINTS:
        if not path.exists():
            print(f"  {label:22s} SKIPPED - no checkpoint at {path}")
            continue
        from stable_baselines3 import PPO
        model = PPO.load(str(path))
        rows.append(run_policy(env, label,
                               lambda o, m=model: m.predict(o, deterministic=True)[0]))

    for gain, label in ((0.0, "analytic hex"), (1.2, "analytic hex + repulsion")):
        pol = AnalyticPlacementPolicy(
            s.n_drones, s.hit_radius_m, s.min_separation_m,
            s.max_speed_mps, s.max_accel_mps2, repulsion_gain=gain,
        )
        rows.append(run_policy(
            env, label,
            lambda o, p=pol: p.act(env._positions),
            reset=lambda p=pol: p.reset(env._predicted_point),
        ))

    # Paired comparisons against the null policy, on matched episodes.
    null_flags = np.array(rows[0]["hit_flags"])
    print(f"\n  paired against the null policy (same 100 episodes)")
    print(f"  {'policy':>26}  {'mean diff':>10}  {'95% CI':>18}  {'sig?':>5}")
    paired = {}
    for row in rows[1:]:
        pb = paired_bootstrap(np.array(row["hit_flags"]), null_flags)
        paired[row["policy"]] = pb
        sig = "yes" if pb["excludes_zero"] else "no"
        print(f"  {row['policy']:>26}  {pb['mean_difference']:+10.3f}  "
              f"[{pb['ci95'][0]:+.3f}, {pb['ci95'][1]:+.3f}]  {sig:>5}")
    print(f"  (a CI containing zero means the policy is not distinguishable"
          f" from doing nothing)")

    # Aggregate across the genuine replicates only -- the seed-0 rerun is a
    # determinism check and counting it twice would fake a third sample.
    replicates = [r for r in rows
                  if r["policy"].startswith("PPO") and "rerun" not in r["policy"]]
    if len(replicates) > 1:
        vals = np.array([r["hit_rate"] for r in replicates])
        print(f"\n  PPO across {len(vals)} independent seeds: "
              f"mean {vals.mean():.3f}, range [{vals.min():.2f}, {vals.max():.2f}]")
        null_rate = rows[0]["hit_rate"]
        print(f"  null policy: {null_rate:.3f}  -> PPO beats doing nothing at "
              f"{int((vals > null_rate).sum())}/{len(vals)} seeds")

    # The feasibility ceiling, in BOTH regimes.
    #
    # The packing law applies only when the separation limit is at least 2r.
    # Here it is not: min_separation is 2.5 m against 2r = 6 m, so the
    # environment permits overlapping coverage discs and the governing constant
    # is Kershner's covering density, not the packing density. Quoting only the
    # packing ceiling would understate the denominator - and would contradict
    # this paper's own analysis of the two regimes.
    mean_sigma = rows[0]["mean_sigma_m"]
    p_reach = rows[0]["reachable_fraction"]
    sep, two_r = s.min_separation_m, 2.0 * s.hit_radius_m
    p_pack = coverage_closed_form(s.n_drones, mean_sigma, s.hit_radius_m)
    p_cov = coverage_closed_form_covering(s.n_drones, mean_sigma, s.hit_radius_m)
    ceil_pack, ceil_cov = p_reach * p_pack, p_reach * p_cov

    print(f"\n  feasibility ceiling for this configuration")
    print(f"    mean sigma                  {mean_sigma:.2f} m")
    print(f"    P(crossing inside sector)   {p_reach:.3f}")
    print(f"    separation limit            {sep:.1f} m vs 2r = {two_r:.1f} m "
          f"-> {'PACKING' if sep >= two_r else 'COVERING'} regime applies")
    print(f"    ceiling, packing law        {ceil_pack:.3f}")
    print(f"    ceiling, covering law       {ceil_cov:.3f}   <- the applicable one")
    print(f"\n    {'policy':>26}  {'rate':>5}  {'of packing':>11}  {'of covering':>12}")
    for r in rows:
        print(f"    {r['policy']:>26}  {r['hit_rate']:5.2f}  "
              f"{r['hit_rate'] / ceil_pack * 100:10.1f}%  "
              f"{r['hit_rate'] / ceil_cov * 100:11.1f}%")
        r["pct_of_ceiling_packing"] = r["hit_rate"] / ceil_pack * 100.0
        r["pct_of_ceiling_covering"] = r["hit_rate"] / ceil_cov * 100.0

    # Episode-level correlation, which decides whether pairing actually buys
    # any precision. Reported because it turns out not to.
    null_arr = np.array(rows[0]["hit_flags"])
    corrs = {}
    for row in rows[1:]:
        a = np.array(row["hit_flags"])
        corrs[row["policy"]] = (float(np.corrcoef(a, null_arr)[0, 1])
                                if a.std() > 0 else float("nan"))
    print(f"\n  episode-level correlation with the null policy: "
          f"{min(corrs.values()):+.3f} to {max(corrs.values()):+.3f}")
    print(f"  -> near zero, so pairing does not narrow the interval; it is")
    print(f"     nonetheless the comparison the matched design licenses.")

    dump("e6_policy_comparison", {
        "scene": {
            "n_drones": s.n_drones, "coverage_half_extent_m": s.coverage_half_extent_m,
            "crossing_area_half_extent_m": s.crossing_area_half_extent_m,
            "hit_radius_m": s.hit_radius_m, "max_speed_mps": s.max_speed_mps,
            "max_accel_mps2": s.max_accel_mps2, "n_cueing_samples": s.n_cueing_samples,
        },
        "episodes": N_EPISODES, "seed0": SEED0,
        "checkpoints": {label: (str(p) if p.exists() else None) for label, p in CHECKPOINTS},
        "policies": rows,
        "paired_vs_null": paired,
        "feasibility_ceiling": {
            "mean_sigma_m": mean_sigma, "p_reach": p_reach,
            "min_separation_m": sep, "two_r_m": two_r,
            "regime": "packing" if sep >= two_r else "covering",
            "p_cover_packing": p_pack, "p_cover_covering": p_cov,
            "ceiling_packing": ceil_pack, "ceiling_covering": ceil_cov,
        },
        "episode_correlation_with_null": corrs,
    })


if __name__ == "__main__":
    main()
