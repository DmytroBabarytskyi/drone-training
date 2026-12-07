"""E10 - the placement comparison, v2: E6's protocol plus the W3b learners.

Protocol copied from ``e6_policy_comparison.py`` (which is left untouched):
same environment built from the same YAML, same 100 test episodes (seeds
3000..3099), same deterministic action, same metrics, same bootstrap
(percentile, 10 000 draws, RNG seeded 20260925 and consumed in the same order
for the E6 rows, so that the E6 rows - including their CIs - must reproduce
E6's published output exactly). Step 1 below checks that against
``out/e6_policy_comparison.json`` before anything new is reported.

New rows (W3b, see drone-training/kaggle/W3b_REPORT.md):
  * centralised PPO, best sweep config, trainer seeds 0-4, snapshots at
    401,408 env steps (= the original budget), ~2M and ~5M;
  * MAPPO (shared decentralised actor + centralised critic), same;
  * behaviour cloning of the analytic hex policy into the same actor networks.
Hyper-parameters were selected on a separate validation scenario set
(seeds 900000..900199); the test seeds below are used here only.

Across-seed statistics: mean of the per-seed hit rates with (a) a t-interval
over seeds and (b) a two-level bootstrap (resample seeds, then episodes).
Paired comparisons use the per-episode hit indicator averaged over seeds.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import OUT, REPO, dump
import e6_policy_comparison as e6

sys.path.insert(0, str(REPO / "scripts"))

N_EPISODES, SEED0 = e6.N_EPISODES, e6.SEED0
RNG = e6.RNG                      # same generator object, same consumption order
RUNS = Path(__file__).resolve().parent / "checkpoints"   # shipped with the repo (see README)
FINAL_DIRS = {"PPO-w3b": RUNS / "ppo_w3b_final", "MAPPO": RUNS / "mappo_w3b"}
BC_DIR = RUNS / "bc_w3b"
SNAP_LABEL = {401: "401k", 2000: "2M", 2001: "2M", 2002: "2M", 5000: "5M", 5001: "5M", 5002: "5M"}


def t_interval(x: np.ndarray) -> list[float]:
    from scipy import stats
    if len(x) < 2:
        return [float("nan"), float("nan")]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def two_level_bootstrap(flags: np.ndarray, n: int = 10_000) -> list[float]:
    """flags: (n_seeds, n_episodes). Resample seeds, then episodes."""
    rng = np.random.default_rng(20261205)
    S, E = flags.shape
    si = rng.integers(0, S, size=(n, S))
    ei = rng.integers(0, E, size=(n, S, E))
    means = flags[si[..., None], ei].mean(axis=(1, 2))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def discover(arch_dir: Path, ext: str) -> dict:
    """{snapshot_label: {seed: path}} for final runs named <...>_s<seed>/model[_<k>k].<ext>."""
    out: dict = {}
    for d in sorted(arch_dir.glob("*_s[0-9]*")):
        m = re.search(r"_s(\d+)$", d.name)
        if not m:
            continue
        seed = int(m.group(1))
        for f in d.glob(f"model_*k.{ext}"):
            k = int(re.search(r"_(\d+)k\.", f.name).group(1))
            lab = SNAP_LABEL.get(k, f"{k}k")
            out.setdefault(lab, {})[seed] = f
    return out


def main() -> None:
    print("E10: placement policy comparison v2")
    env = e6.build_env()

    # ---- Step 1: the E6 rows, in E6's order, through the copied protocol ----
    rows = [e6.run_policy(env, "null (static lattice)", lambda o: np.zeros(env.action_space.shape))]
    from stable_baselines3 import PPO
    for label, path in e6.CHECKPOINTS:
        if path.exists():
            m = PPO.load(str(path))
            rows.append(e6.run_policy(env, label, lambda o, m=m: m.predict(o, deterministic=True)[0]))
    from dronesim.ml.swarm.analytic_policy import AnalyticPlacementPolicy
    s = env.scene
    for gain, label in ((0.0, "analytic hex"), (1.2, "analytic hex + repulsion")):
        pol = AnalyticPlacementPolicy(s.n_drones, s.hit_radius_m, s.min_separation_m,
                                      s.max_speed_mps, s.max_accel_mps2, repulsion_gain=gain)
        rows.append(e6.run_policy(env, label, lambda o, p=pol: p.act(env._positions),
                                  reset=lambda p=pol: p.reset(env._predicted_point)))

    pub = json.loads((OUT / "e6_policy_comparison.json").read_text(encoding="utf8"))
    pub_rows = {r["policy"]: r for r in pub["policies"]}
    check = []
    for r in rows:
        p = pub_rows.get(r["policy"])
        ok = (p is not None and p["hit_flags"] == r["hit_flags"]
              and np.allclose(p["hit_rate_ci95"], r["hit_rate_ci95"])
              and abs(p["collision_rate"] - r["collision_rate"]) < 1e-12)
        check.append({"policy": r["policy"], "reproduces_e6": bool(ok),
                      "hit_rate": r["hit_rate"], "e6_hit_rate": p and p["hit_rate"],
                      "ci95": r["hit_rate_ci95"], "e6_ci95": p and p["hit_rate_ci95"]})
    print("\n  harness check against out/e6_policy_comparison.json:")
    for c in check:
        print(f"    {c['policy']:26s} {'OK ' if c['reproduces_e6'] else 'MISMATCH'} "
              f"hit {c['hit_rate']:.2f} (e6 {c['e6_hit_rate']})  ci {c['ci95']} (e6 {c['e6_ci95']})")
    harness_ok = all(c["reproduces_e6"] for c in check)
    print(f"  -> harness {'MATCHES' if harness_ok else 'DOES NOT MATCH'} E6")

    null_flags = np.array(rows[0]["hit_flags"])
    hex_flags = np.array(rows[len(rows) - 2]["hit_flags"])

    # ---- Step 2: the new learners ----
    from train_swarm_intercept_mappo import load_mappo_policy
    loaders = {"PPO-w3b": (lambda p: (lambda o, m=PPO.load(str(p)): m.predict(o, deterministic=True)[0]), "zip"),
               "MAPPO": (load_mappo_policy, "pt")}
    groups = []
    for arch, (loader, ext) in loaders.items():
        snaps = discover(FINAL_DIRS[arch], ext)
        for lab in sorted(snaps, key=lambda l: {"401k": 0, "2M": 1, "5M": 2}.get(l, 9)):
            seed_rows = []
            for seed, path in sorted(snaps[lab].items()):
                r = e6.run_policy(env, f"{arch} {lab} seed {seed}", loader(path))
                r.update(arch=arch, snapshot=lab, seed=seed, checkpoint=str(path))
                rows.append(r)
                seed_rows.append(r)
            groups.append((f"{arch} @ {lab}", seed_rows))

    for f in sorted(BC_DIR.glob("bc_*/bc_*_w*.*")):
        if f.suffix not in (".pt", ".zip"):
            continue
        act = load_mappo_policy(f) if f.suffix == ".pt" else \
            (lambda o, m=PPO.load(str(f)): m.predict(o, deterministic=True)[0])
        r = e6.run_policy(env, f"BC {f.stem}", act)
        r.update(arch="BC", checkpoint=str(f))
        rows.append(r)

    # ---- Step 3: across-seed aggregation and paired tests ----
    agg = []
    print(f"\n  {'group':22s} {'seeds':>5}  {'mean':>6}  {'t-CI over seeds':>17}  "
          f"{'2-level boot CI':>17}  {'coll':>5}  {'vs null':>22}  {'vs hex':>22}")
    for name, srows in groups:
        if not srows:
            continue
        F = np.array([r["hit_flags"] for r in srows])
        rates = F.mean(axis=1)
        per_ep = F.mean(axis=0)
        vs_null = e6.paired_bootstrap(per_ep, null_flags)
        vs_hex = e6.paired_bootstrap(per_ep, hex_flags)
        a = {"group": name, "n_seeds": len(srows), "seeds": [r["seed"] for r in srows],
             "per_seed_hit_rate": rates.tolist(), "mean_hit_rate": float(rates.mean()),
             "sd_over_seeds": float(rates.std(ddof=1)) if len(rates) > 1 else float("nan"),
             "t_ci95_over_seeds": t_interval(rates), "two_level_boot_ci95": two_level_bootstrap(F),
             "mean_collision_rate": float(np.mean([r["collision_rate"] for r in srows])),
             "paired_vs_null": vs_null, "paired_vs_hex": vs_hex,
             "seeds_beating_null": int((rates > null_flags.mean()).sum())}
        agg.append(a)
        print(f"  {name:22s} {len(srows):5d}  {a['mean_hit_rate']:6.3f}  "
              f"[{a['t_ci95_over_seeds'][0]:.3f}, {a['t_ci95_over_seeds'][1]:.3f}]  "
              f"[{a['two_level_boot_ci95'][0]:.3f}, {a['two_level_boot_ci95'][1]:.3f}]  "
              f"{a['mean_collision_rate']:5.2f}  "
              f"{vs_null['mean_difference']:+.3f} [{vs_null['ci95'][0]:+.3f},{vs_null['ci95'][1]:+.3f}]  "
              f"{vs_hex['mean_difference']:+.3f} [{vs_hex['ci95'][0]:+.3f},{vs_hex['ci95'][1]:+.3f}]")

    csv_path = OUT / "e10_policy_comparison_v2_rows.csv"
    with open(csv_path, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "arch", "snapshot", "seed", "hit_rate", "ci_lo", "ci_hi",
                    "collision_rate", "mean_reward", "checkpoint"])
        for r in rows:
            w.writerow([r["policy"], r.get("arch", ""), r.get("snapshot", ""), r.get("seed", ""),
                        r["hit_rate"], *r["hit_rate_ci95"], r["collision_rate"], r["mean_reward"],
                        r.get("checkpoint", "")])
    csv_agg = OUT / "e10_policy_comparison_v2_groups.csv"
    with open(csv_agg, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n_seeds", "mean_hit_rate", "sd", "t_lo", "t_hi", "boot_lo", "boot_hi",
                    "mean_collision_rate", "diff_vs_null", "vs_null_lo", "vs_null_hi",
                    "diff_vs_hex", "vs_hex_lo", "vs_hex_hi", "seeds_beating_null"])
        for a in agg:
            w.writerow([a["group"], a["n_seeds"], a["mean_hit_rate"], a["sd_over_seeds"],
                        *a["t_ci95_over_seeds"], *a["two_level_boot_ci95"], a["mean_collision_rate"],
                        a["paired_vs_null"]["mean_difference"], *a["paired_vs_null"]["ci95"],
                        a["paired_vs_hex"]["mean_difference"], *a["paired_vs_hex"]["ci95"],
                        a["seeds_beating_null"]])
    print(f"  -> wrote {csv_path.name}, {csv_agg.name}")

    dump("e10_policy_comparison_v2", {
        "episodes": N_EPISODES, "seed0": SEED0, "harness_check": check, "harness_ok": harness_ok,
        "policies": rows, "groups": agg,
    })


if __name__ == "__main__":
    main()
