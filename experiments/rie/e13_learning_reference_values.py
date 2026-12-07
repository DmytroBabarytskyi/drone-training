"""E13 - reference values for the learning scenario (replaces the "applicable ceiling").

Scenario (E6/E10 YAML environment): N = 25 agents, hit radius r = 3 m, mean prediction
sigma = 4.573 m (E6 record), crossing inside the reachable sector in every episode.

Three numbers, with different logical status:
  (a) UPPER BOUND   p <= p_reach * (1 - exp(-z)),  z = N r^2 / (2 sigma^2).
      Valid for ANY arrangement, overlap included (area(U) <= N pi r^2 and the centred
      disc maximises Gaussian mass among sets of equal area: bathtub principle).
      Combined with reachability as in the paper's feasibility-ceiling definition
      (product of the reachable fraction and the coverage value).
  (b) BEST FOUND   best overlapping arrangement from the E11 multi-start optimiser
      (exact union mass).  Not a proven optimum, a lower bound on the optimum.
  (c) APPROXIMATION  covering law 1 - exp(-z/theta2), theta2 = 2 pi/sqrt(27)
      (the former "applicable ceiling" 0.988).  Neither a bound nor best-found.
The prediction sigma differs between the 100 test scenarios (2.6-8.0 m), and the hit rate
is an average over them, so every reference value is computed PER EPISODE (at that
episode's sigma, seeds 3000-3099) and averaged: this is the primary value.  The plug-in
value at the mean sigma (the convention of the previous "applicable ceiling" 0.988) is
reported as well.  Also reported: packing law (eq. p2), best packing found (E9/E11).

Outputs: experiments/rie/out/e13/reference_values.json, out/e13/policy_fractions.csv
Run: python experiments/rie/e13_learning_reference_values.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
ROOT = HERE   # experiments/rie
OUT = ROOT / "out" / "e13"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

import e11_overlap_vs_classical as e11  # noqa: E402

N, R_HIT = 25, 3.0
E6 = json.loads((ROOT / "out" / "e6_policy_comparison.json").read_text(encoding="utf8"))
SIGMA = E6["feasibility_ceiling"]["mean_sigma_m"]
P_REACH = E6["feasibility_ceiling"]["p_reach"]
P_PACK_LAW = E6["feasibility_ceiling"]["p_cover_packing"]
KAPPA = SIGMA / R_HIT
SEED = 20261207


def per_episode_sigma():
    """sigma of each of the 100 test scenarios (seeds 3000-3099), via the E6 environment."""
    from e6_policy_comparison import build_env, SEED0, N_EPISODES
    env = build_env()
    s = []
    for i in range(N_EPISODES):
        env.reset(seed=SEED0 + i)
        s.append(env._confidence_radius / np.sqrt(2.0))
    return np.array(s)


def main():
    z = N * R_HIT ** 2 / (2.0 * SIGMA ** 2)
    bound = 1.0 - np.exp(-z)
    cov = float(e11.p_cov(N, KAPPA))
    res = e11.job((KAPPA, N, SEED))
    best = float(res["best_overlap"])
    out = dict(N=N, r=R_HIT, sigma_mean=SIGMA, kappa=KAPPA, p_reach=P_REACH, z=float(z),
               bound_equal_area=float(bound), ref_a_upper_bound=float(P_REACH * bound),
               ref_b_best_found_overlap=P_REACH * best, best_found_label=res["best_label"],
               best_found_n_starts=res["n_starts"], best_found_spread_top3=res["spread_top3"],
               best_found_best_start_value=res["best_start_value"],
               ref_c_covering_law=P_REACH * cov, covering_law_old_ceiling=P_REACH * cov,
               packing_law=float(P_PACK_LAW), best_packing_found=float(res["best_packing"]),
               best_packing_label=res["packing_label"], nn_median_in_r=res["nn_median"],
               nn_min_in_r=res["nn_min"], seed=SEED)
    sig = per_episode_sigma()
    zz = N * R_HIT ** 2 / (2.0 * sig ** 2)
    out["plug_in_at_mean_sigma"] = dict(upper_bound=out.pop("ref_a_upper_bound"),
                                        best_found=out.pop("ref_b_best_found_overlap"),
                                        covering_law=out.pop("ref_c_covering_law"),
                                        packing_law=out.pop("packing_law"),
                                        best_packing_found=out.pop("best_packing_found"))
    out.pop("covering_law_old_ceiling")
    out["sigma_episode_min_max"] = [float(sig.min()), float(sig.max())]
    jobs = [(float(s / R_HIT), N, SEED + 7 * i) for i, s in enumerate(sig)]
    with Pool(min(8, len(jobs))) as pool:
        rr = pool.map(e11.job, jobs)
    ep = dict(
        upper_bound=P_REACH * float(np.mean(1.0 - np.exp(-zz))),
        best_found=P_REACH * float(np.mean([r["best_overlap"] for r in rr])),
        covering_law=P_REACH * float(np.mean(1.0 - np.exp(-zz / e11.THETA2))),
        packing_law=P_REACH * float(np.mean([e11.p_pack(N, s / R_HIT) for s in sig])),
        best_packing_found=P_REACH * float(np.mean([r["best_packing"] for r in rr])))
    ep["bound_violations"] = int(sum(r["best_overlap"] > r["bound"] + 1e-9 for r in rr))
    ep["max_spread_top3"] = float(max(r["spread_top3"] for r in rr))
    ep["min_best_minus_best_start"] = float(min(r["best_overlap"] - r["best_start_value"] for r in rr))
    out["per_episode_mean"] = ep
    (OUT / "reference_values.json").write_text(json.dumps(out, indent=2), encoding="utf8")

    groups = {}
    with open(ROOT / "out" / "e10_policy_comparison_v2_groups.csv", encoding="utf8") as f:
        for row in csv.DictReader(f):
            groups[row["group"]] = float(row["mean_hit_rate"])
    refs = {"null": 0.14, "analytic hex": 0.84, "analytic hex + repulsion": 0.79}
    refs.update(groups)
    a, b = ep["upper_bound"], ep["best_found"]
    with open(OUT / "policy_fractions.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "hit_rate", "frac_of_a_upper_bound", "frac_of_b_best_found"])
        for k, v in refs.items():
            w.writerow([k, f"{v:.3f}", f"{v / a:.4f}", f"{v / b:.4f}"])
    print(json.dumps(out, indent=2))
    for k, v in refs.items():
        print(f"{k:28s} {v:.3f}  {v / a:6.1%} of (a)  {v / b:6.1%} of (b)")

def learning_curve_figure():
    """Redraw the validation learning curves (W3b final runs) as a two-panel figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    src = HERE.parents[1] / "kaggle" / "w3b_results" / "final_val_curves.csv"
    rows = list(csv.DictReader(open(src, encoding="utf8")))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, arch, title, col in ((axes[0], "ppo", "(a) centralised PPO", "tab:blue"),
                                 (axes[1], "mappo", "(b) MAPPO", "tab:orange")):
        runs = {}
        for r in rows:
            if r["arch"] == arch:
                runs.setdefault(r["run"], []).append((int(r["timesteps"]) / 1e6, float(r["val_hit"])))
        grid = None
        for name, pts in sorted(runs.items()):
            pts.sort()
            ax.plot(*zip(*pts), color=col, alpha=0.3, lw=0.8)
        ts = sorted({t for pts in runs.values() for t, _ in pts})
        mean = [np.mean([v for pts in runs.values() for t, v in pts if abs(t - tt) < 1e-9]) for tt in ts]
        ax.plot(ts, mean, color=col, lw=2.0, label=f"mean of {len(runs)} seeds")
        ax.axhline(0.185, color="gray", ls="--", lw=1.0, label="null")
        ax.axhline(0.815, color="green", ls="--", lw=1.0, label="analytic hex")
        ax.axvline(0.401408, color="k", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("environment steps (M)", fontsize=8)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("validation hit rate", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "submission_RiE" / "figs" / f"fig9_learning_curves.{ext}", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
    learning_curve_figure()


