"""E12 - regenerate two figures with corrected labels; runs no experiment.

* Fig. 2 (coverage vs N): same data (out/e2_sizing_law.json) and plotting code as
  figures.fig2_coverage, but the eta_2 line is labelled "packing asymptote" instead of
  "packing ceiling" (eta_2 is the limit of the optimum, not an upper bound; see Sec. V-E).
* E9 figure: same data (out/e9/table_2d.csv, table_3d.csv) and plotting code as
  e9_finite_packing_optimum.make_figure, with the axis relabelled kappa = sigma/r
  (the manuscript uses s for the minimum separation).

Writes new files only: submission_RiE/figs/fig2_coverage_v2.{png,pdf} and
submission_RiE/figs/fig7_finite_optimum_v2.pdf (+ .png).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures as F  # noqa: E402  (sets the same rcParams as the original figures)

ROOT = HERE   # experiments/rie
DEST = ROOT / "out" / "figs"
DEST.mkdir(parents=True, exist_ok=True)
ETA2 = np.pi / np.sqrt(12.0)
ETA3 = np.pi / np.sqrt(18.0)


def fig2_coverage_v2() -> None:
    d = F.load("e2_sizing_law")
    eta = d["eta"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    n = np.array([c["n"] for c in d["coverage_curve"]])
    mc = np.array([c["mc"] for c in d["coverage_curve"]])
    cf = np.array([c["closed_form"] for c in d["coverage_curve"]])
    ax1.plot(n, mc, "o", ms=4, label="Monte Carlo")
    ax1.plot(n, cf, "-", lw=1.2, label="closed form")
    ax1.axhline(eta, color="crimson", ls="--", lw=1.0)
    ax1.text(n.max() * 0.45, eta + 0.015, rf"packing asymptote $\eta_2={eta:.4f}$",
             color="crimson", fontsize=7)
    ax1.set_xlabel("mesh size $N$")
    ax1.set_ylabel("coverage probability")
    ax1.set_ylim(0, 1.0)
    ax1.set_title(r"(a) coverage vs $N$  ($\kappa=\sigma/r=4.6$)")
    F.legend(ax1, "lower right")

    audit = d["area_ratio_audit"]
    m = np.arange(len(audit))
    ax2.bar(m - 0.19, [a["claimed"] for a in audit], 0.38, label="claimed by area ratio")
    ax2.bar(m + 0.19, [a["actual"] for a in audit], 0.38, label="actually delivered")
    ax2.axhline(eta, color="crimson", ls="--", lw=1.0)
    ax2.set_xticks(m)
    ax2.set_xticklabels([f"$m={a['m']}$\n$N={a['n_rule']}$" for a in audit], fontsize=7)
    ax2.set_ylabel("coverage probability")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("(b) the area-ratio rule, audited")
    F.legend(ax2, "upper left")
    for ext in ("png", "pdf"):
        fig.savefig(DEST / f"fig2_coverage_v2.{ext}")
    plt.close(fig)


def fig7_finite_optimum_v2() -> None:
    rows = {}
    for dim in (2, 3):
        with open(ROOT / "out" / "e9" / f"table_{dim}d.csv") as fh:
            rows[dim] = [{k: (float(v) if k in ("s", "a", "b", "c") else v) for k, v in r.items()}
                         for r in csv.DictReader(fh)]
    with plt.rc_context({"axes.grid": False, "font.size": 10, "savefig.bbox": "standard"}):
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col",
                               gridspec_kw=dict(height_ratios=[2, 1.2]))
        for col, dim in enumerate((2, 3)):
            R = rows[dim]; eta = ETA2 if dim == 2 else ETA3
            s = np.array([r["s"] for r in R])
            a = np.array([r["a"] for r in R]); b = np.array([r["b"] for r in R])
            c = np.array([r["c"] for r in R])
            A = ax[0, col]
            A.plot(s, a, "o-", color="#9a9a9a", label="(a) single centred " + ("disc" if dim == 2 else "ball"))
            A.plot(s, b, "s-", color="#3b6fb6", label="(b) best " + ("hex" if dim == 2 else "FCC/HCP") + " lattice offset")
            A.plot(s, c, "^-", color="#d0582a", ms=5, label="(c) best found (optimised)")
            A.axhline(eta, color="k", ls="--", lw=1, label=f"$\\eta_{dim}$ = {eta:.5f}")
            A.set_xscale("log"); A.set_ylim(min(eta - 0.15, 0.55), 1.005)
            A.set_title(f"{dim}D: max Gaussian mass of non-overlapping {'discs' if dim == 2 else 'balls'}")
            A.set_ylabel("covered probability mass"); A.legend(fontsize=8, loc="lower left")
            A.grid(alpha=0.3, which="both")
            B = ax[1, col]
            B.plot(s, b - eta, "s-", color="#3b6fb6", label="(b) − η")
            B.plot(s, c - eta, "^-", color="#d0582a", ms=5, label="(c) − η")
            B.axhline(0, color="k", lw=1); B.axhline(1e-3, color="k", lw=0.7, ls=":")
            B.set_yscale("symlog", linthresh=1e-4); B.set_xscale("log")
            B.set_xlabel(r"$\kappa = \sigma / r$ (log)"); B.set_ylabel("excess over η"); B.legend(fontsize=8)
            B.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(DEST / "fig7_finite_optimum_v2.pdf")
        fig.savefig(DEST / "fig7_finite_optimum_v2.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    fig2_coverage_v2()
    fig7_finite_optimum_v2()
    print("wrote", DEST / "fig2_coverage_v2.png", DEST / "fig7_finite_optimum_v2.pdf")
