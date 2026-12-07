"""Figures for the paper. Reads the JSON written by E1-E5; runs nothing itself."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import FIGS, OUT

plt.rcParams.update({
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"  -> figs/{name}.png")


def legend(ax, loc: str = "best", *, fontsize: float = 7.0, ncol: int = 1) -> None:
    """Legend with an opaque backing, so an unavoidable overlap stays readable.

    Matplotlib's default legend is transparent, which lets curves run through
    the labels. Every legend in this paper sits on white with no border.
    """
    ax.legend(loc=loc, fontsize=fontsize, ncol=ncol, frameon=True,
              framealpha=0.92, edgecolor="none", facecolor="white",
              borderpad=0.4, handlelength=1.6, labelspacing=0.35)


def headroom(ax, factor: float = 1.0, top_frac: float = 0.22) -> None:
    """Open space above the data so a top-anchored legend does not sit on it.

    On a log axis the extra room has to be multiplicative, so `factor` scales
    the upper limit directly; on a linear axis `top_frac` adds a fraction of
    the current span.
    """
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log":
        ax.set_ylim(lo, hi * (factor if factor > 1.0 else 6.0))
    else:
        ax.set_ylim(lo, hi + top_frac * (hi - lo))


def fig1_uncertainty() -> None:
    """Closed form against Monte Carlo, and against the heuristic it replaced."""
    d = load("e1_crossing_uncertainty")
    sweep = d["sweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    cf = np.array([s["closed_form_R_m"] for s in sweep])
    mc = np.array([s["mc_rms_m"] for s in sweep])
    n_fixes = np.array([s["n_fixes"] for s in sweep])

    for n in sorted(set(n_fixes)):
        m = n_fixes == n
        ax1.scatter(mc[m], cf[m], s=26, label=f"$n={n}$")
    lim = [0, max(cf.max(), mc.max()) * 1.08]
    ax1.plot(lim, lim, "k--", lw=0.8, zorder=0)
    ax1.set_xlim(lim); ax1.set_ylim(lim)
    ax1.set_xlabel("Monte Carlo RMS radial error (m)")
    ax1.set_ylabel("Closed-form $R$ (m)")
    ax1.set_title("(a) prediction vs measurement")
    headroom(ax1)
    legend(ax1, "upper left")

    for n in sorted(set(n_fixes)):
        m = n_fixes == n
        t = np.array([s["t_c_s"] for s in sweep])[m]
        order = np.argsort(t)
        ax2.plot(t[order], mc[m][order], "o-", ms=3, lw=1.1, label=f"$n={n}$")
    heur = np.array([s["heuristic_m"] for s in sweep])
    t_all = np.array([s["t_c_s"] for s in sweep])
    for n in sorted(set(n_fixes)):
        m = n_fixes == n
        order = np.argsort(t_all[m])
        ax2.plot(t_all[m][order], heur[m][order], ":", lw=1.0, color="gray")
    ax2.set_xlabel("lead time $t_c$ (s)")
    ax2.set_ylabel("radial uncertainty (m)")
    ax2.set_title("(b) growth with lead time")
    # Curves fan out to the right, so the free space is top-left. The legend
    # goes there in two columns and the annotation sits below it.
    headroom(ax2, top_frac=0.20)
    legend(ax2, "upper left", ncol=2)
    ax2.text(0.05, 0.70, "dotted: prior heuristic", transform=ax2.transAxes,
             fontsize=7, color="gray", va="top")
    save(fig, "fig1_uncertainty")


def fig2_coverage() -> None:
    """Coverage vs mesh size, the packing ceiling, and the area-ratio error."""
    d = load("e2_sizing_law")
    eta = d["eta"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    n = np.array([c["n"] for c in d["coverage_curve"]])
    mc = np.array([c["mc"] for c in d["coverage_curve"]])
    cf = np.array([c["closed_form"] for c in d["coverage_curve"]])
    ax1.plot(n, mc, "o", ms=4, label="Monte Carlo")
    ax1.plot(n, cf, "-", lw=1.2, label="closed form")
    ax1.axhline(eta, color="crimson", ls="--", lw=1.0)
    ax1.text(n.max() * 0.45, eta + 0.015, rf"packing ceiling $\eta={eta:.4f}$",
             color="crimson", fontsize=7)
    ax1.set_xlabel("mesh size $N$")
    ax1.set_ylabel("coverage probability")
    ax1.set_ylim(0, 1.0)
    ax1.set_title(r"(a) coverage vs $N$  ($\sigma/r=4.6$)")
    legend(ax1, "lower right")

    audit = d["area_ratio_audit"]
    m = np.arange(len(audit))
    claimed = [a["claimed"] for a in audit]
    actual = [a["actual"] for a in audit]
    ax2.bar(m - 0.19, claimed, 0.38, label="claimed by area ratio")
    ax2.bar(m + 0.19, actual, 0.38, label="actually delivered")
    ax2.axhline(eta, color="crimson", ls="--", lw=1.0)
    ax2.set_xticks(m)
    ax2.set_xticklabels([f"$m={a['m']}$\n$N={a['n_rule']}$" for a in audit], fontsize=7)
    ax2.set_ylabel("coverage probability")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("(b) the area-ratio rule, audited")
    legend(ax2, "upper left")
    save(fig, "fig2_coverage")


def fig3_volume() -> None:
    """Planar vs volumetric sizing."""
    d2, d4 = load("e2_sizing_law"), load("e4_packing_3d")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))

    n4 = np.array([c["n"] for c in d4["coverage_curve"]])
    ax.plot(n4, [c["mc"] for c in d4["coverage_curve"]], "s", ms=4, label="volume, MC")
    ax.plot(n4, [c["closed_form"] for c in d4["coverage_curve"]], "-", lw=1.2,
            label="volume, closed form")
    n2 = np.array([c["n"] for c in d2["coverage_curve"]])
    ax.plot(n2, [c["closed_form"] for c in d2["coverage_curve"]], "--", lw=1.2,
            label="plane, closed form")
    ax.axhline(d4["eta_3"], color="crimson", ls=":", lw=1.0)
    ax.axhline(d2["eta"], color="darkorange", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("mesh size $N$")
    ax.set_ylabel("coverage probability")
    ax.set_ylim(0, 1.0)
    ax.set_title(r"exponent 2 vs 3 in $\sigma/r$")
    legend(ax, "upper left")
    save(fig, "fig3_volume")


def fig4_commit_window() -> None:
    """The commit-time squeeze and the empty window."""
    d = load("e5_commit_time")
    rows = d["sweep"]
    T = np.array([r["T_s"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax1.plot(T, [r["sigma_sensor_m"] for r in rows], "-", lw=1.3, label="sensor noise")
    ax1.plot(T, [r["sigma_manoeuvre_m"] for r in rows], "-", lw=1.3, label="manoeuvre")
    ax1.plot(T, [r["sigma_m"] for r in rows], "k--", lw=1.1, label="total $\\sigma$")
    ax1.set_yscale("log")
    ax1.set_xlabel("commit time $T$ before crossing (s)")
    ax1.set_ylabel("per-axis uncertainty (m)")
    ax1.set_title("(a) what dominates the budget")
    headroom(ax1)
    legend(ax1, "upper left")

    need = np.array([r["required_transit_m"] for r in rows])
    need_t = np.array([r["required_transit_typical_m"] for r in rows])
    have = np.array([r["available_reach_m"] for r in rows])
    ax2.plot(T, need, "-", lw=1.3, color="crimson", label="transit needed (worst assigned)")
    ax2.plot(T, need_t, ":", lw=1.2, color="crimson", label="transit needed (typical)")
    ax2.plot(T, have, "-", lw=1.3, color="seagreen", label="reach available")
    ax2.fill_between(T, need, have, where=have >= need, color="seagreen", alpha=0.15)
    ax2.set_yscale("log")
    ax2.set_xlabel("commit time $T$ before crossing (s)")
    ax2.set_ylabel("distance (m)")
    ax2.set_title("(b) the window is empty")
    headroom(ax2, factor=4.0)
    legend(ax2, "upper left")
    save(fig, "fig4_commit_window")


def fig5_strategies() -> None:
    """Placement strategies at fixed budget, relative to hex packing."""
    d = load("e7_packing_strategies")
    counts = d["counts"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # Colours pinned per strategy: panel (b) omits the hex row, so relying on
    # the default cycle would give the same strategy different colours in the
    # two panels.
    palette = {
        "hex lattice": "#1f77b4",
        "sunflower spiral": "#ff7f0e",
        "square lattice": "#2ca02c",
        "Lloyd / CVT": "#d62728",
        "random, non-overlapping": "#9467bd",
    }

    for row in d["strategies"]:
        is_hex = row["strategy"] == "hex lattice"
        ax1.plot(counts, row["coverage"], "o-" if is_hex else "s--", ms=4,
                 lw=1.8 if is_hex else 1.1, color=palette[row["strategy"]],
                 label=row["strategy"])
    ax1.set_xlabel("mesh size $N$")
    ax1.set_ylabel("coverage probability")
    ax1.set_title("(a) absolute coverage")
    headroom(ax1)
    legend(ax1, "upper left", fontsize=6.5)

    for row in d["strategies"]:
        if "relative_to_hex" not in row:
            continue
        ax2.plot(counts, row["relative_to_hex"], "s--", ms=4, lw=1.1,
                 color=palette[row["strategy"]], label=row["strategy"])
    ax2.axhline(1.0, color="k", lw=1.0)
    ax2.set_xlabel("mesh size $N$")
    ax2.set_ylabel("coverage relative to hex")
    ax2.set_ylim(0.4, 1.08)
    ax2.set_title("(b) relative to hexagonal packing")
    legend(ax2, "lower right", fontsize=6.5)
    save(fig, "fig5_strategies")


def fig6_robustness() -> None:
    """What a wrong error model costs, at a mesh sized for the Gaussian."""
    d = load("e8_error_model_robustness")
    cases = d["cases"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    labels = [c["model"] for c in cases]
    delivered = [c["delivered"] for c in cases]
    colours = ["0.45" if c["kind"] != "biased" else "crimson" for c in cases]
    y = np.arange(len(cases))
    ax1.barh(y, delivered, color=colours)
    ax1.axvline(d["target"], color="seagreen", ls="--", lw=1.2)
    ax1.text(d["target"] + 0.01, len(cases) - 0.4, "target", color="seagreen", fontsize=7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("coverage actually delivered")
    ax1.set_title(f"(a) at $N={d['n_used']}$, sized for a Gaussian")

    need = [c["n_for_target"] if c["n_for_target"] else np.nan for c in cases]
    ax2.barh(y, need, color=colours)
    ax2.axvline(d["n_used"], color="seagreen", ls="--", lw=1.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()  # match panel (a); without this the rows read backwards
    ax2.set_xlabel("units needed to reach the target")
    ax2.set_title("(b) cost of the departure")
    save(fig, "fig6_robustness")


def main() -> None:
    print("figures:")
    fig1_uncertainty()
    fig2_coverage()
    fig3_volume()
    fig4_commit_window()
    fig5_strategies()
    fig6_robustness()


if __name__ == "__main__":
    main()
