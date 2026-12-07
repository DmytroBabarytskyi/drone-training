"""E2 - the mesh sizing law, checked against exact numerical coverage.

Research notes S3 give N ~ (m*sigma)^2 / r^2, i.e. "tile the disc of radius
m*sigma with non-overlapping lethal discs". That is an area ratio, and it
silently assumes the discs tile the plane perfectly. They do not: the densest
packing of equal circles covers only eta = pi/(2*sqrt(3)) = 0.9069 of the
plane, so an area-ratio count is optimistic by construction.

This experiment (a) measures the true coverage probability of a hex-packed
mesh by Monte Carlo against the actual lattice generator used in flight,
(b) tests a refined closed form that carries the packing density, and
(c) checks that the exponent on sigma/r really is 2.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from common import OUT, dump
from dronesim.ml.swarm.analytic_policy import hex_lattice_slots

RNG = np.random.default_rng(20260922)
ETA = np.pi / (2.0 * np.sqrt(3.0))       # 0.9069, densest circle packing (Thue)
THETA = 2.0 * np.pi / np.sqrt(27.0)      # 1.2092, thinnest covering (Kershner 1939)
N_TRIALS = 200_000


def coverage_mc(n_drones: int, sigma: float, r: float, n_trials: int = N_TRIALS) -> float:
    """P(target lands within r of some drone), target ~ N(0, sigma^2 I_2).

    Uses the production hex lattice with touching, non-overlapping kill discs,
    centred on the mode of the target distribution - the best a static mesh of
    this size can do against a radially symmetric prediction error.
    """
    slots = hex_lattice_slots(n_drones, spacing=2.0 * r, centre=np.zeros(2))
    hits = 0
    # Chunked so that the (trials x slots) distance matrix stays in cache.
    chunk = 20_000
    done = 0
    while done < n_trials:
        m = min(chunk, n_trials - done)
        targets = RNG.normal(0.0, sigma, size=(m, 2))
        d = np.linalg.norm(targets[:, None, :] - slots[None, :, :], axis=-1)
        hits += int(np.sum(d.min(axis=1) <= r))
        done += m
    return hits / n_trials


def coverage_closed_form(n_drones: int, sigma: float, r: float) -> float:
    """Refined analytic coverage.

    N touching discs of radius r occupy a roughly circular region of area
    N*pi*r^2/eta, i.e. out to radius rho = r*sqrt(N/eta). Within that region a
    fraction eta of the area is lethal, and the enclosed Gaussian mass is
    1 - exp(-rho^2 / (2 sigma^2)). Hence

        p(N) = eta * (1 - exp(-N r^2 / (2 eta sigma^2)))

    which inverts to N(p) = -(2 eta sigma^2 / r^2) * ln(1 - p/eta).
    """
    rho2 = (r**2) * n_drones / ETA
    return ETA * (1.0 - np.exp(-rho2 / (2.0 * sigma**2)))


def n_required(p: float, sigma: float, r: float) -> float:
    """Units needed for coverage p, in the packing regime (separation >= 2r)."""
    if p >= ETA:
        return float("inf")
    return -(2.0 * ETA * sigma**2 / r**2) * np.log(1.0 - p / ETA)


def coverage_closed_form_covering(n_drones: float, sigma: float, r: float) -> float:
    """Coverage when discs MAY overlap, i.e. the covering regime.

    If the platform tolerates a separation below 2r the discs need not be
    disjoint, and the governing constant becomes the thinnest covering density
    theta = 2*pi/sqrt(27) = 1.2092 (Kershner 1939) instead of the densest
    packing density eta. N discs can then completely cover a region of area
    N*pi*r^2/theta, so

        p(N) = 1 - exp(-N r^2 / (2 theta sigma^2))

    with no leading eta: the covered region has no gaps, so p -> 1 and the
    packing ceiling does not exist. Overlap wastes area, which is why theta > 1
    and why this loses to packing at small N - but it wins once the target
    coverage is high enough that the gaps in a pack matter more than the
    overlap does.
    """
    rho2 = (r**2) * n_drones / THETA
    return 1.0 - np.exp(-rho2 / (2.0 * sigma**2))


def n_required_covering(p: float, sigma: float, r: float) -> float:
    if p >= 1.0:
        return float("inf")
    return -(2.0 * THETA * sigma**2 / r**2) * np.log(1.0 - p)


def main() -> None:
    print("E2: mesh sizing law")
    print(f"  packing density eta = {ETA:.4f}")

    sigma, r = 9.25, 2.0
    print(f"\n  coverage vs N   (sigma={sigma} m, r={r} m)")
    print(f"  {'N':>4}  {'MC':>7}  {'closed form':>11}  {'abs err':>8}")
    curve = []
    for n in (1, 3, 5, 9, 15, 25, 40, 60, 90, 130):
        mc = coverage_mc(n, sigma, r)
        cf = coverage_closed_form(n, sigma, r)
        curve.append({"n": n, "mc": mc, "closed_form": cf, "abs_err": abs(mc - cf)})
        print(f"  {n:4d}  {mc:7.4f}  {cf:11.4f}  {abs(mc-cf):8.4f}")
    worst_cf = max(c["abs_err"] for c in curve)
    print(f"  worst absolute error of closed form: {worst_cf:.4f}")

    # The notes' rule, audited. N = (m sigma)^2 / r^2 is supposed to deliver the
    # Gaussian mass enclosed at m sigma; measure what it actually delivers.
    print(f"\n  audit of the area-ratio rule N = (m*sigma)^2/r^2")
    print(f"  {'m':>4}  {'N rule':>7}  {'claimed':>8}  {'actual':>8}  {'shortfall':>10}  {'N needed':>9}")
    audit = []
    for m in (1.0, 1.5, 2.0, 2.5):
        n_rule = int(np.ceil((m * sigma) ** 2 / r**2))
        claimed = 1.0 - np.exp(-(m**2) / 2.0)
        actual = coverage_mc(n_rule, sigma, r)
        # No clipping. A target at or above eta is unreachable in the packing
        # regime at ANY N, and reporting the count for eta - epsilon instead
        # would silently contradict the very point the row demonstrates.
        needed = n_required(claimed, sigma, r)
        audit.append({"m": m, "n_rule": n_rule, "claimed": claimed, "actual": actual,
                      "shortfall": claimed - actual, "n_needed": needed,
                      "attainable_packing": bool(np.isfinite(needed)),
                      "inflation": (needed / n_rule) if np.isfinite(needed) else None,
                      "n_needed_covering": n_required_covering(claimed, sigma, r)})
        shown = f"{needed:9.1f}" if np.isfinite(needed) else f"{'unreachable':>9}"
        print(f"  {m:4.1f}  {n_rule:7d}  {claimed:8.4f}  {actual:8.4f}  "
              f"{claimed-actual:10.4f}  {shown}")

    # Exponent. Fitting N(p) from the closed form against sigma/r would be
    # circular - (2) makes the exponent exactly 2 by construction, so such a
    # fit validates nothing. The empirical version inverts MONTE CARLO
    # measurements instead: for each (sigma, r), search for the smallest N
    # whose MEASURED coverage reaches the target, then fit those counts.
    print(f"\n  exponent check: N(p=0.7) from Monte Carlo, vs sigma/r")
    print(f"  (the closed form gives exactly 2 by construction; this does not)")

    def n_measured(p: float, sig: float, rr: float, hi: int = 3000) -> float | None:
        lo = 1
        if coverage_mc(hi, sig, rr, n_trials=20_000) < p:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if coverage_mc(mid, sig, rr, n_trials=20_000) >= p:
                hi = mid
            else:
                lo = mid + 1
        return float(lo)

    ratios, needs, predicted = [], [], []
    for sig, rr in [(3.0, 2.0), (4.6, 2.0), (6.6, 2.0), (9.25, 2.0),
                    (6.6, 3.0), (9.25, 3.0), (14.0, 3.0), (20.0, 5.0)]:
        got = n_measured(0.70, sig, rr)
        if got is None:
            continue
        ratios.append(sig / rr)
        needs.append(got)
        predicted.append(n_required(0.70, sig, rr))
        print(f"    sigma/r={sig/rr:5.2f}  MC N={got:6.0f}  closed form={predicted[-1]:6.1f}")
    slope, intercept = np.polyfit(np.log(ratios), np.log(needs), 1)
    rel = [abs(a - b) / b for a, b in zip(needs, predicted)]
    print(f"  fitted exponent (from MC) = {slope:.4f}  (closed form: exactly 2)")
    print(f"  MC vs closed-form counts agree to {max(rel)*100:.1f}% worst case")

    # Packing is not the only regime. If the platform tolerates separation
    # below 2r, discs may overlap and the governing constant is Kershner's
    # thinnest-covering density instead. Locate where that becomes the better
    # arrangement.
    print(f"\n  packing vs covering  (eta={ETA:.4f}, theta={THETA:.4f})")
    print(f"  {'N':>6}  {'packing':>9}  {'covering':>9}  winner")
    regimes = []
    for n in (5, 15, 25, 43, 60, 86, 130, 200, 400):
        pk = coverage_closed_form(n, sigma, r)
        cv = coverage_closed_form_covering(n, sigma, r)
        regimes.append({"n": n, "packing": pk, "covering": cv})
        print(f"  {n:6d}  {pk:9.4f}  {cv:9.4f}  {'packing' if pk > cv else 'COVERING'}")

    f = lambda u: ETA * (1 - np.exp(-u / ETA)) - (1 - np.exp(-u / THETA))
    u_star = float(brentq(f, 0.5, 5.0))
    p_star = ETA * (1 - np.exp(-u_star / ETA))
    print(f"  crossover at coverage p = {p_star:.4f}")
    print(f"  -> below it packing wins and the eta ceiling binds;")
    print(f"     above it overlap wins and there is no ceiling at all.")

    dump("e2_sizing_law", {
        "eta": ETA, "sigma_m": sigma, "r_m": r, "n_trials": N_TRIALS,
        "coverage_curve": curve, "worst_closed_form_abs_err": worst_cf,
        "theta_covering": THETA,
        "area_ratio_audit": audit,
        "fitted_exponent_mc": float(slope),
        "exponent_mc_points": [{"sigma_over_r": a, "n_mc": b, "n_closed_form": c}
                               for a, b, c in zip(ratios, needs, predicted)],
        "regimes": regimes,
        "packing_covering_crossover_p": p_star,
        "n_required_examples": {
            f"p={p}": {f"sigma={s},r={rr}": n_required(p, s, rr)
                       for s, rr in [(4.6, 3.0), (9.25, 2.0), (9.43, 3.0), (4.60, 3.0)]}
            for p in (0.5, 0.7, 0.8, 0.86)
        },
    })


if __name__ == "__main__":
    main()
