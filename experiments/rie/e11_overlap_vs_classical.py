"""E11 - overlapping (covering) regime: best arrangements vs classical closed forms.

Problem: N closed discs of radius r (= 1 here), centres free (overlap allowed),
maximise the Gaussian mass of the union under N(0, kappa^2 I_2), kappa = sigma/r.

Compared, for kappa in {1, 2, 3, 4.6, 6} and N up to coverage >= 0.99:
  (i)   manuscript covering law  p_cov = 1 - exp(-z/theta2),  theta2 = 2 pi/sqrt(27)
  (ii)  classical confetti approximations (Washburn, Notes on Firing Theory, 2002,
        Sec. 3.2; after Morse & Kimball):
          SULR (3-8): (1 - exp(-sqrt z))^2
          SOLR (3-10): 1 - (1 + sqrt(2z)) exp(-sqrt(2z))
  (iii) equal-area upper bound (3-6): 1 - exp(-z), z = N r^2 / (2 sigma^2)
        (rigorous: area(U) <= N pi r^2, and by the bathtub principle the centred
        disc of that area maximises the mass of any set of that area)
  (iv)  best overlapping arrangement found (multi-start L-BFGS on the exact union mass)
  (v)   manuscript packing law p(N) = eta2 (1 - exp(-z/eta2)), and the best packing
        found (hex packing, best of three centrings, then the E9 penalised optimiser).

Union mass: exact boundary integral. With Psi(rho) = (1 - exp(-rho^2/2k^2))/(2 pi),
the field F(x) = x Psi(|x|)/|x|^2 is smooth and div F = Gaussian density, so
mu(U) = sum over exposed arcs of int F.n ds, evaluated by Gauss-Legendre on arcs
split to length <= pi/8 (smooth integrand; validated against Sobol QMC below).
The gradient w.r.t. centre c_i is the shape derivative int_{exposed arcs of i} phi n ds.

Fixed seeds; outputs in out/e11/.  Requires numpy, scipy, numba, matplotlib.
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import ncx2, qmc, norm

ROOT = Path(__file__).resolve().parent   # experiments/rie
OUT = ROOT / "out" / "e11"
sys.path.insert(0, str(Path(__file__).resolve().parent))

ETA2 = np.pi / np.sqrt(12.0)
THETA2 = 2.0 * np.pi / np.sqrt(27.0)
SEED = 20261205
KAPPAS = [1.0, 2.0, 3.0, 4.6, 6.0]
GL_X, GL_W = np.polynomial.legendre.leggauss(16)
MAX_PIECE = np.pi / 8.0


# ----------------------------------------------------------------- closed forms
def z_of(N, k):
    return np.asarray(N, float) / (2.0 * k * k)


def p_bound(N, k):
    return 1.0 - np.exp(-z_of(N, k))


def p_sulr(N, k):
    return (1.0 - np.exp(-np.sqrt(z_of(N, k)))) ** 2


def p_solr(N, k):
    q = np.sqrt(2.0 * z_of(N, k))
    return 1.0 - (1.0 + q) * np.exp(-q)


def p_cov(N, k):
    return 1.0 - np.exp(-z_of(N, k) / THETA2)


def p_pack(N, k):
    return ETA2 * (1.0 - np.exp(-z_of(N, k) / ETA2))


# ----------------------------------------------------------------- exact union mass
@njit(cache=True)
def _union_mass_grad(X, kappa, glx, glw, max_piece):
    n = X.shape[0]
    twopi = 2.0 * np.pi
    inv2k2 = 1.0 / (2.0 * kappa * kappa)
    norm_c = 1.0 / (twopi * kappa * kappa)
    val = 0.0
    G = np.zeros((n, 2))
    starts = np.empty(4 * n + 4)
    ends = np.empty(4 * n + 4)
    for i in range(n):
        cx = X[i, 0]
        cy = X[i, 1]
        m = 0
        covered = False
        for j in range(n):
            if j == i:
                continue
            dx = X[j, 0] - cx
            dy = X[j, 1] - cy
            d = np.sqrt(dx * dx + dy * dy)
            if d >= 2.0:
                continue
            if d < 1e-12:
                if j < i:
                    covered = True
                    break
                continue
            beta = np.arctan2(dy, dx)
            alpha = np.arccos(0.5 * d)
            a = (beta - alpha) % twopi
            b = a + 2.0 * alpha
            if b <= twopi:
                starts[m] = a
                ends[m] = b
                m += 1
            else:
                starts[m] = a
                ends[m] = twopi
                m += 1
                starts[m] = 0.0
                ends[m] = b - twopi
                m += 1
        if covered:
            continue
        # merge intervals -> exposed arcs = complement in [0, 2pi]
        order = np.argsort(starts[:m])
        arcs_a = np.empty(m + 1)
        arcs_b = np.empty(m + 1)
        na = 0
        cur = 0.0
        for q in range(m):
            s = starts[order[q]]
            e = ends[order[q]]
            if s > cur:
                arcs_a[na] = cur
                arcs_b[na] = s
                na += 1
            if e > cur:
                cur = e
        if cur < twopi:
            arcs_a[na] = cur
            arcs_b[na] = twopi
            na += 1
        for q in range(na):
            a0 = arcs_a[q]
            b0 = arcs_b[q]
            L = b0 - a0
            if L <= 0.0:
                continue
            npc = int(np.ceil(L / max_piece))
            h = L / npc
            for pc in range(npc):
                lo = a0 + pc * h
                for g in range(glx.shape[0]):
                    th = lo + 0.5 * h * (glx[g] + 1.0)
                    w = 0.5 * h * glw[g]
                    ux = np.cos(th)
                    uy = np.sin(th)
                    x = cx + ux
                    y = cy + uy
                    r2 = x * x + y * y
                    t = r2 * inv2k2
                    if r2 > 1e-14:
                        psi_over = -np.expm1(-t) / (twopi * r2)
                    else:
                        psi_over = inv2k2 / twopi
                    val += w * psi_over * (x * ux + y * uy)
                    ph = norm_c * np.exp(-t)
                    G[i, 0] += w * ph * ux
                    G[i, 1] += w * ph * uy
    return val, G


def union_mass(X, kappa):
    v, _ = _union_mass_grad(np.ascontiguousarray(X, float), float(kappa), GL_X, GL_W, MAX_PIECE)
    return float(v)


def optimise(X0, kappa, maxiter=4000):
    n = len(X0)

    def f(x):
        v, G = _union_mass_grad(x.reshape(n, 2), kappa, GL_X, GL_W, MAX_PIECE)
        return -v, -G.ravel()

    r = minimize(f, np.ascontiguousarray(X0, float).ravel(), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, maxcor=30, ftol=1e-15, gtol=1e-11))
    X = r.x.reshape(n, 2)
    return X, union_mass(X, kappa)


# ----------------------------------------------------------------- starts
HEX_OFFS = {"disc": np.zeros(2), "hole": np.array([0.5, 0.5 / np.sqrt(3.0)]),
            "edge": np.array([0.5, 0.0])}


def hex_start(n, a, centre):
    """n points of the hex lattice of spacing a nearest the origin (unit-spacing offsets scaled)."""
    m = int(np.ceil(np.sqrt(n))) + 4
    i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing="ij")
    P = np.stack([i.ravel() + 0.5 * j.ravel(), np.sqrt(3.0) / 2.0 * j.ravel()], 1)
    P = P - HEX_OFFS[centre]
    P = P[np.argsort(np.linalg.norm(P, axis=1), kind="stable")[:n]]
    return a * P


def ring_start(n, a, phase_rng):
    pts = [np.zeros(2)]
    j = 1
    while len(pts) < n:
        cnt = max(1, int(round(2.0 * np.pi * j)))
        ph = phase_rng.uniform(0, 2 * np.pi)
        for k in range(cnt):
            th = ph + 2.0 * np.pi * k / cnt
            pts.append(j * a * np.array([np.cos(th), np.sin(th)]))
        j += 1
    return np.array(pts[:n])


def solr_start(n, kappa, rng):
    """Sample centres from the optimal SOLR confetti density d*(x) (Washburn eq. 3-9)."""
    z = n / (2.0 * kappa ** 2)
    R = kappa * (8.0 * z) ** 0.25
    out = []
    while len(out) < n:
        x = rng.uniform(-R, R, size=(4 * n, 2))
        rr = np.sum(x * x, 1) / kappa ** 2
        dens = np.maximum(0.0, np.sqrt(2.0 * z) - rr / 2.0)
        keep = rng.uniform(0, np.sqrt(2.0 * z), size=len(x)) < dens
        out.extend(x[keep].tolist())
    return np.array(out[:n])


def scan_spacing(builder, kappa, lo=0.6, hi=2.4):
    vals = []
    grid = np.linspace(lo, hi, 25)
    for a in grid:
        vals.append(union_mass(builder(a), kappa))
    i = int(np.argmax(vals))
    a_lo, a_hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    r = minimize_scalar(lambda a: -union_mass(builder(a), kappa), bounds=(a_lo, a_hi),
                        method="bounded", options=dict(xatol=1e-5))
    a_best = r.x if -r.fun > vals[i] else grid[i]
    return float(a_best), union_mass(builder(a_best), kappa)


# ----------------------------------------------------------------- packing baseline
def best_packing(n, kappa):
    from e9_finite_packing_optimum import Mass, penalty_opt, repair
    mass = Mass(kappa, 2)
    best, lab, Xb = -1.0, "", None
    for c in HEX_OFFS:
        X = hex_start(n, 2.0, c)
        v = mass.total_exact(X)
        if v > best:
            best, lab, Xb = v, "hex_" + c, X
    Xo = penalty_opt(Xb, mass)
    Xo, _ = repair(Xo, mass)
    vo = mass.total_exact(Xo)  # if repair dropped discs, still a valid packing of <= n discs
    if vo > best:
        best, lab = vo, "opt_from_" + lab
    return best, lab


# ----------------------------------------------------------------- one job
def job(args):
    kappa, n, seed = args
    rng = np.random.default_rng(seed)
    t0 = time.time()
    cands = []
    if n == 1:
        X = np.zeros((1, 2))
        v = union_mass(X, kappa)
        cands.append(("single", X, v))
    else:
        for c in HEX_OFFS:
            a, v = scan_spacing(lambda a, c=c: hex_start(n, a, c), kappa)
            cands.append((f"hex_{c}_a{a:.3f}", hex_start(n, a, c), v))
        a, v = scan_spacing(lambda a: ring_start(n, a, np.random.default_rng(seed + 1)), kappa)
        cands.append((f"rings_a{a:.3f}", ring_start(n, a, np.random.default_rng(seed + 1)), v))
        for t in range(2):
            X = solr_start(n, kappa, rng)
            cands.append((f"solr_rand{t}", X, union_mass(X, kappa)))
        for t in range(2 if n > 30 else 8):
            X = rng.normal(scale=kappa * (n / (2 * kappa ** 2)) ** 0.25, size=(n, 2))
            cands.append((f"gauss_rand{t}", X, union_mass(X, kappa)))
    start_best = max(cands, key=lambda c: c[2])
    results = []
    for lab, X0, v0 in cands:
        if n == 1:
            results.append((lab, v0, v0, X0))
            continue
        Xo, vo = optimise(X0, kappa)
        results.append((lab, v0, vo, Xo))
    results.sort(key=lambda r: -r[2])
    lab, v0, vbest, Xbest = results[0]
    vals = np.array([r[2] for r in results])
    pk, pk_lab = best_packing(n, kappa)
    # overlap statistics of the best arrangement
    from scipy.spatial import cKDTree
    if n > 1:
        dd, _ = cKDTree(Xbest).query(Xbest, k=2)
        nn = dd[:, 1]
        nn_med, nn_min = float(np.median(nn)), float(nn.min())
    else:
        nn_med = nn_min = float("nan")
    return dict(kappa=kappa, N=n, z=float(z_of(n, kappa)),
                best_overlap=vbest, best_label=lab, best_start_value=float(start_best[2]),
                best_start_label=start_best[0], n_starts=len(results),
                spread_top3=float(vals[0] - vals[min(2, len(vals) - 1)]),
                nn_median=nn_med, nn_min=nn_min,
                best_packing=pk, packing_label=pk_lab,
                bound=float(p_bound(n, kappa)), sulr=float(p_sulr(n, kappa)),
                solr=float(p_solr(n, kappa)), cov_law=float(p_cov(n, kappa)),
                pack_law=float(p_pack(n, kappa)), secs=time.time() - t0,
                X=Xbest.tolist())


def n_grid(kappa):
    nmax = int(np.ceil(1.25 * 2.0 * THETA2 * kappa ** 2 * np.log(100.0)))
    if nmax <= 30:
        return list(range(1, nmax + 1))
    g = np.unique(np.round(np.geomspace(1, nmax, 22)).astype(int))
    extra = np.unique(np.round(np.linspace(0.5 * nmax, nmax, 8)).astype(int))
    return sorted(set(g.tolist()) | set(extra.tolist()))


# ----------------------------------------------------------------- validation
def validation():
    rng = np.random.default_rng(SEED)
    out = []
    # single and disjoint discs vs ncx2
    for k in (1.0, 4.6):
        for X in (np.zeros((1, 2)), np.array([[1.3, 0.4]]), np.array([[0.0, 0.0], [2.5, 0.0]])):
            ex = float(sum(ncx2.cdf(1.0 / k ** 2, 2, np.sum(c * c) / k ** 2) for c in X))
            out.append(dict(kind="disjoint_vs_ncx2", kappa=k, N=len(X), boundary=union_mass(X, k),
                            reference=ex, err=union_mass(X, k) - ex))
    # overlapping configurations vs scrambled Sobol QMC (2^22 points, 8 scrambles)
    for k, n in ((1.0, 6), (3.0, 40), (4.6, 120)):
        X = solr_start(n, k, rng)
        b = union_mass(X, k)
        from scipy.spatial import cKDTree
        tree = cKDTree(X)
        ests = []
        for rep in range(8):
            u = qmc.Sobol(2, scramble=True, seed=SEED + rep).random_base2(22)
            pts = norm.ppf(np.clip(u, 1e-16, 1 - 1e-16)) * k
            d, _ = tree.query(pts, k=1)
            ests.append(float(np.mean(d <= 1.0)))
        ests = np.array(ests)
        se = ests.std(ddof=1) / np.sqrt(len(ests))
        out.append(dict(kind="overlap_vs_sobol_qmc", kappa=k, N=n, boundary=b, reference=float(ests.mean()),
                        qmc_se=float(se), err=b - float(ests.mean()), z=float((b - ests.mean()) / max(se, 1e-300))))
    # quadrature refinement check (halve pieces, 32 nodes)
    k, n = 3.0, 40
    X = solr_start(n, k, np.random.default_rng(SEED + 99))
    gx, gw = np.polynomial.legendre.leggauss(32)
    v_fine, _ = _union_mass_grad(X, k, gx, gw, MAX_PIECE / 4)
    out.append(dict(kind="quadrature_refinement", kappa=k, N=n, boundary=union_mass(X, k),
                    reference=float(v_fine), err=union_mass(X, k) - float(v_fine)))
    # gradient check (central differences)
    v, G = _union_mass_grad(X, k, GL_X, GL_W, MAX_PIECE)
    h = 1e-6
    errs = []
    for i in range(5):
        for c in range(2):
            Xp = X.copy(); Xp[i, c] += h
            Xm = X.copy(); Xm[i, c] -= h
            fd = (union_mass(Xp, k) - union_mass(Xm, k)) / (2 * h)
            errs.append(abs(fd - G[i, c]))
    out.append(dict(kind="gradient_fd", kappa=k, N=n, max_abs_err=float(max(errs))))
    return out


# ----------------------------------------------------------------- analysis
def analyse(rows):
    summ = {}
    for k in KAPPAS:
        R = sorted([r for r in rows if r["kappa"] == k], key=lambda r: r["N"])
        N = np.array([r["N"] for r in R]); best = np.array([r["best_overlap"] for r in R])
        pk = np.array([r["best_packing"] for r in R])
        s = dict(kappa=k, N=N.tolist(), n_points=len(R), max_best=float(best.max()))
        for key in ("bound", "sulr", "solr", "cov_law", "pack_law"):
            e = np.array([r[key] for r in R]) - best
            i = int(np.argmax(np.abs(e)))
            s[f"maxabs_{key}"] = float(np.abs(e).max()); s[f"argmax_N_{key}"] = int(N[i])
            s[f"signed_at_max_{key}"] = float(e[i])
            s[f"mean_{key}"] = float(e.mean())
            m80 = best >= 0.8
            s[f"maxabs_{key}_p_ge_0.8"] = float(np.abs(e[m80]).max()) if m80.any() else None
        # bound must hold
        s["bound_violations"] = int(np.sum(np.array([r["bound"] for r in R]) < best - 1e-9))
        gain = best - pk
        s["gain"] = gain.tolist()
        for thr in (0.005, 0.01, 0.02):
            idx = np.where(gain > thr)[0]
            s[f"first_N_gain_gt_{thr}"] = int(N[idx[0]]) if len(idx) else None
            s[f"p_best_at_first_gain_gt_{thr}"] = float(best[idx[0]]) if len(idx) else None
            s[f"p_pack_at_first_gain_gt_{thr}"] = float(pk[idx[0]]) if len(idx) else None
        # gain interpolated at best-packing coverage 0.5, 0.7, 0.8
        for p0 in (0.5, 0.7, 0.8, 0.85):
            if pk.max() >= p0:
                s[f"gain_at_pack_{p0}"] = float(np.interp(p0, pk, gain))
            else:
                s[f"gain_at_pack_{p0}"] = None
        # law crossover (manuscript) N* at this kappa
        Ns = np.linspace(1, N.max(), 20000)
        dlaw = p_cov(Ns, k) - p_pack(Ns, k)
        j = np.where(dlaw > 0)[0]
        s["law_crossover_N"] = float(Ns[j[0]]) if len(j) else None
        s["law_crossover_p"] = float(p_pack(Ns[j[0]], k)) if len(j) else None
        # N for 0.99 by best found vs formulas
        if best.max() >= 0.99:
            s["N99_best"] = int(N[np.where(best >= 0.99)[0][0]])
        s["N99_bound"] = float(2 * k * k * np.log(100))
        s["N99_cov_law"] = float(2 * THETA2 * k * k * np.log(100))
        summ[k] = s
    # pooled
    pooled = {}
    for key in ("bound", "sulr", "solr", "cov_law"):
        e = np.array([r[key] - r["best_overlap"] for r in rows])
        pooled[key] = dict(maxabs=float(np.abs(e).max()), rmse=float(np.sqrt(np.mean(e * e))),
                           mean=float(e.mean()))
        for lo, hi in ((0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
            m = np.array([lo <= r["best_overlap"] < hi for r in rows])
            pooled[key][f"maxabs_[{lo},{hi})"] = float(np.abs(e[m]).max()) if m.any() else None
    return summ, pooled


def figure(rows, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7})
    fig, axs = plt.subplots(2, len(KAPPAS), figsize=(7.2, 3.6), sharex="col",
                            gridspec_kw=dict(height_ratios=[2, 1.2]))
    sty = dict(bound=("k", "--", "equal-area bound $1-e^{-z}$"),
               cov_law=("#3b6fb6", "-", r"covering law (Kershner, $\theta_2$)"),
               solr=("#2a9d5c", "-.", "SOLR (square-root) formula"),
               sulr=("#8a5fb5", ":", "SULR"),
               pack_law=("#d0582a", "-", r"packing law $p(N)$"))
    for c, k in enumerate(KAPPAS):
        R = sorted([r for r in rows if r["kappa"] == k], key=lambda r: r["N"])
        N = np.array([r["N"] for r in R]); best = np.array([r["best_overlap"] for r in R])
        pk = np.array([r["best_packing"] for r in R])
        A, B = axs[0, c], axs[1, c]
        Nf = np.linspace(1, N.max(), 400)
        fn = dict(bound=p_bound, cov_law=p_cov, solr=p_solr, sulr=p_sulr, pack_law=p_pack)
        for key, (col, ls, lab) in sty.items():
            A.plot(Nf, fn[key](Nf, k), color=col, ls=ls, lw=1.1, label=lab)
            B.plot(N, np.array([r[key] for r in R]) - best, color=col, ls=ls, lw=1.1)
        A.plot(N, best, "o", ms=2.2, color="#c0392b", label="best overlapping found")
        A.plot(N, pk, "s", ms=2, mfc="none", color="#555", label="best packing found")
        B.plot(N, pk - best, "s", ms=2, mfc="none", color="#555")
        A.set_title(rf"$\kappa=\sigma/r={k:g}$")
        A.set_ylim(0, 1.02); A.grid(alpha=0.3); B.grid(alpha=0.3)
        B.axhline(0, color="k", lw=0.8)
        B.set_xlabel("$N$")
        if c == 0:
            A.set_ylabel("Gaussian mass covered"); B.set_ylabel("minus best overl.")
            pass
        B.set_ylim(-0.25, 0.12)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig_e11_overlap.png", dpi=170)
    fig.savefig(OUT / "fig_e11_overlap.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    val = validation()
    (OUT / "validation.json").write_text(json.dumps(val, indent=1))
    print(json.dumps(val, indent=1), flush=True)
    jobs = []
    for ki, k in enumerate(KAPPAS):
        for n in n_grid(k):
            jobs.append((k, n, SEED + 1000 * ki + n))
    jobs.sort(key=lambda j: -j[1])  # big first for load balance
    nproc = max(1, (os.cpu_count() or 2) - 1)
    with Pool(nproc) as pool:
        rows = []
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"k={r['kappa']:<4} N={r['N']:<4} best={r['best_overlap']:.5f} pack={r['best_packing']:.5f} "
                  f"{r['best_label']} {r['secs']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["kappa"], r["N"]))
    np.savez_compressed(OUT / "best_configs.npz",
                        **{f"k{r['kappa']}_N{r['N']}": np.array(r["X"]) for r in rows})
    keys = [k for k in rows[0] if k != "X"]
    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    summ, pooled = analyse(rows)
    with open(OUT / "errors_by_kappa.csv", "w", newline="") as fh:
        cols = ["kappa"] + [f"maxabs_{k}" for k in ("bound", "sulr", "solr", "cov_law", "pack_law")] + \
               [f"argmax_N_{k}" for k in ("bound", "sulr", "solr", "cov_law")] + \
               ["first_N_gain_gt_0.005", "p_pack_at_first_gain_gt_0.005", "first_N_gain_gt_0.01",
                "p_pack_at_first_gain_gt_0.01", "gain_at_pack_0.5", "gain_at_pack_0.7", "gain_at_pack_0.8",
                "gain_at_pack_0.85", "law_crossover_N", "law_crossover_p", "N99_best", "N99_bound", "N99_cov_law"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for k in KAPPAS:
            w.writerow(summ[k])
    (OUT / "summary.json").write_text(json.dumps(dict(by_kappa={str(k): v for k, v in summ.items()},
                                                      pooled=pooled, seed=SEED, nproc=nproc,
                                                      secs=time.time() - T0), indent=1))
    figure(rows, summ)
    print(json.dumps(pooled, indent=1))


import os  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--validate":
        OUT.mkdir(parents=True, exist_ok=True)
        print(json.dumps(validation(), indent=1))
    elif len(sys.argv) > 1 and sys.argv[1] == "--figure":
        rows = []
        with open(OUT / "results.csv") as fh:
            for r in csv.DictReader(fh):
                rows.append({k: (float(v) if k not in ("best_label", "best_start_label", "packing_label") else v)
                             for k, v in r.items()})
        figure(rows, None)
    else:
        main()
