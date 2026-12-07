"""E9 - best finite packing of equal discs (balls) under an isotropic Gaussian.

Maximise  M(C) = sum_i F(|c_i|),  F(d) = P(|X - c| <= r), X ~ N(0, sigma^2 I),
subject to |c_i - c_j| >= 2r.  Exact F: noncentral chi-square,
F(d) = ncx2.cdf(r^2/sigma^2, df=dim, nc=d^2/sigma^2).

Units: r = 1, sigma = s.

(a) single centred disc, (b) best lattice (hex in 2D; FCC/HCP in 3D) over
offsets, (c) best found by penalty + L-BFGS from many starts, repaired to exact
feasibility (min centre distance >= 2) and evaluated with the exact F.
Also: fixed-N view at s = 4.6 vs the paper's closed form, and validation.

Standalone: numpy, scipy, matplotlib only.  Outputs in out/e9/.
"""
from __future__ import annotations

import json
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import ncx2

ROOT = Path(__file__).resolve().parent   # experiments/rie
OUT = ROOT / "out" / "e9"
ETA2 = np.pi / np.sqrt(12.0)
ETA3 = np.pi / np.sqrt(18.0)
SEED = 20261205
FEAS_TOL = 1e-9

S2D = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2, 2.5, 3, 4, 4.6, 6]
S3D = [0.3, 0.5, 0.7, 1.0, 1.5, 2, 3]
S_FIXED = 4.6
N_FIXED = list(range(1, 131))


# ----------------------------------------------------------------- mass model
class Mass:
    """F(d) exact via ncx2; spline copy (value + derivative) for optimisation."""

    def __init__(self, s: float, dim: int, n_grid: int = 40001):
        self.s, self.dim = float(s), dim
        self.dmax = 1.0 + 10.0 * s
        d = np.linspace(0.0, self.dmax, n_grid)
        self.sp = CubicSpline(d, self.exact(d))
        self.dsp = self.sp.derivative()

    def exact(self, d):
        d = np.asarray(d, float)
        return ncx2.cdf(1.0 / self.s**2, self.dim, d**2 / self.s**2)

    def F(self, d):
        out = self.sp(np.minimum(d, self.dmax))
        out[d >= self.dmax] = 0.0
        return out

    def dF(self, d):
        out = self.dsp(np.minimum(d, self.dmax))
        out[d >= self.dmax] = 0.0
        return out

    def total_exact(self, X):
        return float(np.sum(self.exact(np.linalg.norm(X, axis=1))))


# ----------------------------------------------------------------- lattices
def lattice_basis(kind: str):
    """Return (A: rows = primitive vectors, motif: points in the cell)."""
    if kind == "hex":
        A = np.array([[2.0, 0.0], [1.0, np.sqrt(3.0)]])
        return A, np.zeros((1, 2))
    if kind == "fcc":
        A = np.sqrt(2.0) * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
        return A, np.zeros((1, 3))
    if kind == "hcp":
        h = 2.0 * np.sqrt(2.0 / 3.0)
        A = np.array([[2.0, 0, 0], [1.0, np.sqrt(3.0), 0], [0, 0, 2 * h]])
        return A, np.array([[0, 0, 0], [1.0, 1.0 / np.sqrt(3.0), h]])
    raise ValueError(kind)


def lattice_points(kind: str, R: float, offset=None) -> np.ndarray:
    """All points of the lattice (+offset) within radius R of the origin."""
    A, motif = lattice_basis(kind)
    dim = A.shape[1]
    # bound on integer coefficients
    k = int(np.ceil(R / np.min(np.linalg.svd(A, compute_uv=False)))) + 2
    rng = np.arange(-k, k + 1)
    grids = np.meshgrid(*([rng] * dim), indexing="ij")
    coef = np.stack([g.ravel() for g in grids], 1).astype(float)
    base = coef @ A
    pts = (base[:, None, :] + motif[None, :, :]).reshape(-1, dim)
    if offset is not None:
        pts = pts + offset
    return pts[np.linalg.norm(pts, axis=1) <= R]


def best_lattice(mass: Mass, kind: str, n_grid: int):
    """Grid over the fundamental cell + Nelder-Mead polish; exact final value."""
    A, _ = lattice_basis(kind)
    dim = A.shape[1]
    R = mass.dmax + 2.0 * np.sqrt(dim) * 2.0
    P0 = lattice_points(kind, R + 6.0)

    def val(uv):
        off = np.asarray(uv) @ A
        d = np.linalg.norm(P0 + off, axis=1)
        return float(np.sum(mass.F(d)))

    g = (np.arange(n_grid) + 0.0) / n_grid
    grids = np.meshgrid(*([g] * dim), indexing="ij")
    U = np.stack([x.ravel() for x in grids], 1)
    vals = np.array([val(u) for u in U])
    order = np.argsort(-vals)[:3]
    best_u, best_v = None, -1
    from scipy.optimize import minimize as _min
    for i in order:
        r = _min(lambda u: -val(u), U[i], method="Nelder-Mead",
                 options=dict(xatol=1e-7, fatol=1e-14, maxiter=4000))
        if -r.fun > best_v:
            best_v, best_u = -r.fun, r.x
    off = best_u @ A
    X = P0 + off
    X = X[np.linalg.norm(X, axis=1) < mass.dmax]
    return X, mass.total_exact(X), off


# ----------------------------------------------------------------- optimiser
def min_dist(X):
    if len(X) < 2:
        return np.inf
    d, _ = cKDTree(X).query(X, k=2)
    return float(d[:, 1].min())


def repair(X, mass):
    """Exact feasibility: drop the lighter disc of any badly overlapping pair,
    then scale about the origin by 2/min_dist (scaling >= 1 keeps feasibility)."""
    X = X.copy()
    while len(X) > 1:
        pairs = cKDTree(X).query_pairs(2.0 - 1e-3, output_type="ndarray")
        if len(pairs) == 0:
            break
        w = mass.F(np.linalg.norm(X, axis=1))
        drop = set()
        for i, j in pairs:
            if i in drop or j in drop:
                continue
            drop.add(i if w[i] < w[j] else j)
        X = np.delete(X, sorted(drop), axis=0)
    scale = 1.0
    md = min_dist(X)
    if md < 2.0:
        scale = (2.0 / md) * (1.0 + 1e-13)
        X = X * scale
    assert min_dist(X) >= 2.0 - FEAS_TOL
    return X, scale


def penalty_opt(X0, mass, mus=(1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10),
                maxiter=3000):
    X = X0.copy()
    n, dim = X.shape

    for mu in mus:
        pairs = cKDTree(X).query_pairs(4.0, output_type="ndarray")
        if len(pairs) == 0:
            pairs = np.zeros((0, 2), int)
        I, J = pairs[:, 0], pairs[:, 1]

        def f(x):
            Y = x.reshape(n, dim)
            d = np.linalg.norm(Y, axis=1)
            val = -np.sum(mass.F(d))
            g = -(mass.dF(d) / np.maximum(d, 1e-12))[:, None] * Y
            if len(I):
                dv = Y[I] - Y[J]
                dd = np.linalg.norm(dv, axis=1)
                viol = np.maximum(0.0, 2.0 - dd)
                m = viol > 0
                if m.any():
                    val += mu * np.sum(viol[m] ** 2)
                    coef = (-2.0 * mu * viol[m] / np.maximum(dd[m], 1e-12))[:, None] * dv[m]
                    np.add.at(g, I[m], coef)
                    np.add.at(g, J[m], -coef)
            return val, g.ravel()

        r = minimize(f, X.ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxcor=30, ftol=1e-16, gtol=1e-13))
        X = r.x.reshape(n, dim)
    return X


def insert_discs(X, mass, step=0.3):
    """Greedy insertion of extra discs into feasible holes (highest F first)."""
    dim = X.shape[1]
    Rmax = min(mass.dmax, 1.0 + 7.0 * mass.s)
    g = np.arange(-Rmax, Rmax + step, step)
    grids = np.meshgrid(*([g] * dim), indexing="ij")
    C = np.stack([x.ravel() for x in grids], 1)
    C = C[np.linalg.norm(C, axis=1) <= Rmax]
    if len(C) > 400000:
        return X, 0
    tree = cKDTree(X)
    dmin, _ = tree.query(C)
    C = C[dmin >= 2.0]
    if len(C) == 0:
        return X, 0
    w = mass.F(np.linalg.norm(C, axis=1))
    C = C[np.argsort(-w)]
    added = []
    for c in C:
        if added and np.min(np.linalg.norm(np.array(added) - c, axis=1)) < 2.0:
            continue
        added.append(c)
        if len(added) >= 50:
            break
    if not added:
        return X, 0
    return np.vstack([X, np.array(added)]), len(added)


def run_opt(X0, mass, insert_rounds=1):
    X = penalty_opt(X0, mass)
    X, sc = repair(X, mass)
    v = mass.total_exact(X)
    n_ins = 0
    for _ in range(insert_rounds):
        Xi, k = insert_discs(X, mass)
        if k == 0:
            break
        Xi = penalty_opt(Xi, mass, mus=(1e4, 1e6, 1e8, 1e10))
        Xi, sci = repair(Xi, mass)
        vi = mass.total_exact(Xi)
        if vi > v:
            X, v, sc, n_ins = Xi, vi, sci, n_ins + k
    return X, v, sc, n_ins


# ----------------------------------------------------------------- starts
def rand_rotation(rng, dim):
    Q, R = np.linalg.qr(rng.normal(size=(dim, dim)))
    return Q * np.sign(np.diag(R))


def rsa_start(rng, mass, n, dim):
    """Random sequential addition from Gaussian samples (exactly-feasible start)."""
    pts = []
    tries = 0
    while len(pts) < n and tries < 200 * n:
        tries += 1
        p = rng.normal(scale=max(mass.s, 0.7), size=dim)
        if not pts or np.min(np.linalg.norm(np.array(pts) - p, axis=1)) >= 2.0:
            pts.append(p)
    return np.array(pts)


def make_starts(Xb, mass, kind, n_restarts, rng, fixed_n=None):
    """List of (label, X0)."""
    dim = Xb.shape[1]
    starts = [("lattice_best", Xb.copy())]
    k = 1
    while len(starts) < n_restarts:
        t = k % 5
        if t == 1:   # perturbed best lattice
            amp = [0.05, 0.2, 0.5][(k // 5) % 3]
            starts.append((f"perturb{amp}", Xb + rng.normal(scale=amp, size=Xb.shape)))
        elif t == 2:  # random rotation + random offset lattice
            A, _ = lattice_basis(kind)
            off = rng.random(dim) @ A
            P = lattice_points(kind, mass.dmax + 4.0, offset=off) @ rand_rotation(rng, dim).T
            P = P[np.linalg.norm(P, axis=1) < mass.dmax]
            if fixed_n:
                P = P[np.argsort(np.linalg.norm(P, axis=1))[:fixed_n]]
            starts.append(("rot_offset", P))
        elif t == 3:  # fewer discs: keep the m heaviest of the best lattice
            w = mass.F(np.linalg.norm(Xb, axis=1))
            m = max(1, int(len(Xb) * rng.uniform(0.3, 1.0)))
            if len(Xb) > 1 and fixed_n is None:
                m = min(m, len(Xb) - 1)
            starts.append((f"subset{m}", Xb[np.argsort(-w)[:m]] * 0.97))
        elif t == 4:  # random sequential addition
            n = fixed_n or len(Xb)
            starts.append(("rsa", rsa_start(rng, mass, n, dim)))
        else:         # compressed lattice (infeasible start, let optimiser expand)
            starts.append(("compress0.9", Xb * 0.9 + rng.normal(scale=0.05, size=Xb.shape)))
        k += 1
    return starts


# ----------------------------------------------------------------- jobs
def n_restarts_for(s, dim):
    if dim == 2:
        return 24 if s <= 1.0 else (12 if s <= 2.5 else (6 if s <= 4.6 else 4))
    return 12 if s <= 1.0 else (6 if s <= 1.5 else (3 if s <= 2 else 2))


def job_lattice(args):
    s, dim = args
    t0 = time.time()
    mass = Mass(s, dim)
    a = float(mass.exact(0.0))
    if dim == 2:
        Xb, vb, off = best_lattice(mass, "hex", 48)
        res = dict(s=s, dim=dim, a=a, b=vb, b_kind="hex", b_offset=off.tolist(), b_N=len(Xb))
        lat = {"hex": (Xb, vb)}
    else:
        ng = 14 if s <= 1.5 else 10
        Xf, vf, of = best_lattice(mass, "fcc", ng)
        Xh, vh, oh = best_lattice(mass, "hcp", ng)
        res = dict(s=s, dim=dim, a=a, b_fcc=vf, b_hcp=vh, b=max(vf, vh),
                   b_kind="fcc" if vf >= vh else "hcp", b_offset_fcc=of.tolist(),
                   b_offset_hcp=oh.tolist(), b_N=len(Xf if vf >= vh else Xh))
        lat = {"fcc": (Xf, vf), "hcp": (Xh, vh)}
    res["t_lattice"] = time.time() - t0
    return res, lat


def job_opt(args):
    s, dim, kind, label, X0, seed = args
    t0 = time.time()
    mass = Mass(s, dim)
    rounds = 1 if len(X0) * dim < 20000 else 0
    X, v, sc, n_ins = run_opt(X0, mass, insert_rounds=rounds)
    return dict(s=s, dim=dim, kind=kind, label=label, seed=seed, value=v, N=len(X),
                N_nonneg=int(np.sum(mass.exact(np.linalg.norm(X, axis=1)) > 1e-12)),
                scale=sc, inserted=n_ins, min_dist=min_dist(X), t=time.time() - t0), X


def job_fixed(args):
    n, label, X0 = args
    mass = Mass(S_FIXED, 2)
    X = penalty_opt(X0, mass)
    X, sc = repair(X, mass)
    return dict(N=n, label=label, N_final=len(X), value=mass.total_exact(X), scale=sc,
                min_dist=min_dist(X))


def hex_nearest(n, centre):
    offs = {"disc": np.zeros(2), "hole": np.array([1.0, 1.0 / np.sqrt(3.0)]),
            "edge": np.array([1.0, 0.0])}
    P = lattice_points("hex", 2.0 * np.sqrt(n) + 8.0, offset=-offs[centre])
    return P[np.argsort(np.linalg.norm(P, axis=1), kind="stable")[:n]]


# ----------------------------------------------------------------- validation
def validation():
    rng = np.random.default_rng(SEED)
    out = {"mc": [], "single": [], "hex_centred": []}
    for s, d, dim in [(0.6, 0.0, 2), (1.0, 1.7, 2), (4.6, 9.3, 2), (1.0, 1.2, 3)]:
        m = Mass(s, dim)
        Z = rng.normal(scale=s, size=(1_000_000, dim))
        c = np.zeros(dim); c[0] = d
        hit = np.linalg.norm(Z - c, axis=1) <= 1.0
        p = hit.mean(); se = np.sqrt(p * (1 - p) / len(Z))
        out["mc"].append(dict(s=s, d=d, dim=dim, exact=float(m.exact(d)), spline=float(m.F(np.array([d]))[0]),
                              mc=float(p), mc_se=float(se), z=float((p - m.exact(d)) / se)))
    for s in [0.3, 1.0, 4.6]:
        m = Mass(s, 2)
        out["single"].append(dict(s=s, ncx2=float(m.exact(0.0)), closed=float(1 - np.exp(-1 / (2 * s * s)))))
    offs = {"disc": np.zeros(2), "hole": np.array([1.0, 1.0 / np.sqrt(3.0)]),
            "edge": np.array([1.0, 0.0])}
    for s in [0.45, 0.6, 0.8, 1.0]:
        m = Mass(s, 2)
        row = dict(s=s)
        for k, o in offs.items():
            X = lattice_points("hex", m.dmax + 4, offset=-o)
            row[k] = m.total_exact(X[np.linalg.norm(X, axis=1) < m.dmax])
        out["hex_centred"].append(row)
    return out


# ----------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    timings = {}
    rng = np.random.default_rng(SEED)
    nproc = int(os.environ.get("E9_NPROC", "4"))

    t = time.time()
    val = validation()
    timings["validation"] = time.time() - t
    (OUT / "validation.json").write_text(json.dumps(val, indent=2))
    print(json.dumps(val, indent=1), flush=True)

    with Pool(nproc) as pool:
        # --- baselines
        t = time.time()
        lat_jobs = [(s, 2) for s in S2D] + [(s, 3) for s in S3D]
        lat_res = pool.map(job_lattice, lat_jobs, chunksize=1)
        timings["lattices"] = time.time() - t
        base = {(r["s"], r["dim"]): (r, lat) for r, lat in lat_res}
        print("lattices done", timings["lattices"], flush=True)

        # --- optimisation jobs
        jobs = []
        for (s, dim), (r, lat) in base.items():
            kinds = list(lat.keys())
            nr = n_restarts_for(s, dim)
            for ki, kind in enumerate(kinds):
                Xb = lat[kind][0]
                nk = nr if ki == 0 else max(1, nr // 3)
                srng = np.random.default_rng([SEED, int(s * 1000), dim, ki])
                for lab, X0 in make_starts(Xb, Mass(s, dim), kind, nk, srng):
                    jobs.append((s, dim, kind, lab, X0, SEED))
        # big jobs first
        jobs.sort(key=lambda j: -len(j[4]) * j[1])
        print("opt jobs:", len(jobs), flush=True)
        t = time.time()
        opt_out = pool.map(job_opt, jobs, chunksize=1)
        timings["optimisation"] = time.time() - t
        print("opt done", timings["optimisation"], flush=True)

        # --- fixed N
        t = time.time()
        fjobs = []
        frng = np.random.default_rng([SEED, 46])
        mfix = Mass(S_FIXED, 2)
        for n in N_FIXED:
            for c in ("disc", "hole", "edge"):
                fjobs.append((n, "hex_" + c, hex_nearest(n, c)))
            fjobs.append((n, "rsa", rsa_start(frng, mfix, n, 2)))
            P = hex_nearest(n, "disc")
            fjobs.append((n, "perturb0.3", P + frng.normal(scale=0.3, size=P.shape)))
        fixed_out = pool.map(job_fixed, fjobs, chunksize=4)
        timings["fixed_N"] = time.time() - t

    # ---------------- assemble
    import csv
    runs = [r for r, _ in opt_out]
    with open(OUT / "restarts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
        w.writeheader(); w.writerows(runs)

    rows = {2: [], 3: []}
    best_X = {}
    for (s, dim), (r, lat) in sorted(base.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rr = [(o, X) for o, X in opt_out if o["s"] == s and o["dim"] == dim]
        vals = np.array([o["value"] for o, _ in rr])
        ib = int(np.argmax(vals))
        ob, Xb = rr[ib]
        best_X[(s, dim)] = Xb
        eta = ETA2 if dim == 2 else ETA3
        # top-k discs carrying all but 1e-6 of the mass
        wts = np.sort(Mass(s, dim).exact(np.linalg.norm(Xb, axis=1)))[::-1]
        n_core = int(np.searchsorted(np.cumsum(wts), wts.sum() - 1e-6) + 1)
        lat_vals = vals[[o["label"] == "lattice_best" for o, _ in rr]]
        row = dict(s=s, a=r["a"], b=r["b"], b_kind=r["b_kind"], b_N=r["b_N"],
                   c=float(vals.max()), c_label=ob["label"], c_kind=ob["kind"],
                   c_N_nonneg=ob["N_nonneg"], c_N_core_1e6=n_core,
                   eta=eta, gap_c_eta=float(vals.max() - eta), gap_b_eta=r["b"] - eta,
                   gain_c_b=float(vals.max() - r["b"]),
                   c_from_lattice=float(lat_vals.max()) if len(lat_vals) else np.nan,
                   restarts=len(vals), spread_max_min=float(vals.max() - vals.min()),
                   n_within_1e6_of_best=int(np.sum(vals >= vals.max() - 1e-6)),
                   repair_scale=ob["scale"], min_dist=ob["min_dist"])
        if dim == 3:
            row["b_fcc"], row["b_hcp"] = r["b_fcc"], r["b_hcp"]
        rows[dim].append(row)
    for dim in (2, 3):
        with open(OUT / f"table_{dim}d.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[dim][0].keys()))
            w.writeheader(); w.writerows(rows[dim])
    np.savez_compressed(OUT / "best_configs.npz",
                        **{f"d{dim}_s{s}": X for (s, dim), X in best_X.items()})

    # fixed N
    frows = []
    for n in N_FIXED:
        rr = [o for o in fixed_out if o["N"] == n]
        hexv = {}
        for c in ("disc", "hole", "edge"):
            hexv[c] = mfix.total_exact(hex_nearest(n, c))
        best = max(rr, key=lambda o: o["value"])
        pN = ETA2 * (1 - np.exp(-n / (2 * ETA2 * S_FIXED**2)))
        frows.append(dict(N=n, closed_form=pN, hex_best_centring=max(hexv.values()),
                          hex_centring=max(hexv, key=hexv.get), opt_best=best["value"],
                          opt_label=best["label"], opt_N_final=best["N_final"],
                          opt_spread=max(o["value"] for o in rr) - min(o["value"] for o in rr),
                          closed_minus_opt=pN - best["value"]))
    with open(OUT / "fixed_N_s4.6.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frows[0].keys()))
        w.writeheader(); w.writerows(frows)

    timings["total"] = time.time() - T0
    (OUT / "summary.json").write_text(json.dumps(dict(rows2d=rows[2], rows3d=rows[3],
                                                      fixed=frows, timings=timings,
                                                      nproc=nproc, seed=SEED), indent=1))
    make_figure(rows)
    print(json.dumps(timings, indent=1))


def make_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
        B.set_xlabel("s = σ / r (log)"); B.set_ylabel("excess over η"); B.legend(fontsize=8)
        B.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "fig_finite_optimum.png", dpi=160)
    fig.savefig(OUT / "fig_finite_optimum.pdf")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":
        import csv
        rows = {}
        for dim in (2, 3):
            with open(OUT / f"table_{dim}d.csv") as fh:
                rows[dim] = [{k: (float(v) if k in "s a b c" else v) for k, v in r.items()}
                             for r in csv.DictReader(fh)]
        make_figure(rows)
    else:
        main()
