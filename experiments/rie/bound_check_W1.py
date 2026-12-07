"""[Originally revision/W1_check.py; renamed bound_check_W1.py for the repository.
The proof it checks is out/W1/W1_bound.tex (.pdf); results go to out/W1/W1_results.csv,
the human-readable summary is out/W1/W1_report.md.]

W1 numerical check: Gaussian mass of a unit-disc packing vs the rigorous bound.

Units: disc radius r = 1, s = sigma / r.
Lower bounds (actual packings), exact via noncentral chi-square:
    mu(D_i) = P(chi'^2_2(lambda=|c_i|^2/s^2) <= 1/s^2)
Upper bound B(s) from W1_bound.tex (Theorem 1):
    B(s) = E[ min{1, eta2 * exp(Z(|X|+R))} ],  |X| ~ Rayleigh(s),
    Z(t) = c1 t / s^2 + 17/(48 s^2) + t^2/(8 s^4),  c1 = R (1 - eta2),  R = 2/sqrt(3).
Also reported: Bmono(s) = min_{s' <= s} B(s') (valid since sup_P mu is nonincreasing in s).
"""
import numpy as np, csv, os
from scipy.stats import ncx2
from scipy.integrate import quad

ETA2 = np.pi / np.sqrt(12.0)
R = 2.0 / np.sqrt(3.0)
C1 = R * (1.0 - ETA2)

def Z(t, s):
    return C1 * t / s**2 + 17.0 / (48.0 * s**2) + t**2 / (8.0 * s**4)

def B(s):
    """B(s) = 1 - E[(1 - eta2 e^{Z})_+]; the positive part is supported on [0, rho*)."""
    h = lambda rho: ETA2 * np.exp(Z(rho + R, s))
    if h(0.0) >= 1.0:
        return 1.0
    from scipy.optimize import brentq
    hi = 1.0
    while h(hi) < 1.0:
        hi *= 2
    rstar = brentq(lambda x: np.log(ETA2) + Z(x + R, s), 0.0, hi, xtol=1e-14)
    f = lambda rho: (1.0 - h(rho)) * rho / s**2 * np.exp(-rho**2 / (2 * s**2))
    val, _ = quad(f, 0, rstar, limit=400, epsabs=1e-14, epsrel=1e-12)
    return 1.0 - val

def B_nomin(s):   # eta2 * E exp(Z), i.e. eta2 (1 + g(s)) with g(s) = E e^Z - 1
    f = lambda rho: np.exp(Z(rho + R, s) - rho**2 / (2 * s**2)) * rho / s**2
    val, _ = quad(f, 0, 60 * s, limit=400)
    return ETA2 * val

def C_explicit(s0):
    """Constant C(s0) with g(s) <= C(s0)/s for all s >= s0 (Corollary in W1_bound.tex)."""
    Y = lambda w: C1 * (w + R / s0) + (w + R / s0)**2 / (8 * s0) + 17 / (48 * s0)
    f = lambda w: Y(w) * np.exp(Y(w) / s0 - w * w / 2) * w
    val, _ = quad(f, 0, 80, limit=400)
    return val

# --- 3D analogue (local constant delta3 from the cap argument; see tex Sec. 4)
V3 = 4 * np.pi / 3
VR3 = 4 * np.pi / 3 * R**3
hcap = R - 1.0
capV = np.pi * hcap**2 * (3 * R - hcap) / 3
capOmega = 2 * np.pi * (1 - 1 / R)
A3 = VR3 - 4 * np.pi * capV / capOmega
DELTA3 = V3 / A3
C1_3 = R * (1 - DELTA3)
vmin3 = V3 / VR3
K3 = vmin3 * 0.6 + (1 - vmin3) * R**2       # max of E|Y|^2 over admissible cells

def B3(s):
    from scipy.stats import chi
    from scipy.optimize import brentq
    lz = lambda t: np.log(DELTA3) + C1_3 * t / s**2 + K3 / (2 * s**2) + t**2 / (10 * s**4)
    if lz(R) >= 0:
        return 1.0
    hi = 1.0
    while lz(hi + R) < 0:
        hi *= 2
    rstar = brentq(lambda x: lz(x + R), 0.0, hi, xtol=1e-14)
    f = lambda rho: (1.0 - np.exp(lz(rho + R))) * chi.pdf(rho / s, 3) / s
    val, _ = quad(f, 0, rstar, limit=400)
    return 1.0 - val

# --- packings
def hex_points(offset, rmax):
    a1 = np.array([2.0, 0.0]); a2 = np.array([1.0, np.sqrt(3.0)])
    n = int(rmax / 1.7) + 3
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    P = i.reshape(-1, 1) * a1 + j.reshape(-1, 1) * a2 - np.asarray(offset)
    return P[np.hypot(P[:, 0], P[:, 1]) <= rmax]

def packing_mass(P, s):
    lam = (P[:, 0]**2 + P[:, 1]**2) / s**2
    return ncx2.cdf(1.0 / s**2, 2, lam).sum()

OFFSETS = {
    "disc": (0.0, 0.0),
    "hole": (1.0, 1.0 / np.sqrt(3.0)),          # centroid of a lattice triangle
    "edge": (1.0, 0.0),                          # midpoint between two touching discs
}

def best_hex(s, grid=7):
    rmax = 1.0 + 12.0 * s + 4.0
    res = {k: packing_mass(hex_points(o, rmax), s) for k, o in OFFSETS.items()}
    # grid search of offsets over the fundamental triangle (fine check)
    best = max(res.values())
    for u in np.linspace(0, 1, grid):
        for v in np.linspace(0, 1 - u, grid):
            o = u * np.array([2.0, 0]) + v * np.array([1.0, np.sqrt(3.0)])
            best = max(best, packing_mass(hex_points(o, rmax), s))
    return res, best


# --- sanity check of Lemma 1 and of the per-cell inequality (Lemma 3) on random packings
def sanity_cells(seed=0, L=9.0, h=0.01, s_list=(0.7, 1.0, 2.0, 3.0)):
    """Random sequential adsorption packing (plus a jammed hex patch) in [-L,L]^2.
    Pixel estimate of |W_i| (W_i = Voronoi cell cut by B(c_i, R)) and check
      |W_i| >= 2 sqrt 3   and   mu(D_i) <= min{1, eta2 exp Z(|c_i|)} mu(W_i)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    C = [np.array([0.0, 0.0]) + o for o in [np.zeros(2)]]
    hexp = hex_points((0.3, 0.1), 3.0)
    C = [c for c in hexp]
    tries = 0
    while tries < 60000:
        x = rng.uniform(-L + 2, L - 2, 2); tries += 1
        if min(np.hypot(*(x - c)) for c in C) >= 2.0:
            C.append(x)
    C = np.array(C)
    g = np.arange(-L, L, h) + h / 2
    X, Y = np.meshgrid(g, g); P = np.c_[X.ravel(), Y.ravel()]
    d, idx = cKDTree(C).query(P)
    inW = d <= R
    worst_area = np.inf; worst_ratio = 0.0
    for s in s_list:
        phi = np.exp(-(P[:, 0]**2 + P[:, 1]**2) / (2 * s * s)) / (2 * np.pi * s * s) * h * h
        muW = np.bincount(idx[inW], weights=phi[inW], minlength=len(C))
        areaW = np.bincount(idx[inW], minlength=len(C)) * h * h
        t = np.hypot(C[:, 0], C[:, 1])
        muD = ncx2.cdf(1 / s**2, 2, t**2 / s**2)
        bound = np.minimum(1.0, ETA2 * np.exp(Z(t, s)))
        inner = np.all(np.abs(C) < L - R - 0.1, axis=1)      # cells fully inside the grid
        worst_area = min(worst_area, areaW[inner].min())
        worst_ratio = max(worst_ratio, np.max(muD[inner] / (bound[inner] * muW[inner])))
    return len(C), worst_area, worst_ratio

if __name__ == "__main__":
    s_grid = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0,
              8.0, 10.0, 20.0, 50.0]
    rows = []
    runmin = 1.0
    print(f"eta2={ETA2:.6f} R={R:.6f} c1={C1:.6f} delta3={DELTA3:.6f} c1_3={C1_3:.6f} K3={K3:.4f}")
    hdr = ("s", "single", "hex_disc", "hex_hole", "hex_edge", "hex_best_grid", "best_found",
           "eta2", "B", "B_mono", "g_s", "s_times_g", "violated")
    for s in s_grid:
        single = 1.0 - np.exp(-1.0 / (2 * s**2))
        if s <= 10:
            res, bestgrid = best_hex(s)
        else:
            res = {k: float("nan") for k in OFFSETS}; bestgrid = float("nan")
        found = np.nanmax([single, *res.values(), bestgrid])
        b = B(s); runmin = min(runmin, b)
        g = B_nomin(s) / ETA2 - 1
        viol = found > runmin + 1e-12
        rows.append((s, single, res["disc"], res["hole"], res["edge"], bestgrid, found, ETA2, b, runmin, g, s * g, viol))
        print(" ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in rows[-1]))
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "W1")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "W1_results.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    # first s where bound becomes informative (< 1), fine scan
    ss = np.linspace(0.3, 20, 1971)
    bb = np.array([B(x) for x in ss])
    print("B<1 first at s =", ss[np.argmax(bb < 1)])
    print("3D: B3 at s=2,5,10,50:", [round(B3(x), 4) for x in (2, 5, 10, 50)],
          " B3<1 first at", next(x for x in np.linspace(0.3, 30, 298) if B3(x) < 1))
    print("C(s0) with g(s)<=C/s for s>=s0:", {s0: round(C_explicit(s0), 4) for s0 in (1, 2, 3, 5, 10, 20)})
    for sd in (0, 1, 2):
        n, wa, wr = sanity_cells(sd)
        print(f"sanity seed={sd}: discs={n}, min |W_i| = {wa:.4f} (2sqrt3={2*np.sqrt(3):.4f}), "
              f"max mu(D)/(bound*mu(W)) = {wr:.4f} (must be <= 1 up to pixel error)")
    print("asymptotic slope c1*sqrt(pi/2) =", C1 * np.sqrt(np.pi / 2))
