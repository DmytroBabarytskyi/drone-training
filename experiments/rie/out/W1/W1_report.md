# W1: rigorous Gaussian-mass bound for disc packings

Files: `W1_bound.tex` / `W1_bound.pdf` (theorem and full proof), `W1_check.py` (numerical check), `W1_results.csv` (table).

## What is proved (units r = 1, s = σ/r, R = 2/√3, c₁ = R(1−η₂) ≈ 0.107503)

**Theorem 1.** For every packing of closed radius-r discs (finite or countable) and every σ > 0:

μ_σ(∪D_i) ≤ B(s) := E[min{1, η₂·exp Z_s(|X|+R)}],  X ~ N(0, s²I₂),
Z_s(t) = c₁ t/s² + 17/(48 s²) + t²/(8 s⁴).

B is a one-dimensional integral against the Rayleigh(s) density, so it is explicit.

**Corollary (form η₂(1+g), rate O(1/s)).** For s ≥ s₀ > 1/2:
B(s) ≤ η₂(1+g(s)), where g(s) = E[e^{Z_s(|X|+R)}] − 1 ≤ C(s₀)/s.
Constants: C(1) = 8.33, C(2) = 0.877, C(3) = 0.501, C(5) = 0.318, C(10) = 0.217.
Also s·g(s) → R(1−η₂)√(π/2) ≈ 0.1347, so the excess is η₂·g ≈ 0.122/s for large s.

**Proposition.** The true supremum S*(s) is nonincreasing in s, because N(0,s²) = N(0,s'²) * N(0,s²−s'²) and translates of packings are packings. So S*(s) ≤ inf_{s'≤s} B(s').

**Proof route.**
1. Fejes Tóth's local lemma. The truncated cell W_i = Voronoi(c_i) ∩ B̄(c_i, 2r/√3) has area ≥ 2√3 r². I re-proved it in full: a three-points-in-a-ball lemma shows the cut-off segments are disjoint, and convexity of segment area in arc angle does the rest. Untruncated cells can be unbounded, so they are never used.
2. Per-cell inequality: μ(D_i) ≤ min{1, η₂ e^{Z_s(|c_i|)}} μ(W_i).
   - Upper side: an exact exponential-moment bound for the uniform disc, ∫_{|y|≤1} e^{⟨a,y⟩} ≤ π e^{|a|²/8}.
   - Lower side: Jensen applied to log φ over W_i. The centroid shift of W_i is ≤ (1−π/|W_i|)R, because D_i ⊂ W_i is centrally symmetric.
   - The worst case over |W_i| ∈ [2√3, 4π/3] is handled exactly, with no numerics; the case split uses x−1 ≥ log x.
3. Sum over cells. Use |c_i| ≤ |x|+R on W_i and the fact that the W_i are essentially disjoint.

**3D (Theorem 3).** The same argument with an elementary local lemma gives vol(W_i) ≥ 5.21093, i.e. a local fraction δ₃ = 0.803848. The resulting bound is
μ(∪D_i) ≤ B₃(s) = δ₃(1 + 0.361/s + o(1/s)), and B₃ < 1 for s ≳ 1.9.

This does **not** reach η₃ = 0.7405. No single-cell argument can go below the dodecahedral fraction ≈ 0.7547 (Hales–McLaughlin), and reaching η₃ would need Hales' multi-cell method. My δ₃ = 0.8039 is also weaker than Rogers' 0.7797.

## When the bound is informative
B(s) < 1 only for s ≳ 2.29. For s ≤ 2.29 the theorem gives only the trivial bound 1. The true S*(s) does exceed η₂ there (≥ 1 − e^{−1/2s²} → 1 as s → 0), so no bound of the form η₂ + o(1) can hold uniformly at small s.

Values of B(s): 0.9961 at s=3, 0.9787 at s=4, 0.9610 at s=5, 0.9481 at s=6, 0.9263 at s=10, 0.9147 at s=20, 0.9096 at s=50.

## Numerical table (exact ncx2 sums; `W1_results.csv` has every column)

| s | best packing found | η₂ | B(s) | η₂(1+g(s)) |
|---|---|---|---|---|
| 0.30 | 0.997891 (hex, disc-centred) | 0.906900 | 1 | ∞ |
| 0.45 | 0.967116 | 0.906900 | 1 | ≫1 |
| 0.60 | 0.930175 | 0.906900 | 1 | ≫1 |
| 0.80 | 0.910633 | 0.906900 | 1 | 17.6 |
| 1.00 | 0.907249 | 0.906900 | 1 | 4.29 |
| 1.50 | 0.906900 | 0.906900 | 1 | 1.617 |
| 2.00 | 0.906900 | 0.906900 | 1 | 1.240 |
| 3.00 | 0.906900 | 0.906900 | 0.99608 | 1.046 |
| 4.00 | 0.906900 | 0.906900 | 0.97868 | 0.9885 |
| 5.00 | 0.906900 | 0.906900 | 0.96096 | 0.9626 |
| 6.00 | 0.906900 | 0.906900 | 0.94813 | 0.9483 |
| 10.0 | 0.906900 | 0.906900 | 0.92631 | 0.9263 |

- Disc-centred hexagonal packings are the best ones found at every s. Hole- and edge-centred packings and a 7×7 offset grid were also tried.
- The given Monte Carlo values (0.967, 0.931, 0.911) are reproduced.
- The bound is never violated.
- A pixel check on random sequential-adsorption packings confirms:
  - Lemma 2: min |W_i| = 3.4640 vs 2√3 = 3.4641.
  - The per-cell inequality: maximal ratio 0.961 ≤ 1.

## Gaps and honest caveats
1. **Not sharp.** The proven excess is ≈ 0.122/s. Hexagonal packings exceed η₂ by < 10⁻⁶ for s ≥ 1.5, so the true excess is probably much smaller (possibly exponentially small), but this is **not proved**. The 1/s term is a worst case: every cell's spare area sits on the side away from the origin. I did not show that this cannot happen coherently across cells.
2. **Useless for s ≲ 2.3**, which is exactly the regime where the original false claim fails. In that regime the only valid statement is the trivial bound ≤ 1 (plus monotonicity).
3. **Quadrature, not interval arithmetic.** B(s), C(s₀) and the threshold s ≈ 2.29 come from adaptive quadrature of smooth one-dimensional integrands (errors ~1e−10). The inequalities themselves are proved analytically.
4. **3D** gives δ₃ ≈ 0.8039, not η₃. This is a genuine limitation of the method, explained above.
5. **Citations.** The local lemma is attributed to Fejes Tóth (Math. Z. 48 (1942/43), doi:10.1007/BF01180035, and the book *Lagerungen*, Springer 2023, doi:10.1007/978-3-031-21800-2). I could not check the exact theorem or page number in the book, so the proof in the tex is self-contained and does not rely on the citation. The other DOIs were checked via Crossref: Hales–McLaughlin JAMS 23 (2010) 299–344, Rogers PLMS 8 (1958) 609–620, Hales Ann. Math. 162 (2005) 1065–1185.
