# W3b: learning study (centralised PPO vs MAPPO vs behaviour cloning)

Status: **complete**. All planned runs finished; test-set evaluation done with
`experiments/e10_policy_comparison_v2.py`. Dates: 2026-12-05 to 2026-12-07.
Protocol: REVISION_PLAN_RiE.md, section W3b. Design: `kaggle/W3a_DESIGN.md`.

## 0. Harness check (done first)

E10 copies E6's protocol: same YAML env, test seeds 3000–3099, deterministic actions, and the same bootstrap RNG consumed in the same order.
It reproduces `out/e6_policy_comparison.json` **exactly** for all seven E6 rows: identical per-episode hit flags, identical CIs and identical collision rates.

- null 0.14 [0.08, 0.21]
- PPO orig. 0.12 [0.06, 0.19]
- PPO rerun 0.12
- PPO seed 1 0.19 [0.12, 0.27]
- PPO seed 2 0.14 [0.08, 0.21]
- hex 0.84 [0.77, 0.91]
- hex+rep 0.79 [0.71, 0.87]

Output: `w3b_results/e10_output.log`.

## 1. Protocol as executed

| step | as executed |
|---|---|
| Scenario sets | **Test** 3000–3099 (E10 only). **Validation** 900000–900199 (curves, selection, BC checkpoint choice). **Training**: each trainer seeds its own env RNG stream once (SB3: env seed = trainer seed; MAPPO: 1,000,000+1000·seed+env; BC: 2,000,000+…). Validation baselines: null 0.185, analytic hex 0.815, hex+rep 0.785 (`w3b/val_baselines.json`). |
| Tuning seeds | Trainer seeds ≥ 100 (stage 1: seed 100; stage 2: 101, 102). Final runs: seeds 0–4. |
| Sweep (identical for both) | Grid: lr {1e-4, 3e-4, 1e-3} × ent {0, 1e-3, 1e-2} × clip {0.1, 0.2, 0.3} × (rollout, batch) {7 pairs} × width {64, 128, 256}. 14 random points (fixed RNG 20261205) plus P00 = the **original PPO config** and P01 = the W3a MAPPO default. Definition: `w3b/sweep.py`, fixed before any run. |
| Budget per sweep run | 1M env steps, validation every 100k. Score = mean validation hit rate over the last 3 evaluations. |
| Stage 2 | Top 3 per architecture re-run at seeds 101 and 102. Winner = best mean over seeds 100–102. |
| Final | Winner × seeds 0–4 × 5M env steps. Snapshots at 401,408 (= original budget), ~2M and ~5M. Validation curve every 100k. |
| BC | DAgger, 8 iterations × 400 episodes. Expert = analytic hex (repulsion 0), labelled at learner-visited states. Same actor networks as the RL learners: MAPPO shared actor (w64/128/256) and SB3 MlpPolicy actor (w64/128/256). Checkpoint = best validation iteration. |
| Reward | Baseline reward only. **No per-agent-reward variant was run.** |
| Evaluation | `experiments/e10_policy_comparison_v2.py` (new; e6 untouched). Per-seed bootstrap CI over the 100 test scenarios. Across seeds: mean, t-interval and two-level bootstrap. Paired episode bootstrap of the seed-averaged hit indicator vs null and vs analytic hex. |

**Selected configs**

- **PPO: P14.** lr 3e-4, ent 0.001, clip 0.2, n_steps 4096, batch 1024, net [256, 256]. Mean validation score 0.193.
  - The original config P00 scored 0.129 (rank 4/16 in stage 1).
- **MAPPO: P13.** lr 1e-4, ent 0.01, clip 0.3, rollout 2048 (16×128), batch 256, width 128. Mean validation score 0.651.

## 2. Sweep results (validation set; every configuration)

The score is the mean validation hit rate over the last 3 evaluations (0.8–1.0M steps). Full curves are in `w3b_results/sweep_stage1.csv` and `sweep_stage2.csv`; the ranking is in `selection.csv`.

| point | lr | ent | clip | rollout/batch | width | PPO s100 | PPO mean s100–102 | MAPPO s100 | MAPPO mean s100–102 | PPO wall h | MAPPO wall h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P00 (orig. PPO) | 0.0003 | 0.0 | 0.2 | 2048/256 | 128 | 0.160 | 0.129 (0.160 0.087 0.140) | 0.283 | — | 0.54 | 1.11 |
| P01 (W3a MAPPO) | 0.0003 | 0.0 | 0.2 | 2048/256 | 64 | 0.107 | — | 0.183 | — | 0.52 | 0.64 |
| P02 | 0.0001 | 0.01 | 0.1 | 2048/64 | 256 | 0.117 | — | 0.567 | 0.559 (0.567 0.585 0.525) | 0.82 | 3.34 |
| P03 | 0.001 | 0.0 | 0.3 | 2048/64 | 64 | 0.007 | — | 0.307 | — | 0.64 | 0.86 |
| P04 | 0.0001 | 0.01 | 0.3 | 1024/256 | 128 | 0.110 | — | 0.180 | — | 0.53 | 1.11 |
| P05 | 0.0003 | 0.0 | 0.1 | 2048/256 | 128 | 0.130 | — | 0.577 | 0.577 (0.577 0.612 0.543) | 0.53 | 1.1 |
| P06 | 0.0003 | 0.001 | 0.3 | 2048/64 | 64 | 0.087 | — | 0.252 | — | 0.58 | 0.86 |
| P07 | 0.001 | 0.001 | 0.2 | 4096/1024 | 256 | 0.137 | — | 0.110 | — | 0.61 | 3.12 |
| P08 | 0.0003 | 0.01 | 0.3 | 2048/1024 | 128 | 0.135 | — | 0.550 | — | 0.44 | 1.23 |
| P09 | 0.001 | 0.001 | 0.1 | 2048/256 | 64 | 0.092 | — | 0.257 | — | 0.46 | 0.62 |
| P10 | 0.0003 | 0.01 | 0.1 | 2048/1024 | 64 | 0.158 | 0.139 (0.158 0.080 0.178) | 0.552 | — | 0.37 | 0.58 |
| P11 | 0.0003 | 0.01 | 0.1 | 2048/256 | 256 | 0.092 | — | 0.538 | — | 0.66 | 3.11 |
| P12 | 0.001 | 0.0 | 0.1 | 2048/1024 | 256 | 0.055 | — | 0.132 | — | 0.61 | 3.08 |
| P13 | 0.0001 | 0.01 | 0.3 | 2048/256 | 128 | 0.120 | — | 0.633 | **0.651** (0.633 0.653 0.665) | 0.55 | 1.24 |
| P14 | 0.0003 | 0.001 | 0.2 | 4096/1024 | 256 | 0.205 | **0.193** (0.205 0.170 0.205) | 0.493 | — | 0.59 | 2.02 |
| P15 | 0.001 | 0.0 | 0.1 | 2048/256 | 128 | 0.015 | — | 0.197 | — | 0.55 | 1.24 |

All 44 sweep jobs exited with code 0. No PPO point exceeded the validation null rate (0.185) by more than 0.02 at 1M steps. 11 of 16 MAPPO points did.

## 3. Final results (TEST set, 100 scenarios, seeds 0–4)

| group | per-seed hit rate (seeds 0-4) | mean | t-CI over seeds | 2-level bootstrap CI | mean coll. | diff vs null [95% CI] | diff vs analytic hex [95% CI] | seeds > null |
|---|---|---|---|---|---|---|---|---|
| PPO-w3b @ 401k | 0.23 / 0.18 / 0.10 / 0.10 / 0.18 | 0.158 | [0.088, 0.228] | [0.106, 0.214] | 0.75 | +0.018 [-0.060, +0.088] | -0.682 [-0.756, -0.602] | 3/5 |
| PPO-w3b @ 2M | 0.21 / 0.20 / 0.14 / 0.17 / 0.25 | 0.194 | [0.142, 0.246] | [0.148, 0.242] | 0.79 | +0.054 [-0.020, +0.124] | -0.646 [-0.724, -0.560] | 4/5 |
| PPO-w3b @ 5M | 0.33 / 0.31 / 0.31 / 0.35 / 0.32 | 0.324 | [0.303, 0.345] | [0.282, 0.366] | 0.77 | +0.184 [+0.104, +0.262] | -0.516 [-0.598, -0.432] | 5/5 |
| MAPPO @ 401k | 0.65 / 0.59 / 0.52 / 0.48 / 0.01 | 0.450 | [0.134, 0.766] | [0.218, 0.612] | 1.00 | +0.310 [+0.222, +0.394] | -0.390 [-0.464, -0.316] | 4/5 |
| MAPPO @ 2M | 0.71 / 0.44 / 0.66 / 0.71 / 0.68 | 0.640 | [0.499, 0.781] | [0.534, 0.722] | 1.00 | +0.500 [+0.404, +0.590] | -0.200 [-0.274, -0.122] | 5/5 |
| MAPPO @ 5M | 0.53 / 0.52 / 0.51 / 0.61 / 0.59 | 0.552 | [0.496, 0.608] | [0.496, 0.608] | 1.00 | +0.412 [+0.312, +0.508] | -0.288 [-0.372, -0.198] | 5/5 |

Reference rows and BC (test set):

| policy | hit rate [95% CI] | collision rate |
|---|---|---|
| null (static lattice) | 0.14 [0.08, 0.21] | 0.00 |
| PPO (orig., seed 0) | 0.12 [0.06, 0.19] | 0.78 |
| PPO (rerun, seed 0) | 0.12 [0.06, 0.19] | 0.78 |
| PPO (seed 1) | 0.19 [0.12, 0.27] | 0.74 |
| PPO (seed 2) | 0.14 [0.08, 0.21] | 0.61 |
| analytic hex | 0.84 [0.77, 0.91] | 0.62 |
| analytic hex + repulsion | 0.79 [0.71, 0.87] | 0.49 |
| BC → MAPPO actor w128 | 0.88 [0.81, 0.94] | 0.33 |
| BC → MAPPO actor w256 | 0.88 [0.81, 0.94] | 0.38 |
| BC → MAPPO actor w64 | 0.87 [0.80, 0.93] | 0.26 |
| BC → SB3 MLP actor w128 (orig. PPO net) | 0.71 [0.62, 0.80] | 0.98 |
| BC → SB3 MLP actor w256 (PPO-w3b net) | 0.71 [0.62, 0.80] | 0.78 |
| BC → SB3 MLP actor w64 | 0.75 [0.66, 0.83] | 0.85 |

BC best validation hit rates: MAPPO actor 0.875 / 0.855 / 0.865 (w64/128/256); MLP actor 0.815 / 0.745 / 0.81. Curves are in `w3b_results/bc_val_curves.csv`.

Full per-row data: `w3b_results/e10_policy_comparison_v2_rows.csv` and `_groups.csv`. The paper folder has the same files in `out/` plus `out/e10_policy_comparison_v2.json`.

**Learning curves** (validation): `w3b_results/learning_curves.png` and `final_val_curves.csv`.
- **MAPPO:** rises to about 0.6 by ~0.8M steps, then drifts slightly down to about 0.55–0.58 by 5M.
- **PPO:** stays near the null level to ~2M, then climbs slowly to about 0.30 at 5M. It was still rising at 5M.

**Reading the numbers (what they support, no more):**
- The analytic hex rate is 0.84 on the test set. With the baseline reward and a matched tuning budget, neither learner reached it at any snapshot, and every paired difference vs analytic hex is negative with a CI excluding zero.
- MAPPO beats the null policy at every snapshot (CI excludes 0) and beats the best-tuned centralised PPO at every matched snapshot.
- PPO at the original budget (401k) is not distinguishable from null, even after tuning. It does beat null at 5M (+0.18).
- The same actor networks trained by BC reach or exceed the analytic rate (MAPPO actor 0.87–0.88), or come 0.09–0.13 below it (MLP actor 0.71–0.75).
  - So both networks can represent a strong placement policy; the gap to hex under RL is not explained by network capacity alone.
  - Caveat: the MLP actor's BC rate is below analytic, so for the centralised network capacity/representation is not fully excluded.

## 4. Deviations and caveats

1. **The "5M if still rising at 2M" rule.** I trained all final runs to 5M up front, because chaining a continuation would have cost more and the compute was approved. All three snapshots are reported.
   - I fixed no numeric rising-rule before the runs. Applied post hoc (mean validation over 1.6–2.0M vs 1.2–1.6M), it says PPO 0.187 vs 0.190 (not rising) and MAPPO 0.616 vs 0.585 (rising).
   - The full curves contradict both: PPO rose later, and MAPPO peaked near 2M and then declined.
   - Treat 5M as a reported extra, not a selected snapshot.
2. **MAPPO collision rate is 1.00 at every snapshot and seed.** This is E6's metric: at least one pair closer than 2.5 m at the final step. The learned policy concentrates drones more tightly than hex (hex 0.62, BC 0.26–0.38). Hit rate is not adjusted for this.
3. **MAPPO seed 4 at 401k is 0.01.** It had not yet left its initial collapse (validation 0.01–0.17 until ~0.5M). This is why the across-seed CI at 401k is wide.
4. **Entropy coefficient is not identical in effect.** SB3 multiplies the entropy of the 50-dim joint Gaussian; MAPPO multiplies per-agent (2-dim) entropy averaged over agents. The numeric grid was the same, the effective weight was not.
5. **Validation-noise selection.** A single 200-scenario validation set was used for selection, curves and the BC checkpoint. Stage-1 selection was from one seed (100). Stage 2 confirmed the top-3 ranking with 3 seeds.
6. **Per-agent reward variant: not run.** No extra row.
7. **Pipeline incidents, none affecting results:**
   - The first push of the final MAPPO kernels failed in 30 s (exit 2; the code dataset predated the `--max-hours` flag). I versioned the dataset and re-pushed.
   - Stage-2 MAPPO ran the trainer version without resume code. The logic is otherwise identical, and resume was verified bit-identical locally.
   - Three local BC runs were killed mid-run by the session stop. They were moved to `runs/rl/bc_w3b/local_partial_killed/` and are not used; all reported BC runs were redone on Kaggle.
8. **GPU.** The quota is 6 h/week (`kaggle quota`: 21,600 s). The W3a T4 smoke kernel sat queued for more than a day and has now completed; its output was not used. All W3b runs used CPU kernels only.
   - This was also the faster option: the env is CPU-bound, and the per-process speed was predictable.
   - The queued GPU kernel could not be cancelled through the CLI (no cancel command, only delete), and I did not delete it.
9. **Earlier RESEARCH_NOTES wording.** "explained_variance ≈ 0 ⇒ critic failed" should be read with care: the terminal reward depends on the unobserved true crossing point.

## 5. Compute used

- **Kernels:** 14 private Kaggle CPU kernels (4 vCPU Intel Xeon 2.2 GHz, 31 GB RAM). Up to 5 ran concurrently with no queueing.
- **Totals:** 27.2 kernel-hours, 81.8 process-hours, 0 GPU-hours. This excludes the W3a smoke kernels and the 30-second failed push.
- **Per-run wall times:**
  - PPO final: 1.7–2.2 h per seed for 5M steps.
  - MAPPO final: 4.0–5.4 h per seed for 5M steps.
  - Sweep: 0.4–0.8 h (PPO) and 0.6–3.3 h (MAPPO) per 1M-step run.
  - BC: 0.1–0.6 h per run.
- **Kaggle resources (all private):**
  - Dataset `dmytrobabarytskyi/swarm-intercept-mappo-code`, versions 1–4.
  - Kernels `w3b-s1-k0..k4`, `w3b-s2ppo-k0..k1`, `w3b-s2mappo-k0`, `w3b-bc-k0..k1`, `w3b-fppo-k0..k1`, `w3b-fmappo-k0..k1`.
- The Kaggle key was loaded into environment variables per command only. It is in no file, log, kernel or dataset.

## 6. Files

- **Code (new, uncommitted):**
  - `scripts/train_swarm_intercept_mappo.py` (MAPPO; validation curves, snapshots, time-limit resume)
  - `scripts/train_swarm_intercept_ppo_w3b.py` (SB3 PPO; same construction as the original trainer, plus overrides, snapshots and validation)
  - `scripts/train_swarm_intercept_bc.py`
  - `scripts/w3b_common.py`
  - `kaggle/w3b/{sweep.py, build_kernels.py, runner_template.py, analyze.py, val_baselines.py, *.json}`
  - `kaggle/package_dataset.py`
- **Runs (new folders only):**
  - `runs/rl/ppo_w3b_sweep/`, `runs/rl/mappo_w3b_sweep/` (sweep)
  - `runs/rl/ppo_w3b_final/`, `runs/rl/mappo_w3b/` (final; `model_{401k,2000k/2002k,5000k/5001k}.*`)
  - `runs/rl/bc_w3b/`
  - Each job folder has `job.json`, `train.log`, `model.val.csv` and the checkpoints.
- **Results:** `kaggle/w3b_results/*.csv`, `learning_curves.png`, `e10_output.log`.
- **Evaluation:** `experiments/rie/e10_policy_comparison_v2.py`, writing `experiments/rie/out/e10_policy_comparison_v2{.json,_rows.csv,_groups.csv}`.
- `uv.lock` in the repo was untracked before this work and was not touched.
