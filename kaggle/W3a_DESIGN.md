# W3a: a second learning architecture for the E6 placement comparison

Status: design + smoke test only. **No full training run has been launched.**
Date: 2026-12-05.

## 1. Findings (what exists)

**Environment** `src/dronesim/ml/swarm/swarm_env.py::SwarmInterceptEnv`, config `configs/ml/swarm_intercept.yaml`
(N = 25 drones, sector ±35 m, crossing ±20 m, r = 3 m, v = 25 m/s, a = 15 m/s², dt 0.1 s).

| item | value |
|---|---|
| observation | joint, 104-dim: `[pred_y, pred_z, conf_radius, time_frac]` + `(pos_y, pos_z, vel_y, vel_z) × 25`, absolute coordinates |
| action | joint, 50-dim Box[-1,1]: per-drone **desired velocity** (× v_max), rate-limited by a_max |
| episode | fixed 40 steps (4 s), always `terminated` at step 40; resting 5×5 lattice, spacing 15 m |
| reward | team scalar: dense mean Gaussian-density term (cluster_scale 8), per-drone OOB and collision fractions, time penalty; terminal +50 per drone within r of the **true** crossing point (saturating at 3), −100 if none |
| hidden state | the true crossing point is never observed: the terminal ±100..150 is a lottery given the state |

**Centralised PPO baseline** (`scripts/train_swarm_intercept.py`, `configs/ml/ppo_swarm_intercept{,_seed1,_seed2}.yaml`):
SB3 `PPO("MlpPolicy")`, net [128,128] (66.5k params), lr 3e-4, n_steps 2048, batch 256, 10 epochs, γ 0.995,
other SB3 defaults, **400k env steps (401,408 logged)**, single env, CPU. Wall time from `train.log`: **742 s at ~540 fps** (local CPU).
Checkpoints `runs/rl/ppo_swarm_intercept/model_*.zip`.

**Fitting issues documented** (`train.log`, RESEARCH_NOTES §6, README):
explained_variance hovers around 0 for the whole run (ends −0.12); action std never moves (1.00 → 0.995) — i.e. the
50-dim Gaussian is essentially not being shaped; approx_kl 0.05–0.15 and clip_fraction 0.4–0.55 per update
(the joint ratio is a product of 50 per-dim ratios, so clipping saturates); ep_rew_mean flat at ≈ −75.
Result: hit 0.12/0.19/0.14 over 3 seeds vs null 0.14, collisions 61–78 %; hex 0.84 (ceiling 0.904).
RESEARCH_NOTES §4 lists decentralised control as `[OPEN]`; §8 item 5 suggests a permutation-equivariant learner.

**E6 evaluation** (`experiments/e6_policy_comparison.py`): `build_env()` reads the same YAML; 100 episodes, `reset(seed=3000+i)`;
policy contract is just `act(obs) -> action` (SB3 via `PPO.load(...).predict(obs, deterministic=True)[0]`);
reports hit rate + percentile bootstrap CI, collision rate, paired bootstrap vs null, % of ceiling, mean across seeds.

## 2. Proposal: MAPPO-style decentralised parameter-shared actor + centralised DeepSets critic

Why this one: it changes exactly the two things the reviewer can blame for the PPO result — the unstructured
104→50 joint mapping and the joint-ratio credit assignment — while keeping env, reward, obs/action spaces,
PPO hyper-parameters and budget fixed. It is also the standard multi-agent baseline (Yu et al. 2022, MAPPO)
and it answers the notes' own `[OPEN]` item (decentralised execution). Rejected alternatives: Hungarian-assigned
slot learner (bakes in the analytic answer, so it would not be evidence about learning); GNN/attention actor
(more compute, little gain at N = 25 with k-NN); off-policy MADDPG/MATD3 (more tuning, a different algorithm family
— would confound architecture with algorithm).

**Per-agent local observation** (built inside the network from the unchanged joint obs; 38-dim):
own position relative to predicted point /10 m (2), own velocity /v_max (2), own position /35 m (walls, 2),
confidence radius /10 m (1), time fraction (1), and for the k = 6 nearest neighbours: relative position /10 m,
relative velocity /v_max, distance /10 m (5×6).

**Actor (shared by all 25 drones, decentralised):** MLP 38→64→64→2 (tanh), mean = desired velocity; state-independent
log-std (2 params, init −0.5). Joint policy factorises over drones ⇒ permutation-equivariant, N-agnostic. 6.8k params.

**Critic (centralised, training only):** DeepSets — shared per-drone encoder 38→64→64, mean‖max pooling over drones,
concat (conf radius, time fraction) → 64 → 1. Value normalisation (running mean/std of returns). Total 21.9k params.

**Algorithm:** PPO with **per-agent clipped surrogate** (each drone's ratio clipped against the shared, minibatch-normalised
team advantage), GAE(λ = 0.95), small custom PyTorch implementation (`scripts/train_swarm_intercept_mappo.py`, ~400 lines,
torch + numpy + omegaconf + gymnasium only). SB3 cannot express per-agent ratios or a centralised critic cleanly.

**Hyper-parameters** (all matched to the SB3 baseline where defined): lr 3e-4 (Adam, eps 1e-5), γ 0.995, clip 0.2,
10 epochs, rollout 2048 env steps (16 envs × 128), minibatch 256 env steps (= 6400 agent samples), ent 0, vf 0.5,
grad-norm 0.5. Configs `configs/ml/mappo_swarm_intercept_seed{0,1,2}.yaml`.

**Budget and seeds:** one run per trainer seed 0/1/2, 2M env steps, with a snapshot at **401,408 steps = the PPO
budget exactly** (`save_at_timesteps: [400000, 1000000]` → `model_seed{s}_400k.pt`, `_1000k.pt`, final `model_seed{s}.pt`).
The 400k snapshot is the matched-budget comparison; 1M/2M show whether more data would change the conclusion
(pre-empts "under-trained"). Training episode seeds start at 1,000,000+1000·seed, disjoint from E6's 3000–3099.
Outputs go to the new folder `runs/rl/mappo_swarm_intercept/` (nothing in existing `runs/` is touched).

**Plugging into E6 (protocol unchanged).** `load_mappo_policy(path)` in the trainer returns `act(obs)` (deterministic = per-drone
mean, clipped) — the same contract as SB3 `predict(..., deterministic=True)`. Proposed E6 patch (not applied):

```python
from train_swarm_intercept_mappo import load_mappo_policy   # scripts/ is already on sys.path
MAPPO_CHECKPOINTS = [(f"MAPPO (seed {s})", REPO / f"runs/rl/mappo_swarm_intercept/model_seed{s}_400k.pt") for s in (0, 1, 2)]
for label, path in MAPPO_CHECKPOINTS:
    if path.exists():
        rows.append(run_policy(env, label, load_mappo_policy(path)))
```
plus generalising the "replicates" aggregation to group by architecture (`startswith("PPO")` → per-prefix).
Verified: a smoke checkpoint evaluates through the unmodified `e6.build_env()` + `e6.run_policy()`.

## 3. Compute estimate

Local (this PC, 1 thread): ~350 env-steps/s for MAPPO (policy update dominates; env step ≈ 0.34 ms) → 400k ≈ 19 min,
2M ≈ 95 min per seed. Kaggle: see §4. Plan: one CPU (or T4) kernel running the 3 seeds as 3 parallel
single-thread processes.

Measured on Kaggle CPU kernel (4 vCPU AMD EPYC 7B12, 31 GB RAM, Python 3.13, torch 2.11+cpu; omegaconf/gymnasium
preinstalled): **~880 env-steps/s single process**, **680–760 env-steps/s per process with 3 seeds in parallel**
(4 threads for one process gives no speed-up — the model is too small).

| run | per seed | 3 seeds in parallel, one CPU kernel |
|---|---|---|
| 400k (matched budget only) | ~8–10 min | **~10–12 min** |
| 2M with 400k/1M snapshots (proposed) | ~45–50 min | **~50–60 min** |
| + optional sweep (4 configs × 1 seed × 400k) | — | +~15 min |

Far inside Kaggle's 12 h session limit; GPU not needed (CPU is ~2.5× faster than this PC per process).
Short smoke runs may slightly overstate fps; budget 1.5 h for the full 3-seed 2M job to be safe.
The GPU (T4) smoke kernel was still queued at the time of writing; its numbers are not needed for the plan.

## 4. Smoke test

- **Local:** trainer runs (≈350 fps, 1 thread); intermediate-snapshot mechanism verified; checkpoint loads via
  `load_mappo_policy` and evaluates through the *unmodified* `e6.build_env()` + `e6.run_policy()`.
- **Kaggle CPU kernel `swarm-mappo-smoke-cpu` (v1): COMPLETE**, 36 s total. Ran 4096 env steps (2 PPO iterations) in
  three layouts — 1 process/1 thread, 1 process/4 threads, 3 seeds in parallel — all exit 0, checkpoints saved,
  checkpoint reloaded in-kernel and rolled one episode. The seed-0 training log reproduces the local run's numbers
  exactly (rew −87.4, ev +0.35 at iteration 2), so the trainer is deterministic across machines.
- **Pulled and reloaded locally** (`kaggle/smoke_cpu/output/out/`): `smoke_cpu1_seed0.pt` and `smoke_par3_seed2.pt` load
  under local torch 2.13 and evaluate through E6's code path (100 episodes, seeds 3000–3099): hit 0.17 / 0.18, coll 0.00
  — i.e. an essentially untrained policy that barely moves, close to the null policy's 0.14, as expected after 4k steps.
- Kaggle GPU kernel `swarm-mappo-smoke` (v1, T4 requested) was pushed first and sat in the GPU queue for >40 min; the CPU
  kernel was pushed as a separate private kernel instead of re-pushing it. It may still run later (~1 min of GPU).

## 5. Kaggle resources (all private)

- Dataset `dmytrobabarytskyi/swarm-intercept-mappo-code` (private; 12 files, 21 KB: the env, predictor, config loader,
  4 YAMLs, the trainer — built by `kaggle/package_dataset.py` from an explicit allow-list; no `.env`, no runs).
- Kernel `dmytrobabarytskyi/swarm-mappo-smoke-cpu` (private, CPU; `kaggle/smoke_cpu/`) — completed, output in `kaggle/smoke_cpu/output/`.
- Kernel `dmytrobabarytskyi/swarm-mappo-smoke` (private, T4 requested; `kaggle/smoke/`) — queued at time of writing.
- Credentials loaded from env vars per command only; the key is in no file, kernel or dataset.
- To update code: `python kaggle/package_dataset.py <staging>` then `kaggle datasets version -p <staging> --dir-mode zip -m ...`.

## 6. Risks and open questions

**Local pilots (not full runs, scratch only):** 40k steps at lr 3e-4 → e6 hit 0.13 [0.07, 0.20], coll 0.31;
100k steps at lr 1e-3 → hit 0.13 [0.07, 0.20], coll 0.54. Training-time hit rate fluctuates 0.10–0.20, ev stays near 0,
but unlike SB3 PPO the update is healthy: approx_kl 0.002–0.006, clip fraction 0.01–0.07, and the action std does
shrink (0.61 → 0.34 at lr 1e-3), i.e. the policy is being shaped — it has not yet found concentration by 25 % of budget.


1. **It may also fail.** The terminal reward depends on the unobserved true crossing point, so most return variance is
   irreducible given the state; explained_variance ≈ 0 is partly expected and is *not* by itself proof the critic
   is broken (worth softening that sentence in the notes). Credit assignment through a single team scalar over 25 agents
   is weak. A null/negative MAPPO result is still a valid answer to the reviewer if the matched-budget and 5× budget
   snapshots agree — but a reviewer may then say "untuned".
2. **Tuning protocol (decision needed).** Option A: matched SB3 hyper-parameters only (cleanest "only the architecture
   changed"). Option B: a small pre-registered sweep (lr ∈ {3e-4, 1e-3}, log_std_init ∈ {−0.5, 0}) at one extra seed,
   selected on training-seed validation episodes (never 3000–3099), then 3 seeds of the winner. B costs ~+1 h CPU.
3. **Per-agent reward decomposition** (difference/local rewards reconstructed from state) would likely help a lot but changes
   the learning signal relative to the baseline — recommend not, or only as a clearly labelled extra row.
4. Should the 400k or the 2M snapshot be the headline row? Recommend 400k (matched), 2M in the text/appendix.
5. Kaggle GPU sessions queue; CPU is sufficient — GPU is not needed for this model size.
6. `uv.lock` in the repo was already untracked before this work started; not created by W3a.
