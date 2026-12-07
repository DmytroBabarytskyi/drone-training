"""Collect W3b sweep / final / BC results into CSVs and the learning-curve figure.

    python kaggle/w3b/analyze.py
Writes kaggle/w3b_results/{sweep_stage1,sweep_stage2,selection,final_val_curves,bc}.csv
and learning_curves.png. Validation data only (test-set numbers come from E10).
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "rl"
RES = REPO / "kaggle" / "w3b_results"
RES.mkdir(exist_ok=True)
VALB = json.loads((Path(__file__).with_name("val_baselines.json")).read_text())
STATUS = {}
for f in list((RUNS / "ppo_w3b_sweep").glob("runner_status_*.json")) + \
         list((RUNS / "ppo_w3b_final").glob("runner_status_*.json")) + \
         list((RUNS / "bc_w3b").glob("runner_status_*.json")):
    for n, j in json.loads(f.read_text())["jobs"].items():
        STATUS[n] = j


def val_curve(d: Path):
    f = d / "model.val.csv"
    if not f.exists():
        return None
    v = list(csv.DictReader(open(f)))
    return np.array([[float(r["timesteps"]), float(r["val_hit_rate"]), float(r["val_collision_rate"])]
                     for r in v])


def score(c):
    return float(c[-3:, 1].mean())


def sweep_rows():
    rows = []
    for arch, sub in (("ppo", "ppo_w3b_sweep"), ("mappo", "mappo_w3b_sweep")):
        for d in sorted((RUNS / sub).glob(f"{arch}_P*_s*")):
            job = json.loads((d / "job.json").read_text())
            c = val_curve(d)
            st = STATUS.get(d.name, {})
            p = job["point"]
            rows.append({
                "arch": arch, "point": p["id"], "seed": job["seed"],
                "learning_rate": p["learning_rate"], "ent_coef": p["ent_coef"],
                "clip_range": p["clip_range"], "rollout": p["rollout_batch"][0],
                "batch": p["rollout_batch"][1], "width": p["width"],
                "score_last3_val_hit": score(c) if c is not None else "",
                "max_val_hit": float(c[:, 1].max()) if c is not None else "",
                "final_val_hit": float(c[-1, 1]) if c is not None else "",
                "final_val_collision": float(c[-1, 2]) if c is not None else "",
                "final_steps": int(c[-1, 0]) if c is not None else "",
                "wall_h": round((st.get("end_s", 0) - st.get("start_s", 0)) / 3600, 2) if st else "",
                "exit": st.get("exit", ""),
                "val_curve": " ".join(f"{x:.3f}" for x in c[:, 1]) if c is not None else "",
            })
    return rows


def write(name, rows):
    if not rows:
        return
    with open(RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", RES / name, len(rows), "rows")


def main():
    rows = sweep_rows()
    write("sweep_stage1.csv", [r for r in rows if r["seed"] == 100])
    write("sweep_stage2.csv", [r for r in rows if r["seed"] in (101, 102)])
    sel = []
    for arch in ("ppo", "mappo"):
        by = {}
        for r in rows:
            if r["arch"] == arch and r["score_last3_val_hit"] != "":
                by.setdefault(r["point"], []).append(r["score_last3_val_hit"])
        for pid, sc in sorted(by.items(), key=lambda kv: -np.mean(kv[1])):
            sel.append({"arch": arch, "point": pid, "n_seeds": len(sc),
                        "mean_score": float(np.mean(sc)), "scores": " ".join(f"{x:.3f}" for x in sc)})
    write("selection.csv", sel)

    # final runs + figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fin = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (arch, sub, col) in zip(axes[:2], (("ppo", "ppo_w3b_final", "tab:blue"),
                                              ("mappo", "mappo_w3b", "tab:orange"))):
        curves = []
        for d in sorted((RUNS / sub).glob(f"{arch}_final_s*")):
            c = val_curve(d)
            if c is None:
                continue
            curves.append(c)
            ax.plot(c[:, 0] / 1e6, c[:, 1], color=col, alpha=0.35, lw=1)
            for t, h, cl in c:
                fin.append({"arch": arch, "run": d.name, "timesteps": int(t), "val_hit": h,
                            "val_collision": cl})
        if curves:
            L = min(len(c) for c in curves)
            m = np.mean([c[:L, 1] for c in curves], axis=0)
            ax.plot(curves[0][:L, 0] / 1e6, m, color=col, lw=2.5, label=f"mean of {len(curves)} seeds")
        ax.axhline(VALB["null"]["hit_rate"], color="gray", ls="--", label="null (val)")
        ax.axhline(VALB["analytic hex"]["hit_rate"], color="green", ls="--", label="analytic hex (val)")
        ax.axvline(0.401408, color="k", lw=0.8, ls=":", label="401,408 steps")
        ax.set_title({"ppo": "Centralised PPO (best sweep config)", "mappo": "MAPPO (best sweep config)"}[arch])
        ax.set_xlabel("env steps (M)"); ax.set_ylabel("validation hit rate (200 scenarios)")
        ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper left")
    ax = axes[2]
    for r in rows:
        if r["seed"] == 100 and r["val_curve"]:
            y = [float(x) for x in r["val_curve"].split()]
            ax.plot(np.arange(1, len(y) + 1) * 0.1, y, color="tab:blue" if r["arch"] == "ppo" else "tab:orange",
                    alpha=0.5, lw=1)
    ax.plot([], [], color="tab:blue", label="PPO, 16 sweep points"); ax.plot([], [], color="tab:orange", label="MAPPO, 16 sweep points")
    ax.axhline(VALB["null"]["hit_rate"], color="gray", ls="--"); ax.axhline(VALB["analytic hex"]["hit_rate"], color="green", ls="--")
    ax.set_title("Sweep stage 1 (seed 100, 1M steps)"); ax.set_xlabel("env steps (M)"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "learning_curves.png", dpi=130)
    write("final_val_curves.csv", fin)

    bc = []
    for f in sorted((RUNS / "bc_w3b").glob("bc_*/*.bc.csv")):
        for r in csv.DictReader(open(f)):
            bc.append({"run": f.parent.name, **r})
    write("bc_val_curves.csv", bc)


if __name__ == "__main__":
    main()
