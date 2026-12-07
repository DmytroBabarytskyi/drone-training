"""Stage the minimal code needed to train MAPPO on SwarmInterceptEnv as a
PRIVATE Kaggle dataset. Copies an explicit allow-list only -- no .env, no runs/,
no datasets/, no secrets.

    python kaggle/package_dataset.py <staging_dir>
    kaggle datasets create -p <staging_dir> --dir-mode zip      # private by default
    kaggle datasets version -p <staging_dir> --dir-mode zip -m "update"
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET_ID = "dmytrobabarytskyi/swarm-intercept-mappo-code"
FILES = [
    "src/dronesim/__init__.py",
    "src/dronesim/core/__init__.py",
    "src/dronesim/core/config.py",
    "src/dronesim/ml/__init__.py",
    "src/dronesim/ml/swarm/__init__.py",
    "src/dronesim/ml/swarm/swarm_env.py",
    "src/dronesim/ml/swarm/intercept_predictor.py",
    "src/dronesim/ml/swarm/analytic_policy.py",
    "configs/ml/swarm_intercept.yaml",
    "configs/ml/mappo_swarm_intercept_seed0.yaml",
    "configs/ml/mappo_swarm_intercept_seed1.yaml",
    "configs/ml/mappo_swarm_intercept_seed2.yaml",
    "scripts/train_swarm_intercept_mappo.py",
    "scripts/train_swarm_intercept_ppo_w3b.py",
    "scripts/w3b_common.py",
    "scripts/train_swarm_intercept_bc.py",
]


def main(staging: str) -> None:
    out = Path(staging)
    if out.exists():
        shutil.rmtree(out)
    root = out / "drone_training_min"
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)
    for f in root.rglob("*"):
        assert f.suffix in {".py", ".yaml", ""}, f
        assert ".env" not in f.name, f
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": "swarm-intercept-mappo-code",
        "id": DATASET_ID,
        "licenses": [{"name": "other"}],
    }, indent=2))
    print(f"staged {len(FILES)} files under {root}")


if __name__ == "__main__":
    main(sys.argv[1])
