"""Null / analytic baselines on the W3b VALIDATION scenarios (900000..900199)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np
from w3b_common import analytic_policy, evaluate, make_env
env = make_env()
res = {"null": evaluate(env, lambda o: np.zeros(env.action_space.shape))}
for g, n in ((0.0, "analytic hex"), (1.2, "analytic hex + repulsion")):
    act, reset = analytic_policy(env, g)
    res[n] = evaluate(env, act, reset=reset)
for k, v in res.items():
    print(f"{k:26s} val hit {v['hit_rate']:.3f} coll {v['collision_rate']:.2f}")
    v.pop("hit_flags")
json.dump(res, open(Path(__file__).with_name("val_baselines.json"), "w"), indent=1)
