"""Split a jobs JSON over K private Kaggle kernels (longest-processing-time
assignment) and write one kernel folder per kernel.

    python kaggle/w3b/build_kernels.py stage1.json --kernels 5 --workers 4 --prefix w3b-s1 [--gpu]
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "dmytrobabarytskyi/swarm-intercept-mappo-code"

ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("--kernels", type=int, default=5)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--prefix", required=True)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--kernel-sources", nargs="*", default=[])
a = ap.parse_args()
jobs = json.load(open(a.jobs))["jobs"]
# LPT over K*W slots, then group slots by kernel
slots = [[0.0, []] for _ in range(a.kernels * a.workers)]
for j in sorted(jobs, key=lambda j: -j["est_h"]):
    s = min(slots, key=lambda s: s[0]); s[0] += j["est_h"]; s[1].append(j)
tmpl = (HERE / "runner_template.py").read_text()
for k in range(a.kernels):
    ks = slots[k * a.workers:(k + 1) * a.workers]
    kj = [j for s in ks for j in s[1]]
    d = HERE / "kernels" / f"{a.prefix}-k{k}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "runner.py").write_text(tmpl.replace("__JOBS__", json.dumps(kj)).replace("__WORKERS__", str(a.workers)))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"dmytrobabarytskyi/{a.prefix}-k{k}", "title": f"{a.prefix}-k{k}",
        "code_file": "runner.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true" if a.gpu else "false",
        "enable_internet": "true", "dataset_sources": [DATASET],
        "competition_sources": [], "kernel_sources": a.kernel_sources}, indent=1))
    print(d.name, len(kj), "jobs, max slot", round(max(s[0] for s in ks), 2), "h:",
          ", ".join(j["name"] for j in kj))
