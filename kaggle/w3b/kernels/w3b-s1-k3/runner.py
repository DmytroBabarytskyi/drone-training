"""W3b Kaggle job runner (generated; no secrets). Runs JOBS with a pool of
WORKERS single-threaded processes, longest-first. Each job writes into
/kaggle/working/out/<name>/ (model snapshots, .val.csv curve, progress, log)."""
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

JOBS = json.loads(r'''[{"name": "ppo_P07_s100", "arch": "ppo", "point": {"id": "P07", "learning_rate": 0.001, "ent_coef": 0.001, "clip_range": 0.2, "rollout_batch": [4096, 1024], "width": 256}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P07_s100/model.zip", "--set", "learning_rate=0.001", "ent_coef=0.001", "clip_range=0.2", "n_steps=4096", "batch_size=1024", "width=256", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.46}, {"name": "ppo_P13_s100", "arch": "ppo", "point": {"id": "P13", "learning_rate": 0.0001, "ent_coef": 0.01, "clip_range": 0.3, "rollout_batch": [2048, 256], "width": 128}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P13_s100/model.zip", "--set", "learning_rate=0.0001", "ent_coef=0.01", "clip_range=0.3", "n_steps=2048", "batch_size=256", "width=128", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.35}, {"name": "ppo_P11_s100", "arch": "ppo", "point": {"id": "P11", "learning_rate": 0.0003, "ent_coef": 0.01, "clip_range": 0.1, "rollout_batch": [2048, 256], "width": 256}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P11_s100/model.zip", "--set", "learning_rate=0.0003", "ent_coef=0.01", "clip_range=0.1", "n_steps=2048", "batch_size=256", "width=256", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.46}, {"name": "ppo_P15_s100", "arch": "ppo", "point": {"id": "P15", "learning_rate": 0.001, "ent_coef": 0.0, "clip_range": 0.1, "rollout_batch": [2048, 256], "width": 128}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P15_s100/model.zip", "--set", "learning_rate=0.001", "ent_coef=0.0", "clip_range=0.1", "n_steps=2048", "batch_size=256", "width=128", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.35}, {"name": "ppo_P12_s100", "arch": "ppo", "point": {"id": "P12", "learning_rate": 0.001, "ent_coef": 0.0, "clip_range": 0.1, "rollout_batch": [2048, 1024], "width": 256}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P12_s100/model.zip", "--set", "learning_rate=0.001", "ent_coef=0.0", "clip_range=0.1", "n_steps=2048", "batch_size=1024", "width=256", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.46}, {"name": "ppo_P01_s100", "arch": "ppo", "point": {"id": "P01", "learning_rate": 0.0003, "ent_coef": 0.0, "clip_range": 0.2, "rollout_batch": [2048, 256], "width": 64}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P01_s100/model.zip", "--set", "learning_rate=0.0003", "ent_coef=0.0", "clip_range=0.2", "n_steps=2048", "batch_size=256", "width=64", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.31}, {"name": "ppo_P14_s100", "arch": "ppo", "point": {"id": "P14", "learning_rate": 0.0003, "ent_coef": 0.001, "clip_range": 0.2, "rollout_batch": [4096, 1024], "width": 256}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P14_s100/model.zip", "--set", "learning_rate=0.0003", "ent_coef=0.001", "clip_range=0.2", "n_steps=4096", "batch_size=1024", "width=256", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.46}, {"name": "ppo_P03_s100", "arch": "ppo", "point": {"id": "P03", "learning_rate": 0.001, "ent_coef": 0.0, "clip_range": 0.3, "rollout_batch": [2048, 64], "width": 64}, "seed": 100, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_ppo_w3b.py", "--out", "OUT/ppo_P03_s100/model.zip", "--set", "learning_rate=0.001", "ent_coef=0.0", "clip_range=0.3", "n_steps=2048", "batch_size=64", "width=64", "seed=100", "total_timesteps=1000000", "--val-every", "100000"], "est_h": 0.31}]''')
WORKERS = 4
T0 = time.time()
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)

for mod in ("omegaconf", "gymnasium", "stable_baselines3"):
    try: __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        {"stable_baselines3": "stable-baselines3"}.get(mod, mod)], check=False)

hits = list(Path("/kaggle/input").rglob("train_swarm_intercept_mappo.py"))
if not hits:
    z = next(Path("/kaggle/input").rglob("*.zip")); zipfile.ZipFile(z).extractall("/kaggle/working/unz")
    hits = list(Path("/kaggle/working/unz").rglob("train_swarm_intercept_mappo.py"))
REPO = Path("/kaggle/tmp_repo")
if REPO.exists(): shutil.rmtree(REPO)
shutil.copytree(hits[0].parents[1], REPO)

info = {"cpu_count": os.cpu_count(), "workers": WORKERS,
        "cpu_model": subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True,
                                    capture_output=True, text=True).stdout.strip(),
        "jobs": {}}
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
queue = sorted(JOBS, key=lambda j: -j["est_h"])
running = {}

def start(j):
    d = OUT / j["name"]; d.mkdir(parents=True, exist_ok=True)
    argv = [a.replace("OUT/", str(OUT) + "/") for a in j["argv"]]
    log = open(d / "train.log", "w")
    p = subprocess.Popen([sys.executable, str(REPO / argv[0]), *argv[1:]], cwd=REPO,
                         stdout=log, stderr=subprocess.STDOUT, env=env)
    info["jobs"][j["name"]] = {"start_s": round(time.time() - T0, 1), "est_h": j["est_h"]}
    (d / "job.json").write_text(json.dumps(j, indent=1))
    return p

while queue or running:
    while queue and len(running) < WORKERS:
        j = queue.pop(0); running[j["name"]] = start(j)
    time.sleep(20)
    for name, p in list(running.items()):
        if p.poll() is not None:
            info["jobs"][name].update(end_s=round(time.time() - T0, 1), exit=p.returncode)
            print(name, "exit", p.returncode, "after", info["jobs"][name]["end_s"] - info["jobs"][name]["start_s"], "s", flush=True)
            del running[name]
    (OUT / "runner_status.json").write_text(json.dumps(info, indent=1))

info["total_s"] = round(time.time() - T0, 1)
(OUT / "runner_status.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
