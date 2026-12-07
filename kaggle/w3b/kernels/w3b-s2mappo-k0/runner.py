"""W3b Kaggle job runner (generated; no secrets). Runs JOBS with a pool of
WORKERS single-threaded processes, longest-first. Each job writes into
/kaggle/working/out/<name>/ (model snapshots, .val.csv curve, progress, log)."""
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

JOBS = json.loads(r'''[{"name": "mappo_P02_s101", "arch": "mappo", "point": {"id": "P02", "learning_rate": 0.0001, "ent_coef": 0.01, "clip_range": 0.1, "rollout_batch": [2048, 64], "width": 256}, "seed": 101, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P02_s101/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0001", "ent_coef=0.01", "clip_range=0.1", "n_steps_per_env=128", "batch_size=64", "policy.actor_hidden=[256,256]", "policy.critic_hidden=[256,256]", "seed=101", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 3.3}, {"name": "mappo_P02_s102", "arch": "mappo", "point": {"id": "P02", "learning_rate": 0.0001, "ent_coef": 0.01, "clip_range": 0.1, "rollout_batch": [2048, 64], "width": 256}, "seed": 102, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P02_s102/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0001", "ent_coef=0.01", "clip_range=0.1", "n_steps_per_env=128", "batch_size=64", "policy.actor_hidden=[256,256]", "policy.critic_hidden=[256,256]", "seed=102", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 3.3}, {"name": "mappo_P13_s101", "arch": "mappo", "point": {"id": "P13", "learning_rate": 0.0001, "ent_coef": 0.01, "clip_range": 0.3, "rollout_batch": [2048, 256], "width": 128}, "seed": 101, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P13_s101/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0001", "ent_coef=0.01", "clip_range=0.3", "n_steps_per_env=128", "batch_size=256", "policy.actor_hidden=[128,128]", "policy.critic_hidden=[128,128]", "seed=101", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 1.2}, {"name": "mappo_P05_s101", "arch": "mappo", "point": {"id": "P05", "learning_rate": 0.0003, "ent_coef": 0.0, "clip_range": 0.1, "rollout_batch": [2048, 256], "width": 128}, "seed": 101, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P05_s101/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0003", "ent_coef=0.0", "clip_range=0.1", "n_steps_per_env=128", "batch_size=256", "policy.actor_hidden=[128,128]", "policy.critic_hidden=[128,128]", "seed=101", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 1.2}, {"name": "mappo_P13_s102", "arch": "mappo", "point": {"id": "P13", "learning_rate": 0.0001, "ent_coef": 0.01, "clip_range": 0.3, "rollout_batch": [2048, 256], "width": 128}, "seed": 102, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P13_s102/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0001", "ent_coef=0.01", "clip_range=0.3", "n_steps_per_env=128", "batch_size=256", "policy.actor_hidden=[128,128]", "policy.critic_hidden=[128,128]", "seed=102", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 1.2}, {"name": "mappo_P05_s102", "arch": "mappo", "point": {"id": "P05", "learning_rate": 0.0003, "ent_coef": 0.0, "clip_range": 0.1, "rollout_batch": [2048, 256], "width": 128}, "seed": 102, "steps": 1000000, "argv": ["scripts/train_swarm_intercept_mappo.py", "--config", "ml/mappo_swarm_intercept_seed0", "--out", "OUT/mappo_P05_s102/model.pt", "--val-every", "100000", "--set", "learning_rate=0.0003", "ent_coef=0.0", "clip_range=0.1", "n_steps_per_env=128", "batch_size=256", "policy.actor_hidden=[128,128]", "policy.critic_hidden=[128,128]", "seed=102", "total_timesteps=1000000", "save_at_timesteps=[]"], "est_h": 1.2}]''')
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
