"""Run the cross-validation trainings as a pool (29 Nov; for the Mac Studio's 24 cores).

Every (fold, seed) is one `night.py gce` process; up to JOBS run at once, THREADS each.
Resumable: a fold/seed whose model already exists in models/exp is skipped.
Usage: python src/run_cv_pool.py <tag prefix> <split suffix> [JOBS=12] [THREADS=2]
  e.g. python src/run_cv_pool.py cv2034 _v5      -> data/cv/fold<k>_v5.json, models night_cv2034_f<k>_s<s>.pt
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P, SUF = sys.argv[1], sys.argv[2]
JOBS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
folds = sorted(int(p.stem[4]) for p in (ROOT / "data" / "cv").glob(f"fold[0-9]{SUF}.json"))
todo = [(k, s) for k in folds for s in (0, 1, 2)
        if not (ROOT / "models" / "exp" / f"night_{P}_f{k}_s{s}.pt").exists()]
(ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
print(f"{time.strftime('%H:%M')} {len(todo)} trainings to run, {JOBS} at a time", flush=True)


def one(job):
    k, s = job
    log = ROOT / "outputs" / "logs" / f"{P}_f{k}_s{s}.log"
    env = dict(os.environ, SPLIT=f"cv/fold{k}{SUF}.json")
    with log.open("w") as f:
        r = subprocess.run([sys.executable, str(ROOT / "src" / "night.py"), "gce", "--seeds", str(s),
                            "--threads", str(THREADS), "--tag", f"{P}_f{k}"], env=env, stdout=f, stderr=subprocess.STDOUT)
    line = next((x for x in log.read_text().splitlines() if " epochs, " in x), f"FAILED (exit {r.returncode}), see {log.name}")
    print(f"{time.strftime('%H:%M')} fold {k} seed {s}: {line}", flush=True)


with ThreadPoolExecutor(JOBS) as ex:
    list(ex.map(one, todo))
done = len(list((ROOT / "models" / "exp").glob(f"night_{P}_f*_s*.pt")))
print(f"{time.strftime('%H:%M')} TRAINING_DONE: {done} of {len(folds) * 3} models", flush=True)
