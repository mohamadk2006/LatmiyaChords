"""Live progress of the cross-validation trainings (29 Nov). Read-only: it only reads the logs.

Reads outputs/logs/<prefix>_f<k>_s<s>.log (night.py prints one PROGRESS line per epoch) and shows, per
training: state, epoch, best validation so far, epochs without improvement (stops at 6, or at 40 epochs),
time per epoch; then overall progress and an estimated finish time (pool of JOBS trainings at once; a
training's length is guessed from the finished ones, default 17 epochs).
Usage: python src/cv_progress.py [prefix=cv2034] [JOBS=12] [--once]
"""
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
P = args[0] if args else "cv2034"
JOBS = int(args[1]) if len(args) > 1 else 12
ONCE = "--once" in sys.argv
PROG = re.compile(r"PROGRESS epoch (\d+)/(\d+) val ([\d.]+) best ([\d.]+) wait (\d+)/(\d+) secs (\d+)")
DONE = re.compile(r"val ([\d.]+) train ([\d.]+) \((\d+) epochs, (\d+)s\)")


def fmt(s):
    s = int(max(s, 0)); return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def bar(frac, n=30):
    k = int(round(frac * n)); return "#" * k + "." * (n - k)


def snapshot():
    cv = sorted(ROOT.glob("data/cv/fold[0-9]*.json"))
    suf = "_v5" if P.startswith("cv2034") else ""
    folds = sorted({int(p.stem[4]) for p in cv if p.stem[5:] == suf})
    jobs, now = [], time.time()
    for k in folds:
        for s in (0, 1, 2):
            log = ROOT / "outputs" / "logs" / f"{P}_f{k}_s{s}.log"
            model = ROOT / "models" / "exp" / f"night_{P}_f{k}_s{s}.pt"
            j = {"k": k, "s": s, "state": "waiting"}
            txt = log.read_text(errors="ignore") if log.exists() else ""
            d = DONE.search(txt)
            ps = PROG.findall(txt)
            if d and model.exists():
                j.update(state="done", val=float(d[1]), ep=int(d[3]), secs=int(d[4]))
            elif "Traceback" in txt or "Error" in txt:
                j.update(state="FAILED")
            elif log.exists():
                j["state"] = "running" if now - log.stat().st_mtime < 900 else "stalled?"
                j["age"] = now - log.stat().st_mtime
                if ps:
                    ep, mx, val, best, wait, pat, secs = ps[-1]
                    j.update(ep=int(ep), max=int(mx), val=float(val), best=float(best), wait=int(wait),
                             pat=int(pat), secs=int(secs) + j["age"], spe=int(secs) / int(ep))
                else:
                    j.update(ep=0, secs=now - log.stat().st_ctime)
            jobs.append(j)
    return jobs


def estimate(jobs):
    done = [j for j in jobs if j["state"] == "done"]
    typ = sorted(j["ep"] for j in done)[len(done) // 2] if done else 17
    spes = [j["spe"] for j in jobs if j.get("spe")] + [j["secs"] / j["ep"] for j in done]
    spe = sorted(spes)[len(spes) // 2] if spes else None
    if spe is None:
        return None, typ
    rem_run = []
    for j in jobs:
        if j["state"] == "running":
            ep = j.get("ep", 0)
            stop = min(j.get("max", 40), max(typ, ep + j.get("pat", 6) - j.get("wait", 0))) if ep else typ
            rem_run.append(max(stop - ep, 0.5) * j.get("spe", spe))
    waiting = [typ * spe] * sum(j["state"] == "waiting" for j in jobs)
    slots = sorted(rem_run + [0.0] * max(JOBS - len(rem_run), 0))[:max(JOBS, len(rem_run))]
    for w in waiting:                     # each waiting training starts when the first slot frees up
        slots.sort(); slots[0] += w
    return max(slots) if slots else 0.0, typ


def show():
    jobs = snapshot()
    n = len(jobs)
    nd = sum(j["state"] == "done" for j in jobs)
    nr = sum(j["state"] == "running" for j in jobs)
    eta, typ = estimate(jobs)
    out = [f"LatmiyaChords cross-validation  [{P}]   {time.strftime('%H:%M:%S')}   CPU load {os.getloadavg()[0]:.1f}", ""]
    out.append(f"{'fold':>4} {'seed':>4}  {'state':9} {'epoch':>7}  {'val':>6} {'best':>6}  {'no gain':>7}  {'per epoch':>9}  {'elapsed':>8}")
    for j in jobs:
        st = j["state"]
        if st == "done":
            row = f"{j['ep']:>7}  {'':>6} {j['val']:>6.3f}  {'':>7}  {fmt(j['secs'] / j['ep']):>9}  {fmt(j['secs']):>8}"
        elif st in ("running", "stalled?") and j.get("ep"):
            row = (f"{j['ep']:>3}/{j['max']:<3}  {j['val']:>6.3f} {j['best']:>6.3f}  {j['wait']:>3}/{j['pat']:<3}  "
                   f"{fmt(j['spe']):>9}  {fmt(j['secs']):>8}")
        elif st in ("running", "stalled?"):
            row = f"{'loading':>7}  {'':>6} {'':>6}  {'':>7}  {'':>9}  {fmt(j['secs']):>8}"
        else:
            row = ""
        out.append(f"{j['k']:>4} {j['s']:>4}  {st:9} {row}")
    # overall: finished trainings + share of the typical length done by the running ones
    part = sum(min(j.get("ep", 0) / typ, 0.95) for j in jobs if j["state"] == "running")
    frac = (nd + part) / max(n, 1)
    out += ["", f"done {nd}/{n}, running {nr}   [{bar(frac)}] {frac * 100:4.0f}%"]
    if nd == n and n:
        out.append("ALL TRAININGS FINISHED - bring the SSD back to the MacBook.")
    elif eta is not None:
        out.append(f"estimated time left ~{fmt(eta)}  (finish around {time.strftime('%H:%M', time.localtime(time.time() + eta))}; "
                   f"a training stops after 6 epochs without gain, typically ~{typ} epochs)")
    else:
        out.append("estimated time left: after the first epochs finish")
    if any(j["state"] == "FAILED" for j in jobs):
        out.append("A training FAILED: send a screenshot of outputs/logs/" + P + "_f<fold>_s<seed>.log")
    if any(j["state"] == "stalled?" for j in jobs):
        out.append("A training has written nothing for 15 min: check that TRAIN.command is still running.")
    return "\n".join(out)


if __name__ == "__main__":
    if ONCE:
        print(show()); sys.exit()
    try:
        while True:
            txt = show()
            print("\033[2J\033[H" + txt + "\n\n(updates every 15 s; close this window any time, training continues)", flush=True)
            time.sleep(15)
    except KeyboardInterrupt:
        pass
