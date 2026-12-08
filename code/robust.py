import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moran as M
OUT = "robust"

def job(a):
    tag, f, wm, seed, extra = a
    path = f"{OUT}/{tag}_f{f}_{'wm' if wm else 'sp'}_s{seed}.json"
    if os.path.exists(path):
        return path
    A = {**dict(steps=6000, measure_window=1500, forage_mode="fixed", f=f, well_mixed=wm), **extra}
    s = M.MoranSim(2, "darwinian", 50000 + 100 * f + seed + {"more": 0, "beta0.5": 30, "beta2.0": 60, "long": 90}[tag], A=A)
    r = s.run(); r.update(tag=tag, f=f, well_mixed=wm, seed=seed, assumptions=s.A)
    json.dump(r, open(path, "w"))
    return path

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [("more", f, wm, s, {}) for f in (10, 11, 12, 13, 14) for wm in (False, True) for s in range(10, 30)]
    jobs += [("more", f, True, s, {}) for f in (6, 8, 9) for s in range(10, 30)]
    jobs += [(f"beta{b}", 12, False, s, dict(beta=b)) for b in (0.5, 2.0) for s in range(10)]
    jobs += [("long", 12, False, s, dict(steps=12000, measure_window=1500)) for s in range(10)]
    with Pool(10) as pool:
        for i, p in enumerate(pool.imap_unordered(job, jobs), 1):
            if i % 50 == 0 or i == len(jobs): print(f"[{i}/{len(jobs)}]", flush=True)
