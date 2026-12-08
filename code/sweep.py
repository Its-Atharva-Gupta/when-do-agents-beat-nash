import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moran as M

OUT = sys.argv[1]
FS = [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20]
# (regime, policy, well_mixed, seeds)
CONDS = [("darwinian", "mlp", False, 10), ("darwinian", "mlp", True, 10),
         ("darwinian", "always_attack", False, 3), ("darwinian", "always_attack", True, 3),
         ("darwinian", "always_forage", False, 3), ("darwinian", "always_forage", True, 3),
         ("baldwinian", "mlp", False, 5)]
STEPS, WINDOW = 6000, 1500


def job(a):
    f, regime, policy, wm, seed = a
    path = f"{OUT}/f{f}_{regime}_{policy}_{'wm' if wm else 'sp'}_s{seed}.json"
    if os.path.exists(path):
        return path
    A = dict(steps=STEPS, measure_window=WINDOW, forage_mode="fixed", f=f, well_mixed=wm)
    t0 = time.time()
    s = M.MoranSim(2, regime, 10000 + 100 * f + seed, policy=policy, A=A)
    r = s.run()
    r.update(f=f, well_mixed=wm, seed=seed, secs=time.time() - t0, assumptions=s.A)
    with open(path, "w") as fh:
        json.dump(r, fh)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(f, rg, pol, wm, s) for (rg, pol, wm, n) in CONDS for f in FS for s in range(n)]
    with Pool(10) as pool:
        for i, p in enumerate(pool.imap_unordered(job, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]", flush=True)
