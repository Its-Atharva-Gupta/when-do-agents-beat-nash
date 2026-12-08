import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim as S

OUT = sys.argv[1]
SEEDS = range(int(sys.argv[2]))
STEPS = int(sys.argv[3])
WINDOW = int(sys.argv[4])
CONDS = sys.argv[5].split(",")      # regime:policy:variant, e.g. baldwinian:mlp:paper
TIERS = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [1, 2, 3, 4, 5]


VARIANTS = {"paper": {}, "conserve": dict(steal=15.0, forage_radius=1)}


def job(args):
    tier, regime, policy, variant, seed = args
    path = f"{OUT}/t{tier}_{regime}_{policy}_{variant}_s{seed}.json"
    if os.path.exists(path):
        return path
    A = dict(S.ASSUMPTIONS, steps=STEPS, measure_window=WINDOW, **VARIANTS[variant])
    t0 = time.time()
    res = S.Sim(tier, regime, 1000 * tier + seed, policy=policy, A=A).run()
    res.update(seed=seed, variant=variant, secs=time.time() - t0, assumptions=A)
    with open(path, "w") as f:
        json.dump(res, f)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(t, *c.split(":"), s) for t in reversed(TIERS) for c in CONDS for s in SEEDS]
    with Pool(10) as pool:
        for i, p in enumerate(pool.imap_unordered(job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {os.path.basename(p)}", flush=True)
