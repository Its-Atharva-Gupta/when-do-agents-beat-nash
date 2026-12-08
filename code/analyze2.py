import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

runs = defaultdict(list)
for p in glob.glob(f"{RES}/*.json"):
    r = json.load(open(p))
    runs[(r["regime"], r["policy"], r["well_mixed"], r["f"])].append(r)
FS = sorted({k[3] for k in runs})


def stat(rs, key):
    x = np.array([r.get(key, np.nan) for r in rs], float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, 0
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return x.mean(), se, len(x)


T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def ci_diff(a, b):
    """Welch difference of means a - b with a 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 9
    t = T975.get(int(max(1, min(9, np.floor(dof)))), 1.96) if dof < 10 else 1.96 + 2.4 / dof
    return d, d - t * se, d + t * se


lines = []
P = lines.append
summary = {}
for wm in (False, True):
    mode = "well-mixed" if wm else "spatial"
    P(f"\n## {mode}\n")
    P("| f | attack % (evolved) | welfare evolved | welfare Nash (always-attack) | welfare cooperative (always-forage) "
      "| evolved - Nash (95% CI) | share of cooperation gain captured | temptation to attack (dE attack - dE forage) "
      "| P(neighbour) in all-Hawk pop | predicted Hawk-dominance threshold 18q-0.3 | dove fraction | assortment |")
    P("|" + "---|" * 12)
    for f in FS:
        ev = runs.get(("darwinian", "mlp", wm, f), [])
        aa = runs.get(("darwinian", "always_attack", wm, f), [])
        af = runs.get(("darwinian", "always_forage", wm, f), [])
        if not ev or not aa or not af:
            continue
        we = [r["welfare"] for r in ev if np.isfinite(r["welfare"])]
        wn = [r["welfare"] for r in aa]
        wc = stat(af, "welfare")[0]
        d, lo, hi = ci_diff(we, wn)
        share = (np.mean(we) - np.mean(wn)) / (wc - np.mean(wn)) if wc > np.mean(wn) else np.nan
        tempt = np.array([r["att_gain"] - r["for_gain"] for r in ev
                          if np.isfinite(r["att_gain"]) and np.isfinite(r["for_gain"])])
        q = stat(aa, "has_nb")[0]
        thr = 18 * q - 0.3
        att = stat(ev, "attack_rate")
        row = dict(f=f, attack=att[0], attack_se=att[1], W_ev=np.mean(we),
                   W_ev_se=np.std(we, ddof=1) / np.sqrt(len(we)), W_nash=np.mean(wn), W_coop=wc,
                   diff=d, lo=lo, hi=hi, share=share, tempt=tempt.mean() if len(tempt) else np.nan,
                   q=q, thr=thr, dove=stat(ev, "dove_frac")[0], assort=stat(ev, "assort")[0], n=len(we))
        summary[(wm, f)] = row
        P(f"| {f} | {att[0] * 100:.1f} ± {att[1] * 100:.1f} | {row['W_ev']:.2f} ± {row['W_ev_se']:.2f} | "
          f"{row['W_nash']:.2f} | {wc:.2f} | {d:+.2f} ({lo:+.2f}, {hi:+.2f}) | "
          f"{share * 100 if np.isfinite(share) else float('nan'):.0f}% | {row['tempt']:+.2f} | {q:.2f} | {thr:.1f} | "
          f"{row['dove']:.2f} | {row['assort']:+.2f} |")

P("\n## Baldwinian (learning) vs Darwinian, spatial: attack rate and welfare\n")
P("| f | Darwinian attack % | Baldwinian attack % | Darwinian welfare | Baldwinian welfare |")
P("|---|---|---|---|---|")
for f in FS:
    d = runs.get(("darwinian", "mlp", False, f), [])
    b = runs.get(("baldwinian", "mlp", False, f), [])
    if d and b:
        P(f"| {f} | {stat(d, 'attack_rate')[0] * 100:.1f} | {stat(b, 'attack_rate')[0] * 100:.1f} | "
          f"{stat(d, 'welfare')[0]:.2f} | {stat(b, 'welfare')[0]:.2f} |")

ext = sum(r["extinct"] for rs in runs.values() for r in rs)
P(f"\nTotal runs: {sum(len(v) for v in runs.values())}, extinct: {ext}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
for wm, col, lab in ((False, "C0", "spatial"), (True, "C1", "well-mixed")):
    rows = [summary[(wm, f)] for f in FS if (wm, f) in summary]
    x = [r["f"] for r in rows]
    ax[0].errorbar(x, [r["attack"] * 100 for r in rows], [r["attack_se"] * 100 for r in rows], color=col,
                   marker="o", capsize=3, label=f"evolved, {lab}")
    thr = np.mean([r["thr"] for r in rows])
    ax[0].axvline(thr, color=col, ls=":", label=f"predicted switch, {lab} (f={thr:.1f})")
    ax[1].errorbar(x, [r["W_ev"] for r in rows], [r["W_ev_se"] for r in rows], color=col, marker="o",
                   capsize=3, label=f"evolved, {lab}")
    ax[1].plot(x, [r["W_nash"] for r in rows], color=col, ls="--", label=f"Nash: always-attack, {lab}")
    ax[2].plot(x, [r["tempt"] for r in rows], color=col, marker="o", label=lab)
    ax[3].plot(x, [r["dove"] for r in rows], color=col, marker="o", label=f"dove fraction, {lab}")
    ax[3].plot(x, [r["assort"] for r in rows], color=col, marker="s", ls="--", label=f"assortment, {lab}")
rows = [summary[(False, f)] for f in FS if (False, f) in summary]
ax[1].plot([r["f"] for r in rows], [r["W_coop"] for r in rows], "g-.", label="cooperative: always-forage")
ax[2].axhline(0, color="k", lw=0.8)
ax[3].axhline(0, color="k", lw=0.8)
ax[0].set(title="Attack rate of evolved agents (%)", xlabel="forage value f")
ax[1].set(title="Welfare (mean energy gain per agent-step)", xlabel="forage value f")
ax[2].set(title="Temptation: dE(attack) - dE(forage)", xlabel="forage value f")
ax[3].set(title="Do peaceful agents cluster?", xlabel="forage value f")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/f_sweep.png", dpi=130)

open(f"{OUT}/results.md", "w").write("\n".join(lines) + "\n")
json.dump({f"{'wm' if k[0] else 'sp'}_{k[1]}": v for k, v in summary.items()}, open(f"{OUT}/summary.json", "w"),
          indent=1, default=float)
print("\n".join(lines))
