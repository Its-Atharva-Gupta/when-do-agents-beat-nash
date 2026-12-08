import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RES = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
P_STAR = 41 / 95

PAPER = {  # Table 1 of main.pdf (Baldwinian)
    1: dict(pNN=58.12, att=15.96, E=90.50, R=1.071),
    2: dict(pNN=67.25, att=16.93, E=84.17, R=1.615),
    3: dict(pNN=70.83, att=17.10, E=75.70, R=2.135),
    4: dict(pNN=70.17, att=16.72, E=71.57, R=2.663),
    5: dict(pNN=70.06, att=16.92, E=69.78, R=3.252),
}

runs = defaultdict(list)
for p in sorted(glob.glob(f"{RES}/*.json")):
    r = json.load(open(p))
    runs[(r["variant"], r["regime"], r["policy"], r["tier"])].append(r)


def ms(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, 0
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, len(x)


def fmt(m, s, scale=1.0, d=2):
    return f"{m * scale:.{d}f} ± {s * scale:.{d}f}"


lines = []
P = lines.append
COLS = [("pop", "Pop (live)", 1, 0), ("attack_rate", "Attack rate %", 100, 2),
        ("enc_attack", "Attack given neighbour %", 100, 2),
        ("pNN_above_uniform", "pNN: frac agents att>1/7 %", 100, 1),
        ("pNN_att_gt_for", "pNN: frac att>forage %", 100, 1),
        ("pNN_steal_gt_food", "pNN: frac steal E>food E %", 100, 1),
        ("pNN_ever_hit", "pNN: frac ever hit %", 100, 1),
        ("E", "Mean energy", 1, 2), ("R", "Clark-Evans R (correct)", 1, 3),
        ("R_null", "R, random placement", 1, 3), ("R_nominal", "R using nominal N0", 1, 3),
        ("att_gain", "dE per Attack action", 1, 2), ("for_gain", "dE per Forage action", 1, 2)]

summary = {}
for key in sorted(runs):
    variant, regime, policy, tier = key
    rs = runs[key]
    row = {}
    for c, *_ in COLS:
        row[c] = ms([r.get(c) for r in rs])
    row["extinct"] = sum(r["extinct"] for r in rs)
    row["n"] = len(rs)
    summary[key] = row

for variant in ("paper", "conserve"):
    for regime, policy in (("baldwinian", "mlp"), ("darwinian", "mlp"), ("darwinian", "uniform")):
        keys = [k for k in summary if k[:3] == (variant, regime, policy)]
        if not keys:
            continue
        P(f"\n### variant={variant} regime={regime} policy={policy}\n")
        P("| Metric | " + " | ".join(f"L{k[3]}" for k in keys) + " |")
        P("|---|" + "---|" * len(keys))
        P("| seeds (extinct) | " + " | ".join(f"{summary[k]['n']} ({summary[k]['extinct']})" for k in keys) + " |")
        for c, name, sc, d in COLS:
            P(f"| {name} | " + " | ".join(fmt(*summary[k][c][:2], sc, d) for k in keys) + " |")
        # Nash gap for each definition
        for c, name, *_ in COLS:
            if c.startswith("pNN") or c in ("attack_rate", "enc_attack"):
                gaps = []
                for k in keys:
                    g = [abs(r[c] - P_STAR) * 100 for r in runs[k] if r.get(c) is not None]
                    gaps.append(fmt(*ms(g)[:2], 1, 1))
                P(f"| Nash gap using {name.split(':')[-1].strip()} | " + " | ".join(gaps) + " |")

# ---- correlation between R and gap is driven by tier only? --------------------------
P("\n### Paper's own R vs sqrt(N0)\n")
for t, N0 in zip(range(1, 6), (80, 180, 320, 500, 720)):
    P(f"- L{t}: R={PAPER[t]['R']:.3f}, R/sqrt(N0)={PAPER[t]['R'] / np.sqrt(N0):.4f}")

# ---- Experiment C: clustering ---------------------------------------------------------
P("\n## Experiment C: k-means on behaviour vectors [rho_att, rho_for, rho_mov, E] at Level 4\n")
expC = {}
for variant, regime, policy in (("paper", "baldwinian", "mlp"), ("paper", "darwinian", "uniform"),
                                ("conserve", "baldwinian", "mlp")):
    rs = runs.get((variant, regime, policy, 4), [])
    if not rs:
        continue
    sil_raw, sil_std, ari_energy, sizes, cents = defaultdict(list), defaultdict(list), [], [], []
    for r in rs:
        X = np.array(r.get("behavior", []))
        if len(X) < 20:
            continue
        Xs = StandardScaler().fit_transform(X)
        for k in range(2, 6):
            lr = KMeans(k, n_init=10, random_state=0).fit_predict(X)
            ls = KMeans(k, n_init=10, random_state=0).fit_predict(Xs)
            sil_raw[k].append(silhouette_score(X, lr))
            sil_std[k].append(silhouette_score(Xs, ls))
        km = KMeans(3, n_init=10, random_state=0).fit(X)
        le = KMeans(3, n_init=10, random_state=0).fit_predict(X[:, 3:4])
        ari_energy.append(adjusted_rand_score(km.labels_, le))
        order = np.argsort(-km.cluster_centers_[:, 3])
        sizes.append(np.bincount(km.labels_, minlength=3)[order] / len(X))
        cents.append(km.cluster_centers_[order])
    if not sizes:
        continue
    best_raw = {k: np.mean(v) for k, v in sil_raw.items()}
    best_std = {k: np.mean(v) for k, v in sil_std.items()}
    P(f"\n**{variant}/{regime}/{policy}** ({len(sizes)} seeds)\n")
    P("- silhouette, unscaled features: " + ", ".join(f"k={k}: {v:.3f}" for k, v in best_raw.items())
      + f" -> best k={max(best_raw, key=best_raw.get)}")
    P("- silhouette, standardised features: " + ", ".join(f"k={k}: {v:.3f}" for k, v in best_std.items())
      + f" -> best k={max(best_std, key=best_std.get)}")
    P(f"- adjusted Rand index between unscaled k=3 clusters and k-means on energy alone: "
      f"{np.mean(ari_energy):.3f} (1.0 = clusters are just energy bins)")
    C = np.mean(cents, 0)
    S_ = np.mean(sizes, 0)
    for i in range(3):
        P(f"- cluster {i + 1}: {S_[i] * 100:.1f}% of agents, attack {C[i, 0] * 100:.1f}%, forage "
          f"{C[i, 1] * 100:.1f}%, move {C[i, 2] * 100:.1f}%, energy {C[i, 3]:.1f}")
    expC[(variant, regime, policy)] = dict(sil_raw=best_raw, sil_std=best_std, ari=float(np.mean(ari_energy)))

# ---- Experiment D: paired Baldwinian - Darwinian energy -------------------------------
P("\n## Experiment D: Baldwinian minus Darwinian mean energy (paired by seed)\n")
rng = np.random.default_rng(0)
for variant in ("paper", "conserve"):
    for t in range(1, 6):
        b = {r["seed"]: r["E"] for r in runs.get((variant, "baldwinian", "mlp", t), [])}
        d = {r["seed"]: r["E"] for r in runs.get((variant, "darwinian", "mlp", t), [])}
        common = sorted(set(b) & set(d))
        if len(common) < 2:
            continue
        diff = np.array([b[s] - d[s] for s in common])
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        P(f"- {variant} L{t}: dE = {diff.mean():+.2f} (95% bootstrap CI {lo:+.2f} to {hi:+.2f}, n={len(diff)})")

# ---- figures --------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tiers = np.arange(1, 6)
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
style = {("paper", "baldwinian", "mlp"): ("Baldwinian NN (repro)", "C0", "o"),
         ("paper", "darwinian", "mlp"): ("Darwinian NN (repro)", "C1", "s"),
         ("paper", "darwinian", "uniform"): ("Uniform-random control", "0.5", "^"),
         ("conserve", "baldwinian", "mlp"): ("Baldwinian, energy-conserving variant", "C2", "D")}
for spec, (lab, col, mk) in style.items():
    rows = [summary.get(spec + (t,)) for t in tiers]
    if any(r is None for r in rows):
        continue
    for i, (c, sc) in enumerate((("attack_rate", 100), ("R", 1), ("E", 1))):
        m = np.array([r[c][0] for r in rows]) * sc
        s = np.array([r[c][1] for r in rows]) * sc
        ax[i].errorbar(tiers, m, s, color=col, marker=mk, label=lab, capsize=3)
ax[0].plot(tiers, [PAPER[t]["att"] for t in tiers], "k--x", label="Paper, Table 1")
ax[0].axhline(P_STAR * 100, color="r", ls=":", label="p* = 43.16%")
ax[0].set(title="Attack-action rate (%)", xlabel="Complexity level")
ax[1].plot(tiers, [PAPER[t]["R"] for t in tiers], "k--x", label="Paper, Table 1")
ax[1].axhline(2.1491, color="r", ls=":", label="Max possible R (hexagonal)")
ax[1].set(title="Clark-Evans R", xlabel="Complexity level")
ax[2].plot(tiers, [PAPER[t]["E"] for t in tiers], "k--x", label="Paper, Table 1")
ax[2].set(title="Mean population energy", xlabel="Complexity level")
for spec, (lab, col, mk) in style.items():
    rs = runs.get(spec + (4,), [])
    if rs:
        T = np.array(rs[0]["ts"]["t"])
        A_ = np.array([r["ts"]["attack"] for r in rs]) * 100
        ax[3].plot(T, A_.mean(0), color=col, label=lab)
ax[3].axhline(P_STAR * 100, color="r", ls=":")
ax[3].axhspan(15.96, 17.10, color="k", alpha=0.15, label="Paper's reported range")
ax[3].set(title="Attack rate over time, Level 4", xlabel="Step")
for a in ax:
    a.grid(alpha=0.3)
ax[0].legend(fontsize=7)
ax[1].legend(fontsize=7)
ax[3].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/repro_vs_paper.png", dpi=130)

# replicator dynamics of the paper's own reduced game
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
p = np.linspace(0, 1, 201)
EH, ED = -16.5 * p + 17.7, -45 * p + 30
ax[0].plot(p, EH - ED)
ax[0].axhline(0, color="k", lw=0.8)
ax[0].axvline(P_STAR, color="r", ls=":", label="p* = 43.16%")
ax[0].set(title="E(Hawk) - E(Dove) in the paper's matrix", xlabel="Hawk fraction p")
ax[0].legend()
for p0 in (0.1, 0.3, 0.42, 0.44, 0.6, 0.9):
    x, xs = p0, []
    for _ in range(400):
        xs.append(x)
        x += 0.002 * x * (1 - x) * ((-16.5 * x + 17.7) - (-45 * x + 30))
    ax[1].plot(xs, label=f"p0={p0}")
ax[1].axhline(P_STAR, color="r", ls=":")
ax[1].set(title="Replicator dynamics: p* repels", xlabel="time", ylabel="p")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/replicator.png", dpi=130)

open(f"{OUT}/results.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
