"""Compute every number and figure used in the paper from the saved run logs.

Usage: python make_paper_numbers.py <study_dir>   (study_dir contains results/ and robust/)
Writes <study_dir>/paper/numbers.json and <study_dir>/paper/fig_*.pdf
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
OUT = f"{D}/paper"
os.makedirs(OUT, exist_ok=True)
FS = [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20]


def load(pat):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{D}/{pat}"))]


def evolved(f, mode, regime="darwinian"):
    rs = load(f"results/f{f}_{regime}_mlp_{mode}_s*.json")
    if regime == "darwinian":
        rs += load(f"robust/more_f{f}_{mode}_s*.json")
    return rs


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mse(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


peaceful = lambda r: r["attack_rate"] < 0.5
N = {}

# ---- benchmarks and thresholds -------------------------------------------------------------
for mode in ("sp", "wm"):
    aa = [r for f in FS for r in load(f"results/f{f}_darwinian_always_attack_{mode}_s*.json")]
    q = np.mean([r["has_nb"] for r in aa])
    N[f"q_{mode}"] = float(q)
    N[f"threshold_{mode}"] = float(18 * q - 0.3)
    N[f"W_nash_{mode}"] = float(np.mean([r["welfare"] for r in aa]))
    N[f"n_always_attack_{mode}"] = len(aa)

# ---- per-f table ---------------------------------------------------------------------------
rows = {}
for mode in ("sp", "wm"):
    for f in FS:
        rs = evolved(f, mode)
        k = sum(peaceful(r) for r in rs)
        lo, hi = wilson(k, len(rs))
        af = load(f"results/f{f}_darwinian_always_forage_{mode}_s*.json")
        rows[f"{mode}_{f}"] = dict(
            f=f, n=len(rs), attack=mse([r["attack_rate"] * 100 for r in rs]),
            welfare=mse([r["welfare"] for r in rs]), W_coop=float(np.mean([r["welfare"] for r in af])),
            peaceful=k / len(rs), peaceful_ci=(lo, hi),
            assort=float(np.nanmean([r.get("assort", np.nan) for r in rs[:10]])),
            attack_given_adjacent=float(np.mean([r["enc_attack"] for r in rs]) * 100),
            attack_given_alone=float(np.mean([(r["attack_rate"] - r["has_nb"] * r["enc_attack"]) / (1 - r["has_nb"])
                                              for r in rs]) * 100))
N["rows"] = rows

# ---- matched-distance comparison --------------------------------------------------------
N["matched"] = []
for f_wm, f_sp in ((6, 11), (8, 13), (9, 14)):
    N["matched"].append(dict(
        wm=dict(f=f_wm, dist=N["threshold_wm"] - f_wm, **{k: rows[f"wm_{f_wm}"][k] for k in ("peaceful", "peaceful_ci", "n")}),
        sp=dict(f=f_sp, dist=N["threshold_sp"] - f_sp, **{k: rows[f"sp_{f_sp}"][k] for k in ("peaceful", "peaceful_ci", "n")})))

# ---- selection strength, long runs ----------------------------------------------------------
N["beta"] = {}
for tag, rs in (("0.5", load("robust/beta0.5_f12_sp_s*.json")), ("1.0", evolved(12, "sp")),
                ("2.0", load("robust/beta2.0_f12_sp_s*.json"))):
    k = sum(peaceful(r) for r in rs)
    N["beta"][tag] = dict(n=len(rs), peaceful=k / len(rs), ci=wilson(k, len(rs)),
                          welfare=mse([r["welfare"] for r in rs]))
long = load("robust/long_f12_sp_s*.json")
fin = np.array([r["attack_rate"] for r in long])
N["long"] = dict(n=len(long), peaceful=int((fin < 0.2).sum()), mixed=int(((fin >= 0.2) & (fin < 0.8)).sum()),
                 aggressive=int((fin >= 0.8).sum()), final_attack=sorted((fin * 100).round(1).tolist()))

# ---- Baldwinian vs Darwinian ------------------------------------------------------------------
bd = []
for f in FS:
    b = load(f"results/f{f}_baldwinian_mlp_sp_s*.json")
    d = load(f"results/f{f}_darwinian_mlp_sp_s*.json")
    bd.append(dict(f=f, bald_attack=float(np.mean([r["attack_rate"] for r in b]) * 100),
                   darw_attack=float(np.mean([r["attack_rate"] for r in d]) * 100),
                   bald_W=float(np.mean([r["welfare"] for r in b])), darw_W=float(np.mean([r["welfare"] for r in d])),
                   bald_peace=float(np.mean([peaceful(r) for r in b])), darw_peace=float(np.mean([peaceful(r) for r in d]))))
N["baldwin"] = bd
N["total_runs"] = len(glob.glob(f"{D}/results/*.json")) + len(glob.glob(f"{D}/robust/*.json"))
N["extinct"] = sum(r["extinct"] for p in ("results/*.json", "robust/*.json") for r in load(p))
json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1)

# ---- figures -------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9})
C = {"sp": "#1f6fb4", "wm": "#d9711c"}
LAB = {"sp": "spatial (local dispersal)", "wm": "well-mixed (positions shuffled)"}

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for mode in ("sp", "wm"):
    x = FS
    a = [rows[f"{mode}_{f}"]["attack"] for f in FS]
    w = [rows[f"{mode}_{f}"]["welfare"] for f in FS]
    ax[0].errorbar(x, [m for m, _ in a], [s for _, s in a], color=C[mode], marker="o", ms=3, capsize=2, label=LAB[mode])
    ax[0].axvline(N[f"threshold_{mode}"], color=C[mode], ls=":", lw=1)
    ax[1].errorbar(x, [m for m, _ in w], [s for _, s in w], color=C[mode], marker="o", ms=3, capsize=2, label=f"evolved, {mode}")
    ax[1].axhline(N[f"W_nash_{mode}"], color=C[mode], ls="--", lw=1, label=f"Nash (all attack), {mode}")
ax[1].plot(FS, [rows[f"sp_{f}"]["W_coop"] for f in FS], color="green", ls="-.", lw=1, label="all forage")
ax[0].set(xlabel="forage value $f$", ylabel="attack rate (%)", title="(a) evolved attack rate")
ax[1].set(xlabel="forage value $f$", ylabel="welfare (energy / agent-step)", title="(b) welfare")
ax[0].legend(fontsize=7, loc="lower left")
ax[1].legend(fontsize=6.5, loc="upper left")
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_sweep.pdf")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
rng = np.random.default_rng(0)
for i, mode in enumerate(("wm", "sp")):
    for f in FS:
        rs = evolved(f, mode)
        y = [r["attack_rate"] * 100 for r in rs]
        ax[i].scatter(f + rng.uniform(-0.25, 0.25, len(y)), y, s=5, color=C[mode], alpha=0.6)
    ax[i].axvline(N[f"threshold_{mode}"], color="k", ls=":", lw=1)
    ax[i].set(title=f"({'ab'[i]}) {LAB[mode]}", xlabel="forage value $f$")
    ax[i].grid(alpha=0.3)
ax[0].set_ylabel("final attack rate per seed (%)")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_seeds.pdf")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
bs = ["0.5", "1.0", "2.0"]
p = [N["beta"][b]["peaceful"] * 100 for b in bs]
err = [[(N["beta"][b]["peaceful"] - N["beta"][b]["ci"][0]) * 100 for b in bs],
       [(N["beta"][b]["ci"][1] - N["beta"][b]["peaceful"]) * 100 for b in bs]]
ax[0].bar(bs, p, yerr=err, color=C["sp"], capsize=3)
ax[0].set(xlabel=r"selection strength $\beta$", ylabel="seeds ending peaceful (%)", title="(a) $f=12$, spatial")
for r in long:
    ax[1].plot(r["ts"]["t"], np.array(r["ts"]["attack"]) * 100, lw=0.8, color=C["sp"], alpha=0.7)
ax[1].set(xlabel="step", ylabel="attack rate (%)", title="(b) 12,000-step runs, $f=12$")
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_robust.pdf")
print(json.dumps({k: v for k, v in N.items() if k not in ("rows", "baldwin")}, indent=1))
