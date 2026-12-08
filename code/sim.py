"""Independent reimplementation of the simulator described in main.pdf, Sections 3 and 6.

Parameters the paper states are used exactly. Everything the paper leaves unspecified is
collected in ASSUMPTIONS and printed with each result, so nothing is silently chosen.
"""
import math
import numpy as np
from scipy.spatial import cKDTree

# ---- Parameters stated in the paper -------------------------------------------------
E_MAX = 130.0
FOOD_E = 30.0
C_BASE, C_MOVE, C_ATTACK = 0.15, 0.05, 0.30
STEAL, VICTIM = 18.0, 15.0
D_H, N_ACT, D_IN = 24, 7, 8
TAU_RL, LR, BETA_ENT = 32, 0.002, 0.01
REPRO_E = 75.0
P_MUT, SIG_MUT = 0.08, 0.18
FOOD_CAP_FRAC = 0.12
UP, DOWN, LEFT, RIGHT, FORAGE, ATTACK, REST = range(7)
MOVES = np.array([[0, 1], [0, -1], [-1, 0], [1, 0]])

TIERS = {
    1: dict(W=30, N0=80, lam=(3, 3), T=None, food="uniform"),
    2: dict(W=45, N0=180, lam=(5, 5), T=None, food="uniform"),
    3: dict(W=60, N0=320, lam=(1, 7), T=100, food="clusters"),
    4: dict(W=80, N0=500, lam=(2, 9), T=50, food="clusters"),
    5: dict(W=100, N0=720, lam=(2, 11), T=25, food="moving"),
}

# ---- Not specified in the paper: our choices -----------------------------------------
ASSUMPTIONS = dict(
    steps=4000, measure_window=1000,           # run length and averaging window
    init_E=60.0, child_E=40.0, parent_cost=20.0,  # energy bookkeeping for reproduction
    repro_radius=2, repro_cooldown=30,         # "proximate partner" = Chebyshev <= 2
    pop_cap_mult=2.0,                          # hard cap = 2 x N0 (attacks create +3 net energy)
    gamma=0.95,                                # reward-to-go discount inside a 32-step segment
    reward="per-step energy change",
    forage="eats pellet on own cell",
    attack_target="uniform random agent within Chebyshev <= 1",
    n_clusters=4, cluster_sigma_frac=1 / 12, focus_speed=0.5,
    init_food_frac=0.5,                        # of carrying capacity
    weight_init="N(0, 1/sqrt(fan_in))",
    steal=STEAL,                               # paper: 18 (non-conserving); variant: 15
    forage_radius=0,                           # 0 = own cell (Chebyshev), 1 = 3x3 neighbourhood
    ts_every=100,
    forage_mode="pellets",                     # "fixed": every Forage action yields exactly f
    f=FOOD_E,
    death_rate=0.0,                            # extra per-step random death probability
    well_mixed=False,                          # True: reshuffle all positions every step
)


def torus_delta(a, b, W):
    d = b - a
    return (d + W / 2) % W - W / 2


class Sim:
    def __init__(self, tier, regime, seed, policy="mlp", A=ASSUMPTIONS):
        self.cfg, self.A = TIERS[tier], A
        self.tier, self.regime, self.policy = tier, regime, policy
        self.rng = np.random.default_rng(seed)
        W = self.W = self.cfg["W"]
        self.N0 = self.cfg["N0"]
        self.cap = int(A["pop_cap_mult"] * self.N0)
        self.food_cap = int(FOOD_CAP_FRAC * W * W)
        self.lr = LR if regime == "baldwinian" else 0.0
        self.food = np.zeros((W, W), bool)
        self._spawn_food_uniform(int(A["init_food_frac"] * self.food_cap))
        self.centers = self.rng.uniform(0, W, (A["n_clusters"], 2))
        self.vel = self.rng.normal(0, 1, (A["n_clusters"], 2))
        self.vel *= A["focus_speed"] / np.linalg.norm(self.vel, axis=1, keepdims=True)
        n = self.N0
        self.pos = self.rng.integers(0, W, (n, 2))
        self.E = np.full(n, A["init_E"])
        self.cool = np.zeros(n, int)
        self.g = self._init_genomes(n)                     # inherited baseline priors theta_0
        self.w = {k: v.copy() for k, v in self.g.items()}  # lifetime (plastic) weights
        self._reset_buffers(n)
        self.stats = self._zero_stats(n)
        self.t = 0
        self.log = dict(pop=[], E=[], R=[], R_nominal=[], R_null=[], attack=[], enc_attack=[],
                        att_gain=[], for_gain=[], has_nb=[], welfare=[])
        self.ts = dict(t=[], pop=[], attack=[], E=[])
        self._ts_att = []

    # -- helpers --------------------------------------------------------------------
    def _init_genomes(self, n):
        r = self.rng
        return dict(W1=r.normal(0, 1 / math.sqrt(D_IN), (n, D_IN, D_H)), b1=np.zeros((n, D_H)),
                    W2=r.normal(0, 1 / math.sqrt(D_H), (n, D_H, N_ACT)), b2=np.zeros((n, N_ACT)))

    def _reset_buffers(self, n):
        self.bs = np.zeros((n, TAU_RL, D_IN))
        self.ba = np.zeros((n, TAU_RL), int)
        self.br = np.zeros((n, TAU_RL))
        self.bm = np.zeros((n, TAU_RL), bool)

    @staticmethod
    def _zero_stats(n):
        return {k: np.zeros(n) for k in
                ("steps", "att", "for", "mov", "rest", "att_hit", "e_food", "e_steal")}

    def _spawn_food_uniform(self, k):
        if k <= 0:
            return
        c = self.rng.integers(0, self.W, (k, 2))
        self._place(c)

    def _place(self, c):
        room = self.food_cap - int(self.food.sum())
        if room <= 0:
            return
        c = c[:room]
        self.food[c[:, 0], c[:, 1]] = True

    def _lam(self):
        lo, hi = self.cfg["lam"]
        T = self.cfg["T"]
        if T is None:
            return lo
        return hi if (self.t // T) % 2 == 0 else lo

    def _spawn(self):
        k = self.rng.poisson(self._lam())
        if k == 0:
            return
        if self.cfg["food"] == "uniform":
            return self._spawn_food_uniform(k)
        if self.cfg["food"] == "moving":
            self.centers = (self.centers + self.vel) % self.W
        which = self.rng.integers(0, len(self.centers), k)
        sig = self.A["cluster_sigma_frac"] * self.W
        c = np.rint(self.centers[which] + self.rng.normal(0, sig, (k, 2))).astype(int) % self.W
        self._place(c)

    def _observe(self):
        n, W = len(self.E), self.W
        s = np.zeros((n, D_IN))
        s[:, 0] = self.E / E_MAX
        self._nf = None
        fx = np.argwhere(self.food) if self.A["forage_mode"] == "pellets" else np.zeros((0, 2), int)
        if len(fx):
            tf = cKDTree(fx + 0.0, boxsize=W)
            df, jf = tf.query(self.pos + 0.0)
            d = torus_delta(self.pos, fx[jf], W)
            self._nf = (fx, jf, np.abs(d).max(1))
            s[:, 1:3] = d / (W / 2)
            s[:, 3] = df / (W / 2)
        nb_E = self.E.copy()
        if n >= 2:
            ta = cKDTree(self.pos + 0.0, boxsize=W)
            da, ja = ta.query(self.pos + 0.0, k=2)
            self_first = ja[:, 0] == np.arange(n)
            j = np.where(self_first, ja[:, 1], ja[:, 0])
            dd = np.where(self_first, da[:, 1], da[:, 0])
            d = torus_delta(self.pos, self.pos[j], W)
            s[:, 4:6] = d / (W / 2)
            s[:, 6] = dd / (W / 2)
            nb_E = self.E[j]
        s[:, 7] = (nb_E - self.E) / E_MAX
        return s

    def _forward(self, s, w):
        h = np.tanh(np.einsum("...i,...ij->...j", s, w["W1"]) + w["b1"])
        z = np.einsum("...j,...jk->...k", h, w["W2"]) + w["b2"]
        z = z - z.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        return h, p

    @staticmethod
    def _forward_seq(s, w):
        h = np.tanh(np.einsum("nti,nij->ntj", s, w["W1"]) + w["b1"][:, None])
        z = np.einsum("ntj,njk->ntk", h, w["W2"]) + w["b2"][:, None]
        z = z - z.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        return h, p

    def _neighbor_counts(self):
        W = self.W
        occ = np.zeros((W, W), int)
        np.add.at(occ, (self.pos[:, 0], self.pos[:, 1]), 1)
        tot = sum(np.roll(np.roll(occ, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        return tot[self.pos[:, 0], self.pos[:, 1]] - 1

    # -- REINFORCE update over the last tau_RL steps (eq. 4) ------------------------
    def _learn(self):
        if self.lr == 0 or len(self.E) == 0:
            return
        m = self.bm
        T = TAU_RL
        G = np.zeros_like(self.br)
        acc = np.zeros(len(self.E))
        for t in range(T - 1, -1, -1):
            acc = self.br[:, t] + self.A["gamma"] * acc * m[:, t]
            G[:, t] = acc
        cnt = np.maximum(m.sum(1, keepdims=True), 1)
        mu = (G * m).sum(1, keepdims=True) / cnt
        sd = np.sqrt((((G - mu) * m) ** 2).sum(1, keepdims=True) / cnt) + 1e-6
        adv = (G - mu) / sd * m
        h, p = self._forward_seq(self.bs, self.w)
        oh = np.eye(N_ACT)[self.ba]
        logp = np.log(p + 1e-12)
        H = -(p * logp).sum(-1, keepdims=True)
        gz = (adv[..., None] * (oh - p) + BETA_ENT * (-p * (logp + H))) * m[..., None] / cnt[..., None]
        dW2 = np.einsum("ntj,ntk->njk", h, gz)
        db2 = gz.sum(1)
        gh = np.einsum("ntk,njk->ntj", gz, self.w["W2"]) * (1 - h ** 2)
        dW1 = np.einsum("nti,ntj->nij", self.bs, gh)
        db1 = gh.sum(1)
        for k, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
            self.w[k] += self.lr * g
        self.bm[:] = False

    # -- one environment step --------------------------------------------------------
    def step(self, measuring):
        n = len(self.E)
        if n == 0:
            self.t += 1
            return
        rng, W = self.rng, self.W
        if self.A["well_mixed"]:
            self.pos = rng.integers(0, W, (n, 2))
        if self.A["forage_mode"] == "pellets":
            self._spawn()
        s = self._observe()
        if self.policy == "uniform":
            a = rng.integers(0, N_ACT, n)
        elif self.policy == "always_attack":
            a = np.full(n, ATTACK)
        elif self.policy == "always_forage":
            a = np.full(n, FORAGE)
        else:
            _, p = self._forward(s, self.w)
            a = (np.log(p + 1e-12) + rng.gumbel(size=p.shape)).argmax(1)
        E_before = self.E.copy()
        nb = self._neighbor_counts()
        dE = np.full(n, -C_BASE)
        mv = a < 4
        dE[mv] -= C_MOVE
        self.pos[mv] = (self.pos[mv] + MOVES[a[mv]]) % W
        # forage: pellet on own cell, random order breaks ties
        got_food = np.zeros(n, bool)
        food_gain = FOOD_E
        if self.A["forage_mode"] == "fixed":
            got_food = a == FORAGE
            food_gain = self.A["f"]
        elif self._nf is not None:
            fx, jf, cheb = self._nf
            fidx = np.flatnonzero((a == FORAGE) & (cheb <= self.A["forage_radius"]))
            fidx = fidx[rng.permutation(len(fidx))]
            _, first = np.unique(jf[fidx], return_index=True)
            winners = fidx[first]
            got_food[winners] = True
            cells = fx[jf[winners]]
            self.food[cells[:, 0], cells[:, 1]] = False
        dE[got_food] += food_gain
        # attack: simultaneous resolution
        aidx = np.flatnonzero(a == ATTACK)
        hit = np.zeros(n, bool)
        dE[aidx] -= C_ATTACK
        if len(aidx) and n >= 2:
            tree = cKDTree(self.pos + 0.0, boxsize=W)
            lists = tree.query_ball_point(self.pos[aidx] + 0.0, r=1.0, p=np.inf)
            for i, L in zip(aidx, lists):
                L = [j for j in L if j != i]
                if L:
                    v = L[rng.integers(len(L))]
                    dE[i] += self.A["steal"]
                    dE[v] -= VICTIM
                    hit[i] = True
        self._last_dE = dE
        self.E = np.minimum(self.E + dE, E_MAX)
        r = self.E - E_before
        slot = self.t % TAU_RL
        self.bs[:, slot], self.ba[:, slot], self.br[:, slot], self.bm[:, slot] = s, a, r, True

        if measuring:
            st = self.stats
            st["steps"] += 1
            st["att"] += a == ATTACK
            st["for"] += a == FORAGE
            st["mov"] += mv
            st["rest"] += a == REST
            st["att_hit"] += hit
            st["e_food"] += got_food * food_gain
            st["e_steal"] += hit * self.A["steal"]
            L = self.log
            L["attack"].append((a == ATTACK).mean())
            enc = nb > 0
            L["has_nb"].append(enc.mean())
            L["welfare"].append(dE.mean())
            L["enc_attack"].append((a[enc] == ATTACK).mean() if enc.any() else np.nan)
            L["att_gain"].append(r[a == ATTACK].mean() if (a == ATTACK).any() else np.nan)
            L["for_gain"].append(r[a == FORAGE].mean() if (a == FORAGE).any() else np.nan)

        self._ts_att.append((a == ATTACK).mean())
        if (self.t + 1) % self.A["ts_every"] == 0:
            self.ts["t"].append(self.t + 1); self.ts["pop"].append(n)
            self.ts["attack"].append(float(np.mean(self._ts_att))); self.ts["E"].append(float(self.E.mean()))
            self._ts_att = []
        if slot == TAU_RL - 1:
            self._learn()
        self._deaths()
        self._reproduce()
        self.cool = np.maximum(self.cool - 1, 0)
        self.t += 1

    def _keep(self, keep):
        self.pos, self.E, self.cool = self.pos[keep], self.E[keep], self.cool[keep]
        for d in (self.g, self.w):
            for k in d:
                d[k] = d[k][keep]
        self.bs, self.ba, self.br, self.bm = self.bs[keep], self.ba[keep], self.br[keep], self.bm[keep]
        for k in self.stats:
            self.stats[k] = self.stats[k][keep]

    def _deaths(self):
        alive = self.E > 0
        if self.A["death_rate"] > 0:
            alive &= self.rng.random(len(self.E)) >= self.A["death_rate"]
        if not alive.all():
            self._keep(alive)

    def _reproduce(self):
        n = len(self.E)
        room = self.cap - n
        elig = np.flatnonzero((self.E >= REPRO_E) & (self.cool == 0))
        if room <= 0 or len(elig) < 2:
            return
        W, rng, A = self.W, self.rng, self.A
        tree = cKDTree(self.pos[elig] + 0.0, boxsize=W)
        pairs = tree.query_pairs(r=A["repro_radius"], p=np.inf, output_type="ndarray")
        if len(pairs) == 0:
            return
        pairs = pairs[rng.permutation(len(pairs))]
        used, chosen = set(), []
        for i, j in pairs:
            if i in used or j in used:
                continue
            used.update((i, j))
            chosen.append((elig[i], elig[j]))
            if len(chosen) >= room:
                break
        if not chosen:
            return
        P = np.array(chosen)
        k = len(P)
        pa, pb = P[:, 0], P[:, 1]
        self.E[pa] -= A["parent_cost"]
        self.E[pb] -= A["parent_cost"]
        self.cool[pa] = self.cool[pb] = A["repro_cooldown"]
        # neuron-level modular crossover: each hidden unit's in/out weights from one parent
        src = self.g if self.regime == "baldwinian" else self.w  # identical when Darwinian
        pick = rng.random((k, D_H)) < 0.5
        child = {
            "W1": np.where(pick[:, None, :], src["W1"][pa], src["W1"][pb]),
            "b1": np.where(pick, src["b1"][pa], src["b1"][pb]),
            "W2": np.where(pick[:, :, None], src["W2"][pa], src["W2"][pb]),
            "b2": np.where(rng.random((k, N_ACT)) < 0.5, src["b2"][pa], src["b2"][pb]),
        }
        for key, v in child.items():
            mask = rng.random(v.shape) < P_MUT
            v += mask * rng.normal(0, SIG_MUT, v.shape)
        cpos = (self.pos[pa] + rng.integers(-1, 2, (k, 2))) % W
        self.pos = np.concatenate([self.pos, cpos])
        self.E = np.concatenate([self.E, np.full(k, A["child_E"])])
        self.cool = np.concatenate([self.cool, np.full(k, A["repro_cooldown"])])
        for key in child:
            self.g[key] = np.concatenate([self.g[key], child[key]])
            self.w[key] = np.concatenate([self.w[key], child[key].copy()])
        self.bs = np.concatenate([self.bs, np.zeros((k, TAU_RL, D_IN))])
        self.ba = np.concatenate([self.ba, np.zeros((k, TAU_RL), int)])
        self.br = np.concatenate([self.br, np.zeros((k, TAU_RL))])
        self.bm = np.concatenate([self.bm, np.zeros((k, TAU_RL), bool)])
        for key in self.stats:
            self.stats[key] = np.concatenate([self.stats[key], np.zeros(k)])

    # -- spatial statistic -------------------------------------------------------------
    def clark_evans(self, pos, n_for_density=None):
        n = len(pos)
        if n < 2:
            return np.nan
        d, _ = cKDTree(pos + 0.0, boxsize=self.W).query(pos + 0.0, k=2)
        dens = (n if n_for_density is None else n_for_density) / self.W ** 2
        return d[:, 1].mean() / (0.5 / math.sqrt(dens))

    def run(self):
        A = self.A
        start = A["steps"] - A["measure_window"]
        for t in range(A["steps"]):
            m = t >= start
            self.step(m)
            if m and t % 20 == 0 and len(self.E) >= 2:
                L = self.log
                L["pop"].append(len(self.E))
                L["E"].append(self.E.mean())
                L["R"].append(self.clark_evans(self.pos))
                L["R_nominal"].append(self.clark_evans(self.pos, n_for_density=self.N0))
                null = self.rng.integers(0, self.W, (len(self.E), 2))
                L["R_null"].append(self.clark_evans(null))
        return self.summary()

    def summary(self):
        L, st = self.log, self.stats
        f = lambda k: float(np.nanmean(L[k])) if len(L[k]) else np.nan
        ok = st["steps"] >= 200       # agents observed for >= 200 steps of the window
        steps = np.maximum(st["steps"], 1)
        rho_att = st["att"] / steps
        out = dict(tier=self.tier, regime=self.regime, policy=self.policy,
                   pop=f("pop"), E=f("E"), R=f("R"), R_nominal=f("R_nominal"), R_null=f("R_null"),
                   attack_rate=f("attack"), enc_attack=f("enc_attack"), has_nb=f("has_nb"),
                   att_gain=f("att_gain"), for_gain=f("for_gain"), welfare=f("welfare"), n_agents_ok=int(ok.sum()),
                   extinct=len(self.E) == 0, ts=self.ts)
        if ok.sum() > 0:
            out.update(
                pNN_above_uniform=float((rho_att[ok] > 1 / 7).mean()),
                pNN_ever_hit=float((st["att_hit"][ok] > 0).mean()),
                pNN_steal_gt_food=float((st["e_steal"][ok] > st["e_food"][ok]).mean()),
                pNN_att_gt_for=float((st["att"][ok] > st["for"][ok]).mean()),
            )
            out.update(self._assortment(rho_att, ok))
            beh = np.stack([rho_att, st["for"] / steps, st["mov"] / steps, self.E], 1)[ok]
            out["behavior"] = beh.tolist()
        return out


def _assortment(self, rho_att, ok):
    """Do agents with similar attack propensity sit next to each other?

    Pearson correlation of attack rates across all neighbour pairs (Chebyshev <= 1) among
    agents observed for >= 200 steps; ~0 without spatial clustering of strategies.
    """
    idx = np.flatnonzero(ok)
    out = dict(dove_frac=float((rho_att[idx] < 0.5).mean()) if len(idx) else np.nan, assort=np.nan)
    if len(idx) < 10:
        return out
    pairs = cKDTree(self.pos[idx] + 0.0, boxsize=self.W).query_pairs(r=1.0, p=np.inf, output_type="ndarray")
    if len(pairs) < 10:
        return out
    x = np.concatenate([rho_att[idx][pairs[:, 0]], rho_att[idx][pairs[:, 1]]])
    y = np.concatenate([rho_att[idx][pairs[:, 1]], rho_att[idx][pairs[:, 0]]])
    if x.std() > 1e-9:
        out["assort"] = float(np.corrcoef(x, y)[0, 1])
    return out


Sim._assortment = _assortment
