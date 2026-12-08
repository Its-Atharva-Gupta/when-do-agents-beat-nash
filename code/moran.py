"""Fixed-size population with payoff-proportional (softmax) reproduction: a Moran-style process.

Replaces the paper's "E >= 75 plus partner" rule, which gave almost no selection once energy was
plentiful. Every other mechanic (movement, attack, observation, MLP, crossover, mutation) is the
same as sim.py.
"""
import numpy as np
from scipy.spatial import cKDTree

import sim as S

MORAN = dict(death_rate=0.005,     # mean lifespan 200 steps
             beta=1.0,             # selection strength on recent payoff
             fitness_tau=50,       # EMA time constant (steps) for recent payoff
             mate_radius=2,
             local_dispersal=True)


class MoranSim(S.Sim):
    def __init__(self, tier, regime, seed, policy="mlp", A=None):
        A = {**S.ASSUMPTIONS, **MORAN, **(A or {})}
        super().__init__(tier, regime, seed, policy=policy, A=A)
        self.F = np.zeros(len(self.E))
        self.births = 0

    def step(self, measuring):
        super().step(measuring)

    # update payoff EMA right after actions, before deaths/births (called from S.Sim.step)
    def _deaths(self):
        if len(self.F) == len(self._last_dE):
            self.F += (self._last_dE - self.F) / self.A["fitness_tau"]
        super()._deaths()

    def _keep(self, keep):
        self.F = self.F[keep]
        super()._keep(keep)

    def _reproduce(self):
        n = len(self.E)
        k = self.N0 - n
        if k <= 0 or n < 1:
            return
        rng, A, W = self.rng, self.A, self.W
        w = np.exp(A["beta"] * (self.F - self.F.max()))
        w /= w.sum()
        pa = rng.choice(n, size=k, p=w)
        pb = pa.copy()
        tree = cKDTree(self.pos + 0.0, boxsize=W)
        for i, p in enumerate(pa):
            nb = [j for j in tree.query_ball_point(self.pos[p] + 0.0, r=A["mate_radius"], p=np.inf) if j != p]
            if nb:
                ww = w[nb] / w[nb].sum()
                pb[i] = nb[rng.choice(len(nb), p=ww)]
        src = self.g if self.regime == "baldwinian" else self.w
        pick = rng.random((k, S.D_H)) < 0.5
        child = {
            "W1": np.where(pick[:, None, :], src["W1"][pa], src["W1"][pb]),
            "b1": np.where(pick, src["b1"][pa], src["b1"][pb]),
            "W2": np.where(pick[:, :, None], src["W2"][pa], src["W2"][pb]),
            "b2": np.where(rng.random((k, S.N_ACT)) < 0.5, src["b2"][pa], src["b2"][pb]),
        }
        for v in child.values():
            v += (rng.random(v.shape) < S.P_MUT) * rng.normal(0, S.SIG_MUT, v.shape)
        if A["local_dispersal"] and not A["well_mixed"]:
            cpos = (self.pos[pa] + rng.integers(-1, 2, (k, 2))) % W
        else:
            cpos = rng.integers(0, W, (k, 2))
        self.pos = np.concatenate([self.pos, cpos])
        self.E = np.concatenate([self.E, np.full(k, A["child_E"])])
        self.F = np.concatenate([self.F, self.F[pa]])
        self.cool = np.concatenate([self.cool, np.zeros(k, int)])
        for key in child:
            self.g[key] = np.concatenate([self.g[key], child[key]])
            self.w[key] = np.concatenate([self.w[key], child[key].copy()])
        self.bs = np.concatenate([self.bs, np.zeros((k, S.TAU_RL, S.D_IN))])
        self.ba = np.concatenate([self.ba, np.zeros((k, S.TAU_RL), int)])
        self.br = np.concatenate([self.br, np.zeros((k, S.TAU_RL))])
        self.bm = np.concatenate([self.bm, np.zeros((k, S.TAU_RL), bool)])
        for key in self.stats:
            self.stats[key] = np.concatenate([self.stats[key], np.zeros(k)])
        self.births += k
