"""Versions 1 and 3 of "beating Nash", tested on rock-paper-scissors.

A softmax policy learns by REINFORCE against a fixed opponent.
- vs the Nash opponent (uniform): zero-sum minimax theory says the learner's mean payoff is 0.
  Any significant "win" here would indicate a bug or a measurement error.
- vs a biased opponent: the Nash strategy (uniform) still scores exactly 0, but a learner can exploit.
"""
import numpy as np

PAY = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)  # row: R, P, S


def train(opp, seed, rounds=20000, lr=0.05, eval_rounds=5000):
    rng = np.random.default_rng(seed)
    z = np.zeros(3)
    base = 0.0
    for _ in range(rounds):
        p = np.exp(z - z.max()); p /= p.sum()
        a = rng.choice(3, p=p)
        b = rng.choice(3, p=opp)
        r = PAY[a, b]
        base += 0.01 * (r - base)
        g = -p; g[a] += 1
        z += lr * (r - base) * g
    p = np.exp(z - z.max()); p /= p.sum()
    a = rng.choice(3, size=eval_rounds, p=p)
    b = rng.choice(3, size=eval_rounds, p=opp)
    return PAY[a, b].mean(), p


def report(name, opp, seeds=30):
    res = [train(opp, s) for s in range(seeds)]
    pay = np.array([r[0] for r in res])
    m, se = pay.mean(), pay.std(ddof=1) / np.sqrt(len(pay))
    nash = opp @ PAY.T @ np.ones(3) / 3  # uniform row strategy vs opp
    nash_val = float(np.ones(3) / 3 @ PAY @ opp)
    best = float((PAY @ opp).max())
    print(f"{name}: learner payoff {m:+.4f} ± {1.96 * se:.4f} (95% CI, {seeds} seeds); "
          f"Nash-strategy payoff {nash_val:+.4f}; best-response payoff {best:+.4f}; "
          f"mean learned policy {np.mean([r[1] for r in res], 0).round(3)}")
    return m, se


if __name__ == "__main__":
    report("V3 zero-sum, opponent = Nash (uniform)", np.ones(3) / 3)
    report("V1 exploit, opponent = 50% Rock", np.array([0.5, 0.25, 0.25]))
