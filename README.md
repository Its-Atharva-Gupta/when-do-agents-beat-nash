# When Do Evolving Neural Agents Beat Nash?

Code, run logs and paper for *When Do Evolving Neural Agents Beat Nash? Spatial Assortment in a Foraging–Predation Ecology*.

Small neural-network agents live on a 45×45 torus, where each step they can move, forage (gaining a fixed energy `f`) or attack a neighbour (+18 to the attacker, −15 to the victim). Varying `f` moves the per-step game from attack-dominant, through a Prisoner's Dilemma, to forage-dominant. The study asks whether evolving agents reach outcomes better than the Nash outcome, and what spatial structure has to do with it.

**Main results** (paper: [`paper/main.pdf`](paper/main.pdf))

- **The well-mixed prediction holds:** agents switch from attacking to foraging at the predicted threshold `f* = 18q − 0.3` (9.6 well-mixed, 14.8 spatial).
- **Spatial agents beat Nash inside the dilemma:** in the window `f = 10–14`, spatially structured populations often settle in peaceful states that earn up to 5.9× the Nash welfare. Well-mixed populations almost never do: at matched distances below each condition's threshold, 80% vs 3% and 93% vs 10% of seeds end peaceful.
- **Mechanism and caveats:** the effect comes from assortment (relatives stay together) and depends strongly on selection strength. Within-lifetime learning has no detectable effect.

## Layout

| Path | Contents |
|---|---|
| `code/sim.py` | Environment and agents (MLP policies, REINFORCE for Baldwinian agents) |
| `code/moran.py` | Fixed-size population with payoff-proportional (softmax) reproduction |
| `code/sanity.py` | Zero-sum and exploitation checks on rock–paper–scissors |
| `code/sweep.py`, `code/robust.py` | The main `f` sweep and the robustness runs |
| `code/make_paper_numbers.py` | Computes every number and figure in the paper from the logs |
| `results/`, `robust/` | One JSON log per run (845 runs) |
| `measurement_traps/` | Runs behind Section 7 (uniform-random controls, Clark–Evans and clustering traps) |
| `paper/` | LaTeX source, figures and compiled PDF |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd code
python sanity.py                       # Section 4
python sweep.py ../results             # main sweep (555 runs, ~15 min on 10 cores)
python robust.py                       # robustness runs (writes ./robust; move it to ../robust)
python make_paper_numbers.py ..        # writes paper/numbers.json and the figures
```

Runs are seeded, so rerunning reproduces the logs. The runners skip any run whose log file already exists, so delete or move `results/` and `robust/` first to rerun from scratch. `make_paper_numbers.py` regenerates all paper numbers from the logs already in this repository, without rerunning anything.

## License

MIT
