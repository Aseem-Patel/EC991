# EC991Week10, Python version

Python code for the week 10 lab: growth through creative destruction. Part A is the lecture's economy with one product line (Aghion and Howitt 1992), solved by formula and by bisection and checked against simulated histories of innovations. Part B has a unit mass of product lines owned by firms (Klette and Kortum 2004): the balanced growth path, the firm's Bellman equation, the firm-size distribution, firms followed one by one, and a whole economy simulated one innovation at a time. It mirrors the Julia package `../EC991Week10` file by file and function by function, and gives the same numbers. `ec991week10/__init__.py` lists the files.

Layout: `ec991week10/` holds the models and simulators and never plots or prints; `run/` holds scripts that call them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; `../week10_klette_kortum.html` derives the model of Part B and is to be read first; the Jupyter notebook `../week10_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/aghion_howitt.py       # Part A: the lecture's numbers, formulas against simulation
python run/klette_kortum.py       # Part B: the balanced growth path, firms, the economy of lines
python run/make_figures.py        # figures into output/
python -m pytest                  # the checks
```

Or from Python, started in this folder:

```python
import numpy as np
from ec991week10 import *
m = AghionHowitt()                                    # Part A
research_employment(m)                                # z* = 20
growth_rate(m)                                        # lambda z* log gamma
N = innovation_counts(m.lam * 20, 100.0)              # innovations in 100 years on 10,000 histories
k = KletteKortum()                                    # Part B
b = solve_bgp(k)
S = simulate_firms(b.z, b.x, n0=1, T=50)              # 10,000 entrants followed for 50 years
e = simulate_economy(k, b, J=10_000, T=300)           # an economy of 10,000 product lines
size_shares(e.lines, 5), firm_shares(b.z, b.z_e, 5)
```

Part A defaults, with time in years: L = 100, alpha = 0.6, gamma = 1.5, lambda = 0.001, rho = 0.06, the lecture's example. They give z* = 20, a displacement rate of 0.02 per year, expected log growth of 0.81% per year and a planner's allocation of 70.

Part B defaults, with time in years: L = 1, gamma = 1.25, rho = 0.05, zeta = 20, eta = 2, psi = 2. They give z = 0.05, z_e = 0.035, x = 0.085 and growth of 1.90% per year. The quality step is written gamma > 1 in both parts: an innovation multiplies quality by gamma.

Differences from the Julia version:

- Python counts from 0: `V[0]` is the value of a firm with one line, and row `t` of `simulate_firms` is year t.
- Greek letters are spelled out: `alpha`, `gamma`, `omega`. The arrival rate λ is `lam`, because `lambda` is a reserved word.
- Random numbers come from NumPy's generator, so simulated results differ from Julia's by sampling error. The formulas and solutions agree to nine digits, and so do the simulators when they are given Julia's draws.
- The loops of the simulators are compiled by Numba (`@njit`), which makes them about as fast as Julia. Each is a function of its own, `draw_dates`, `draw_firms` and so on, below the function that calls it. The first call takes a few seconds, because it compiles.
- `waiting_times(rate, draws, rng)` returns many waiting times at once, where Julia calls `waiting_time` in a comprehension.
