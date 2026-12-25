"""Independent check of the exact (no-sampling) values, written from the paper alone.

This script does not import the project code and does not use the C++ solver.
It rebuilds the price states, the transition law and the dynamic programme from
Section 7 and Appendix A of the paper, in plain numpy, and compares:

  * the expected quarterly net margin of the adapted policy at ages 0 and 9 for
    grid steps 0.5, 0.25 and 0.125 MWh (Table B.1, column "Exact adapted");
  * the exact adapted break-even rate (quoted in Section 8.1).

with the published values in reference/results.json. None of these numbers
depends on simulated price paths, so they must agree to rounding error.
Exits with status 1 if any value differs by more than the tolerance.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# ---- inputs, as stated in the paper (Section 7.1 and Table A.1) ----
HALF_HOURS = 48
DAYS = 90
ETA = np.sqrt(0.85)                       # one-way efficiency
WEAR = 20.0                               # A$/MWh discharged at the cell
MAX_MOVE = 0.5                            # MWh per half-hour at 1 MW
CAP_PRICE, FLOOR_PRICE = 23200.0, -1000.0
REGIMES = np.array([0.5, 0.7, 1.0, 1.35, 1.8])
REGIME_P = np.array([[.75, .25, 0, 0, 0], [.25, .5, .25, 0, 0], [0, .25, .5, .25, 0],
                     [0, 0, .25, .5, .25], [0, 0, 0, .25, .75]])
SHAPE_HOUR = np.array([0, 4, 7.5, 10, 12, 14, 16, 18.5, 21, 24.0])
SHAPE_PRICE = np.array([80, 65, 115, 40, 20, 25, 75, 180, 125, 80.0])
SPIKE_PRICE = np.array([300.0, 1000.0, 5000.0, 23200.0])
SPIKE_PROB = np.array([0.55, 0.30, 0.12, 0.03])
SPIKE_END = 0.45
N_DEV, PERSISTENCE, DEV_SD = 11, 0.95, 45.0
RATE, YEARS, FADE, CAPACITY = 0.05, 10, 0.02, 4.0


def rouwenhorst(n, rho):
    """Transition matrix of the Rouwenhorst chain with symmetric probability (1+rho)/2."""
    p = (1 + rho) / 2
    mat = np.array([[p, 1 - p], [1 - p, p]])
    for m in range(3, n + 1):
        big = np.zeros((m, m))
        big[:-1, :-1] += p * mat
        big[:-1, 1:] += (1 - p) * mat
        big[1:, :-1] += (1 - p) * mat
        big[1:, 1:] += p * mat
        big[1:-1] /= 2
        mat = big
    return mat


DEV_P = rouwenhorst(N_DEV, PERSISTENCE)
DEV_VALUE = np.linspace(-1, 1, N_DEV) * DEV_SD * np.sqrt(N_DEV - 1)   # -45*sqrt(10) .. +45*sqrt(10)


def prices(y):
    """price[h, d, s]: s = 0 ordinary, s = 1..4 the four spike prices."""
    shape = np.interp(np.arange(HALF_HOURS) * 0.5, SHAPE_HOUR, SHAPE_PRICE) - 85.0
    out = np.empty((HALF_HOURS, N_DEV, 5))
    out[:, :, 0] = np.clip(85.0 + y * (shape[:, None] + DEV_VALUE[None, :]), FLOOR_PRICE, CAP_PRICE)
    out[:, :, 1:] = SPIKE_PRICE
    return out


def spike_start(y):
    """Probability that a spike starts on the transition into half-hour h."""
    h = np.arange(HALF_HOURS)
    return np.where((h >= 32) & (h < 42), 0.012, 0.001) * y      # 16:00 to 20:30


def energy_grid(capacity, step):
    pts = []
    i = 0
    while i * step < capacity - 1e-9:
        pts.append(i * step)
        i += 1
    pts.append(capacity)
    return np.array(pts)


def expected_quarter_margin(y, age, step=0.25, wear=WEAR):
    """Value of the adapted policy from an empty battery, central deviation, no spike."""
    grid = energy_grid(CAPACITY * (1 - FADE) ** age, step)
    n = len(grid)
    move = grid[:, None] - grid[None, :]                 # positive = discharge at the cell
    allowed = np.abs(move) <= MAX_MOVE + 1e-9
    energy = np.where(move >= 0, move * ETA, move / ETA)  # energy at the grid connection
    cost = wear * np.maximum(move, 0.0)
    price = prices(y)
    start = spike_start(y)
    steps = DAYS * HALF_HOURS

    value = np.full((n, N_DEV, 5), -np.inf)
    value[0] = 0.0                                       # the quarter must end empty
    for t in range(steps - 1, -1, -1):
        h, h_next = t % HALF_HOURS, (t + 1) % HALF_HOURS
        v = np.where(np.isfinite(value), value, -1e100)
        spike_value = v[:, :, 1:] @ SPIKE_PROB
        after_ordinary = (1 - start[h_next]) * v[:, :, 0] + start[h_next] * spike_value
        after_spike = SPIKE_END * v[:, :, 0] + (1 - SPIKE_END) * spike_value
        cont = np.stack([after_ordinary @ DEV_P.T, after_spike @ DEV_P.T], axis=2)   # [dest, d, 0/1]
        cont = cont[:, :, [0, 1, 1, 1, 1]]                                              # [dest, d, s]
        # reward[origin, dest, d, s]
        total = (price[h][None, None] * energy[:, :, None, None]
                 - cost[:, :, None, None] + cont[None])
        total = np.where(allowed[:, :, None, None], total, -np.inf)
        value = total.max(axis=1)
    return float(value[0, N_DEV // 2, 0])


def exact_rate(step=0.25):
    """Exact adapted break-even rate: Bellman values integrated over the regime chain."""
    quarterly = np.array([[expected_quarter_margin(y, age, step) for age in range(YEARS)] for y in REGIMES])
    discount = np.exp(-RATE * np.arange(1, 4 * YEARS + 1) / 4)
    annuity = discount.sum() / 4
    occupancy = np.zeros(len(REGIMES))
    occupancy[2] = 1.0                                   # the first year starts at y = 1
    present_value = 0.0
    for year in range(YEARS):
        present_value += (occupancy @ quarterly[:, year]) * discount[4 * year:4 * year + 4].sum()
        occupancy = occupancy @ REGIME_P
    return present_value / annuity, annuity


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtol", type=float, default=1e-9)
    args = ap.parse_args()
    ref = json.loads((ROOT / "reference" / "results.json").read_text())
    rows = []
    for item in ref["grid"]:
        mine = expected_quarter_margin(1.0, item["age"], item["step"])
        rows.append((f"quarterly margin, age {item['age']}, step {item['step']} MWh", item["expected_dp_margin"], mine))
    rate, annuity = exact_rate()
    rows.append(("annuity (years)", ref["design"]["annuity"], annuity))
    rows.append(("exact adapted break-even rate", ref["exact_dp_K0"], rate))
    bad = 0
    for name, published, mine in rows:
        rel = abs(mine - published) / abs(published)
        ok = rel <= args.rtol
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:44s} published {published:.6f}  recomputed {mine:.6f}  rel. diff {rel:.1e}")
    print(f"Compared {len(rows)} exact values; {bad} differ (rtol={args.rtol:g}).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
