"""Out-of-sample test on observed prices: Australia (NEM) and Great Britain.

For each market and quarter, the forecasting policy is estimated on the previous
four quarters only, then run on the test quarter's actual prices. The forecasting
settings below were chosen once and not tuned on results; their effect is
reported under "sensitivity". The trained clock was added as a simpler
competitor after the first Australian run.

Run: python src/run_markets.py      Inputs: data/prices/ (see its README.md)
"""
import csv, ctypes as ct, gzip, json, math, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ETA, CAP, STEP = math.sqrt(.85), 4.0, .25
SHARES = [0, .25, .5, .7, .8, .9]
QUANT = (.10, .25, .40, .55, .70, .82, .90, .95, .98)  # price-state edges
PSEUDO = 5.0    # weight, in observations, of the all-day transition matrix
NTRAIN = 4      # training quarters
FIRST, LAST = (2022, 4), (2025, 4)  # test quarters available in both countries
SEED, NBOOT = 20261222, 5000
COUNTRIES = {
    "Australia": {"file": "nem_halfhourly_rrp.csv.gz", "currency": "A$", "wear": 20.0},
    "Great Britain": {"file": "gb_halfhourly_mid.csv.gz", "currency": "GBP", "wear": 10.0},
}


def lib():
    so, cpp = SRC / "market_dispatch.so", SRC / "market_dispatch.cpp"
    if not so.exists() or so.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    L = ct.CDLL(str(so)); I, F = ct.c_int, ct.c_double
    D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"); U = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    L.run_feasible.argtypes = [I, I, F, F, F, F, I, D, D, D, U, U, D]
    L.run_hindsight.argtypes = [I, F, F, F, F, D, D]
    L.run_clock.argtypes = [I, F, F, F, I, I, D, D]
    return L


LIB = lib()


def load(name):
    with gzip.open(ROOT / "data" / "prices" / name, "rt") as f:
        rows = list(csv.reader(f))
    t = [datetime.fromisoformat(r[0]) for r in rows[1:]]
    p = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    assert len(t) % 48 == 0 and t[0].hour == 0 and (t[-1] - t[0]).total_seconds() == 1800 * (len(t) - 1)
    return rows[0][1:], np.array([x.year * 4 + (x.month - 1) // 3 for x in t]), p


def states(p, edges):
    return (p[:, None] > edges[np.arange(len(p)) % 48]).sum(1).astype(np.uint8)


def estimate(train, quant=QUANT, pseudo=PSEUDO):
    """Price-state edges, mean price by state, and half-hourly transition matrices."""
    K = len(quant) + 1; days = train.reshape(-1, 48)
    edges = np.quantile(days, quant, axis=0).T
    s = states(train, edges).reshape(-1, 48)
    mean = np.array([[days[s[:, h] == k, h].mean() if (s[:, h] == k).any() else np.quantile(days[:, h], (k + .5) / K)
                      for k in range(K)] for h in range(48)])
    flat = s.ravel(); h = np.arange(len(flat)) % 48
    count = np.zeros((48, K, K)); np.add.at(count, (h[1:], flat[:-1], flat[1:]), 1)
    pooled = count.sum(0) + 1e-3; pooled /= pooled.sum(1, keepdims=True)
    tr = count + pseudo * pooled; tr /= tr.sum(2, keepdims=True)
    return edges, np.ascontiguousarray(mean), np.ascontiguousarray(tr)


def feasible(test, last, model, wear, lag=1):
    """lag=1: each half-hour's power is set before its price is known."""
    edges, mean, tr = model; s = states(test, edges)
    prev = np.r_[np.uint8((last > edges[47]).sum()), s[:-1]].astype(np.uint8); out = np.empty(2)
    assert LIB.run_feasible(len(test), mean.shape[1], CAP, STEP, ETA, wear, lag, tr, mean, test, s, prev, out) == 0
    return out


def hindsight(test, wear):
    out = np.empty(2); assert LIB.run_hindsight(len(test), CAP, STEP, ETA, wear, test, out) == 0
    return out


def clock(test, charge=20, discharge=34):
    """Charge for four hours from half-hour `charge`, discharge from `discharge`."""
    out = np.empty(2); assert LIB.run_clock(len(test), CAP, STEP, ETA, charge, discharge, test, out) == 0
    return out


def best_clock(train):
    """The four-hour charge and discharge windows that earned most in training."""
    prof = train.reshape(-1, 48).mean(0); c = np.r_[0, prof.cumsum()]; w = c[8:] - c[:-8]
    return max(((i, j) for i in range(33) for j in range(i + 8, 41)), key=lambda a: w[a[1]] * ETA - w[a[0]] / ETA)


def es(loss, a):
    x = np.sort(loss)[::-1]; m = (1 - a) * len(x); k = int(m + 1e-9)
    return (x[:k].sum() + ((m - k) * x[k] if m - k > 1e-9 else 0)) / m


def pmap(f, items):
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        return list(ex.map(lambda a: f(*a), items))


def split(q, p, t, ntrain=NTRAIN):
    return p[(q >= t - ntrain) & (q < t)].copy(), p[q == t].copy()


def study(name, spec):
    regions, q, P = load(spec["file"]); wear = spec["wear"]
    tests = np.arange(FIRST[0] * 4 + FIRST[1] - 1, LAST[0] * 4 + LAST[1]); nr, nq = len(regions), len(tests)
    eff = [wear / (1 - th) for th in SHARES]; cells = [(r, i) for r in range(nr) for i in range(nq)]
    net = lambda x: x[..., 0] - wear * x[..., 1]
    fe = np.empty((2, len(SHARES), nr, nq, 2)); pf, cl, tc = (np.empty((nr, nq, 2)) for _ in range(3)); win = {}

    def job(r, i):
        tr, te = split(q, np.ascontiguousarray(P[:, r]), tests[i]); model = estimate(tr)
        for lag in (0, 1):
            for w, c in enumerate(eff):
                fe[lag, w, r, i] = feasible(te, tr[-1], model, c, lag)
        win[r, i] = best_clock(tr)
        pf[r, i], cl[r, i], tc[r, i] = hindsight(te, wear), clock(te), clock(te, *win[r, i])

    pmap(job, cells)
    F0, F, H, C, B = net(fe[0, 0]), net(fe[1, 0]), net(pf), net(cl), net(tc)
    for x in (F0, F, C, B):
        assert (H >= x - 1e-6).all()  # hindsight must beat every rule on every path
    G = fe[1, ..., 0]

    def stats(ix):
        f, h = F[:, ix].mean(), H[:, ix].mean(); g = G[:, :, ix].sum((1, 2))
        return np.r_[h / f - 1, h / F0[:, ix].mean() - 1, C[:, ix].mean() / f - 1, B[:, ix].mean() / f - 1, h / B[:, ix].mean() - 1, 1 - g[1:] / g[0]]

    rng = np.random.default_rng(SEED)
    boot = np.array([stats(rng.integers(0, nq, nq)) for _ in range(NBOOT)])  # whole quarters, all regions together
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    names = ["hindsight_premium", "hindsight_premium_price_observed", "clock_gap", "trained_clock_gap", "hindsight_over_trained_clock"] + [f"gross_drop_{t:g}" for t in SHARES[1:]]
    bi = rng.integers(0, nq, (NBOOT, nq)); capture = []  # share of the hindsight margin each rule earns
    for n in range(nr):
        for rule, x in (("feasible", F), ("trained_clock", B), ("clock", C)):
            b = x[n][bi].sum(1) / H[n][bi].sum(1)
            capture.append({"region": regions[n], "rule": rule, "share": float(x[n].sum() / H[n].sum()),
                            "ci95": np.quantile(b, [.025, .975]).tolist()})
    sd = lambda x: float(np.sqrt(np.mean(x.var(axis=1, ddof=1))))
    res = {"currency": spec["currency"], "wear": wear, "regions": regions, "quarters": [f"{t // 4}Q{t % 4 + 1}" for t in tests],
           "pooled": {n: {"estimate": float(a), "ci95": [float(b), float(c)]} for n, a, b, c in zip(names, stats(np.arange(nq)), lo, hi)},
           "rates": [{"region": n, "feasible": float(4 * F[ix].mean()), "hindsight": float(4 * H[ix].mean()), "clock": float(4 * C[ix].mean()),
                      "trained_clock": float(4 * B[ix].mean()), "premium": float(H[ix].mean() / F[ix].mean() - 1),
                      "clock_gap": float(C[ix].mean() / F[ix].mean() - 1), "trained_clock_gap": float(B[ix].mean() / F[ix].mean() - 1),
                      "gross_drop_80": float(1 - G[4][ix].sum() / G[0][ix].sum()), "loss_quarters": int((F[ix] < 0).sum())}
                     for n, ix in [(regions[r], slice(r, r + 1)) for r in range(nr)] + ([("Average", slice(None))] if nr > 1 else [])],
           "capture": capture, "sd_quarter": {"no_swap": sd(F), "clock": sd(F - C), "trained_clock": sd(F - B), "hindsight": sd(F - H)},
           "windows": {regions[r]: sorted({tuple(int(v) for v in win[r, i]) for i in range(nq)}) for r in range(nr)},
           "quarterly": {"feasible": F.tolist(), "hindsight": H.tolist(), "clock": C.tolist(), "trained_clock": B.tolist()}}
    if nr > 1:  # Proposition 2 across regions; 80% level because there are few quarters
        port = F.sum(0); a = .8; dep = es(port.mean() - port, a)
        ind = np.mean([es(port.mean() - sum(rng.permutation(F[r]) for r in range(nr)), a) for _ in range(NBOOT)])
        res["tail"] = {"level": a, "observed": float(dep), "independent": float(ind),
                       "comonotonic": float(sum(es(F[r].mean() - F[r], a) for r in range(nr))),
                       "mean_correlation": float(np.corrcoef(F)[np.triu_indices(nr, 1)].mean())}

    def variant(quant=QUANT, pseudo=PSEUDO, ntrain=NTRAIN, wear=wear, tt=tests):
        def one(r, t):
            tr, te = split(q, np.ascontiguousarray(P[:, r]), t, ntrain); m = estimate(tr, quant, pseudo)
            a, b, h, c = feasible(te, tr[-1], m, wear), feasible(te, tr[-1], m, wear / .2), hindsight(te, wear), clock(te, *best_clock(tr))
            return a[0] - wear * a[1], h[0] - wear * h[1], c[0] - wear * c[1], a[0], b[0]
        z = np.array(pmap(one, [(r, t) for r in range(nr) for t in tt])).sum(0)
        return {"premium": float(z[1] / z[0] - 1), "trained_clock_gap": float(z[2] / z[0] - 1), "gross_drop_80": float(1 - z[4] / z[3])}

    allq = np.arange(q.min() + 4, q.max() + 1)
    res["sensitivity"] = {"Baseline": variant(), "5 price states": variant(quant=(.2, .4, .6, .8)),
                          "15 price states": variant(quant=tuple(np.arange(1, 14) / 14) + (.97,)),
                          "Light smoothing": variant(pseudo=1.), "Heavy smoothing": variant(pseudo=50.),
                          "Two training quarters": variant(ntrain=2), "Half the wear cost": variant(wear=wear / 2), "Double the wear cost": variant(wear=wear * 2)}
    if len(allq) > nq:
        res["sensitivity"][f"All {len(allq)} available quarters"] = variant(tt=allq)
    return res


def main():
    out = {k: study(k, v) for k, v in COUNTRIES.items()}
    (ROOT / "results" / "markets.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a not in ("quarterly", "quarters")}, indent=1))


if __name__ == "__main__":
    main()
