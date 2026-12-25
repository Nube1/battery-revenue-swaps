# Battery revenue swaps: replication code

Code and results for **"Dispatch Policy, Control and Tail Risk in the Pricing of Battery Revenue Swaps"**. The authors' names are withheld for double-blind peer review.

The repository has two parts: a synthetic ten-year experiment, and an out-of-sample test on observed prices from five Australian regions and Great Britain. The simulated inputs are included here. The observed prices are not, because they belong to AEMO and Elexon; `data/prices/README.md` gives the sources, the terms and the commands that rebuild the files.

The manuscript reports both parts. The observed-price test is its Section 9, with Tables 10 and 11 and Figure 4.

## Requirements

- Linux, macOS or Windows with WSL
- Python 3.11 or newer
- A C++17 compiler available as `g++`
- `make`

## Quick start

```bash
make setup      # create .venv with the pinned packages
make test       # unit tests and checks on the saved results
make outputs    # rebuild tables/ and figures/ from the saved results
make markets    # rerun the observed-price test (about half a minute; needs the price files)
make independent  # recompute the exact values without the project code (about half a minute)
```

## Reproduce everything from scratch

```bash
make setup
make all WORKERS=6
```

This simulates the price paths, solves every dispatch policy, runs the robustness checks and tests, rebuilds the tables and figures, and compares every number with the published values in `reference/`. It reruns the observed-price test only if the price files are present; otherwise that test's saved results are used. Set `WORKERS` to your number of CPU cores. A full run took about two minutes on a two-core Linux machine, including installing the packages.

`make verify` runs the comparison alone. It allows a relative difference of 1e-6, since the last digits can vary between processors and compilers.

## Checks made

- **Full rerun.** For version 1.2.0, with the price files present, the saved results were deleted and `make all WORKERS=2` was run on a two-core Linux machine. All 4,718 published values were reproduced; the largest relative difference was 3.5e-14. The twelve tests passed.
- **Tables.** The rerun rewrote `tables/` without changing a byte. The twelve files that the manuscript uses (`macros.tex` and eleven tables) are identical to the tables and in-text numbers in the manuscript.
- **Observed-price test.** For version 1.2.2, with the price files present, `make markets` was rerun on a two-core Linux machine. It reproduced `results/markets.json`, and `make verify` found no difference in the 4,718 published values. The rows of `tables/markets.tex` and `tables/markets_sensitivity.tex` are identical to Tables 10 and 11 of the manuscript, and `figures/markets.pdf` is its Figure 4.
- **Independent check.** `scripts/independent_check.py` was written from Section 7 and Appendix A of the paper. It does not import the project code or use the C++ solver. It recomputes the six "Exact adapted" values of Table B.1, the annuity and the exact adapted break-even rate, and agrees with the published values to rounding error. These are the numbers that do not depend on simulated price paths.

The independent check covers the dynamic programme and its inputs. It does not cover the simulated paths, the contract assembly or the risk calculations, which the unit tests and the full rerun cover.

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiment.py --quarters 600 --contracts 30000 --workers 6
python src/supplementary.py
python src/run_markets.py
python src/test_replication.py
python src/test_markets.py
python src/make_outputs.py
python src/make_market_outputs.py
python scripts/verify_results.py
python scripts/independent_check.py
```

## Which file makes which result

Tables and figures are written by `src/make_outputs.py`, except Tables 10 and 11 and Figure 4, which come from `src/make_market_outputs.py`.

| Paper | File | Computed by |
|---|---|---|
| Table 1 | `tables/policy.tex` | `run_experiment.py` |
| Table 2 | `tables/spikes.tex` | `supplementary.py` |
| Table 3 | `tables/regime.tex` | `run_experiment.py` |
| Table 4 | `tables/gross_response.tex` | `run_experiment.py` |
| Table 5 | `tables/gross_quotes.tex` | `run_experiment.py` |
| Table 6 | `tables/selection.tex` | `run_experiment.py` |
| Table 7 | `tables/integrated.tex` | `supplementary.py` |
| Table 8 | `tables/benchmark.tex` | `run_experiment.py` |
| Table 9 | `tables/collar.tex` | `supplementary.py` |
| Table 10 | `tables/markets.tex` | `run_markets.py` |
| Table 11 | `tables/markets_sensitivity.tex` | `run_markets.py` |
| Table B.1 | `tables/grid.tex` | `run_experiment.py` |
| Table B.2 | `tables/tenor.tex` | `run_experiment.py` |
| Figure 1 | `figures/pricing_tail.pdf` | `run_experiment.py` |
| Figure 2 | `figures/owner_response.pdf` | `run_experiment.py` |
| Figure 3 | `figures/participation.pdf` | `run_experiment.py` |
| Figure 4 | `figures/markets.pdf` | `run_markets.py` |
| Numbers quoted in the text (synthetic) | `tables/macros.tex` | `run_experiment.py` |

Table A.1 lists the model inputs, which are set at the top of `src/run_experiment.py`.

## Layout

```
src/dispatch.cpp          C++17 solver: adapted Bellman policy, perfect foresight, rollouts
src/run_experiment.py     price paths, ten-year contracts, risk, pricing, participation
src/supplementary.py      spike intensity, integrated owner, floor and collar
src/test_replication.py   eight unit and invariant tests
src/make_outputs.py       tables, in-text numbers and figures
src/market_dispatch.cpp   C++17 solver for observed prices
src/run_markets.py        Australian and British out-of-sample test
src/test_markets.py       four tests against known answers
src/build_price_data.py   rebuilds data/prices/ from the sources
data/prices/              where the observed price files go (not stored; see its README)
scripts/verify_results.py compares results/ with reference/
scripts/independent_check.py recomputes the exact values from the paper alone
results/                  saved results, quarter library and contract scenarios
reference/                published numbers, never overwritten by the code
```

The C++ solver is compiled automatically the first time a script runs.

## Main settings

- Seed 20261222
- 600 simulated 90-day quarters for each of five spread regimes: 450 primary, 150 holdout
- 30,000 ten-year contracts
- 0.25 MWh energy grid, half-hour intervals

Appendix A of the paper gives the price process, the regimes and the dynamic programme.

## Limits

The synthetic estimates describe the model, not real markets. The observed-price test covers 13 quarters and a few simple feasible rules, so its hindsight premiums are specific to those rules. Both parts are energy-only and price-taking, with an empty battery at each quarter's start and end, deterministic capacity fade, and no credit, hedging or ancillary-service revenue. Bootstrap intervals are conditional on the simulated price library. The risk-sensitive owner's result is the best choice from a finite menu of policies, not a full risk-sensitive optimum.

## AI assistance

ChatGPT (OpenAI) assisted with implementing the simulation and testing the code. Claude (Anthropic) assisted with the design, code and analysis of the observed-price test and with preparing this repository, including the verification script, the independent check and automated checks.

## Citation and licence

See `CITATION.cff` for how to cite this code. It is released under the MIT licence (`LICENSE`).
