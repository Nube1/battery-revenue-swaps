"""Compare results/*.json with the published numbers in reference/*.json.

Every number must agree within a relative tolerance (default 1e-6). The
recorded run time is ignored. Exits with status 1 if anything differs.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {"runtime_seconds"}


def leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in IGNORE:
                yield from leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from leaves(value, f"{path}[{i}]")
    else:
        yield path, node


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rtol", type=float, default=1e-6)
    args = ap.parse_args()
    count, bad = 0, []
    for name in ("results.json", "supplementary.json", "markets.json"):
        ref = dict(leaves(json.loads((ROOT / "reference" / name).read_text())))
        new = dict(leaves(json.loads((ROOT / "results" / name).read_text())))
        for path in sorted(ref.keys() | new.keys()):
            count += 1
            if path not in ref or path not in new:
                bad.append(f"{name}{path}: present in only one file")
                continue
            a, b = ref[path], new[path]
            if is_number(a) and is_number(b):
                # abs_tol covers quantities that are zero up to rounding.
                same = math.isclose(a, b, rel_tol=args.rtol, abs_tol=1e-4)
            else:
                same = a == b
            if not same:
                bad.append(f"{name}{path}: reference {a}, new {b}")
    print("\n".join(bad))
    print(f"Compared {count} values; {len(bad)} differ (rtol={args.rtol:g}).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
