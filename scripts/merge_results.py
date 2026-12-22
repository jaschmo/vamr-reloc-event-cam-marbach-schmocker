"""Add result rows from another machine (e.g. Colab) to results/results.csv.

Only ADDS rows, or replaces rows with the same key, and the key includes the `run` label
(common.RESULT_KEY): rows of other runs (e.g. run=elias) are never changed or removed.

    python scripts/merge_results.py ~/Downloads/results_jan_colab.csv
    python scripts/merge_results.py results_jan_colab.csv --into results/results.csv --dry-run
"""
import argparse
import csv
from pathlib import Path

from common import RESULT_KEY, upsert_results_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="CSV with rows to add (same columns as results.csv)")
    ap.add_argument("--into", default="results/results.csv")
    ap.add_argument("--dry-run", action="store_true", help="only print what would happen")
    args = ap.parse_args()

    into = Path(args.into)
    old = list(csv.DictReader(open(into))) if into.exists() else []
    new = [r for r in csv.DictReader(open(args.source)) if any(r.values())]
    missing = [k for k in RESULT_KEY if new and k not in new[0]]
    if missing:
        raise SystemExit(f"{args.source} lacks key columns {missing}")
    keys = {tuple(r.get(k, "") for k in RESULT_KEY) for r in old}
    for r in new:
        k = tuple(r[k] for k in RESULT_KEY)
        print(f"  {'replace' if k in keys else 'add':<8} run={r['run']} {r['experiment']} "
              f"{r['sequence']} {r['query']} {r['window']}")
        if not args.dry_run:
            upsert_results_row(into, r)
    after = list(csv.DictReader(open(into))) if into.exists() else []
    others_before = [r for r in old if tuple(r.get(k, "") for k in RESULT_KEY) not in
                     {tuple(n[k] for k in RESULT_KEY) for n in new}]
    others_after = [r for r in after if r in others_before]
    assert args.dry_run or len(others_after) == len(others_before), "a row of another run changed"
    print(f"[merge] {len(new)} rows from {args.source}; {into}: {len(old)} -> {len(after)} rows"
          + (" (dry run, nothing written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
