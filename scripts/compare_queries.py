"""Compare all localized query types of one sequence on the SAME query frames.

results.csv has one row per query type, but the types do not cover exactly the same queries
(event images are skipped after the end of the event stream, GT gaps, ...). This script takes
every queries_<name>.csv in the output directory, keeps the query frames present in all of
them, and recomputes the metrics on that common set (failed queries count as failures).

Run from the repository root, after localize_queries.py for the types to compare:
    python scripts/compare_queries.py --config configs/01_peanuts_light.yaml
    python scripts/compare_queries.py --config configs/01_peanuts_light.yaml --names frames e2vid_n0.35

Output: printed table, <output_dir>/comparison.csv and <output_dir>/comparison.png
(cumulative error curves on the common queries).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--names", nargs="+", help="query names to compare (default: all queries_*.csv)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["output_dir"]
    names = args.names or sorted(p.stem[len("queries_"):] for p in out.glob("queries_*.csv"))
    names = sorted(names, key=lambda n: (n != "frames", n))           # frames first
    dfs = {n: pd.read_csv(out / f"queries_{n}.csv").set_index("frame") for n in names}
    common = sorted(set.intersection(*(set(d.index) for d in dfs.values())))
    print(f"[compare] {cfg['sequence']}: {len(common)} common query frames "
          + ", ".join(f"{n} {len(d)}" for n, d in dfs.items()))

    rows = []
    for n, d in dfs.items():
        d = d.loc[common]
        ok = d.success.to_numpy() == 1
        t_err = np.where(ok, d.t_err_cm.to_numpy() / 100, np.inf)
        r_err = np.where(ok, d.r_err_deg.to_numpy(), np.inf)
        rows.append(dict(name=n, **summarize(t_err, r_err, cfg["evaluation"]["thresholds"]),
                         median_inliers=float(np.median(d.num_inliers))))
        d["t_plot"], d["r_plot"] = t_err * 100, r_err
        dfs[n] = d
    table = pd.DataFrame(rows).set_index("name")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.2f}".format):
        print(table)
    table.to_csv(out / "comparison.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, d in dfs.items():
        for a, col in zip(ax, ("t_plot", "r_plot")):
            e = np.sort(d[col].to_numpy())
            e = e[np.isfinite(e)]
            a.plot(e, np.arange(1, len(e) + 1) / len(d) * 100, label=n, lw=2 if n == "frames" else 1.2)
    for a, lab, th in zip(ax, ("position error [cm]", "rotation error [deg]"), (0, 1)):
        for t in cfg["evaluation"]["thresholds"]:
            a.axvline(t[0] * 100 if th == 0 else t[1], c="gray", lw=.5, ls=":")
        a.set(xscale="log", xlabel=lab, ylabel="% of queries below", ylim=(0, 100))
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"{cfg['sequence']}: all query types on the same {len(common)} queries")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    print(f"[done] {out / 'comparison.csv'}, {out / 'comparison.png'}")


if __name__ == "__main__":
    main()
