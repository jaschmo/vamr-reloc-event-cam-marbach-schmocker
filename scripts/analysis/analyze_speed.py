"""Recall and median error vs. camera speed (linear and angular), in bins, for all query types.

Speed: GT of the RGB camera (the rig) at the query frame time, central differences over +-10 ms
(analyze_bias.camera_speeds). The same speed is used for every query type, so all types fall into
the same bins. (The event camera is rigidly attached 1.84 cm away: same angular speed, linear
speed differs by at most |omega| x 1.84 cm, e.g. 0.03 m/s at 100 deg/s.)

Query types: the default runs of the main table (window n0.35): RGB frames, E2VID, event frame,
time surface, high-pass (own NetVLAD retrieval, LightGlue) and EI-Nexus (mutual nearest neighbour,
E2VID pairs). Per sequence only the queries common to all types are used (the event stream ends
before the last frames), so every bin has the same queries for every type.

Per bin: number of queries, recall at 2 cm / 1 deg and at 5 cm / 2 deg, median position and
rotation error (a failed query counts as infinitely wrong). Pooled over the sequences and per
sequence. Bins with fewer than MIN_N queries are marked; read them with care.
Caveat: pooled bins mix sequences, and the fast bins are mostly 08 (fast motion) with its larger
forward offset; the per-sequence tables separate speed from sequence.

Analysis only. Usage (from the repository root):
    python scripts/analysis/analyze_speed.py
Output: results/speed_bins.csv (all bins), results/speed_bins.json,
        results/figures/speed_bins.png (pooled), results/figures/speed_bins_per_sequence.png
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_bias import SPEED_H, camera_speeds, to_json
from common import GroundTruth, load_alignment, load_config, load_frames

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
TYPES = {"RGB frames": "frames", "E2VID": "e2vid_n0.35", "event frame": "event_frame_n0.35",
         "time surface": "time_surface_n0.35", "high-pass": "highpass_n0.35",
         "EI-Nexus": "einexus_mnn_n0.35"}
COLORS = {"RGB frames": "k", "E2VID": "tab:blue", "event frame": "tab:green", "time surface": "tab:olive",
          "high-pass": "tab:purple", "EI-Nexus": "tab:red"}
BINS = {"linear": ([0, 0.5, 0.75, 1.0, 1.5, np.inf], "m/s"),
        "angular": ([0, 25, 50, 75, 100, 150, np.inf], "deg/s")}
MIN_N = 15


def load_sequence(seq):
    """One row per (query frame, type): speeds and errors, on the queries common to all types."""
    cfg = load_config(f"configs/{seq}.yaml")
    out = cfg["output_dir"]
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    T_body_rgb = load_alignment(out / "alignment.json")[3]
    dfs = {}
    for lab, name in TYPES.items():
        p = out / f"queries_{name}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p}: localize {name} on {seq} first")
        d = pd.read_csv(p).set_index("frame")
        d.loc[d.success == 0, ["t_err_cm", "r_err_deg"]] = np.inf
        dfs[lab] = d
    common = sorted(set.intersection(*(set(d.index) for d in dfs.values())))
    tq = np.array([t_of[f] for f in common])
    ok = gt.valid(tq - SPEED_H) & gt.valid(tq + SPEED_H)
    common, tq = [f for f, o in zip(common, ok) if o], tq[ok]
    v, w = camera_speeds(gt, tq, T_body_rgb)
    rows = []
    for lab, d in dfs.items():
        for f, vi, wi in zip(common, v, w):
            rows.append(dict(sequence=seq, frame=f, type=lab, v=vi, w=wi,
                             t_err_cm=d.loc[f, "t_err_cm"], r_err_deg=d.loc[f, "r_err_deg"]))
    return pd.DataFrame(rows)


def bin_table(df, speed, edges):
    out = []
    df = df.assign(bin=pd.cut(df[speed], edges, right=False))
    for (lab, b), g in df.groupby(["type", "bin"], observed=False):
        n = len(g)
        out.append(dict(type=lab, bin=str(b), lo=b.left, hi=b.right, n=n,
                        recall_2cm_1deg=100 * np.mean((g.t_err_cm < 2) & (g.r_err_deg < 1)) if n else np.nan,
                        recall_5cm_2deg=100 * np.mean((g.t_err_cm < 5) & (g.r_err_deg < 2)) if n else np.nan,
                        median_t_cm=float(np.median(g.t_err_cm)) if n else np.nan,
                        median_r_deg=float(np.median(g.r_err_deg)) if n else np.nan))
    return pd.DataFrame(out)


def plot(ax_row, tabs, speed, unit, title_prefix=""):
    metrics = [("recall_2cm_1deg", "recall 2 cm / 1° [%]"), ("recall_5cm_2deg", "recall 5 cm / 2° [%]"),
               ("median_t_cm", "median position error [cm]"), ("median_r_deg", "median rotation error [°]")]
    t0 = tabs[tabs.type == "RGB frames"]
    ticks = [f"{lo:g}-{hi:g}\n(n={n})" if np.isfinite(hi) else f">{lo:g}\n(n={n})"
             for lo, hi, n in zip(t0.lo, t0.hi, t0.n)]
    x = np.arange(len(ticks))
    for ax, (col, lab) in zip(ax_row, metrics):
        for typ, g in tabs.groupby("type", sort=False):
            y = g[col].to_numpy().astype(float)
            y[g.n.to_numpy() < MIN_N] = np.nan                     # too few queries: not drawn
            ax.plot(x, y, "o-", color=COLORS[typ], label=typ, ms=4)
        ax.set_xticks(x, ticks, fontsize=7)
        ax.set_xlabel(f"{title_prefix}{speed} speed [{unit}]", fontsize=8)
        ax.set_title(lab, fontsize=9); ax.grid(alpha=.3)
        if col.startswith("median"):
            ax.set_yscale("log")


def main():
    df = pd.concat([load_sequence(s) for s in SEQUENCES], ignore_index=True)
    order = {t: i for i, t in enumerate(TYPES)}
    all_rows, report = [], dict(min_n=MIN_N, bins={k: v[0] for k, v in BINS.items()}, pooled={}, per_sequence={},
                                n_queries={s: int((df.sequence == s).sum() / len(TYPES)) for s in SEQUENCES})
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for r, (speed, (edges, unit)) in enumerate(BINS.items()):
        key = "v" if speed == "linear" else "w"
        tab = bin_table(df.rename(columns={key: speed}), speed, edges)
        tab = tab.sort_values(["type", "lo"], key=lambda c: c.map(order) if c.name == "type" else c)
        all_rows.append(tab.assign(scope="pooled", speed=speed))
        report["pooled"][speed] = tab.to_dict("records")
        plot(axes[r], tab, speed, unit)
        for seq in SEQUENCES:
            t = bin_table(df[df.sequence == seq].rename(columns={key: speed}), speed, edges)
            t = t.sort_values(["type", "lo"], key=lambda c: c.map(order) if c.name == "type" else c)
            all_rows.append(t.assign(scope=seq, speed=speed))
            report["per_sequence"].setdefault(seq, {})[speed] = t.to_dict("records")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Pooled over 00, 01, 08, 09 ({len(df) // len(TYPES)} queries per type): recall and median error "
                 f"vs GT camera speed (bins with n < {MIN_N} not drawn; fast linear bins are mostly 08)", fontsize=10)
    fig.tight_layout()
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/speed_bins.png", dpi=85)

    # per sequence: recall 2 cm / 1 deg and median position error vs angular / linear speed
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    for i, seq in enumerate(SEQUENCES):
        for j, (speed, (edges, unit)) in enumerate(BINS.items()):
            t = pd.DataFrame(report["per_sequence"][seq][speed])
            sub = axes[i, 2 * j:2 * j + 2]
            t0 = t[t.type == "RGB frames"]
            ticks = [f"{lo:g}-{hi:g}\n(n={n})" if np.isfinite(hi) else f">{lo:g}\n(n={n})"
                     for lo, hi, n in zip(t0.lo, t0.hi, t0.n)]
            x = np.arange(len(ticks))
            for typ, g in t.groupby("type", sort=False):
                for ax, col in zip(sub, ("recall_2cm_1deg", "median_t_cm")):
                    y = g[col].to_numpy().astype(float)
                    y[g.n.to_numpy() < MIN_N] = np.nan
                    ax.plot(x, y, "o-", color=COLORS[typ], label=typ, ms=4)
            for ax, lab in zip(sub, ("recall 2 cm / 1° [%]", "median position error [cm]")):
                ax.set_xticks(x, ticks, fontsize=7); ax.grid(alpha=.3)
                ax.set_title(f"{seq}: {lab} vs {speed} [{unit}]", fontsize=8)
            sub[1].set_yscale("log")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Per sequence (bins with n < {MIN_N} not drawn)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/figures/speed_bins_per_sequence.png", dpi=70)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/speed_bins.csv", index=False)
    Path("results/speed_bins.json").write_text(json.dumps(report, indent=2, default=to_json))
    for speed in BINS:
        t = res[(res.scope == "pooled") & (res.speed == speed)]
        print(f"\n=== pooled, {speed} speed: recall 2 cm / 1 deg [%] (n per bin) | median position error [cm]")
        piv = t.pivot_table(index="type", columns="bin", values="recall_2cm_1deg", sort=False).round(1)
        n = t[t.type == "RGB frames"].set_index("bin").n
        print(piv.reindex(list(TYPES)).to_string())
        print("n:", n.to_dict())
        print(t.pivot_table(index="type", columns="bin", values="median_t_cm", sort=False)
              .reindex(list(TYPES)).round(2).to_string())
    print("[done] results/speed_bins.{csv,json}, results/figures/speed_bins.png, speed_bins_per_sequence.png")


if __name__ == "__main__":
    main()
