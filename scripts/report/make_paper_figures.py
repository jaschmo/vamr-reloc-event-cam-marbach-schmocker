"""Figures for the report: vector PDF, single column (8.3 cm), text >= 7 pt, no titles, one
colorblind-safe colour (Okabe-Ito) and marker per method everywhere.

  a) recall_vs_threshold.pdf   share of queries with position error below a threshold, all methods,
                               one panel per sequence (common queries per sequence)
  b) window_sweep.pdf          median position error vs. window size n (events per pixel), event
                               methods, 01 and 08 (common queries over all methods and windows);
                               RGB frames as a dashed reference
  c) recall_vs_speed.pdf       recall at 5 cm / 2 deg vs. GT linear and angular speed, pooled over the
                               sequences; ticks at the bin edges, queries per bin as a row in the panel
                               (from speed_bins.csv)
  d) forward_offset.pdf        mean forward (camera z) position error of the good queries
                               (< 5 cm, < 2 deg) per method and sequence
  e) example_queries.pdf       two example queries of 01 (easy, hard), 17.5 cm x 6 cm, see fig_e
All run=elias, official calibration, every event method evaluated at the end of its window.

Usage (from the repository root):  python scripts/report/make_paper_figures.py [--only a,b,c,d]
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_bias import error_vectors, load_queries
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_config, load_frames,
                    query_name)
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
SHORT = {"00_peanuts_dark": "00 dark", "01_peanuts_light": "01 light", "08_peanuts_running": "08 running",
         "09_ziggy_flying_pieces": "09 ziggy"}
# method label -> (query kind, colour, marker); Okabe-Ito palette
METHODS = {"RGB frames": ("frames", "#000000", "o"), "E2VID": ("e2vid", "#0072B2", "s"),
           "event frame": ("event_frame", "#009E73", "^"), "time surface": ("time_surface", "#E69F00", "v"),
           "high-pass": ("highpass", "#CC79A7", "D"), "EI-Nexus": ("einexus_mnn", "#D55E00", "X")}
EVENT = [m for m in METHODS if m != "RGB frames"]
WIDTH = 8.3 / 2.54
OUT = Path("results/figures/paper")
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


PREVIEW = None          # --preview <dir>: also write PNGs (for checking without a PDF viewer)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=200)


def name_of(kind, cfg, window=None):
    return "frames" if kind == "frames" else query_name(kind, event_window(cfg, window))


def errors(seq, kind, window=None):
    out = load_config(f"configs/{seq}.yaml")["output_dir"]
    d = pd.read_csv(out / f"queries_{name_of(kind, load_config(f'configs/{seq}.yaml'), window)}.csv").set_index("frame")
    d.loc[d.success == 0, ["t_err_cm", "r_err_deg"]] = np.inf
    return d


def legend_top(fig, labels, ncol=3, rgb_dashed=False):
    handles = [plt.Line2D([], [], color="k", ls="--", label=m) if (m == "RGB frames" and rgb_dashed) else
               plt.Line2D([], [], color=METHODS[m][1], marker=METHODS[m][2], label=m) for m in labels]
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False, handlelength=1.6,
               columnspacing=1.0, borderaxespad=0.2)


def fig_a():
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 2.9), sharex=True, sharey=True)
    tau = np.logspace(-1, np.log10(20), 200)
    for ax, seq in zip(axes.ravel(), SEQUENCES):
        e = {m: errors(seq, k) for m, (k, _, _) in METHODS.items()}
        common = sorted(set.intersection(*(set(d.index) for d in e.values())))
        for m, (k, c, mk) in METHODS.items():
            t = e[m].loc[common, "t_err_cm"].to_numpy()
            ax.plot(tau, [100 * np.mean(t < x) for x in tau], color=c, marker=mk, markevery=25)
        ax.set_xscale("log")
        ax.text(0.96, 0.05, f"{SHORT[seq]}\nN={len(common)}", transform=ax.transAxes, ha="right", va="bottom")
        ax.grid(alpha=.3, lw=0.4)
        ax.set_xticks([0.1, 0.5, 1, 2, 5, 10, 20], ["0.1", "0.5", "1", "2", "5", "10", "20"])
    for ax in axes[1]:
        ax.set_xlabel("position error threshold [cm]")
    for ax in axes[:, 0]:
        ax.set_ylabel("queries below [%]")
    legend_top(fig, list(METHODS))
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.3, h_pad=0.4, w_pad=0.4)
    save(fig, "recall_vs_threshold")


def fig_b():
    sweep = {"01_peanuts_light": [0.1, 0.35, 0.7, 1.4], "08_peanuts_running": [0.35, 0.7, 1.4]}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), sharey=True)
    rows = []
    for ax, (seq, ns) in zip(axes, sweep.items()):
        e = {(m, n): errors(seq, METHODS[m][0], f"count:{n}") for m in EVENT for n in ns}
        fr = errors(seq, "frames")
        common = sorted(set.intersection(set(fr.index), *(set(d.index) for d in e.values())))
        for m in EVENT:
            y = [float(np.median(e[(m, n)].loc[common, "t_err_cm"])) for n in ns]
            for n, v in zip(ns, y):
                d = e[(m, n)].loc[common]
                rows.append(dict(sequence=seq, method=m, n=n, median_t_cm=v,
                                 median_r_deg=float(np.median(d.r_err_deg)),
                                 recall_2cm_1deg=100 * float(np.mean((d.t_err_cm < 2) & (d.r_err_deg < 1))),
                                 recall_5cm_2deg=100 * float(np.mean((d.t_err_cm < 5) & (d.r_err_deg < 2))),
                                 n_queries=len(common)))
            ax.plot(ns, y, color=METHODS[m][1], marker=METHODS[m][2])
        ax.axhline(np.median(fr.loc[common, "t_err_cm"]), color="k", ls="--", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(ns, [f"{n:g}" for n in ns]); ax.minorticks_off()
        ax.set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
        ax.set_xlabel("window $n$ [events/pixel]")
        ax.set_title(f"{SHORT[seq]} (N={len(common)})", fontsize=7, pad=3)   # above the panel (print)
        ax.grid(alpha=.3, lw=0.4)
    axes[0].set_ylabel("median position error [cm]")
    legend_top(fig, list(METHODS), rgb_dashed=True)
    fig.tight_layout(rect=(0, 0, 1, 0.78), pad=0.3, w_pad=0.4)
    save(fig, "window_sweep")
    pd.DataFrame(rows).to_csv("results/window_sweep_elias.csv", index=False)


def fig_c():
    d = pd.read_csv("results/speed_bins.csv")
    d = d[d.scope == "pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
    for ax, (speed, unit) in zip(axes, (("linear", "m/s"), ("angular", "°/s"))):
        t = d[d.speed == speed]
        ref = t[t.type == "RGB frames"].sort_values("lo")
        x = np.arange(len(ref))
        for m, (k, c, mk) in METHODS.items():
            g = t[t.type == m].sort_values("lo")
            ax.plot(x, g.recall_5cm_2deg, color=c, marker=mk)
        # ticks at the bin EDGES (between the points), queries per bin as a row inside the panel
        ax.set_xticks(x[:-1] + 0.5, [f"{e:g}" for e in ref.hi.to_numpy()[:-1]])
        ax.set_xlim(-0.5, len(ref) - 0.5)
        for xi, n in zip(x, ref.n):
            ax.text(xi, 72.5, f"{n}", ha="center", va="center", color="0.35")
        ax.set_xlabel(f"{speed} speed [{unit}]")
        ax.grid(alpha=.3, lw=0.4)
    axes[0].text(-0.45, 75.2, "queries per bin:", ha="left", va="center", color="0.35")
    axes[0].set_ylim(70, 101.5)
    axes[0].set_ylabel("recall 5 cm / 2° [%]")
    legend_top(fig, list(METHODS))
    fig.tight_layout(rect=(0, 0, 1, 0.82), pad=0.3, w_pad=0.4)
    save(fig, "recall_vs_speed")


def fig_d():
    vals = {}
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        names, times = load_frames(cfg["data_dir"])
        gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
        qf = (out / "query_list.txt").read_text().split()
        for m, (k, _, _) in METHODS.items():
            spec = query_spec(k, cfg, qf, dict(zip(names, times)), T_body_rgb, event_window(cfg))
            df, T_est, _ = load_queries(spec.name, out, s, R_a, t_a)
            rot, pos = error_vectors(T_est, gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam))
            good = ((df.t_err_cm < 5) & (df.r_err_deg < 2)).to_numpy()
            vals[(seq, m)] = (pos[good, 2].mean(), pos[good, 2].std(ddof=1) / np.sqrt(good.sum()))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    w = 0.13
    for i, (m, (k, c, mk)) in enumerate(METHODS.items()):
        x = np.arange(len(SEQUENCES)) + (i - 2.5) * w
        y = [vals[(s, m)][0] for s in SEQUENCES]
        e = [vals[(s, m)][1] for s in SEQUENCES]
        ax.bar(x, y, w, color=c, yerr=e, error_kw=dict(lw=0.5, capsize=0), label=m)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(len(SEQUENCES)), [SHORT[s] for s in SEQUENCES])
    ax.set_ylabel("forward offset [cm]")
    ax.grid(alpha=.3, lw=0.4, axis="y")
    ax.legend(ncol=3, frameon=False, loc="upper left", handlelength=1.0, columnspacing=0.8)
    ax.set_ylim(top=max(v[0] for v in vals.values()) * 1.55)
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(left=0.14)
    save(fig, "forward_offset")
    pd.DataFrame([dict(sequence=s, method=m, forward_offset_cm=v[0], sem_cm=v[1]) for (s, m), v in vals.items()]
                 ).to_csv("results/forward_offset_elias.csv", index=False)


def fig_e():
    """Example queries (01): 2 rows (easy, hard) x 5 columns (map image, RGB frame, E2VID, event frame,
    EI-Nexus), 17.5 cm x 6 cm. PnP inliers as small dots in one colour, no match lines. Queries chosen
    as in figure_examples.py (rule in its docstring); map image = the one with the most inliers of the
    RGB frame. The EI-Nexus column shows the
    event frame of the SAME window (same events and visualization; EI-Nexus's own inspection images
    have all its keypoints drawn) with EI-Nexus's inliers."""
    import pickle
    import cv2
    import pycolmap
    from figure_examples import best_map_image, inlier_obs, pick_queries
    seq = "01_peanuts_light"
    cfg = load_config(f"configs/{seq}.yaml")
    out = cfg["output_dir"]
    win = event_window(cfg)
    kinds = [("frames", "RGB frame"), ("e2vid", "E2VID"), ("event_frame", "event frame"), ("einexus_mnn", "EI-Nexus")]
    d = {}
    for k, _ in kinds:
        name = name_of(k, cfg)
        df = pd.read_csv(out / f"queries_{name}.csv").set_index("frame")
        with open(out / f"results_{name}.txt_logs.pkl", "rb") as f:
            d[k] = (name, df, pickle.load(f)["loc"])
    easy, hard, *_ = pick_queries(d)
    rec = pycolmap.Reconstruction(out / "sfm")
    W_IMG = 420                                       # embedded image width [px] (>= 300 dpi at 3.35 cm)
    sc = W_IMG / 640
    cm = 1 / 2.54
    fw, fh = 17.5, 6.0
    left, gap, top_lab, txt = 0.4, 0.08, 0.32, 0.3
    cw = (fw - left - 4 * gap) / 5
    ch = cw * 0.75
    fig = plt.figure(figsize=(fw * cm, fh * cm))
    cols = ["map image", "RGB frame", "E2VID", "event frame", "EI-Nexus"]
    for c, lab in enumerate(cols):
        fig.text((left + c * (cw + gap) + cw / 2) / fw, 1 - 0.05 / fh, lab, ha="center", va="top")
    for r, (rowlab, frame) in enumerate((("easy", easy), ("hard", hard))):
        y0 = fh - top_lab - (r + 1) * ch - r * txt
        fig.text(0.12 / fw, (y0 + ch / 2) / fh, rowlab, rotation=90, ha="center", va="center")
        obs = {k: inlier_obs(rec, d[k][2].get(d[k][1].loc[frame, "name"], {})) for k, _ in kinds}
        # map image: the one with the most inliers of the RGB frame (context only, no match lines;
        # the max-min rule of figure_examples.py would follow the wrong inliers of a failed method)
        _, counts = best_map_image(rec, obs)
        img_id = max(counts, key=lambda i: counts[i]["frames"])
        map_name = rec.images[img_id].name
        panels = [("map", cfg["data_dir"] / "images" / map_name, None)]
        for k, _ in kinds:
            src = (cfg["data_dir"] / "images" / frame if k == "frames" else
                   out / query_name("event_frame" if k == "einexus_mnn" else k, win) / "images" / frame)
            panels.append((k, src, obs[k]))
        for c, (k, src, ob) in enumerate(panels):
            ax = fig.add_axes([(left + c * (cw + gap)) / fw, y0 / fh, cw / fw, ch / fh])
            img = cv2.imread(str(src))
            img = cv2.cvtColor(cv2.resize(img, (W_IMG, int(480 * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            if ob:
                # pixel centres: x_display = (x + 0.5) * scale - 0.5 (keypoints are float16 in the logs)
                kp = (np.array([o[0] for o in ob], dtype=np.float64) + 0.5) * sc - 0.5
                ax.scatter(kp[:, 0], kp[:, 1], s=1.2, c="#56B4E9", linewidths=0)
            ax.set_xlim(0, W_IMG); ax.set_ylim(480 * sc, 0); ax.axis("off")
            if k == "map":
                label = f"map frame {int(Path(map_name).stem.split('_')[-1])}"
            else:
                row = d[k][1].loc[frame]
                label = ("failed" if row.success == 0 else
                         f"{row.t_err_cm:.1f} cm / {row.r_err_deg:.1f}°, {int(row.num_inliers)} inliers")
            fig.text((left + c * (cw + gap) + cw / 2) / fw, (y0 - 0.04) / fh, label, ha="center", va="top")
    save(fig, "example_queries")
    print(f"[fig e] easy {easy}, hard {hard}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="a,b,c,d")
    ap.add_argument("--preview", help="directory for PNG previews")
    args = ap.parse_args()
    global PREVIEW
    PREVIEW = args.preview
    OUT.mkdir(parents=True, exist_ok=True)
    for k in args.only.split(","):
        {"a": fig_a, "b": fig_b, "c": fig_c, "d": fig_d, "e": fig_e}[k]()
        print(f"[done] figure {k}")


if __name__ == "__main__":
    main()
