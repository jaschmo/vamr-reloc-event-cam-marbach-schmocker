"""Why is EI-Nexus weaker in the dark? Compares 00_peanuts_dark with 01_peanuts_light.

For each sequence and event query setting (by default E2VID, event frame and EI-Nexus at n0.35,
plus EI-Nexus at longer windows on 00 if they exist), per query:
  keypoints        number and median detection score of the query's local features (EI-Nexus
                   always keeps its top 1024, so for it only the score is informative)
  matches          2D-2D matches to the retrieved map images that have a 3D point (hloc log)
  correspondences  2D-3D correspondences given to PnP; inliers and inlier ratio of PnP-RANSAC
  spread           inlier keypoints: share of the cells of an 8 x 6 grid (80 px cells) that
                   contain one, and the area of their convex hull / image area
  window           duration [ms] and number of events of the query's window (timestamps.txt)
  residuals        camera-frame error after removing the sequence's mean offset (good queries)
Per sequence, from the raw events of the n0.35 window that ends at each query time:
  event rate       events per ms
  isolated events  share of events at pixels whose 3x3 neighbourhood has no other event in the
                   window; background-activity noise is spatially isolated, scene edges are not
                   (a proxy for noise, not a calibrated noise measurement)

Analysis only. Usage (from the repository root):
    python scripts/analysis/analyze_dark.py
Output: results/dark_analysis.json, results/figures/dark_analysis.png,
        results/figures/dark_examples.png (EI-Nexus inspection images of typical queries)
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
import pickle
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hloc import extract_features
from scipy.spatial import ConvexHull

from analyze_bias import error_vectors, load_queries, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_calib,
                    load_config, load_frames, query_name)
from event_io import EventFile
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light")
SETTINGS = [("e2vid", "count:0.35"), ("event_frame", "count:0.35"), ("einexus_mnn", "count:0.35"),
            ("einexus_mnn", "count:0.7"), ("einexus_mnn", "count:1.4")]
GRID = (8, 6)


def read_timestamps(path):
    """timestamps.txt -> {frame: (duration [ms], number of events)}."""
    d = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        d[p[4]] = (float(p[2]), int(p[3]))
    return d


def spread(kp, W, H):
    """Share of grid cells with an inlier, and convex hull area / image area."""
    if len(kp) == 0:
        return 0.0, 0.0
    cx = np.clip((kp[:, 0] / W * GRID[0]).astype(int), 0, GRID[0] - 1)
    cy = np.clip((kp[:, 1] / H * GRID[1]).astype(int), 0, GRID[1] - 1)
    cells = len(set(zip(cx, cy))) / (GRID[0] * GRID[1])
    hull = ConvexHull(kp).volume / (W * H) if len(kp) >= 3 else 0.0
    return cells, hull


def event_noise(cfg, frames, t_of, W, H):
    """Event rate and share of isolated events in the n0.35 window ending at each query time."""
    ef = EventFile(cfg["data_dir"] / "events.h5")
    win = event_window(cfg, "count:0.35")
    rate, iso = [], []
    for f in frames:
        t_q = t_of[f] * 1e6
        if not ef.t_first <= t_q <= ef.t_last:
            continue
        ev = ef.window_before(t_q, win, W, H)
        cnt = np.bincount(ev[:, 2].astype(np.int64) * W + ev[:, 1].astype(np.int64),
                          minlength=W * H).reshape(H, W).astype(np.float32)
        nb = cv2.boxFilter(cnt, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) - cnt
        px = (ev[:, 2].astype(int), ev[:, 1].astype(int))
        iso.append(float(np.mean(nb[px] == 0)))
        rate.append(len(ev) / ((ev[-1, 0] - ev[0, 0]) / 1e3))
    ef.close()
    return np.array(rate), np.array(iso)


def per_query(cfg, kind, win_arg):
    """Per-query statistics of one query setting, or None if it was not localized."""
    out = cfg["output_dir"]
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    window = event_window(cfg, win_arg)
    try:
        spec = query_spec(kind, cfg, (out / "query_list.txt").read_text().split(), t_of,
                          T_body_rgb, window)
    except FileNotFoundError:
        return None
    if not (out / f"queries_{spec.name}.csv").exists():
        return None
    df, T_est, logs = load_queries(spec.name, out, s, R_a, t_a)
    all_df = pd.read_csv(out / f"queries_{spec.name}.csv")
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    T_gt = gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam)
    rot, pos = error_vectors(T_est, T_gt)
    dt_max, dr_max = cfg["evaluation"]["thresholds"][1]
    good = ((df.t_err_cm < dt_max * 100) & (df.r_err_deg < dr_max)).to_numpy()
    rot_res = np.linalg.norm(rot - rot[good].mean(0), axis=1)
    pos_res = np.linalg.norm(pos - pos[good].mean(0), axis=1)

    W, H = spec.camera["width"], spec.camera["height"]
    feats = out / (extract_features.confs[cfg["features"]["local"]]["output"] + ".h5")
    # E2VID images of my 18.12. run are named e2vid/images/... (folder linked as e2vid_n0.35)
    ts_dir = out / spec.name / "images"
    ts = read_timestamps(ts_dir / "timestamps.txt")
    rows = []
    with h5py.File(feats, "r") as fh:
        for i, n in enumerate(df.name):
            lg = logs[n]
            ret = lg["PnP_ret"]
            mask = np.asarray(ret["inlier_mask"])
            kq = np.asarray(lg["keypoints_query"])[mask]
            cells, hull = spread(kq, W, H)
            dur, nev = ts.get(df.frame[i], (np.nan, 0))
            rows.append(dict(
                frame=df.frame[i], keypoints=fh[n]["keypoints"].shape[0], matches=lg["num_matches"],
                kp_score=float(np.median(fh[n]["scores"][()])),
                correspondences=len(lg["points3D_ids"]), inliers=int(ret["num_inliers"]),
                inlier_ratio=ret["num_inliers"] / max(len(lg["points3D_ids"]), 1),
                grid_cells=cells, hull_area=hull, window_ms=dur, window_events=nev,
                t_err_cm=df.t_err_cm[i], r_err_deg=df.r_err_deg[i], good=bool(good[i]),
                rot_residual_deg=rot_res[i], pos_residual_cm=pos_res[i],
                pos_x=pos[i, 0], pos_z=pos[i, 2], rot_y=rot[i, 1]))
    q = pd.DataFrame(rows)
    n_all = len(all_df)
    return dict(name=spec.name, label=f"{kind}_{window['tag']}", q=q, n_queries=n_all,
                recall_2cm_1deg=100 * np.mean((all_df.t_err_cm < 2) & (all_df.r_err_deg < 1)),
                median_t_cm=float(np.median(all_df.t_err_cm)), median_r_deg=float(np.median(all_df.r_err_deg)))


def summary(r):
    q = r["q"]
    med = lambda c: float(np.median(q[c]))
    return dict(n_queries=r["n_queries"], n_localized=len(q), recall_2cm_1deg=r["recall_2cm_1deg"],
                median_t_cm=r["median_t_cm"], median_r_deg=r["median_r_deg"],
                **{f"median_{c}": med(c) for c in ("keypoints", "kp_score", "matches", "correspondences", "inliers",
                                                   "inlier_ratio", "grid_cells", "hull_area",
                                                   "window_ms", "window_events")},
                residual_after_offset=dict(
                    median_pos_cm=float(np.median(q.pos_residual_cm[q.good])),
                    median_rot_deg=float(np.median(q.rot_residual_deg[q.good])),
                    std_pos_cm=float(np.sqrt(np.mean(q.pos_residual_cm[q.good] ** 2))),
                    std_rot_deg=float(np.sqrt(np.mean(q.rot_residual_deg[q.good] ** 2)))),
                n_good=int(q.good.sum()))


def main():
    res, noise, report = {}, {}, dict(settings={}, events={}, note=__doc__.split("\n\n")[1])
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        for kind, w in SETTINGS:
            r = per_query(cfg, kind, w)
            if r is not None:
                res[(seq, r["label"])] = r
                report["settings"].setdefault(seq, {})[r["label"]] = summary(r)
        names, times = load_frames(cfg["data_dir"])
        _, ev_cam, _ = load_calib(cfg["calib_file"])
        q_frames = (cfg["output_dir"] / "query_list.txt").read_text().split()
        rate, iso = event_noise(cfg, q_frames, dict(zip(names, times)), ev_cam["width"], ev_cam["height"])
        noise[seq] = (rate, iso)
        report["events"][seq] = dict(n_windows=len(rate), median_rate_per_ms=float(np.median(rate)),
                                     median_isolated_share=float(np.median(iso)),
                                     median_window_ms_n0_35=float(np.median(107520 / rate)))

    # ---- table --------------------------------------------------------------------------------
    cols = ["recall_2cm_1deg", "median_t_cm", "median_kp_score", "median_matches", "median_inliers",
            "median_inlier_ratio", "median_grid_cells", "median_hull_area", "median_window_ms"]
    print(f"{'sequence':<17} {'setting':<20}" + "".join(f"{c.replace('median_', ''):>13}" for c in cols)
          + f"{'res pos/rot':>16}")
    for seq, d in report["settings"].items():
        for lab, sm in d.items():
            ra = sm["residual_after_offset"]
            print(f"{seq:<17} {lab:<20}" + "".join(f"{sm[c]:13.2f}" for c in cols)
                  + f"   {ra['median_pos_cm']:.2f}/{ra['median_rot_deg']:.2f}")
    for seq, e in report["events"].items():
        print(f"{seq}: event rate median {e['median_rate_per_ms']:.0f} /ms, isolated events "
              f"{100*e['median_isolated_share']:.1f} %, n0.35 window {e['median_window_ms_n0_35']:.1f} ms")

    # ---- figure -------------------------------------------------------------------------------
    labels = [lab for lab in dict.fromkeys(l for _, l in res)]
    metrics = [("keypoints", "keypoints"), ("inliers", "PnP inliers"), ("inlier_ratio", "inlier ratio"),
               ("grid_cells", "inlier grid coverage"), ("window_ms", "window [ms]"),
               ("pos_residual_cm", "position residual after\nmean offset [cm] (good)")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    colors = {"00_peanuts_dark": "tab:purple", "01_peanuts_light": "tab:orange"}
    for ax, (col, title) in zip(axes.ravel(), metrics):
        data, pos_, cs, ticks = [], [], [], []
        for i, lab in enumerate(labels):
            for j, seq in enumerate(SEQUENCES):
                if (seq, lab) in res:
                    q = res[(seq, lab)]["q"]
                    v = q[col][q.good] if col == "pos_residual_cm" else q[col]
                    data.append(v.dropna()); pos_.append(i * 3 + j); cs.append(colors[seq])
            ticks.append(i * 3 + 0.5)
        bp = ax.boxplot(data, positions=pos_, widths=0.8, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cs):
            patch.set_facecolor(c); patch.set_alpha(.6)
        ax.set_xticks(ticks, [l.replace("einexus_mnn", "EI-Nexus").replace("_", " ") for l in labels],
                      rotation=30, fontsize=8)
        ax.set_title(title); ax.grid(alpha=.3)
    ax = axes.ravel()[6]
    for seq in SEQUENCES:
        ax.hist(100 * noise[seq][1], bins=30, alpha=.6, color=colors[seq], label=seq)
    ax.set(title="isolated events in the n0.35 window [%]", xlabel="%"); ax.legend(fontsize=8)
    ax = axes.ravel()[7]
    for seq in SEQUENCES:
        for lab, mk in [("e2vid_n0.35", "o"), ("event_frame_n0.35", "s"), ("einexus_mnn_n0.35", "^")]:
            if (seq, lab) in res:
                q = res[(seq, lab)]["q"]
                ax.scatter(q.pos_x[q.good] - q.pos_x[q.good].mean(), q.pos_z[q.good] - q.pos_z[q.good].mean(),
                           s=8, marker=mk, color=colors[seq], alpha=.5, label=f"{seq[:2]} {lab.split('_n')[0]}")
    ax.set(title="position error minus mean offset (good queries)", xlabel="x [cm]", ylabel="z [cm]",
           xlim=(-3, 3), ylim=(-4, 4)); ax.legend(fontsize=7); ax.grid(alpha=.3)
    for seq, c in colors.items():
        axes[0, 0].plot([], [], color=c, lw=8, alpha=.6, label=seq)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("00 dark vs 01 light: E2VID, event frame, EI-Nexus (window = events per pixel)")
    fig.tight_layout()
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/dark_analysis.png", dpi=90)

    # ---- example inspection images (EI-Nexus n0.35): the query with the median inlier count ----
    tiles = []
    for seq in SEQUENCES:
        r = res.get((seq, "einexus_mnn_n0.35"))
        if r is None:
            continue
        q = r["q"].sort_values("inliers").reset_index(drop=True)
        row = q.iloc[len(q) // 2]
        img = cv2.imread(str(load_config(f"configs/{seq}.yaml")["output_dir"] / r["name"] / "images" / row.frame))
        cv2.putText(img, f"{seq} {row.frame}: {row.keypoints} kp, {row.inliers} inliers, "
                         f"{row.window_ms:.1f} ms", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tiles.append(img)
    if tiles:
        cv2.imwrite("results/figures/dark_examples.png", np.hstack(tiles))
    Path("results/dark_analysis.json").write_text(json.dumps(report, indent=2, default=to_json))
    print("[done] results/dark_analysis.json, results/figures/dark_analysis.png, results/figures/dark_examples.png")


if __name__ == "__main__":
    main()
