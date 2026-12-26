"""Failure cases: one block of consecutive queries, all methods, with context before and after.

For each query in [first - context, last + context] (frame indices) and each method (RGB frames,
E2VID, event frame, EI-Nexus; default runs, window n0.35):
  position / rotation error, PnP inliers, camera-frame error vector (x right, y down, z forward),
  median depth of the PnP inliers (estimated pose, metres), GT camera speed (linear, angular),
  distance from the GT position to the nearest of the query's retrieved map images.
Figure: error, z error, depth and speed over time with the block shaded; below, one query of the
block for all four methods (query | the same map image, PnP inlier lines, as figure_examples.py).

Analysis only. Usage (from the repository root):
    python scripts/analysis/failure_cases.py --config configs/08_peanuts_running.yaml --first 2955 --last 3005
Output: results/failure_<seq>_<first>-<last>.{csv,json}, results/figures/failure_<seq>_<first>-<last>.jpg
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycolmap

from analyze_bias import camera_speeds, error_vectors, inlier_depths, load_queries, to_json
from common import (GroundTruth, cam_from_world, event_window, gt_camera_poses, load_alignment,
                    load_config, load_frames, query_name, sfm_to_world)
from figure_examples import best_map_image, inlier_obs, panel
from localize_queries import query_spec

METHODS = [("frames", "RGB frame", "k"), ("e2vid", "E2VID", "tab:blue"),
           ("event_frame", "event frame", "tab:green"), ("einexus_mnn", "EI-Nexus", "tab:red")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--context", type=int, default=150, help="frames before and after the block")
    ap.add_argument("--show", type=int, help="frame index of the query shown as images (default: middle)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out, seq = cfg["output_dir"], cfg["sequence"]
    window = event_window(cfg)
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    rec = pycolmap.Reconstruction(out / "sfm")
    centre = {}
    for im in rec.images.values():
        c = cam_from_world(im)
        centre[im.name] = sfm_to_world(c.rotation.matrix(), np.asarray(c.translation), s, R_a, t_a)[:3, 3]
    lo, hi = args.first - args.context, args.last + args.context
    qframes = (out / "query_list.txt").read_text().split()

    rows, logs_by = [], {}
    for kind, label, _ in METHODS:
        spec = query_spec(kind, cfg, qframes, t_of, T_body_rgb, window)
        name = spec.name
        all_df = pd.read_csv(out / f"queries_{name}.csv")
        df, T_est, logs = load_queries(name, out, s, R_a, t_a)
        logs_by[kind] = (all_df.set_index("frame"), logs)
        T_gt = gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam)
        rot, pos = error_vectors(T_est, T_gt)
        depth = inlier_depths(logs, df.name, rec, s)
        pairs = {}
        pf = out / f"pairs-query-{name}.txt"
        for line in open(pf):
            q, db = line.split()
            pairs.setdefault(Path(q).name, []).append(db)
        for i, f in enumerate(df.frame):
            k = int(Path(f).stem.split("_")[-1])
            if not lo <= k <= hi:
                continue
            P = T_gt[i, :3, 3]
            d = [np.linalg.norm(centre[m] - P) for m in pairs.get(f, []) if m in centre]
            rows.append(dict(method=label, frame=f, idx=k, t_err_cm=df.t_err_cm[i], r_err_deg=df.r_err_deg[i],
                             inliers=int(df.num_inliers[i]), x_cm=pos[i, 0], y_cm=pos[i, 1], z_cm=pos[i, 2],
                             depth_m=depth[i], retrieval_nearest_m=min(d) if d else np.nan))
        for f in all_df.frame[all_df.success == 0]:            # failed: no pose
            k = int(Path(f).stem.split("_")[-1])
            if lo <= k <= hi:
                rows.append(dict(method=label, frame=f, idx=k, t_err_cm=np.inf, r_err_deg=np.inf, inliers=0))
    q = pd.DataFrame(rows).sort_values(["method", "idx"])
    idxs = sorted(q.idx.unique())
    tq = np.array([t_of[f"frame_{i:010d}.png"] for i in idxs])
    v, w = camera_speeds(gt, tq, T_body_rgb)
    speed = pd.DataFrame(dict(idx=idxs, v=v, w=w))
    q = q.merge(speed, on="idx")
    tag = f"failure_{seq}_{args.first}-{args.last}"
    q.to_csv(f"results/{tag}.csv", index=False)

    inb = (q.idx >= args.first) & (q.idx <= args.last)
    summ = {}
    for label, g in q.groupby("method", sort=False):
        a, b = g[(g.idx >= args.first) & (g.idx <= args.last)], g[~((g.idx >= args.first) & (g.idx <= args.last))]
        summ[label] = dict(block=dict(median_t_cm=float(a.t_err_cm.median()), median_z_cm=float(a.z_cm.median()),
                                      median_inliers=float(a.inliers.median()), median_depth_m=float(a.depth_m.median()),
                                      over_5cm=int((a.t_err_cm >= 5).sum()), n=len(a),
                                      retrieval_nearest_m_max=float(a.retrieval_nearest_m.max())),
                           context=dict(median_t_cm=float(b.t_err_cm.median()), median_z_cm=float(b.z_cm.median()),
                                        median_inliers=float(b.inliers.median()), median_depth_m=float(b.depth_m.median()),
                                        over_5cm=int((b.t_err_cm >= 5).sum()), n=len(b)))
    sp = speed[(speed.idx >= args.first) & (speed.idx <= args.last)]
    spc = speed[~((speed.idx >= args.first) & (speed.idx <= args.last))]
    summ["speed"] = dict(block_v_median=float(sp.v.median()), block_w_median=float(sp.w.median()),
                         context_v_median=float(spc.v.median()), context_w_median=float(spc.w.median()),
                         )
    Path(f"results/{tag}.json").write_text(json.dumps(summ, indent=2, default=to_json))

    print(f"=== {seq}, block {args.first}-{args.last} (context {lo}-{hi})")
    cols = ["idx", "t_err_cm", "r_err_deg", "inliers", "z_cm", "depth_m", "retrieval_nearest_m", "v", "w"]
    for label, g in q.groupby("method", sort=False):
        print(f"--- {label}")
        print(g[(g.idx >= args.first - 30) & (g.idx <= args.last + 30)][cols].round(2).to_string(index=False))
    print(json.dumps(summ, indent=1, default=to_json))

    # ---- figure -------------------------------------------------------------------------------
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1.15, 1.15])
    axs = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    for kind, label, col in METHODS:
        g = q[q.method == label]
        axs[0].plot(g.idx, np.where(np.isfinite(g.t_err_cm), g.t_err_cm, np.nan), ".-", color=col, ms=3, label=label)
        axs[1].plot(g.idx, g.z_cm, ".-", color=col, ms=3, label=label)
        axs[2].plot(g.idx, g.depth_m, ".-", color=col, ms=3, label=f"inlier depth, {label}")
    axs[0].axhline(5, color="gray", ls="--", lw=1); axs[0].set_yscale("log")
    axs[0].set(title="position error [cm] (dashed: 5 cm threshold)", xlabel="frame")
    axs[1].axhline(0, color="gray", lw=.5); axs[1].set(title="camera-frame z error (forward) [cm]", xlabel="frame")
    axs[2].set(title="median depth of the PnP inliers [m]  /  GT speed", xlabel="frame")
    ax2 = axs[2].twinx()
    ax2.plot(speed.idx, speed.v, ":", color="gray", label="|v| [m/s]")
    ax2.plot(speed.idx, speed.w / 100, "--", color="gray", label="|omega| [100 deg/s]")
    ax2.legend(fontsize=7, loc="upper right")
    for a in axs:
        a.axvspan(args.first, args.last, color="orange", alpha=.15); a.grid(alpha=.3)
    axs[0].legend(fontsize=7); axs[2].legend(fontsize=7, loc="upper left")

    show = args.show or idxs[np.argmin([abs(i - (args.first + args.last) / 2) for i in idxs])]
    frame = f"frame_{show:010d}.png"
    obs = {k: inlier_obs(rec, logs_by[k][1].get(logs_by[k][0].loc[frame, "name"], {})) for k, _, _ in METHODS}
    img_id, _ = best_map_image(rec, obs)
    map_img = cv2.imread(str(cfg["data_dir"] / "images" / rec.images[img_id].name))
    for n, (kind, label, _) in enumerate(METHODS):
        ax = fig.add_subplot(gs[1 + n // 2, 3 * (n % 2):3 * (n % 2) + 3])
        qimg = cv2.imread(str((cfg["data_dir"] / "images" / frame) if kind == "frames"
                              else out / query_name(kind, window) / "images" / frame))
        canvas, nl = panel(rec, img_id, qimg, obs[kind], map_img, (0, 0, 255))
        r = q[(q.method == label) & (q.idx == show)].iloc[0]
        ax.imshow(cv2.cvtColor(cv2.resize(canvas, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{label}: {r.t_err_cm:.2f} cm (z {r.z_cm:+.2f} cm), {r.inliers} inliers ({nl} in map image "
                     f"{rec.images[img_id].name})", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{seq}: queries {args.first}-{args.last} (shaded) with context; images: query {frame}", fontsize=11)
    fig.tight_layout()
    path = Path("results/figures") / f"{tag}.jpg"
    fig.savefig(path, dpi=75, pil_kwargs={"quality": 85})
    print(f"[done] results/{tag}.{{csv,json}}, {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
