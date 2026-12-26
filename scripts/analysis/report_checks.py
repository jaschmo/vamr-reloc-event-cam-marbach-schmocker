"""Small checks for the report (analysis only; changes no existing result, no new localization).

  1. forward offset of EI-Nexus vs E2VID (same cam1 calibration): per sequence the mean forward
     offset of the good queries, median PnP-inlier depth, and where the inliers lie in the image
     (radius from cam1's principal point, share beyond 250 px, centroid); plus a paired per-query
     comparison (difference in z offset vs differences in depth and radius)
  3a. event frame evaluated at the MEAN event time of its window vs at the window end (last event,
      current rule): recall at 2 cm / 1 deg (mean event time recomputed from the events)
  3c. offset-removed recall (2-fold CV of analyze_bias.py) of the event frame with its own retrieval,
      on the queries common to the six main methods (as in results/time_convention.json)
  4. length of the fitted hand-eye translation T_BC per sequence
(Check 2 and 3b are answered from existing files; see the printout.)

Usage (from the repository root):  python scripts/analysis/report_checks.py
Output: results/report_checks.json
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

from analyze_bias import cv_bias_correction, error_vectors, inlier_depths, load_queries, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_calib, load_config,
                    load_frames, pose_errors)
from event_io import EventFile
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
MAIN = {"RGB frames": ("frames", "frames"), "E2VID": ("e2vid", "e2vid_n0.35"),
        "event frame": ("event_frame", "event_frame_n0.35"), "time surface": ("time_surface", "time_surface_n0.35"),
        "high-pass": ("highpass", "highpass_n0.35"), "EI-Nexus": ("einexus_mnn", "einexus_mnn_n0.35")}


def setup(seq):
    cfg = load_config(f"configs/{seq}.yaml")
    out = cfg["output_dir"]
    names, times = load_frames(cfg["data_dir"])
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    return cfg, out, dict(zip(names, times)), gt, (s, R_a, t_a), T_body_rgb


def per_query(cfg, out, t_of, gt, S, T_body_rgb, label, rec):
    kind, name = MAIN[label]
    spec = query_spec(kind, cfg, (out / "query_list.txt").read_text().split(), t_of, T_body_rgb, event_window(cfg))
    df, T_est, logs = load_queries(name, out, *S)
    rot, pos = error_vectors(T_est, gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam))
    cx, cy = spec.camera["params"][2:4]
    depth = inlier_depths(logs, df.name, rec, S[0])
    rad, outer, cxy = [], [], []
    for n in df.name:
        ret = logs[n]["PnP_ret"]
        kp = np.asarray(logs[n]["keypoints_query"])[np.asarray(ret["inlier_mask"])] - 0.5
        r = np.hypot(kp[:, 0] - cx, kp[:, 1] - cy)
        rad.append(np.median(r)); outer.append(np.mean(r > 250)); cxy.append(kp.mean(0) - [cx, cy])
    q = pd.DataFrame(dict(frame=df.frame, t=df.t_err_cm, r=df.r_err_deg, z=pos[:, 2], depth=depth,
                          radius=rad, outer=outer, cx_off=[c[0] for c in cxy], cy_off=[c[1] for c in cxy],
                          inliers=df.num_inliers))
    q["good"] = (q.t < 5) & (q.r < 2)
    return q.set_index("frame")


def main():
    rep = dict(check1={}, check3a={}, check3c={}, check4={})
    print("=== 1. forward offset EI-Nexus vs E2VID (good queries)")
    print(f"{'sequence':<23} {'method':<12} {'fwd [cm]':>8} {'depth [m]':>9} {'radius [px]':>11} {'>250 px':>8} "
          f"{'centroid x/y [px]':>18} {'inliers':>8}")
    for seq in SEQUENCES:
        cfg, out, t_of, gt, S, T_body_rgb = setup(seq)
        rec = pycolmap.Reconstruction(out / "sfm")
        qs = {m: per_query(cfg, out, t_of, gt, S, T_body_rgb, m, rec) for m in ("E2VID", "EI-Nexus", "event frame", "high-pass")}
        rep["check1"][seq] = {}
        for m, q in qs.items():
            g = q[q.good]
            v = dict(forward_cm=float(g.z.mean()), depth_m=float(g.depth.median()), radius_px=float(g.radius.median()),
                     outer_share=float(g.outer.median()), centroid_x_px=float(g.cx_off.median()),
                     centroid_y_px=float(g.cy_off.median()), inliers=float(g.inliers.median()), n_good=int(len(g)))
            rep["check1"][seq][m] = v
            print(f"{seq:<23} {m:<12} {v['forward_cm']:+8.2f} {v['depth_m']:9.2f} {v['radius_px']:11.0f} "
                  f"{100 * v['outer_share']:7.0f}% {v['centroid_x_px']:+8.0f} / {v['centroid_y_px']:+6.0f} {v['inliers']:8.0f}")
        a, b = qs["E2VID"], qs["EI-Nexus"]
        c = a.index[a.good].intersection(b.index[b.good])
        dz, dd, dr = (a.z[c] - b.z[c]), (a.depth[c] - b.depth[c]), (a.radius[c] - b.radius[c])
        dcy = a.cy_off[c] - b.cy_off[c]
        paired = dict(n=len(c), median_dz_cm=float(dz.median()), share_E2VID_larger=float((dz > 0).mean()),
                      corr_dz_ddepth=float(np.corrcoef(dz, dd)[0, 1]), corr_dz_dradius=float(np.corrcoef(dz, dr)[0, 1]),
                      corr_dz_dcentroid_y=float(np.corrcoef(dz, dcy)[0, 1]))
        rep["check1"][seq]["paired_E2VID_minus_EINexus"] = paired
        print(f"   paired ({len(c)} queries): z(E2VID) - z(EI-Nexus) median {paired['median_dz_cm']:+.2f} cm, larger for "
              f"E2VID in {100 * paired['share_E2VID_larger']:.0f} %; corr with depth difference {paired['corr_dz_ddepth']:+.2f}, "
              f"radius difference {paired['corr_dz_dradius']:+.2f}, vertical centroid difference {paired['corr_dz_dcentroid_y']:+.2f}")

    print("\n=== 3a. event frame: GT at the mean event time vs at the window end (last event)")
    for seq in SEQUENCES:
        cfg, out, t_of, gt, S, T_body_rgb = setup(seq)
        spec = query_spec("event_frame", cfg, (out / "query_list.txt").read_text().split(), t_of, T_body_rgb, event_window(cfg))
        df, T_est, _ = load_queries("event_frame_n0.35", out, *S)
        all_df = pd.read_csv(out / "queries_event_frame_n0.35.csv")
        ef = EventFile(cfg["data_dir"] / "events.h5")
        _, ev_cam, _ = load_calib(cfg["calib_file"])
        t_mean = np.array([ef.window_before(t_of[f] * 1e6, event_window(cfg), ev_cam["width"], ev_cam["height"])[:, 0].mean() / 1e6
                           for f in df.frame])
        ef.close()
        res = {}
        for lab, t in (("window end", df.image_time_s.to_numpy()), ("mean event time", t_mean)):
            te, re = pose_errors(T_est, gt_camera_poses(gt, t, spec.T_body_cam))
            ok = pd.Series(False, index=all_df.frame)
            ok[df.frame.to_numpy()] = (te < 0.02) & (re < 1)
            res[lab] = 100 * float(ok.mean())
        res["difference_pp"] = res["mean event time"] - res["window end"]
        res["mean_shift_ms"] = float(np.mean(df.image_time_s.to_numpy() - t_mean) * 1e3)
        rep["check3a"][seq] = res
        print(f"   {seq:<23} recall 2cm/1deg: window end {res['window end']:.1f} %, mean event time {res['mean event time']:.1f} % "
              f"({res['difference_pp']:+.1f} pp; window end - mean time {res['mean_shift_ms']:.1f} ms)")

    print("\n=== 3c. event frame (own retrieval), offset-removed recall 2cm/1deg, queries common to the 6 main methods")
    for seq in SEQUENCES:
        cfg, out, t_of, gt, S, T_body_rgb = setup(seq)
        common = sorted(set.intersection(*(set(pd.read_csv(out / f"queries_{n}.csv").frame) for _, n in MAIN.values())))
        spec = query_spec("event_frame", cfg, (out / "query_list.txt").read_text().split(), t_of, T_body_rgb, event_window(cfg))
        df, T_est, _ = load_queries("event_frame_n0.35", out, *S)
        m = df.frame.isin(common).to_numpy()
        df, T_est = df[m], T_est[m]
        T_gt = gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam)
        te, re = pose_errors(T_est, T_gt)
        good = (te < 0.05) & (re < 2)
        te2, re2 = pose_errors(cv_bias_correction(T_est, T_gt, good, True), T_gt)
        ok = pd.Series(False, index=common)
        ok[df.frame.to_numpy()] = (te2 < 0.02) & (re2 < 1)
        rep["check3c"][seq] = 100 * float(ok.mean())
        print(f"   {seq:<23} {rep['check3c'][seq]:.1f} %  ({len(common)} queries)")

    print("\n=== 4. fitted hand-eye translation |t(T_BC)|")
    for seq in SEQUENCES:
        T_BC = load_alignment(load_config(f"configs/{seq}.yaml")["output_dir"] / "alignment.json")[3]
        rep["check4"][seq] = float(np.linalg.norm(T_BC[:3, 3]) * 100)
        print(f"   {seq:<23} {rep['check4'][seq]:.2f} cm  {np.round(100 * T_BC[:3, 3], 2)}")
    Path("results/report_checks.json").write_text(json.dumps(rep, indent=2, default=to_json))
    print("[done] results/report_checks.json")


if __name__ == "__main__":
    main()
