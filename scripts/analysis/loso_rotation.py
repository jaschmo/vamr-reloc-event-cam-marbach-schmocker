"""Leave-one-sequence-out (LOSO) rotation correction of an event query type.

Question: is the constant rotation offset of the event queries (about +0.33 deg about the camera y
axis) a property of the event camera's calibration? A calibration error must TRANSFER: an offset
estimated on other sequences must also correct an unseen one. A per-sequence effect would not.

For each sequence k (held out):
1. On each of the OTHER sequences, the mean rotation error R_s = mean(R_gt^T R_est) of its good
   queries (successful, t_err < 5 cm, r_err < 2 deg; camera frame, as in analyze_bias.py).
2. R_off = mean of these per-sequence means with EQUAL weight per sequence (08 has ~3x as many
   queries as the others and would dominate a pooled mean).
3. R_off is applied to sequence k as a corrected cam1 extrinsic rotation: the GT event camera
   becomes T_body_ev' = T_body_ev with rotation R_body_ev R_off. Kalibr's translation t of
   T_ev_rgb (in cam1 coordinates) is kept, so the event camera centre moves by about
   |R_off| * |t| = 0.33 deg * 1.84 cm ~ 0.01 cm: the position error should hardly change.
Reported per held-out sequence: median rotation and position error before/after, recall, next to
the frames and next to the in-sequence 2-fold correction (analyze_bias.py, uses the sequence's own GT).

Analysis only. Usage (from the repository root, after localize_queries.py of the type on all sequences):
    python scripts/analysis/loso_rotation.py [--query e2vid] [--window count:0.35]
Output: results/loso_rotation_<name>.json and a printed table.
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from analyze_bias import cv_bias_correction, error_vectors, load_queries, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_calib,
                    load_config, load_frames, pose_errors, summarize)
from localize_queries import DIRECT_KINDS, EVENT_KINDS, query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")


def load_sequence(seq, kind, window):
    """Frames and event-type errors of one sequence; the event GT can be recomputed with new extrinsics."""
    cfg = load_config(f"configs/{seq}.yaml")
    out = cfg["output_dir"]
    names, times = load_frames(cfg["data_dir"])
    t_frame = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    query_frames = (out / "query_list.txt").read_text().split()
    _, _, T_ev_rgb = load_calib(cfg["calib_file"])
    r = dict(cfg=cfg, gt=gt, T_body_rgb=T_body_rgb, T_ev_rgb=T_ev_rgb)
    for k in ("frames", kind):
        spec = query_spec(k, cfg, query_frames, t_frame, T_body_rgb, window)
        df, T_est, _ = load_queries(spec.name, out, s, R_a, t_a)
        T_gt = gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam)
        rot, pos = error_vectors(T_est, T_gt)
        assert np.allclose(np.linalg.norm(rot, axis=1), df.r_err_deg, atol=2e-3), (seq, k)
        dt_max, dr_max = cfg["evaluation"]["thresholds"][1]
        good = ((df.t_err_cm < dt_max * 100) & (df.r_err_deg < dr_max)).to_numpy()
        r["frames" if k == "frames" else "event"] = dict(
            name=spec.name, df=df, T_est=T_est, T_gt=T_gt, good=good, t=df.image_time_s.to_numpy(),
            R_err=np.einsum("nji,njk->nik", T_gt[:, :3, :3], T_est[:, :3, :3]))
    return r


def corrected_event_gt(r, R_off):
    """GT event-camera poses with the cam1 extrinsic rotation corrected by R_off (camera frame).

    T_ev_rgb' = [R_off^T R_ev_rgb | t_ev_rgb]  ->  R_body_ev' = R_body_ev R_off, Kalibr's t kept.
    """
    T = r["T_ev_rgb"].copy()
    T[:3, :3] = R_off.T @ T[:3, :3]
    T_body_ev = r["T_body_rgb"] @ np.linalg.inv(T)
    return gt_camera_poses(r["gt"], r["event"]["t"], T_body_ev)


def stats(T_est, T_gt, thresholds):
    te, re = pose_errors(T_est, T_gt)
    sm = summarize(te, re, thresholds)
    return dict(median_t_cm=sm["median_t_cm"], median_r_deg=sm["median_r_deg"],
                recall_2cm_1deg=sm["recall_2cm_1deg"], t_err_m=te)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", default="e2vid", choices=EVENT_KINDS + DIRECT_KINDS)
    ap.add_argument("--window", help="count:<events per pixel> or time:<ms> (default: config)")
    args = ap.parse_args()

    data, per_seq_mean = {}, {}
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        r = load_sequence(seq, args.query, event_window(cfg, args.window))
        data[seq] = r
        ev = r["event"]
        per_seq_mean[seq] = Rotation.from_matrix(ev["R_err"][ev["good"]]).mean()
    name = data[SEQUENCES[0]]["event"]["name"]
    thr = data[SEQUENCES[0]]["cfg"]["evaluation"]["thresholds"]

    print(f"=== per-sequence mean rotation error of the good queries ({name}), camera frame [deg]")
    for seq, R in per_seq_mean.items():
        print(f"  {seq:<23} {np.degrees(R.as_rotvec()).round(3)}  |{np.degrees(R.magnitude()):.3f}|  "
              f"(N good = {data[seq]['event']['good'].sum()})")
    seqs = list(per_seq_mean)
    pair = [np.degrees((per_seq_mean[a].inv() * per_seq_mean[b]).magnitude())
            for i, a in enumerate(seqs) for b in seqs[i + 1:]]
    print(f"  pairwise angle between the sequence means: max {max(pair):.3f} deg, "
          f"median {np.median(pair):.3f} deg")

    report = dict(query=name, sequences={},
                  method="offset = equal-weight mean of the other 3 sequences' mean rotation error "
                         "(good queries: successful, < 5 cm, < 2 deg; camera frame), applied as a "
                         "corrected cam1 extrinsic rotation with Kalibr's translation kept")
    print(f"\n=== leave-one-sequence-out ({name}); medians over all successful queries")
    print(f"  {'held out':<23} {'offset from other 3 [deg]':<28} {'frames':>15} {'before':>15} "
          f"{'LOSO':>15} {'in-seq 2-fold':>15} {'|dpos| med/max':>15}")
    for k in SEQUENCES:
        others = [per_seq_mean[s] for s in SEQUENCES if s != k]
        R_off = Rotation.concatenate(others).mean()           # equal weight per sequence
        r = data[k]
        ev, fr = r["event"], r["frames"]
        before = stats(ev["T_est"], ev["T_gt"], thr)
        T_gt_new = corrected_event_gt(r, R_off.as_matrix())
        after = stats(ev["T_est"], T_gt_new, thr)
        # variant: transfer only the rotation about the camera y axis (the part that is the same in
        # all sequences); the x / z parts differ between sequences by up to ~0.2 deg
        y_deg = np.mean([np.degrees(R.as_rotvec()[1]) for R in others])
        R_y = Rotation.from_rotvec([0, np.radians(y_deg), 0])
        after_y = stats(ev["T_est"], corrected_event_gt(r, R_y.as_matrix()), thr)
        resid_y = np.degrees((R_y.inv() * per_seq_mean[k]).magnitude())
        insq = stats(cv_bias_correction(ev["T_est"], ev["T_gt"], ev["good"], False), ev["T_gt"], thr)
        frames = stats(fr["T_est"], fr["T_gt"], thr)
        dpos = np.abs(after["t_err_m"] - before["t_err_m"]) * 100
        dcen = np.linalg.norm(T_gt_new[:, :3, 3] - ev["T_gt"][:, :3, 3], axis=1) * 100
        resid = np.degrees((R_off.inv() * per_seq_mean[k]).magnitude())   # what is left of k's own mean
        print(f"  {k:<23} {str(np.degrees(R_off.as_rotvec()).round(3)):<28} "
              f"{frames['median_r_deg']:9.3f} deg {before['median_r_deg']:9.3f} deg "
              f"{after['median_r_deg']:9.3f} deg {insq['median_r_deg']:9.3f} deg "
              f"{np.median(dpos):6.4f}/{dpos.max():.4f} cm")
        print(f"  {'':<23} position median: frames {frames['median_t_cm']:.3f}, before "
              f"{before['median_t_cm']:.3f}, LOSO {after['median_t_cm']:.3f} cm; recall 2cm/1deg "
              f"{before['recall_2cm_1deg']:.1f} -> {after['recall_2cm_1deg']:.1f} % (frames "
              f"{frames['recall_2cm_1deg']:.1f} %); GT centre moved {dcen.max():.4f} cm; "
              f"remaining mean offset of {k}: {resid:.3f} deg")
        print(f"  {'':<23} y-only variant: {y_deg:+.3f} deg about y -> median rotation "
              f"{after_y['median_r_deg']:.3f} deg, recall {after_y['recall_2cm_1deg']:.1f} %, "
              f"remaining mean offset {resid_y:.3f} deg")
        report["sequences"][k] = dict(
            offset_from_others_rotvec_deg=np.degrees(R_off.as_rotvec()),
            own_mean_rotvec_deg=np.degrees(per_seq_mean[k].as_rotvec()),
            remaining_mean_offset_deg=resid,
            frames={x: frames[x] for x in ("median_t_cm", "median_r_deg", "recall_2cm_1deg")},
            before={x: before[x] for x in ("median_t_cm", "median_r_deg", "recall_2cm_1deg")},
            loso={x: after[x] for x in ("median_t_cm", "median_r_deg", "recall_2cm_1deg")},
            in_sequence_2fold={x: insq[x] for x in ("median_t_cm", "median_r_deg", "recall_2cm_1deg")},
            loso_y_only=dict(offset_about_y_deg=y_deg, remaining_mean_offset_deg=resid_y,
                             **{x: after_y[x] for x in ("median_t_cm", "median_r_deg", "recall_2cm_1deg")}),
            position_error_change_cm=dict(median=np.median(dpos), max=dpos.max()),
            gt_centre_shift_cm_max=dcen.max(), n_queries=len(ev["t"]), n_good=int(ev["good"].sum()))
    report["pairwise_angle_between_sequence_means_deg"] = dict(max=max(pair), median=np.median(pair))
    path = Path("results") / f"loso_rotation_{name}.json"
    path.write_text(json.dumps(report, indent=2, default=to_json))
    print(f"[done] {path}")


if __name__ == "__main__":
    main()
