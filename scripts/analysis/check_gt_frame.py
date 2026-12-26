"""Which camera frame does the EDS ground truth refer to? (analysis only; main table unchanged)

The EDS paper (Sec. 9) says the ground-truth poses are "at the camera frame". Our pipeline fits a
hand-eye transform T_BC (body -> RGB camera) jointly with the Sim(3) map alignment. Hypotheses:
  B = E    the GT is the EVENT camera: then T_BC should equal T_EC (cam1 T_cn_cnm1, RGB -> event)
  B = RGB  the GT is the RGB camera: T_BC = identity
Per sequence:
  1. T_BC from alignment.json and D = T_BC * inv(T_EC) (identity if B = E)
  2. D's predicted effect on the current evaluation of the event queries (if B = E and the estimates
     were perfect): rotation error rotvec(R_D^T) = -rotvec(R_D), forward offset -(R_D^T t_D)_z;
     compared with the measured mean offsets of the event methods (good queries)
  3./4. evaluation of RGB frames and the event methods under each hypothesis
        current : RGB GT = T_WB T_BC, event GT = T_WB T_BC inv(T_EC)   (as in results.csv)
        B = E   : RGB GT = T_WB T_EC, event GT = T_WB
        B = RGB : RGB GT = T_WB,      event GT = T_WB inv(T_EC)
     each (a) with the current Sim(3) and (b) with the Sim(3) re-estimated on the map images (same
     robust fit as build_map.py) while T_BC is FIXED to the hypothesis's value; alignment residuals
     of (b) are reported too.
Methods: default runs, window n0.35, common queries per sequence, run=elias.

Usage (from the repository root):  python scripts/analysis/check_gt_frame.py
Output: results/gt_frame_check.json
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from analyze_bias import error_vectors, load_queries, to_json
from common import (GroundTruth, cam_from_world, event_window, gt_camera_poses, load_alignment, load_calib,
                    load_config, load_frames, rotation_angle_deg, sfm_to_world)
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
METHODS = {"RGB frames": ("frames", "frames"), "E2VID": ("e2vid", "e2vid_n0.35"),
           "event frame": ("event_frame", "event_frame_n0.35"), "time surface": ("time_surface", "time_surface_n0.35"),
           "high-pass": ("highpass", "highpass_n0.35"), "EI-Nexus": ("einexus_mnn", "einexus_mnn_n0.35")}


def rv_deg(T):
    return np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec())


def fit_sim3_fixed_bc(sfm_C, sfm_Rwc, T_gt, T_bc, s0, R0, t0, rot_weight=0.2, f_scale=0.02):
    """Sim(3) only (T_bc fixed), same residuals and robust loss as common.refine_sim3_handeye."""
    R_gt, p_gt = T_gt[:, :3, :3], T_gt[:, :3, 3]
    R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]

    def unpack(x):
        return np.exp(x[6]), Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]

    def res(x):
        s, R, t = unpack(x)
        pos = s * (R @ sfm_C.T).T + t - (p_gt + R_gt @ t_bc)
        rot = Rotation.from_matrix(np.einsum("nji,njk->nik", R_gt @ R_bc, R @ sfm_Rwc)).as_rotvec()
        return np.concatenate([pos.ravel(), rot_weight * rot.ravel()])

    x0 = np.concatenate([Rotation.from_matrix(R0).as_rotvec(), t0, [np.log(s0)]])
    s, R, t = unpack(least_squares(res, x0, loss="huber", f_scale=f_scale).x)
    pos = np.linalg.norm(s * (R @ sfm_C.T).T + t - (p_gt + R_gt @ t_bc), axis=1)
    rot = rotation_angle_deg(np.einsum("nji,njk->nik", R_gt @ R_bc, R @ sfm_Rwc))
    return s, R, t, pos, rot


def map_alignment_data(cfg, gt, t_of):
    rec = pycolmap.Reconstruction(cfg["output_dir"] / "sfm")
    C, Rwc, t = [], [], []
    for im in rec.images.values():
        c = cam_from_world(im)
        R = c.rotation.matrix()
        C.append(-R.T @ np.asarray(c.translation)); Rwc.append(R.T); t.append(t_of[im.name])
    C, Rwc, t = np.array(C), np.array(Rwc), np.array(t)
    ok = gt.valid(t)
    return C[ok], Rwc[ok], gt(t[ok])


def evaluate(loaded, common, gt, S, X_rgb, X_ev):
    out = {}
    for lab, (kind, df, logs_T) in loaded.items():
        d = df.set_index("frame")
        rows = d.loc[[f for f in common if f in d.index]]
        T_est, frames = [], []
        for f, r in rows.iterrows():
            if r.success == 1:
                R, t = logs_T[r["name"]]
                T_est.append(sfm_to_world(R, t, *S)); frames.append(f)
        T_est = np.array(T_est)
        X = X_rgb if kind == "frames" else X_ev
        T_gt = gt_camera_poses(gt, d.loc[frames, "image_time_s"].to_numpy(), X)
        rot, pos = error_vectors(T_est, T_gt)
        te, re = np.linalg.norm(pos, axis=1), np.linalg.norm(rot, axis=1)
        good = (te < 5) & (re < 2)
        full_t = pd.Series(np.inf, index=common); full_t[frames] = te
        full_r = pd.Series(np.inf, index=common); full_r[frames] = re
        out[lab] = dict(rot_offset_deg=rot[good].mean(0), forward_offset_cm=float(pos[good, 2].mean()),
                        pos_offset_cm=pos[good].mean(0), median_t_cm=float(np.median(full_t)),
                        median_r_deg=float(np.median(full_r)),
                        recall_2cm_1deg=100 * float(np.mean((full_t < 2) & (full_r < 1))),
                        recall_5cm_2deg=100 * float(np.mean((full_t < 5) & (full_r < 2))))
    return out


def main():
    calib = load_config(f"configs/{SEQUENCES[0]}.yaml")["calib_file"]
    T_EC = load_calib(calib)[2]
    print(f"T_EC (cam1 T_cn_cnm1): rotvec {rv_deg(T_EC).round(2)} deg, t {(100 * T_EC[:3, 3]).round(2)} cm")
    report = dict(T_EC=dict(rotvec_deg=rv_deg(T_EC), t_cm=100 * T_EC[:3, 3]), sequences={})
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        names, times = load_frames(cfg["data_dir"])
        t_of = dict(zip(names, times))
        gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        s, R_a, t_a, T_BC = load_alignment(out / "alignment.json")
        a_json = json.loads((out / "alignment.json").read_text())
        D = T_BC @ np.linalg.inv(T_EC)
        pred_rot = -rv_deg(D)
        pred_fwd = -(D[:3, :3].T @ D[:3, 3])[2] * 100
        r = dict(T_BC=dict(rotvec_deg=rv_deg(T_BC), t_cm=100 * T_BC[:3, 3]),
                 D=dict(rotvec_deg=rv_deg(D), angle_deg=float(np.linalg.norm(rv_deg(D))), t_cm=100 * D[:3, 3]),
                 predicted_if_B_is_E=dict(rot_error_deg=pred_rot, forward_offset_cm=pred_fwd))
        print(f"\n== {seq}")
        print(f"   T_BC: rotvec {rv_deg(T_BC).round(2)} deg, t {(100 * T_BC[:3, 3]).round(2)} cm")
        print(f"   D = T_BC inv(T_EC): rotvec {rv_deg(D).round(2)} deg (|{np.linalg.norm(rv_deg(D)):.2f}|), "
              f"t {(100 * D[:3, 3]).round(2)} cm")
        print(f"   predicted if B = E: rotation error {pred_rot.round(2)} deg, forward offset {pred_fwd:+.2f} cm")

        qf = (out / "query_list.txt").read_text().split()
        loaded = {}
        for lab, (kind, name) in METHODS.items():
            spec = query_spec(kind, cfg, qf, t_of, T_BC, event_window(cfg))
            df, _, logs = load_queries(name, out, s, R_a, t_a)
            all_df = pd.read_csv(out / f"queries_{name}.csv")
            import pickle
            with open(out / f"results_{name}.txt_logs.pkl", "rb") as f:
                lg = pickle.load(f)["loc"]
            poses = {n: (v["PnP_ret"]["cam_from_world"].rotation.matrix(), np.asarray(v["PnP_ret"]["cam_from_world"].translation))
                     for n, v in lg.items() if v.get("PnP_ret") is not None}
            loaded[lab] = (kind, all_df, poses)
        common = sorted(set.intersection(*(set(v[1].frame) for v in loaded.values())))
        sC, sR, Tgt = map_alignment_data(cfg, gt, t_of)
        hyps = {"current": (T_BC, T_BC @ np.linalg.inv(T_EC)),
                "B=E": (T_EC, np.eye(4)),
                "B=RGB": (np.eye(4), np.linalg.inv(T_EC))}
        r["alignment"] = {"current (free hand-eye)": dict(pos_median_cm=100 * a_json["pos_err_median_m"],
                                                          rot_median_deg=a_json["rot_err_median_deg"])}
        r["evaluation"] = {}
        for h, (X_rgb, X_ev) in hyps.items():
            modes = {"a_current_sim3": (s, R_a, t_a)}
            if h != "current":
                s2, R2, t2, pe, ro = fit_sim3_fixed_bc(sC, sR, Tgt, X_rgb, s, R_a, t_a)
                modes["b_refit_sim3"] = (s2, R2, t2)
                r["alignment"][f"{h} refit (T_BC fixed)"] = dict(pos_median_cm=100 * float(np.median(pe)),
                                                                 rot_median_deg=float(np.median(ro)), scale=s2)
                print(f"   alignment {h} refit with T_BC fixed: position median {100 * np.median(pe):.2f} cm, "
                      f"rotation median {np.median(ro):.2f} deg (free hand-eye: {100 * a_json['pos_err_median_m']:.2f} cm, "
                      f"{a_json['rot_err_median_deg']:.2f} deg)")
            for m, S in modes.items():
                ev = evaluate(loaded, common, gt, S, X_rgb, X_ev)
                r["evaluation"][f"{h} / {m}"] = ev
                print(f"   --- {h} / {m}")
                for lab, v in ev.items():
                    print(f"      {lab:<13} rot offset {np.round(v['rot_offset_deg'], 2)} deg, forward {v['forward_offset_cm']:+.2f} cm, "
                          f"median {v['median_t_cm']:.2f} cm / {v['median_r_deg']:.2f} deg, recall 2/1 {v['recall_2cm_1deg']:.1f} %, "
                          f"5/2 {v['recall_5cm_2deg']:.1f} %")
        report["sequences"][seq] = r
    Path("results/gt_frame_check.json").write_text(json.dumps(report, indent=2, default=to_json))
    print("[done] results/gt_frame_check.json")


if __name__ == "__main__":
    main()
