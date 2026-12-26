"""Self-calibration test of a camera's intrinsics against the fixed maps (no ground truth).

Question: the forward (z) offset is the largest error of the event queries and its cause is open;
the constant rotation about y could come from cx or from the extrinsics. Do cam1's INTRINSICS fit
the maps? If a self-calibration on other sequences removes the y rotation on an unseen one, cx is
the likely cause; if not, the extrinsics.

Estimation (no ground truth anywhere):
  data   the PnP inlier 2D-3D matches of the queries of one method (hloc logs), at most
         MAX_PER_QUERY per query (fixed random subset), queries with >= MIN_INLIERS inliers
  model  one shared set of OPENCV intrinsics (fx, fy, cx, cy, k1, k2, p1, p2) + one pose per query
         (cam_from_world: R = exp(w) R0, t = exp(w) t0 + tau, i.e. w = rotation about the camera
         centre and tau = translation, both in camera coordinates); map points FIXED
  cost   reprojection error, Huber loss (HUBER_PX), each training sequence weighted to the same total
         (08 has ~3x more queries), scipy least_squares with a sparse Jacobian
  uncertainty  Gauss-Newton covariance (least_squares' robust-weighted Jacobian), scaled by the
         residual variance; poses eliminated with the Schur complement -> sigma and correlations of
         the intrinsics, and the correlation of cx with each query's rotation about y
Evaluation (leave one sequence out): intrinsics estimated on the 3 other sequences, then PnP +
RANSAC (pycolmap, the RANSAC threshold of the config, as hloc) re-run on every query of the held-out
sequence with the new intrinsics; "before" = the SAME re-run with the official intrinsics. Errors
against the ground truth with the official extrinsics: forward offset (mean camera-frame z error of
the good queries) and rotation about y (mean), medians, recall. The cam1 intrinsics estimated from
E2VID are also applied to EI-Nexus and the event frame (independent matches). Control: the same for
cam0 with the RGB queries (note: the maps were triangulated with cam0's official intrinsics, so this
control is biased towards them and only tests the procedure).
One run, no tuning. The main table keeps the official calibration.

EXPLORATORY follow-up (--part persequence, --part cam0ba; the idea came from the data): did the
focal length change between recording sessions (00, 01: 13.02.; 08: 17.02.; 09: 21.02.)?
  persequence  cam1 intrinsics estimated from EACH sequence alone (same method), each applied to all
               four sequences (PnP re-run) -> 4 x 4 matrices of forward offset and recall 2 cm / 1 deg
               (diagonal: estimated and tested on the same sequence, without ground truth)
  prediction, fixed BEFORE the run:
    P1  dfx(00) and dfx(01) are both smaller than dfx(08) and dfx(09), by more than 0.73 px (the
        fold-to-fold spread of the leave-one-out estimates; the formal sigma is ~5x too small)
    P2  within a pair (00<->01, 08<->09) the transfer works: the other sequence's estimate gives
        |forward offset| <= 0.5 cm and a recall at most 5 points below the target's own estimate
    P3  across the pairs it does not (P2's criterion fails)
    The prediction holds only if P1, all P2 and all P3 hold.
  cam0ba       the cam0 control above is circular (the maps were built with cam0's official values):
               bundle adjustment with FREE cam0 intrinsics on COPIES of the maps
               (<output_dir>/sfm_ba_free_cam0/), change per sequence

Usage (from the repository root):  python scripts/analysis/selfcal_intrinsics.py [--part cam1|cam0|all|persequence|cam0ba]
Output: results/selfcal_intrinsics.json, results/latex/selfcal.tex
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from analyze_bias import error_vectors, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_calib,
                    load_config, load_frames, sfm_to_world)
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")
MAX_PER_QUERY, MIN_INLIERS, HUBER_PX, SEED = 150, 50, 2.0, 0


def project(p, Xc):
    """COLMAP OPENCV model: camera coordinates (n x 3) -> pixels (n x 2)."""
    fx, fy, cx, cy, k1, k2, p1, p2 = p
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], 1)


class Sequence:
    """Logs, map and GT of one sequence for one method."""

    def __init__(self, seq, kind):
        self.cfg = cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        self.seq, self.kind = seq, kind
        names, times = load_frames(cfg["data_dir"])
        self.gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        self.s, self.R_a, self.t_a, T_body_rgb = load_alignment(out / "alignment.json")
        spec = query_spec(kind, cfg, (out / "query_list.txt").read_text().split(), dict(zip(names, times)),
                          T_body_rgb, event_window(cfg))
        self.T_body_cam, self.camera = spec.T_body_cam, spec.camera
        self.df = pd.read_csv(out / f"queries_{spec.name}.csv")
        with open(out / f"results_{spec.name}.txt_logs.pkl", "rb") as f:
            self.logs = pickle.load(f)["loc"]
        self.rec = pycolmap.Reconstruction(out / "sfm")
        self.ransac = cfg["localization"]["ransac_thresh_px"]

    def training_data(self, rng):
        """Inlier matches of the successful queries (no GT involved)."""
        qs = []
        for n in self.df.name[self.df.success == 1]:
            lg = self.logs[n]
            ret = lg["PnP_ret"]
            mask = np.asarray(ret["inlier_mask"])
            if mask.sum() < MIN_INLIERS:
                continue
            uv = np.asarray(lg["keypoints_query"])[mask]          # COLMAP pixel coordinates
            ids = np.asarray(lg["points3D_ids"])[mask]
            sel = rng.choice(len(uv), min(MAX_PER_QUERY, len(uv)), replace=False)
            X = np.array([self.rec.points3D[int(j)].xyz for j in ids[sel]])
            cfw = ret["cam_from_world"]
            qs.append((uv[sel], X, cfw.rotation.matrix(), np.asarray(cfw.translation)))
        return qs

    def relocalize(self, params):
        """PnP + RANSAC on every logged query with the given intrinsics -> error table."""
        cam = pycolmap.Camera(model="OPENCV", width=self.camera["width"], height=self.camera["height"],
                              params=list(params))
        rows = []
        for _, r in self.df.iterrows():
            lg = self.logs.get(r["name"], {})
            ok = False
            if len(lg.get("points3D_ids", [])):
                X = [self.rec.points3D[int(j)].xyz for j in lg["points3D_ids"]]
                ret = pycolmap.estimate_and_refine_absolute_pose(
                    np.asarray(lg["keypoints_query"]), X, cam,
                    estimation_options={"ransac": {"max_error": self.ransac}})
                if ret is not None:
                    cfw = ret["cam_from_world"]
                    T_est = sfm_to_world(cfw.rotation.matrix(), np.asarray(cfw.translation), self.s, self.R_a, self.t_a)
                    T_gt = gt_camera_poses(self.gt, np.array([r["image_time_s"]]), self.T_body_cam)
                    rot, pos = error_vectors(T_est[None], T_gt)
                    rows.append(dict(frame=r["frame"], ok=True, t=np.linalg.norm(pos[0]), r=np.linalg.norm(rot[0]),
                                     z=pos[0, 2], roty=rot[0, 1]))
                    ok = True
            if not ok:
                rows.append(dict(frame=r["frame"], ok=False, t=np.inf, r=np.inf, z=np.nan, roty=np.nan))
        return pd.DataFrame(rows)


def summarize(e):
    good = e.ok & (e.t < 5) & (e.r < 2)
    return dict(n=len(e), localized=int(e.ok.sum()), median_t_cm=float(np.median(e.t)),
                median_r_deg=float(np.median(e.r)),
                recall_2cm_1deg=100 * float(np.mean((e.t < 2) & (e.r < 1))),
                recall_5cm_2deg=100 * float(np.mean((e.t < 5) & (e.r < 2))),
                forward_offset_cm=float(e.z[good].mean()), rot_y_deg=float(e.roty[good].mean()), n_good=int(good.sum()))


def calibrate(train, p0):
    """Shared intrinsics + per-query poses on the training queries {seq: [query data]}."""
    uv, X, qi, w, R0, t0 = [], [], [], [], [], []
    n_tot = sum(sum(len(q[0]) for q in qs) for qs in train.values())
    q = 0
    for seq, qs in train.items():
        n_s = sum(len(d[0]) for d in qs)
        ws = np.sqrt(n_tot / (len(train) * n_s))            # every sequence the same total weight
        for d in qs:
            uv.append(d[0]); X.append(d[1]); qi.append(np.full(len(d[0]), q)); w.append(np.full(len(d[0]), ws))
            R0.append(d[2]); t0.append(d[3]); q += 1
    uv, X, qi, w = np.concatenate(uv), np.concatenate(X), np.concatenate(qi), np.concatenate(w)
    R0, t0 = np.array(R0), np.array(t0)
    Q, n = len(R0), len(uv)

    def fun(x):
        p = x[:8]
        P = x[8:].reshape(Q, 6)
        Rw = Rotation.from_rotvec(P[:, :3]).as_matrix()
        R = Rw @ R0
        t = np.einsum("qij,qj->qi", Rw, t0) + P[:, 3:]
        Xc = np.einsum("nij,nj->ni", R[qi], X) + t[qi]
        return ((project(p, Xc) - uv) * w[:, None]).ravel()

    S = lil_matrix((2 * n, 8 + 6 * Q), dtype=int)
    S[:, :8] = 1
    rows = np.arange(n)
    for k in range(6):
        S[2 * rows, 8 + 6 * qi + k] = 1
        S[2 * rows + 1, 8 + 6 * qi + k] = 1
    x0 = np.concatenate([p0, np.zeros(6 * Q)])
    r0 = fun(x0)
    res = least_squares(fun, x0, jac_sparsity=S, loss="huber", f_scale=HUBER_PX, x_scale="jac",
                        method="trf", tr_solver="lsmr", max_nfev=300, ftol=1e-6, xtol=1e-6)
    p = res.x[:8]

    # covariance of the intrinsics: Schur complement of the pose blocks (robust-weighted Jacobian)
    J = res.jac.tocsc()
    s2 = 2 * res.cost / (2 * n - len(res.x))
    Ji = J[:, :8].toarray()
    A = Ji.T @ Ji
    Sch = A.copy()
    Bs, Dis = [], []
    for k in range(Q):
        Jq = J[:, 8 + 6 * k:8 + 6 * k + 6]
        rws = np.unique(Jq.nonzero()[0])
        Jqd = Jq[rws].toarray()
        B = Ji[rws].T @ Jqd
        Di = np.linalg.inv(Jqd.T @ Jqd)
        Sch -= B @ Di @ B.T
        Bs.append(B); Dis.append(Di)
    Sinv = np.linalg.inv(Sch)
    cov = s2 * Sinv
    sig = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sig, sig)
    c_cx_wy, c_fx_tz = [], []
    for B, Di in zip(Bs, Dis):
        cross = -Sinv @ B @ Di                                # cov(intrinsics, pose) / s2
        vpose = Di + Di @ B.T @ Sinv @ B @ Di
        c_cx_wy.append(cross[2, 1] / np.sqrt(Sinv[2, 2] * vpose[1, 1]))
        c_fx_tz.append(cross[0, 5] / np.sqrt(Sinv[0, 0] * vpose[5, 5]))
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    return dict(params=p, sigma=sig, corr=corr, n_queries=Q, n_matches=n,
                rms_px_before=rms(r0), rms_px_after=rms(res.fun), status=res.status, nfev=res.nfev,
                median_abs_corr_cx_roty=float(np.median(np.abs(c_cx_wy))),
                median_abs_corr_fx_tz=float(np.median(np.abs(c_fx_tz))))


def study(kind, cam_index, apply_to):
    """LOSO self-calibration with the queries of `kind`, applied to the methods in apply_to."""
    rng = np.random.default_rng(SEED)
    official = np.array(load_calib(load_config(f"configs/{SEQUENCES[0]}.yaml")["calib_file"])[cam_index]["params"])
    data = {s: Sequence(s, kind) for s in SEQUENCES}
    train_all = {s: d.training_data(rng) for s, d in data.items()}
    others = {m: {s: (Sequence(s, m) if m != kind else data[s]) for s in SEQUENCES} for m in apply_to}
    out = dict(official=dict(zip(NAMES, official)), folds={})
    for held in SEQUENCES:
        cal = calibrate({s: q for s, q in train_all.items() if s != held}, official)
        fold = dict(estimate=dict(zip(NAMES, cal["params"])), sigma=dict(zip(NAMES, cal["sigma"])),
                    change=dict(zip(NAMES, cal["params"] - official)),
                    corr=cal["corr"], **{k: cal[k] for k in ("n_queries", "n_matches", "rms_px_before",
                                                             "rms_px_after", "status", "nfev",
                                                             "median_abs_corr_cx_roty", "median_abs_corr_fx_tz")},
                    methods={})
        print(f"\n== {kind}: held out {held}; trained on {cal['n_queries']} queries / {cal['n_matches']} matches, "
              f"rms {cal['rms_px_before']:.2f} -> {cal['rms_px_after']:.2f} px (weighted)")
        print("   " + "  ".join(f"{n} {v:+.3g}±{s:.2g}" for n, v, s in zip(NAMES, cal["params"] - official, cal["sigma"])))
        print(f"   median |corr(cx, rot_y of a query)| {cal['median_abs_corr_cx_roty']:.2f}, "
              f"|corr(fx, t_z)| {cal['median_abs_corr_fx_tz']:.2f}")
        for m in apply_to:
            seq = others[m][held]
            before, after = summarize(seq.relocalize(official)), summarize(seq.relocalize(cal["params"]))
            fold["methods"][m] = dict(before=before, after=after)
            print(f"   {m:<12} forward {before['forward_offset_cm']:+.2f} -> {after['forward_offset_cm']:+.2f} cm, "
                  f"rot_y {before['rot_y_deg']:+.3f} -> {after['rot_y_deg']:+.3f} deg, median "
                  f"{before['median_t_cm']:.2f}/{before['median_r_deg']:.2f} -> {after['median_t_cm']:.2f}/"
                  f"{after['median_r_deg']:.2f}, recall 2cm/1deg {before['recall_2cm_1deg']:.1f} -> "
                  f"{after['recall_2cm_1deg']:.1f} %, 5cm/2deg {before['recall_5cm_2deg']:.1f} -> {after['recall_5cm_2deg']:.1f} %")
        out["folds"][held] = fold
    est = np.array([[f["estimate"][n] for n in NAMES] for f in out["folds"].values()])
    out["spread_over_folds"] = dict(zip(NAMES, est.std(0)))
    return out


def per_sequence():
    """cam1 intrinsics from each sequence alone, applied to all four (E2VID); prediction check."""
    rng = np.random.default_rng(SEED)
    official = np.array(load_calib(load_config(f"configs/{SEQUENCES[0]}.yaml")["calib_file"])[1]["params"])
    data = {s: Sequence(s, "e2vid") for s in SEQUENCES}
    est, out = {"official": official}, dict(official=dict(zip(NAMES, official)), estimates={}, matrix={})
    for s, d in data.items():
        cal = calibrate({s: d.training_data(rng)}, official)
        est[s] = cal["params"]
        out["estimates"][s] = dict(change=dict(zip(NAMES, cal["params"] - official)),
                                   sigma=dict(zip(NAMES, cal["sigma"])), n_queries=cal["n_queries"],
                                   rms_px_before=cal["rms_px_before"], rms_px_after=cal["rms_px_after"],
                                   median_abs_corr_cx_roty=cal["median_abs_corr_cx_roty"])
        print(f"[{s}] dfx {cal['params'][0] - official[0]:+.2f} ± {cal['sigma'][0]:.2f} px, "
              f"dfy {cal['params'][1] - official[1]:+.2f}, dcx {cal['params'][2] - official[2]:+.2f}, "
              f"dcy {cal['params'][3] - official[3]:+.2f}, dk1 {cal['params'][4] - official[4]:+.4f}")
    for src, p in est.items():
        out["matrix"][src] = {t: summarize(data[t].relocalize(p)) for t in SEQUENCES}
    m = out["matrix"]
    print("\nforward offset [cm] (rows: estimated from, columns: applied to)")
    print(f"{'':<23}" + "".join(f"{t[:2]:>10}" for t in SEQUENCES))
    for src in est:
        print(f"{src:<23}" + "".join(f"{m[src][t]['forward_offset_cm']:+10.2f}" for t in SEQUENCES))
    print("recall 2 cm / 1 deg [%]")
    for src in est:
        print(f"{src:<23}" + "".join(f"{m[src][t]['recall_2cm_1deg']:10.1f}" for t in SEQUENCES))

    # prediction check (criteria fixed in the docstring before the run)
    dfx = {s: est[s][0] - official[0] for s in SEQUENCES}
    s00, s01, s08, s09 = SEQUENCES
    p1 = max(dfx[s00], dfx[s01]) + 0.73 < min(dfx[s08], dfx[s09])

    def transfers(a, b):
        r, own = m[a][b], m[b][b]
        return abs(r["forward_offset_cm"]) <= 0.5 and r["recall_2cm_1deg"] >= own["recall_2cm_1deg"] - 5
    within = {f"{a[:2]}->{b[:2]}": transfers(a, b) for a, b in [(s00, s01), (s01, s00), (s08, s09), (s09, s08)]}
    across = {f"{a[:2]}->{b[:2]}": not transfers(a, b)
              for a in (s00, s01, s08, s09) for b in ((s08, s09) if a in (s00, s01) else (s00, s01))}
    out["prediction"] = dict(P1=bool(p1), dfx=dfx, P2_within=within, P3_across_fails=across,
                             holds=bool(p1 and all(within.values()) and all(across.values())))
    print(f"\nP1 (dfx 00, 01 < 08, 09 by > 0.73 px): {p1}  {dict((k[:2], round(v, 2)) for k, v in dfx.items())}")
    print(f"P2 within pairs transfer: {within}")
    print(f"P3 across pairs do not transfer: {across}")
    print(f"prediction holds: {out['prediction']['holds']}")
    return out


def cam0_ba():
    """Bundle adjustment with free cam0 intrinsics on copies of the maps."""
    official = np.array(load_calib(load_config(f"configs/{SEQUENCES[0]}.yaml")["calib_file"])[0]["params"])
    out = dict(official=dict(zip(NAMES, official)), sequences={})
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        rec = pycolmap.Reconstruction(cfg["output_dir"] / "sfm")       # read only; written to a copy
        cams = list(rec.cameras.values())
        before = np.array(cams[0].params)
        err0 = rec.compute_mean_reprojection_error()
        opt = pycolmap.BundleAdjustmentOptions()
        opt.refine_focal_length = opt.refine_principal_point = opt.refine_extra_params = True
        pycolmap.bundle_adjustment(rec, opt)
        after = np.array(list(rec.cameras.values())[0].params)
        dst = cfg["output_dir"] / "sfm_ba_free_cam0"
        dst.mkdir(exist_ok=True)
        rec.write(dst)
        out["sequences"][seq] = dict(n_cameras=len(cams), before=dict(zip(NAMES, before)),
                                     change=dict(zip(NAMES, after - before)),
                                     reproj_px_before=err0, reproj_px_after=rec.compute_mean_reprojection_error(),
                                     n_images=rec.num_reg_images(), n_points=rec.num_points3D())
        d = after - before
        print(f"[{seq}] cam0 free BA: dfx {d[0]:+.2f} ({100 * d[0] / before[0]:+.2f} %), dfy {d[1]:+.2f}, "
              f"dcx {d[2]:+.2f}, dcy {d[3]:+.2f}, dk1 {d[4]:+.4f}, dk2 {d[5]:+.4f}; reprojection "
              f"{err0:.3f} -> {rec.compute_mean_reprojection_error():.3f} px")
    return out


def latex(res):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"held out & method & \multicolumn{2}{c}{forward offset [cm]} & \multicolumn{2}{c}{rotation about $y$ [$^\circ$]} "
             r"& \multicolumn{2}{c}{recall 2\,cm/1$^\circ$ [\%]} \\",
             r" & & official & self-cal. & official & self-cal. & official & self-cal. \\", r"\midrule"]
    for study_name, r in res.items():
        for held, f in r["folds"].items():
            for m, v in f["methods"].items():
                b, a = v["before"], v["after"]
                lines.append(f"{held[:2]} & {m.replace('_', ' ')} & {b['forward_offset_cm']:+.2f} & {a['forward_offset_cm']:+.2f} & "
                             f"{b['rot_y_deg']:+.2f} & {a['rot_y_deg']:+.2f} & {b['recall_2cm_1deg']:.1f} & {a['recall_2cm_1deg']:.1f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("cam1", "cam0", "all", "persequence", "cam0ba"), default="all",
                    help="run only one study; results are merged into the existing JSON")
    ap.add_argument("--skip-event-frame", action="store_true", help="cam1: apply to E2VID and EI-Nexus only")
    ap.add_argument("--apply-only", help="apply the stored cam1 fold estimates to this method (no estimation)")
    args = ap.parse_args()
    path = Path("results/selfcal_intrinsics.json")
    res = json.loads(path.read_text()) if path.exists() and (args.part != "all" or args.apply_only) else {}
    if args.part in ("persequence", "cam0ba"):          # exploratory, separate file
        p2 = Path("results/selfcal_sessions.json")
        r2 = json.loads(p2.read_text()) if p2.exists() else {}
        r2["note"] = "EXPLORATORY: hypothesis (focal length changed between sessions) came from the data"
        r2["cam1_per_sequence" if args.part == "persequence" else "cam0_free_ba"] = (
            per_sequence() if args.part == "persequence" else cam0_ba())
        p2.write_text(json.dumps(r2, indent=2, default=to_json))
        print(f"[done] {p2}")
        return
    if args.apply_only:              # apply the stored cam1 fold estimates to one more method
        for held, fold in res["cam1_from_e2vid"]["folds"].items():
            off = np.array(list(res["cam1_from_e2vid"]["official"].values()))
            est = np.array([fold["estimate"][n] for n in NAMES])
            seq = Sequence(held, args.apply_only)
            before, after = summarize(seq.relocalize(off)), summarize(seq.relocalize(est))
            fold["methods"][args.apply_only] = dict(before=before, after=after)
            print(f"   {held} {args.apply_only:<12} forward {before['forward_offset_cm']:+.2f} -> "
                  f"{after['forward_offset_cm']:+.2f} cm, rot_y {before['rot_y_deg']:+.3f} -> {after['rot_y_deg']:+.3f} deg, "
                  f"median {before['median_t_cm']:.2f} -> {after['median_t_cm']:.2f}, recall 2cm/1deg "
                  f"{before['recall_2cm_1deg']:.1f} -> {after['recall_2cm_1deg']:.1f} %")
    elif args.part in ("cam1", "all"):
        res["cam1_from_e2vid"] = study("e2vid", 1, ["e2vid", "einexus_mnn"] + ([] if args.skip_event_frame
                                                                                else ["event_frame"]))
    if args.part in ("cam0", "all"):
        res["cam0_control_from_frames"] = study("frames", 0, ["frames"])
    res = {k: res[k] for k in ("cam1_from_e2vid", "cam0_control_from_frames") if k in res}
    path.write_text(json.dumps(res, indent=2, default=to_json))
    res = json.loads(path.read_text())
    Path("results/latex").mkdir(parents=True, exist_ok=True)
    Path("results/latex/selfcal.tex").write_text(latex(res))
    for k, r in res.items():
        print(f"\n{k}: spread of the estimates over the 4 folds: "
              + "  ".join(f"{n} {v:.3g}" for n, v in r["spread_over_folds"].items()))
    print("[done] results/selfcal_intrinsics.json, results/latex/selfcal.tex")


if __name__ == "__main__":
    main()
