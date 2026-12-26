"""Is the localization error of event queries systematic? Tests two hypotheses on
queries_<name>.csv of one event query type (default E2VID) against the RGB frames.

(H1) calibration error in T_ev_rgb -> constant error VECTOR in the camera frame
(H2) clock offset dt between events and frames/mocap -> error grows with camera speed

Follow-up checks, which calibration parameter could cause the bias:
  4. z error vs. scene depth (focal-length error: z error grows linearly with depth)
  5. principal-point offset that would produce the measured rotation bias
  6. gross failures: same queries for both types?
  7. 2-fold cross-validated bias correction: how much of the events-vs-frames gap is a fixed offset

Run from the repository root, after localize_queries.py --query frames / --query <kind>:
    python scripts/analysis/analyze_bias.py --config configs/01_peanuts_light.yaml
    python scripts/analysis/analyze_bias.py --config configs/01_peanuts_light.yaml --query time_surface --window time:20

Analysis only: reads the per-query CSVs and the hloc logs, changes nothing else.
Output (<name> = event query name, e.g. e2vid_n0.35): printed tables,
        <output_dir>/bias_analysis_<name>.png and
        <output_dir>/bias_analysis_<name>.json (all numbers of sections 1-7, for citing in the report)
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycolmap
from scipy.spatial.transform import Rotation
from scipy.stats import linregress, pearsonr, spearmanr

from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_config,
                    load_frames, pose_errors, sfm_to_world, summarize)
from localize_queries import EVENT_KINDS, DIRECT_KINDS, query_spec   # same GT camera definition as the localization

SPEED_H = 0.01          # [s] half step of the central differences
DT_RANGE_MS = np.arange(-20, 21)


def load_queries(name, out, s, R_a, t_a):
    """Successful queries of one type: names, image times, estimated camera-to-world poses."""
    df = pd.read_csv(out / f"queries_{name}.csv")
    df = df[df.success == 1].reset_index(drop=True)
    with open(out / f"results_{name}.txt_logs.pkl", "rb") as f:
        logs = pickle.load(f)["loc"]
    T_est = np.empty((len(df), 4, 4))
    for i, n in enumerate(df.name):
        cfw = logs[n]["PnP_ret"]["cam_from_world"]
        T_est[i] = sfm_to_world(cfw.rotation.matrix(), np.asarray(cfw.translation), s, R_a, t_a)
    return df, T_est, {n: logs[n] for n in df.name}


def inlier_depths(logs, names, rec, s):
    """Median depth [m] of each query's PnP inlier 3D points, in its estimated camera frame.

    Depth in SfM units (z after cam_from_world) times the Sim(3) scale s -> metres.
    """
    depth = np.empty(len(names))
    for i, n in enumerate(names):
        ret = logs[n]["PnP_ret"]
        ids = np.asarray(logs[n]["points3D_ids"])[np.asarray(ret["inlier_mask"])]
        X = np.array([rec.points3D[int(j)].xyz for j in ids])
        cfw = ret["cam_from_world"]
        z = (cfw.rotation.matrix() @ X.T).T[:, 2] + np.asarray(cfw.translation)[2]
        depth[i] = np.median(z) * s
    return depth


def cv_bias_correction(T_est, T_gt, good, use_position):
    """2-fold cross-validated removal of a constant camera-frame offset.

    Folds = even / odd index in the query list (time order). The offset is estimated on the GOOD
    queries of one fold only and applied to ALL queries of the other fold:
        rotation:  R_off = mean(R_gt^T R_est)          ->  R_corr = R_est R_off^T
        position:  b = mean(R_gt^T (c_est - c_gt))     ->  c_corr = c_est - R_corr b
    The correction itself uses only the estimate and the other fold's offset, never this query's GT.
    """
    fold = np.arange(len(T_est)) % 2
    R_err = np.einsum("nji,njk->nik", T_gt[:, :3, :3], T_est[:, :3, :3])
    p_err = np.einsum("nji,nj->ni", T_gt[:, :3, :3], T_est[:, :3, 3] - T_gt[:, :3, 3])
    T_corr = T_est.copy()
    for k in (0, 1):
        train, test = good & (fold != k), fold == k
        R_off = Rotation.from_matrix(R_err[train]).mean().as_matrix()
        T_corr[test, :3, :3] = T_est[test, :3, :3] @ R_off.T
        if use_position:
            b = p_err[train].mean(0)
            T_corr[test, :3, 3] = T_est[test, :3, 3] - T_corr[test, :3, :3] @ b
    return T_corr


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def error_vectors(T_est, T_gt):
    """Rotation rotvec(R_gt^T R_est) [deg] and position R_gt^T (c_est - c_gt) [cm], camera frame."""
    R_gt = T_gt[:, :3, :3]
    rot = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", R_gt, T_est[:, :3, :3]))
                     .as_rotvec())
    pos = np.einsum("nji,nj->ni", R_gt, T_est[:, :3, 3] - T_gt[:, :3, 3]) * 100
    return rot, pos


def camera_speeds(gt, t, T_body_cam, h=SPEED_H):
    """|v| [m/s] of the camera centre and |omega| [deg/s], central differences of the GT."""
    Tm, Tp = gt_camera_poses(gt, t - h, T_body_cam), gt_camera_poses(gt, t + h, T_body_cam)
    v = np.linalg.norm(Tp[:, :3, 3] - Tm[:, :3, 3], axis=1) / (2 * h)
    dR = np.einsum("nji,njk->nik", Tm[:, :3, :3], Tp[:, :3, :3])
    w = np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec(), axis=1)) / (2 * h)
    return v, w


def bias_table(name, unit, e):
    """Mean, std, |mean| vs. standard error of the mean (vector norm of std/sqrt(N))."""
    n = len(e)
    mean, std, med = e.mean(0), e.std(0, ddof=1), np.median(e, 0)
    sem = std / np.sqrt(n)
    ratio = np.linalg.norm(mean) / np.linalg.norm(sem)
    fmt = lambda a: "[" + ", ".join(f"{x:+7.3f}" for x in a) + "]"
    print(f"  {name:<9} mean {fmt(mean)} {unit}  median {fmt(med)}")
    print(f"  {'':<9} std  {fmt(std)} {unit}  |mean| {np.linalg.norm(mean):.3f}, "
          f"|std/sqrt(N)| {np.linalg.norm(sem):.3f}  -> ratio {ratio:.1f}")
    return dict(n=n, mean=mean, median=med, std=std, abs_mean=np.linalg.norm(mean),
                abs_sem=np.linalg.norm(sem), ratio=ratio)


def to_json(x):
    """json.dumps default: numpy scalars/arrays -> Python types."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.floating):
        return float(x)
    raise TypeError(type(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--query", default="e2vid", choices=EVENT_KINDS + DIRECT_KINDS, help="event query type")
    ap.add_argument("--window", help="override events.window: count:<events per pixel> or time:<ms>")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["output_dir"]
    names, times = load_frames(cfg["data_dir"])
    t_frame = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    query_frames = (out / "query_list.txt").read_text().split()

    rec = pycolmap.Reconstruction(out / "sfm")
    res = {}
    window = event_window(cfg, args.window)
    for kind in ("frames", args.query):
        spec = query_spec(kind, cfg, query_frames, t_frame, T_body_rgb, window)
        kind = spec.name                  # results are keyed by name, e.g. e2vid_n0.35
        T_body_cam = spec.T_body_cam
        df, T_est, logs = load_queries(kind, out, s, R_a, t_a)
        t = df.image_time_s.to_numpy()
        T_gt = gt_camera_poses(gt, t, T_body_cam)
        rot, pos = error_vectors(T_est, T_gt)
        # consistency with localize_queries.py: magnitudes must reproduce the CSV
        assert np.allclose(np.linalg.norm(pos, axis=1), df.t_err_cm, atol=2e-3), kind
        assert np.allclose(np.linalg.norm(rot, axis=1), df.r_err_deg, atol=2e-3), kind

        ok_v = gt.valid(t - SPEED_H) & gt.valid(t + SPEED_H)
        v, w = np.full(len(t), np.nan), np.full(len(t), np.nan)
        v[ok_v], w[ok_v] = camera_speeds(gt, t[ok_v], T_body_cam)
        res[kind] = dict(df=df, T_est=T_est, T_gt=T_gt, T_body_cam=T_body_cam, t=t, rot=rot,
                         pos=pos, v=v, w=w, camera=spec.camera,
                         depth=inlier_depths(logs, df.name, rec, s))

    # ---- 1. error vectors in the camera frame --------------------------------------------
    # The mean is dominated by a few gross failures (tens of cm), so the bias test is repeated on
    # the queries inside the middle recall threshold; the verdict uses that robust subset.
    dt_max, dr_max = cfg["evaluation"]["thresholds"][1]
    # everything printed below is also collected here and saved to bias_analysis.json
    KINDS = tuple(res)                    # ("frames", event query name)
    EV = KINDS[1]
    report = dict(sequence=cfg["sequence"], kinds=list(KINDS),
                  camera_frame="x right, y down, z forward; error = estimate relative to GT",
                  good_queries=f"successful and t_err < {dt_max*100:g} cm and r_err < {dr_max:g} deg",
                  bias={}, speed_correlation={}, time_offset_scan={}, depth_vs_z_error={},
                  principal_point_equivalent={}, gross_errors={}, cv_bias_correction={})
    print("\n=== 1. error vectors in the camera frame (x right, y down, z forward) ===")
    for kind, r in res.items():
        good = ((r["df"].t_err_cm < dt_max * 100) & (r["df"].r_err_deg < dr_max)).to_numpy()
        r["good"] = good
        print(f"{kind}, all successful queries (N = {len(r['t'])})")
        rot_all = bias_table("rotation", "deg", r["rot"])
        pos_all = bias_table("position", "cm ", r["pos"])
        print(f"{kind}, without gross errors: t_err < {dt_max*100:g} cm, r_err < {dr_max:g} deg "
              f"(N = {good.sum()})")
        r["rot_b"] = bias_table("rotation", "deg", r["rot"][good])
        r["pos_b"] = bias_table("position", "cm ", r["pos"][good])
        idx = np.flatnonzero(good)
        quarters = [np.median(r["pos"][q], 0) for q in np.array_split(idx, 4)]
        print(f"  {'':<9} median position error per quarter of the sequence [cm]: "
              + "  ".join("[" + ", ".join(f"{x:+.2f}" for x in q) + "]" for q in quarters))
        report["bias"][kind] = dict(
            all_successful=dict(rotation_deg=rot_all, position_cm=pos_all),
            good=dict(rotation_deg=r["rot_b"], position_cm=r["pos_b"]),
            good_position_cm_median_per_quarter=quarters)

    # ---- 2. correlation with camera speed ------------------------------------------------
    print("\n=== 2. correlation of the error with GT camera speed (at image time) ===")
    for kind, r in res.items():
        m = np.isfinite(r["v"])
        te, re = r["df"].t_err_cm.to_numpy()[m], r["df"].r_err_deg.to_numpy()[m]
        pv, ppv = pearsonr(r["v"][m], te)
        sv, _ = spearmanr(r["v"][m], te)
        pw, ppw = pearsonr(r["w"][m], re)
        sw, _ = spearmanr(r["w"][m], re)
        r["corr"] = dict(v=sv, w=sw, p_v=ppv, p_w=ppw)
        report["speed_correlation"][kind] = dict(
            n=int(m.sum()), t_err_vs_v=dict(pearson=pv, p=ppv, spearman=sv),
            r_err_vs_omega=dict(pearson=pw, p=ppw, spearman=sw),
            v_median_m_s=np.nanmedian(r["v"]), omega_median_deg_s=np.nanmedian(r["w"]))
        print(f"  {kind:<7} t_err vs |v|:     Pearson {pv:+.2f} (p={ppv:.1g}), Spearman {sv:+.2f}"
              f"   |v| median {np.nanmedian(r['v']):.2f} m/s")
        print(f"  {'':<7} r_err vs |omega|: Pearson {pw:+.2f} (p={ppw:.1g}), Spearman {sw:+.2f}"
              f"   |omega| median {np.nanmedian(r['w']):.1f} deg/s")

    # ---- 3. time-offset scan -----------------------------------------------------------------
    # computed for both types: frames are the control (their GT time is the frame time)
    print("\n=== 3. median error with GT at (image time + dt) ===")
    for kind, r in res.items():
        med_t, med_r = [], []
        for dt in DT_RANGE_MS / 1e3:
            m = gt.valid(r["t"] + dt)
            rot, pos = error_vectors(r["T_est"][m], gt_camera_poses(gt, r["t"][m] + dt,
                                                                   r["T_body_cam"]))
            med_t.append(np.median(np.linalg.norm(pos, axis=1)))
            med_r.append(np.median(np.linalg.norm(rot, axis=1)))
        r["scan_t"], r["scan_r"] = np.array(med_t), np.array(med_r)
        i0, ib = np.where(DT_RANGE_MS == 0)[0][0], int(np.argmin(med_t))
        r["dt_best"] = DT_RANGE_MS[ib]
        report["time_offset_scan"][kind] = dict(
            best_dt_ms=DT_RANGE_MS[ib], median_t_cm_at_best=med_t[ib], median_r_deg_at_best=med_r[ib],
            median_t_cm_at_0=med_t[i0], median_r_deg_at_0=med_r[i0], dt_ms=DT_RANGE_MS,
            median_t_cm=r["scan_t"], median_r_deg=r["scan_r"])
        print(f"  {kind:<7} best dt {DT_RANGE_MS[ib]:+d} ms: median {med_t[ib]:.3f} cm / "
              f"{med_r[ib]:.3f} deg   (dt = 0: {med_t[i0]:.3f} cm / {med_r[i0]:.3f} deg)"
              + ("   [at the scan boundary]" if ib in (0, len(DT_RANGE_MS) - 1) else ""))

    # ---- 4. z error vs. scene depth (focal length) -------------------------------------------
    # PnP with f_used = f_true + df places the camera so that depths scale by (1 + df/f):
    # the camera moves back along its optical axis by Z * df/f, i.e. z error = -(df/f) * Z.
    print("\n=== 4. z position error vs. median inlier depth (queries without gross errors) ===")
    for kind, r in res.items():
        g = r["good"]
        d, z = r["depth"][g], r["pos"][g, 2]
        lr = linregress(d, z)
        r["depth_fit"] = lr
        rho = spearmanr(d, z)[0]
        df_px = -lr.slope / 100 * r["camera"]["params"][0]   # slope [cm/m] = df/f [%]
        print(f"  {kind:<7} depth median {np.median(d):.2f} m (range {d.min():.2f}-{d.max():.2f}); "
              f"Pearson {lr.rvalue:+.2f} (p={lr.pvalue:.1g}), Spearman {rho:+.2f}")
        print(f"  {'':<7} z_err = {lr.intercept:+.2f} cm + {lr.slope:+.2f} (+-{lr.stderr:.2f}) cm/m * depth"
              f"  -> implied df/f = {-lr.slope:+.2f} % (+-{lr.stderr:.2f} %), df = {df_px:+.1f} px")
        report["depth_vs_z_error"][kind] = dict(
            n=int(g.sum()), depth_median_m=np.median(d), depth_min_m=d.min(), depth_max_m=d.max(),
            pearson=lr.rvalue, p=lr.pvalue, spearman=rho, intercept_cm=lr.intercept,
            slope_cm_per_m=lr.slope, slope_stderr_cm_per_m=lr.stderr,
            implied_df_over_f_percent=-lr.slope, implied_df_px=df_px)

    # ---- 5. principal-point offset equivalent to the rotation bias ---------------------------
    # cx_used = cx_true + dcx shifts every ray by -dcx/f in x; PnP absorbs it by a rotation
    # +dcx/f about the camera y axis. Likewise dcy <-> -dcy/f about x. (dc = calibrated - true)
    print("\n=== 5. principal-point offset that would explain the mean rotation bias ===")
    for kind, r in res.items():
        fx, fy = r["camera"]["params"][:2]
        th_x, th_y = np.radians(r["rot_b"]["mean"][:2])
        print(f"  {kind:<7} rotation about y {np.degrees(th_y):+.3f} deg -> dcx = {fx*th_y:+.1f} px"
              f" (fx {fx:.1f});  about x {np.degrees(th_x):+.3f} deg -> dcy = {-fy*th_x:+.1f} px")
        report["principal_point_equivalent"][kind] = dict(
            convention="dc = calibrated - true", fx=fx, fy=fy,
            rotation_about_y_deg=np.degrees(th_y), dcx_px=fx * th_y,
            rotation_about_x_deg=np.degrees(th_x), dcy_px=-fy * th_x)

    # ---- 6. gross failures --------------------------------------------------------------------
    print(f"\n=== 6. gross errors (outside {dt_max*100:g} cm / {dr_max:g} deg), by frame index ===")
    bad = {k: {frame_index(n) for n in r["df"].frame[~r["good"]]} for k, r in res.items()}
    both = bad["frames"] & bad[EV]
    print(f"  frames ({len(bad['frames'])}): {sorted(bad['frames'])}")
    print(f"  {EV} ({len(bad[EV])}): {sorted(bad[EV])}")
    print(f"  both ({len(both)}): {sorted(both)}")
    print(f"  only frames: {sorted(bad['frames'] - both)}")
    print(f"  only {EV}: {sorted(bad[EV] - both)}")
    report["gross_errors"] = dict(
        frame_indices={k: sorted(v) for k, v in bad.items()}, both=sorted(both),
        only_frames=sorted(bad["frames"] - both), only_events=sorted(bad[EV] - both))

    # ---- 7. cross-validated bias correction ---------------------------------------------------
    print("\n=== 7. 2-fold cross-validated constant-offset correction (even/odd queries) ===")
    print(f"  {'':<7} {'correction':<19} {'median t':>9} {'median r':>9}  "
          + "  ".join(f"{k:>17}" for k in summarize(np.zeros(1), np.zeros(1),
                                                     cfg["evaluation"]["thresholds"])
                      if k.startswith("recall")))
    for kind, r in res.items():
        r["cv"] = {}
        for label, T in [("none", r["T_est"]),
                         ("rotation", cv_bias_correction(r["T_est"], r["T_gt"], r["good"], False)),
                         ("rotation+position", cv_bias_correction(r["T_est"], r["T_gt"], r["good"],
                                                                  True))]:
            te, re = pose_errors(T, r["T_gt"])
            sm = summarize(te, re, cfg["evaluation"]["thresholds"])
            r["cv"][label] = sm
            print(f"  {kind:<7} {label:<19} {sm['median_t_cm']:7.3f}cm {sm['median_r_deg']:7.3f}°  "
                  + "  ".join(f"{v:16.1f}%" for k, v in sm.items() if k.startswith("recall")))
    for label in ("none", "rotation", "rotation+position"):
        gap_t = res[EV]["cv"][label]["median_t_cm"] - res["frames"]["cv"][label]["median_t_cm"]
        gap_r = res[EV]["cv"][label]["median_r_deg"] - res["frames"]["cv"][label]["median_r_deg"]
        print(f"  {EV} - frames gap after '{label}': {gap_t:+.3f} cm / {gap_r:+.3f} deg")
        report["cv_bias_correction"].setdefault("events_minus_frames_gap", {})[label] = dict(
            median_t_cm=gap_t, median_r_deg=gap_r)
    report["cv_bias_correction"].update(
        method="2 folds = even/odd query index; constant offset estimated on the good queries of "
               "one fold, applied to all queries of the other",
        **{kind: r["cv"] for kind, r in res.items()})

    # ---- plot ----------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.5))
    for kind, color in zip(KINDS, ("tab:blue", "tab:orange")):
        r, g = res[kind], res[kind]["good"]
        lr = r["depth_fit"]
        ax[3].scatter(r["depth"][g], r["pos"][g, 2], s=10, c=color, alpha=.7,
                      label=f"{kind} (slope {lr.slope:+.2f} cm/m, r {lr.rvalue:+.2f})")
        dd = np.linspace(r["depth"][g].min(), r["depth"][g].max(), 2)
        ax[3].plot(dd, lr.intercept + lr.slope * dd, c=color)
    ax[3].axhline(0, c="k", lw=.5)
    ax[3].set(xlabel="median inlier depth [m]", ylabel="z position error, camera frame [cm]",
              title=f"without gross errors (<{dt_max*100:g} cm, <{dr_max:g} deg)")
    for kind, color in zip(KINDS, ("tab:blue", "tab:orange")):
        r = res[kind]
        ax[0].scatter(r["v"], r["df"].t_err_cm, s=10, c=color, alpha=.7,
                      label=f"{kind} (Spearman {r['corr']['v']:+.2f})")
        ax[1].scatter(r["w"], r["df"].r_err_deg, s=10, c=color, alpha=.7,
                      label=f"{kind} (Spearman {r['corr']['w']:+.2f})")
        ax[2].plot(DT_RANGE_MS, r["scan_t"], ".-", c=color, label=f"{kind}: t_err [cm]")
        ax[2].plot(DT_RANGE_MS, r["scan_r"], "x--", c=color, label=f"{kind}: r_err [deg]")
    ax[0].set(xlabel="GT camera speed |v| [m/s]", ylabel="t_err [cm]", yscale="log")
    ax[1].set(xlabel="GT angular speed |omega| [deg/s]", ylabel="r_err [deg]", yscale="log")
    ax[2].set(xlabel="dt [ms] (GT evaluated at image time + dt)", ylabel="median error")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"{cfg['sequence']}: is the {EV} error systematic?")
    fig.tight_layout()
    fig.savefig(out / f"bias_analysis_{EV}.png", dpi=120)

    # ---- verdict -------------------------------------------------------------------------------
    e, f = res[EV], res["frames"]
    i0 = np.where(DT_RANGE_MS == 0)[0][0]
    h1 = e["rot_b"]["ratio"] > 3 and (np.linalg.norm(e["rot_b"]["mean"])
                                      > 2 * np.linalg.norm(f["rot_b"]["mean"]))
    gain = 1 - e["scan_t"].min() / e["scan_t"][i0]
    h2 = (e["corr"]["v"] > 0.3 and e["corr"]["p_v"] < 0.01 and e["corr"]["v"] > f["corr"]["v"] + 0.2
          and abs(e["dt_best"]) >= 2 and gain > 0.1)
    print("\n=== summary ===")
    print(f"H1 (extrinsics): {'SUPPORTED' if h1 else 'not supported'} - without gross errors, "
          f"{EV} mean rotation error {np.linalg.norm(e['rot_b']['mean']):.2f} deg = "
          f"{e['rot_b']['ratio']:.0f}x its standard error, frames "
          f"{np.linalg.norm(f['rot_b']['mean']):.2f} deg ({f['rot_b']['ratio']:.0f}x); {EV} mean "
          f"position error {np.linalg.norm(e['pos_b']['mean']):.2f} cm "
          f"({e['pos_b']['ratio']:.0f}x), frames {np.linalg.norm(f['pos_b']['mean']):.2f} cm.")
    print(f"H2 (time offset): {'SUPPORTED' if h2 else 'not supported'} - Spearman(t_err, |v|) "
          f"{EV} {e['corr']['v']:+.2f} vs frames {f['corr']['v']:+.2f}; best dt {e['dt_best']:+d} ms "
          f"lowers the median t_err by {gain*100:.0f} %.")
    ef, ff = e["depth_fit"], f["depth_fit"]
    print(f"Focal length: z_err vs depth slope {EV} {ef.slope:+.2f} +- {ef.stderr:.2f} cm/m "
          f"(r {ef.rvalue:+.2f}), frames {ff.slope:+.2f} +- {ff.stderr:.2f} cm/m (r {ff.rvalue:+.2f}).")
    c0, c2 = e["cv"]["none"], e["cv"]["rotation+position"]
    print(f"CV correction: {EV} median {c0['median_t_cm']:.2f} cm / {c0['median_r_deg']:.2f} deg -> "
          f"{c2['median_t_cm']:.2f} cm / {c2['median_r_deg']:.2f} deg; frames "
          f"{f['cv']['none']['median_t_cm']:.2f} cm / {f['cv']['none']['median_r_deg']:.2f} deg.")

    report["verdict"] = dict(h1_calibration_bias=h1, h2_time_offset=h2)
    (out / f"bias_analysis_{EV}.json").write_text(json.dumps(report, indent=2, default=to_json))
    print(f"[done] {out / f'bias_analysis_{EV}.png'}, {out / f'bias_analysis_{EV}.json'}")


if __name__ == "__main__":
    main()
