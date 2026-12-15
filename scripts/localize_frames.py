"""WP1 (part 2): localize the held-out RGB query frames in the map = upper reference.

Run from the repository root, after build_map.py:
    python scripts/localize_frames.py --config config.yaml

Outputs:
    output_dir/pairs-query.txt, query matches, results_frames.txt (hloc poses)
    output_dir/wp1_queries.csv          per-query errors and inliers
    output_dir/wp1_errors.png           error over time + cumulative error curves
    results/results.csv                 one summary row appended (tracked in git)
"""
import argparse
import csv
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hloc import extract_features, localize_sfm, match_features, pairs_from_retrieval
from scipy.spatial.transform import Rotation

from common import (GroundTruth, append_results_row, gt_camera_poses, load_alignment, load_calib,
                    load_config, load_frames, pose_errors, sfm_to_world, summarize)


def write_queries_with_intrinsics(path, names, cam):
    with open(path, "w") as f:
        for n in names:
            params = " ".join(f"{v:.10g}" for v in cam["params"])
            f.write(f"{n} {cam['model']} {cam['width']} {cam['height']} {params}\n")


def read_hloc_poses(path):
    """hloc result file: name qw qx qy qz tx ty tz (world-to-camera, SfM frame)."""
    poses = {}
    for line in open(path):
        p = line.split()
        if len(p) != 8:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:])
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        poses[p[0]] = (R, np.array([tx, ty, tz]))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["output_dir"]
    image_dir = cfg["data_dir"] / "images"
    sfm_dir = out / "sfm"
    fc, lc = cfg["features"], cfg["localization"]

    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    rgb_cam, _, _ = load_calib(cfg["calib_file"])
    s, R_a, t_a, T_body_cam = load_alignment(out / "alignment.json")

    query_names = (out / "query_list.txt").read_text().split()
    query_names = [n for n in query_names if gt.valid(t_of[n])[0]]
    print(f"[queries] {len(query_names)} query frames with valid GT")

    # ---- retrieval + matching (features were already extracted by build_map.py) ----
    local_conf = extract_features.confs[fc["local"]]
    global_conf = extract_features.confs[fc["global"]]
    matcher_conf = match_features.confs[fc["matcher"]]
    local_feats = out / f"{local_conf['output']}.h5"
    global_feats = out / f"{global_conf['output']}.h5"

    pairs_q = out / "pairs-query.txt"
    pairs_from_retrieval.main(global_feats, pairs_q, num_matched=lc["num_retrieved"],
                              query_list=query_names, db_model=sfm_dir)
    matches_q = match_features.main(matcher_conf, pairs_q, local_conf["output"], out)

    # ---- PnP + RANSAC against the 3D map ----------------------------------------------
    queries_file = out / "queries_frames_with_intrinsics.txt"
    write_queries_with_intrinsics(queries_file, query_names, rgb_cam)
    results = out / "results_frames.txt"
    localize_sfm.main(sfm_dir, queries_file, pairs_q, local_feats, matches_q, results,
                      ransac_thresh=lc["ransac_thresh_px"])

    poses = read_hloc_poses(results)
    with open(f"{results}_logs.pkl", "rb") as f:
        logs = pickle.load(f)["loc"]

    # ---- evaluation in the GT frame --------------------------------------------------
    q_t = np.array([t_of[n] for n in query_names])
    T_gt = gt_camera_poses(gt, q_t, T_body_cam)
    T_est = np.full((len(query_names), 4, 4), np.nan)
    inliers = np.zeros(len(query_names), int)
    success = np.zeros(len(query_names), bool)
    for i, n in enumerate(query_names):
        ret = logs.get(n, {}).get("PnP_ret")
        # hloc falls back to the top retrieved map pose when PnP fails; we count that as a failure
        if ret is None or n not in poses:
            continue
        success[i] = True
        inliers[i] = int(ret.get("num_inliers", 0))
        T_est[i] = sfm_to_world(*poses[n], s, R_a, t_a)

    t_err = np.full(len(query_names), np.inf)
    r_err = np.full(len(query_names), np.inf)
    t_err[success], r_err[success] = pose_errors(T_est[success], T_gt[success])

    summary = summarize(t_err, r_err, cfg["evaluation"]["thresholds"])
    print(f"[result] localized {summary['num_localized']}/{summary['num_queries']}, "
          f"median error {summary['median_t_cm']:.2f} cm / {summary['median_r_deg']:.2f} deg")
    for k, v in summary.items():
        if k.startswith("recall"):
            print(f"[result] {k}: {v:.1f} %")

    with open(out / "wp1_queries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "time_s", "success", "num_inliers", "t_err_cm", "r_err_deg"])
        for n, tq, ok, ni, te, re in zip(query_names, q_t, success, inliers, t_err, r_err):
            w.writerow([n, f"{tq:.6f}", int(ok), ni, f"{te*100:.3f}", f"{re:.3f}"])

    append_results_row(cfg["evaluation"]["results_csv"], dict(
        experiment="WP1_frames", sequence=cfg["sequence"], query="rgb_frames",
        global_feat=fc["global"], local_feat=fc["local"], matcher=fc["matcher"],
        map_stride=cfg["split"]["map_stride"], **summary))

    # ---- plots ------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    tt = q_t - times[0]
    te_plot = np.where(np.isfinite(t_err), t_err * 100, np.nan)
    ax[0].plot(tt, te_plot, ".-", ms=3); ax[0].set_ylabel("translation error [cm]")
    ax[0].plot(tt[~success], np.zeros((~success).sum()), "rx", label="failed"); ax[0].legend()
    ax[1].plot(tt, np.where(np.isfinite(r_err), r_err, np.nan), ".-", ms=3)
    ax[1].set_ylabel("rotation error [deg]")
    for a in ax[:2]:
        a.set_xlabel("time [s]"); a.set_yscale("log"); a.grid(alpha=.3)
    for err, lab, scale in [(t_err * 100, "translation [cm]", 1), (r_err, "rotation [deg]", 1)]:
        e = np.sort(err[np.isfinite(err)])
        ax[2].plot(e, np.arange(1, len(e) + 1) / len(err) * 100, label=lab)
    ax[2].set_xscale("log"); ax[2].set_xlabel("error"); ax[2].set_ylabel("% of queries below")
    ax[2].legend(); ax[2].grid(alpha=.3)
    fig.suptitle(f"WP1 {cfg['sequence']}: RGB query frames")
    fig.tight_layout()
    fig.savefig(out / "wp1_errors.png", dpi=120)
    print(f"[done] per-query errors in {out/'wp1_queries.csv'}, summary appended to "
          f"{cfg['evaluation']['results_csv']}")


if __name__ == "__main__":
    main()
