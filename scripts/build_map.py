"""WP1: build the map from RGB frames with hloc/COLMAP and align it to ground truth.

Run from the repository root:
    python scripts/build_map.py --config configs/01_peanuts_light.yaml

Outputs (in output_dir):
    map_list.txt, query_list.txt   frame split
    feats-*.h5, global-feats-*.h5  features for map AND query frames (reused for localization)
    pairs-map.txt, matches         map image pairs
    sfm/                           COLMAP model (open with: colmap gui -> File -> Import model)
    alignment.json                 Sim(3) from SfM frame to GT frame + quality numbers
    map_trajectory.png             top view: GT trajectory vs. aligned map cameras
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from hloc import extract_features, match_features, pairs_from_retrieval, reconstruction
from scipy.spatial.transform import Rotation

from common import (GroundTruth, cam_from_world, load_calib, load_config, load_frames,
                    gt_camera_poses, refine_sim3_handeye, rotation_angle_deg, umeyama)


def make_split(names, split_cfg):
    idx = np.arange(len(names))
    map_idx = idx[::split_cfg["map_stride"]]
    query_idx = idx[split_cfg["query_offset"]::split_cfg["query_stride"]]
    query_idx = np.setdiff1d(query_idx, map_idx)
    return [names[i] for i in map_idx], [names[i] for i in query_idx]


def write_list(path, names):
    path.write_text("\n".join(names) + "\n")


def make_pairs(map_names, retrieval_path, n_seq, out_path):
    pairs = set()
    for i in range(len(map_names)):
        for j in range(i + 1, min(i + 1 + n_seq, len(map_names))):
            pairs.add((map_names[i], map_names[j]))
    for line in retrieval_path.read_text().splitlines():
        a, b = line.split()
        if a != b:
            pairs.add(tuple(sorted((a, b))))
    out_path.write_text("\n".join(f"{a} {b}" for a, b in sorted(pairs)) + "\n")
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--rebuild", action="store_true", help="reconstruct even if sfm/ exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    image_dir = cfg["data_dir"] / "images"

    names, times = load_frames(cfg["data_dir"])
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    rgb_cam, _, _ = load_calib(cfg["calib_file"])

    # ---- 1. split ---------------------------------------------------------------
    map_names, query_names = make_split(names, cfg["split"])
    write_list(out / "map_list.txt", map_names)
    write_list(out / "query_list.txt", query_names)
    print(f"[split] {len(names)} frames -> {len(map_names)} map, {len(query_names)} query")

    # ---- 2. features (map + query, so localization can reuse them) -------------
    fc = cfg["features"]
    local_conf = extract_features.confs[fc["local"]]
    global_conf = extract_features.confs[fc["global"]]
    matcher_conf = match_features.confs[fc["matcher"]]
    all_names = map_names + query_names
    local_feats = extract_features.main(local_conf, image_dir, out, image_list=all_names)
    global_feats = extract_features.main(global_conf, image_dir, out, image_list=all_names)

    # ---- 3. map pairs: temporal neighbours + NetVLAD retrieval -----------------
    retrieval_path = out / "pairs-map-retrieval.txt"
    pairs_from_retrieval.main(global_feats, retrieval_path, num_matched=fc["num_retrieval_pairs"],
                              query_list=map_names, db_list=map_names)
    pairs_path = out / "pairs-map.txt"
    n_pairs = make_pairs(map_names, retrieval_path, fc["num_sequential_pairs"], pairs_path)
    print(f"[pairs] {n_pairs} map pairs")
    matches = match_features.main(matcher_conf, pairs_path, local_conf["output"], out)

    # ---- 4. reconstruction with fixed, known intrinsics -------------------------
    image_options = dict(camera_model=rgb_cam["model"],
                         camera_params=",".join(f"{v:.10g}" for v in rgb_cam["params"]))
    mapper_options = dict(ba_refine_focal_length=False,
                          ba_refine_principal_point=False,
                          ba_refine_extra_params=False)
    sfm_dir = out / "sfm"
    if (sfm_dir / "images.bin").exists() and not args.rebuild:
        print(f"[sfm] reusing existing model in {sfm_dir} (use --rebuild to reconstruct again)")
        rec = pycolmap.Reconstruction(sfm_dir)
    else:
        rec = reconstruction.main(sfm_dir, image_dir, pairs_path, local_feats, matches,
                                  camera_mode=pycolmap.CameraMode.SINGLE, image_list=map_names,
                                  image_options=image_options, mapper_options=mapper_options)
    if rec is None:
        raise RuntimeError("Reconstruction failed (no model). Check matches/pairs.")

    n_reg = rec.num_reg_images()
    reproj = rec.compute_mean_reprojection_error()
    print(f"[sfm] registered {n_reg}/{len(map_names)} map images, "
          f"{rec.num_points3D()} 3D points, mean reprojection error {reproj:.3f} px")

    # ---- 5. Sim(3) alignment to ground truth ------------------------------------
    t_of = dict(zip(names, times))
    sfm_C, sfm_Rwc, img_names = [], [], []
    for img in rec.images.values():
        cfw = cam_from_world(img)
        R_cw = cfw.rotation.matrix()
        t_cw = np.asarray(cfw.translation)
        sfm_C.append(-R_cw.T @ t_cw)       # camera centre in SfM frame
        sfm_Rwc.append(R_cw.T)             # camera-to-world rotation in SfM frame
        img_names.append(img.name)
    sfm_C, sfm_Rwc = np.array(sfm_C), np.array(sfm_Rwc)
    img_t = np.array([t_of[n] for n in img_names])

    ok = gt.valid(img_t)
    print(f"[gt] {ok.sum()}/{len(ok)} registered images have valid ground truth")
    T_gt = gt(img_t[ok])
    s, R_a, t_a = umeyama(sfm_C[ok], T_gt[:, :3, 3])

    C_al = (s * (R_a @ sfm_C[ok].T)).T + t_a
    Rwc_al = R_a @ sfm_Rwc[ok]
    pos_err = np.linalg.norm(C_al - T_gt[:, :3, 3], axis=1)

    # GT-frame check: if GT is the RGB camera, R_gt^T R_sfm should be ~identity for every image
    delta = np.einsum("nji,njk->nik", T_gt[:, :3, :3], Rwc_al)
    delta_mean = Rotation.from_matrix(delta).mean().as_matrix()
    spread = rotation_angle_deg(np.einsum("ji,njk->nik", delta_mean, delta))
    offset_deg = float(rotation_angle_deg(delta_mean))

    print(f"[align] Sim(3) on positions only: median {np.median(pos_err)*100:.2f} cm, "
          f"max {pos_err.max()*100:.2f} cm")
    print(f"[gt-check] constant rotation offset GT vs camera: {offset_deg:.2f} deg "
          f"(spread median {np.median(spread):.2f} deg, max {spread.max():.2f} deg)")

    # Joint Sim(3) + T_body_cam (hand-eye) so that GT describes the RGB camera itself
    s, R_a, t_a, T_body_cam, pos_err, rot_err = refine_sim3_handeye(
        sfm_C[ok], sfm_Rwc[ok], T_gt, s, R_a, t_a, delta_mean)
    hand_eye_t_cm = np.linalg.norm(T_body_cam[:3, 3]) * 100
    hand_eye_r_deg = float(rotation_angle_deg(T_body_cam[:3, :3]))
    print(f"[hand-eye] T_body_cam: rotation {hand_eye_r_deg:.2f} deg, "
          f"translation {hand_eye_t_cm:.2f} cm {np.round(T_body_cam[:3, 3]*100, 2)}")
    print(f"[align] Sim(3) + hand-eye: position median {np.median(pos_err)*100:.2f} cm, "
          f"max {pos_err.max()*100:.2f} cm | rotation median {np.median(rot_err):.2f} deg, "
          f"max {rot_err.max():.2f} deg, scale {s:.4f}")

    names_ok = np.array(img_names)[ok]
    worst = np.argsort(pos_err)[::-1][:5]
    print("[align] worst map images (check these images for blur/fast motion):")
    for i in worst:
        print(f"    {names_ok[i]}  pos {pos_err[i]*100:.1f} cm  rot {rot_err[i]:.2f} deg")

    C_al = (s * (R_a @ sfm_C[ok].T)).T + t_a
    result = dict(
        scale=float(s), R=R_a.tolist(), t=t_a.tolist(), T_body_cam=T_body_cam.tolist(),
        num_map_images=len(map_names), num_registered=int(n_reg),
        num_points3D=int(rec.num_points3D()), mean_reproj_error_px=float(reproj),
        pos_err_median_m=float(np.median(pos_err)), pos_err_max_m=float(pos_err.max()),
        rot_err_median_deg=float(np.median(rot_err)), rot_err_max_deg=float(rot_err.max()),
        hand_eye_rotation_deg=hand_eye_r_deg, hand_eye_translation_cm=float(hand_eye_t_cm),
        gt_rotation_offset_before_deg=offset_deg,
    )
    (out / "alignment.json").write_text(json.dumps(result, indent=2))

    # ---- 6. plot ------------------------------------------------------------------
    t_all = times[gt.valid(times)]
    P_all = gt_camera_poses(gt, t_all, T_body_cam)[:, :3, 3]   # GT of the camera itself
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, (i, j, lab) in zip(ax, [(0, 1, "x-y (top)"), (0, 2, "x-z (side)")]):
        a.plot(P_all[:, i], P_all[:, j], "k-", lw=1, label="GT trajectory")
        a.plot(C_al[:, i], C_al[:, j], "r.", ms=3, label="map cameras (aligned)")
        a.set_title(lab); a.axis("equal"); a.legend()
    fig.suptitle(f"{cfg['sequence']}: median pos. error {np.median(pos_err)*100:.2f} cm")
    fig.tight_layout()
    fig.savefig(out / "map_trajectory.png", dpi=120)
    print(f"[done] results in {out}")


if __name__ == "__main__":
    main()
