"""Localize query images in the RGB map (WP1: RGB frames, WP2: images made from events).

Run from the repository root, after build_map.py (and, for event-based queries, after the
script that creates <output_dir>/<kind>_<window tag>/images/: reconstruct_e2vid.py for e2vid,
make_event_images.py for event_frame / time_surface / highpass):
    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query frames
    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query e2vid
    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query e2vid --window time:10
    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query event_frame \
        --matcher NN-mutual --pairs-from e2vid_n0.35      # matcher comparison, same pairs
The event window (events.window in the config, or --window) only selects WHICH images are
localized: they must have been made with the same window.

Everything that differs between query types lives in query_spec() (image folder + names,
intrinsics, ground-truth pose). Retrieval, matching, PnP, alignment and evaluation are the
same code for every type.

Outputs (in output_dir, <name> = frames, or <kind>_<window tag> such as e2vid_n0.35, plus the suffix
_m-<matcher> / _p-<pairs> when --matcher / --pairs-from change the type's defaults, and _k<K> with
--max-query-keypoints K):
    pairs-query-<name>.txt, query matches, results_<name>.txt (hloc poses)
    queries_<name>.csv                 per-query times, errors and inliers
    errors_<name>.png                  error over time + cumulative error curves
    results/results.csv                one summary row per run label (VAMR_RUN), experiment and
                                       window; a re-run replaces only its own row (in git)
"""
import argparse
import csv
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hloc import extract_features, localize_sfm, match_features, pairs_from_retrieval

from common import (GroundTruth, event_window, upsert_results_row, gt_camera_poses, load_alignment,
                    load_calib, load_config, load_frames, pose_errors, query_name, run_label,
                    sfm_to_world, summarize)

EVENT_KINDS = ("e2vid", "event_frame", "time_surface", "highpass",   # WP2: images from events
               "highpass_ct")                                       # high-pass, constant tau (159 ms)
DIRECT_KINDS = ("einexus_mnn",)    # WP3: features directly from events (einexus_features.py)
QUERY_KINDS = ("frames",) + EVENT_KINDS + DIRECT_KINDS


@dataclass
class QuerySpec:
    """Everything that differs between query types."""
    kind: str
    name: str              # file/folder name: "frames" or <kind>_<window tag>
    window: str            # window tag, "" for frames
    experiment: str        # label in results.csv
    image_root: Path       # hloc image_dir; image path = image_root / name
    names: list            # hloc image names (unique across ALL feature files' keys)
    frame_names: list      # RGB query frame each image belongs to (for query time / reporting)
    t_image: np.ndarray    # [s] time the image represents = time of its ground-truth pose
    t_query: np.ndarray    # [s] time of the RGB query frame
    camera: dict           # COLMAP intrinsics (cam0 for frames, cam1 for event-based types)
    T_body_cam: np.ndarray # 4x4, mocap body -> the camera that took the image
    # how features and matches are made (default: hloc extraction, retrieval, matcher of the config)
    features_given: bool = False   # query features already in the local-feature file (written by
                                   # another script, e.g. einexus_features.py): no extraction
    pairs_from: str = None         # reuse the retrieval pairs of this query name (e.g. e2vid_n0.35)
                                   # instead of global features: then only the matching differs
    matcher: str = None            # hloc matcher conf (match_features.confs) instead of the config's
    local_feat: str = None         # label for results.csv instead of the config's local features
    out_name: str = None           # name of the output files (pairs, results, CSV, plot); = name
                                   # unless --matcher / --pairs-from change the type's defaults


MATCHER_TAGS = {"NN-mutual": "nn", "superpoint+lightglue": "lg"}


def apply_overrides(spec, cfg, matcher=None, pairs_from=None):
    """--matcher / --pairs-from: same features, other matcher or other retrieval pairs.

    Only the OUTPUT files get a suffix (e.g. queries_event_frame_n0.35_m-nn_p-e2vid_n0.35.csv); the
    image and feature names stay the same, so the features are shared and the default run's files
    are not overwritten. Without the options nothing changes.
    """
    suffix = ""
    default_matcher = spec.matcher or cfg["features"]["matcher"]
    if matcher and matcher != default_matcher:
        spec.matcher = matcher
        suffix += f"_m-{MATCHER_TAGS.get(matcher, matcher)}"
    if pairs_from and pairs_from != spec.pairs_from:
        # may be the type's own name: then its stored pairs file of the default run is reused as is
        spec.pairs_from = pairs_from
        suffix += f"_p-{pairs_from}"
    spec.out_name = spec.name + suffix
    return spec


def read_image_timestamps(path):
    """timestamps.txt in EDS format (id t[s] ... filename) -> {filename: t}."""
    t = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        t[p[4]] = float(p[1])
    return t


def query_spec(kind, cfg, query_frames, t_frame, T_body_rgb, window=None):
    """(a) images + names, (b) intrinsics, (c) GT camera and time, for one query type.

    window: event window (common.event_window); None = the config's. Ignored for frames.
    """
    rgb_cam, ev_cam, T_ev_rgb = load_calib(cfg["calib_file"])
    if kind == "frames":
        return QuerySpec(kind=kind, name="frames", window="", experiment="WP1_frames",
                         image_root=cfg["data_dir"] / "images",
                         names=list(query_frames), frame_names=list(query_frames),
                         t_image=np.array([t_frame[n] for n in query_frames]),
                         t_query=np.array([t_frame[n] for n in query_frames]),
                         camera=rgb_cam, T_body_cam=T_body_rgb)
    if kind in EVENT_KINDS + DIRECT_KINDS:
        # images in <output_dir>/<kind>_<window tag>/images/ with the RGB query file names; the hloc
        # name is the path relative to output_dir, so it never collides with the RGB frame of the
        # same name or with another type/window
        window = window or event_window(cfg)
        name = query_name(kind, window)
        out = cfg["output_dir"]
        img_dir = out / name / "images"
        if not (img_dir / "timestamps.txt").exists():
            raise FileNotFoundError(f"{img_dir / 'timestamps.txt'}: make the {kind} images with this "
                                    f"window ({window['tag']}) first")
        t_img = read_image_timestamps(img_dir / "timestamps.txt")
        frames = [n for n in query_frames if n in t_img]
        missing = len(query_frames) - len(frames)
        if missing:
            print(f"[{name}] {missing} query frames have no {kind} image, skipped")
        # event camera: T_body_ev = T_body_rgb * T_rgb_ev, T_rgb_ev = inv(T_ev_rgb)
        spec = QuerySpec(kind=kind, name=name, window=window["tag"], experiment=f"WP2_{kind}",
                         image_root=out,
                         names=[str((img_dir / n).relative_to(out)) for n in frames],
                         frame_names=frames,
                         t_image=np.array([t_img[n] for n in frames]),
                         t_query=np.array([t_frame[n] for n in frames]),
                         camera=ev_cam, T_body_cam=T_body_rgb @ np.linalg.inv(T_ev_rgb))
        if kind == "einexus_mnn":
            # EI-Nexus event features (keypoints in raw sensor coordinates, so the same cam1
            # intrinsics apply) in the map's descriptor space: mutual nearest neighbour against
            # the map's SuperPoint features, retrieval pairs of E2VID (only the matching differs)
            ecfg = cfg.get("einexus") or {}
            spec.experiment = "WP3_einexus"
            spec.features_given = True
            spec.pairs_from = ecfg.get("pairs_from", "e2vid_n0.35")
            spec.matcher = "NN-mutual"
            spec.local_feat = "einexus_sp_mvsec"
        return spec
    raise ValueError(f"unknown query type {kind!r}, choose from {QUERY_KINDS}")


def check_given_features(feats_path, names):
    """Features written by another script must exist for every query."""
    import h5py
    with h5py.File(feats_path, "r") as f:
        missing = [n for n in names if n not in f]
    if missing:
        raise RuntimeError(f"{len(missing)} queries have no features in {feats_path.name} "
                           f"(e.g. {missing[0]}): run the script that writes them first")


def subset_keypoints(feats_path, spec, k):
    """Control for the number of keypoints: the top k query keypoints by detection score.

    Written as COPIES under alias names <name>_k<k>/images/<frame> in the same feature file, so
    the original features (and every run that used them) stay untouched. Returns the alias names.
    """
    import h5py
    alias = []
    with h5py.File(feats_path, "a") as f:
        for n, frame in zip(spec.names, spec.frame_names):
            g = f[n]
            kp, desc, sc = g["keypoints"][()], g["descriptors"][()], g["scores"][()]
            keep = np.sort(np.argsort(-sc)[:k])               # top k by score, original order kept
            a = f"{spec.name}_k{k}/images/{frame}"
            if a in f:
                del f[a]
            h = f.create_group(a)
            h.create_dataset("keypoints", data=kp[keep])
            h.create_dataset("descriptors", data=desc[:, keep])  # hloc: D x N
            h.create_dataset("scores", data=sc[keep])
            h.create_dataset("image_size", data=g["image_size"][()])
            alias.append(a)
    return alias


def has_features(feats_path, names):
    import h5py
    if not feats_path.exists():
        return False
    with h5py.File(feats_path, "r") as f:
        return all(n in f for n in names)


def reuse_pairs(src, dst, spec):
    """Retrieval pairs of another query type, for the same query frames.

    Each pair line is "<query name> <map image>"; the query names of both types end in the RGB
    frame name, so the pairs are mapped by frame. Queries the other type does not have are
    reported and get no pairs (they then fail).
    """
    if not src.exists():
        raise FileNotFoundError(f"{src}: localize the query type {src.stem[len('pairs-query-'):]} first")
    by_frame = {}
    for line in src.read_text().splitlines():
        q, db = line.split()
        by_frame.setdefault(Path(q).name, []).append(db)
    lines, missing = [], []
    for name, frame in zip(spec.names, spec.frame_names):
        dbs = by_frame.get(frame)
        if not dbs:
            missing.append(frame)
        lines += [f"{name} {db}" for db in dbs or []]
    dst.write_text("\n".join(lines) + "\n")
    print(f"[pairs] {len(lines)} pairs reused from {src.name}"
          + (f"; {len(missing)} queries without pairs: {missing}" if missing else ""))


def write_queries_with_intrinsics(path, names, cam):
    with open(path, "w") as f:
        for n in names:
            params = " ".join(f"{v:.10g}" for v in cam["params"])
            f.write(f"{n} {cam['model']} {cam['width']} {cam['height']} {params}\n")


def check_event_extrinsics(gt, spec, T_body_rgb, T_ev_rgb, k=5):
    """GT RGB and event camera centres at the same time must be |t(T_ev_rgb)| apart."""
    baseline = np.linalg.norm(T_ev_rgb[:3, 3])
    pick = np.linspace(0, len(spec.names) - 1, k).astype(int)
    t = spec.t_image[pick]
    d = np.linalg.norm(gt_camera_poses(gt, t, T_body_rgb)[:, :3, 3]
                       - gt_camera_poses(gt, t, spec.T_body_cam)[:, :3, 3], axis=1)
    print(f"[check] |t(T_ev_rgb)| = {baseline*100:.3f} cm; GT |C_rgb - C_ev| at "
          + ", ".join(f"{spec.frame_names[i]}: {x*100:.3f} cm" for i, x in zip(pick, d)))
    if not np.allclose(d, baseline, atol=1e-6):
        raise RuntimeError("event-camera GT is inconsistent with the calibration")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--query", default="frames", choices=QUERY_KINDS, help="query image type")
    ap.add_argument("--window", help="event queries: override events.window, count:<events per "
                                     "pixel> or time:<ms>")
    ap.add_argument("--matcher", choices=sorted(MATCHER_TAGS),
                    help="other matcher than the type's default (output files get a suffix)")
    ap.add_argument("--pairs-from", help="reuse the retrieval pairs of this query name, e.g. "
                                         "e2vid_n0.35 (output files get a suffix)")
    ap.add_argument("--evaluate-only", action="store_true",
                    help="no new localization: re-evaluate the existing results of this run against "
                         "the current image timestamps (e.g. after a change of the image-time rule)")
    ap.add_argument("--max-query-keypoints", type=int,
                    help="control: use only the top K query keypoints by score (copies of the "
                         "existing features; needs --pairs-from; output files get _k<K>)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = run_label()            # checked first: fail before the long computation, not after it
    out = cfg["output_dir"]
    sfm_dir = out / "sfm"
    fc, lc = cfg["features"], cfg["localization"]

    names, times = load_frames(cfg["data_dir"])
    t_frame = dict(zip(names, times))
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")

    spec = query_spec(args.query, cfg, (out / "query_list.txt").read_text().split(), t_frame,
                      T_body_rgb, event_window(cfg, args.window))
    apply_overrides(spec, cfg, args.matcher, args.pairs_from)
    valid = gt.valid(spec.t_image)
    for field in ("names", "frame_names"):
        setattr(spec, field, [n for n, v in zip(getattr(spec, field), valid) if v])
    spec.t_image, spec.t_query = spec.t_image[valid], spec.t_query[valid]
    print(f"[queries] {len(spec.names)} {spec.out_name} queries with valid GT "
          f"(camera {spec.camera['width']}x{spec.camera['height']}, images in {spec.image_root})")
    map_names = set((out / "map_list.txt").read_text().split())
    if spec.kind != "frames" and map_names & set(spec.names):
        raise RuntimeError("query names collide with map image names")
    if spec.kind in EVENT_KINDS + DIRECT_KINDS:
        check_event_extrinsics(gt, spec, T_body_rgb, load_calib(cfg["calib_file"])[2])

    if args.evaluate_only:
        # re-evaluate the existing PnP results (logs) against the CURRENT image timestamps
        # (e.g. after a change of the image-time rule); no features, retrieval, matching or PnP
        if args.max_query_keypoints:
            k = args.max_query_keypoints
            spec.names = [f"{spec.name}_k{k}/images/{f}" for f in spec.frame_names]
            spec.out_name += f"_k{k}"
            spec.local_feat = f"{spec.local_feat or fc['local']}_top{k}"
        results = out / f"results_{spec.out_name}.txt"
        if not Path(f"{results}_logs.pkl").exists():
            raise FileNotFoundError(f"{results}_logs.pkl: --evaluate-only needs an earlier run")
        print(f"[evaluate-only] {spec.out_name}: existing poses, current image times")
    else:
        # ---- features, retrieval, matching (same for all query types) ----------------------
        # Query features go into the shared feature files (localize_sfm reads query and map features
        # from one file). overwrite=True re-extracts only these names, so they are never stale.
        local_conf = extract_features.confs[fc["local"]]
        matcher_conf = match_features.confs[spec.matcher or fc["matcher"]]
        local_feats = out / (local_conf["output"] + ".h5")
        if args.max_query_keypoints:
            if not spec.pairs_from:
                raise ValueError("--max-query-keypoints needs --pairs-from (the subset has no images)")
            if not has_features(local_feats, spec.names):
                raise RuntimeError(f"features of {spec.name} missing: localize {spec.name} first")
            k = args.max_query_keypoints
            spec.names = subset_keypoints(local_feats, spec, k)
            spec.features_given = True
            spec.out_name += f"_k{k}"
            spec.local_feat = f"{spec.local_feat or fc['local']}_top{k}"
            print(f"[features] top {k} query keypoints by score -> {spec.out_name}")
        if spec.features_given:
            check_given_features(local_feats, spec.names)
        elif spec.out_name != spec.name and has_features(local_feats, spec.names):
            # a --matcher / --pairs-from variant uses exactly the features of the default run
            print(f"[features] reusing the existing features of {spec.name} (variant {spec.out_name})")
        else:
            local_feats = extract_features.main(local_conf, spec.image_root, out,
                                                image_list=spec.names, overwrite=True)

        pairs_q = out / f"pairs-query-{spec.out_name}.txt"
        if spec.pairs_from:
            reuse_pairs(out / f"pairs-query-{spec.pairs_from}.txt", pairs_q, spec)
        else:
            global_conf = extract_features.confs[fc["global"]]
            global_feats = extract_features.main(global_conf, spec.image_root, out,
                                                 image_list=spec.names, overwrite=True)
            pairs_from_retrieval.main(global_feats, pairs_q, num_matched=lc["num_retrieved"],
                                      query_list=spec.names, db_model=sfm_dir)
        matches_q = match_features.main(matcher_conf, pairs_q, local_conf["output"], out,
                                        overwrite=True)

        # ---- PnP + RANSAC against the 3D map ----------------------------------------------
        queries_file = out / f"queries_{spec.out_name}_with_intrinsics.txt"
        write_queries_with_intrinsics(queries_file, spec.names, spec.camera)
        results = out / f"results_{spec.out_name}.txt"
        localize_sfm.main(sfm_dir, queries_file, pairs_q, local_feats, matches_q, results,
                          ransac_thresh=lc["ransac_thresh_px"])

    # Poses are read from the logs, not from results_<kind>.txt: hloc writes only the last path
    # component of each name there (e2vid/images/x.png -> x.png), the logs keep the full name.
    with open(f"{results}_logs.pkl", "rb") as f:
        logs = pickle.load(f)["loc"]

    # ---- evaluation in the GT frame --------------------------------------------------
    n_q = len(spec.names)
    T_gt = gt_camera_poses(gt, spec.t_image, spec.T_body_cam)
    T_est = np.full((n_q, 4, 4), np.nan)
    inliers = np.zeros(n_q, int)
    success = np.zeros(n_q, bool)
    for i, n in enumerate(spec.names):
        lg = logs.get(n)
        if lg is None:          # logs of an older run under an older folder name: match by frame
            lg = next((v for k, v in logs.items() if Path(k).name == Path(n).name), {})
        ret = lg.get("PnP_ret")
        # hloc falls back to the top retrieved map pose when PnP fails; we count that as a failure
        if ret is None:
            continue
        success[i] = True
        inliers[i] = int(ret.get("num_inliers", 0))
        cfw = ret["cam_from_world"]            # world-to-camera, SfM frame (pycolmap.Rigid3d)
        T_est[i] = sfm_to_world(cfw.rotation.matrix(), np.asarray(cfw.translation), s, R_a, t_a)

    t_err = np.full(n_q, np.inf)
    r_err = np.full(n_q, np.inf)
    t_err[success], r_err[success] = pose_errors(T_est[success], T_gt[success])

    summary = summarize(t_err, r_err, cfg["evaluation"]["thresholds"])
    print(f"[result] {spec.out_name}: localized {summary['num_localized']}/{summary['num_queries']}, "
          f"median error {summary['median_t_cm']:.2f} cm / {summary['median_r_deg']:.2f} deg")
    for k, v in summary.items():
        if k.startswith("recall"):
            print(f"[result] {k}: {v:.1f} %")

    lag_ms = (spec.t_query - spec.t_image) * 1e3
    with open(out / f"queries_{spec.out_name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "frame", "query_time_s", "image_time_s", "query_minus_image_ms",
                    "success", "num_inliers", "t_err_cm", "r_err_deg"])
        for row in zip(spec.names, spec.frame_names, spec.t_query, spec.t_image, lag_ms,
                       success, inliers, t_err, r_err):
            n, fr, tq, ti, lag, ok, ni, te, re = row
            w.writerow([n, fr, f"{tq:.6f}", f"{ti:.6f}", f"{lag:.3f}", int(ok), ni,
                        f"{te*100:.3f}", f"{re:.3f}"])

    upsert_results_row(cfg["evaluation"]["results_csv"], dict(
        run=run, experiment=spec.experiment, sequence=cfg["sequence"],
        query="rgb_frames" if spec.kind == "frames" else spec.kind, window=spec.window,
        global_feat=f"pairs:{spec.pairs_from}" if spec.pairs_from else fc["global"],
        local_feat=spec.local_feat or fc["local"], matcher=spec.matcher or fc["matcher"],
        map_stride=cfg["split"]["map_stride"], **summary))

    # ---- plots ------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    tt = spec.t_image - times[0]
    te_plot = np.where(np.isfinite(t_err), t_err * 100, np.nan)
    ax[0].plot(tt, te_plot, ".-", ms=3); ax[0].set_ylabel("translation error [cm]")
    ax[0].plot(tt[~success], np.zeros((~success).sum()), "rx", label="failed"); ax[0].legend()
    ax[1].plot(tt, np.where(np.isfinite(r_err), r_err, np.nan), ".-", ms=3)
    ax[1].set_ylabel("rotation error [deg]")
    for a in ax[:2]:
        a.set_xlabel("time [s]"); a.set_yscale("log"); a.grid(alpha=.3)
    for err, lab in [(t_err * 100, "translation [cm]"), (r_err, "rotation [deg]")]:
        e = np.sort(err[np.isfinite(err)])
        ax[2].plot(e, np.arange(1, len(e) + 1) / len(err) * 100, label=lab)
    ax[2].set_xscale("log"); ax[2].set_xlabel("error"); ax[2].set_ylabel("% of queries below")
    ax[2].legend(); ax[2].grid(alpha=.3)
    fig.suptitle(f"{spec.experiment} {cfg['sequence']}: {spec.out_name} queries")
    fig.tight_layout()
    fig.savefig(out / f"errors_{spec.out_name}.png", dpi=120)
    print(f"[done] per-query errors in {out / f'queries_{spec.out_name}.csv'}, summary written to "
          f"{cfg['evaluation']['results_csv']}")


if __name__ == "__main__":
    main()
