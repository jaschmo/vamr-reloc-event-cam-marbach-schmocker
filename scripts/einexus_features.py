"""WP3, step 1: local features directly from events with EI-Nexus (no image reconstruction).

EI-Nexus (Yi et al., WACV 2025) trains an event extractor whose keypoints and descriptors are
distilled from SuperPoint. Its image side is the original SuperPoint (superpoint_v1), the SAME
weights as our map's hloc `superpoint_aachen` (checked: all 24 tensors identical). So the event
descriptors live in the descriptor space of our map, and the queries can be matched against the
existing map with mutual nearest neighbour; no new map is needed.

Per query frame:
1. Events of the window that ENDS at the query time (past events only; events.window in the
   config or --window). Image time = end of the window: the last event (count windows), the
   window boundary (time windows).
2. Undistort the event coordinates with the event camera calibration (cam1): EI-Nexus was trained
   on rectified events. Undistorted coordinates keep the camera matrix K, so features keep their
   scale; events that fall outside the image after undistortion are dropped.
3. Voxel grid with 16 time bins (EI-Nexus's own function, bilinear in x, y, t, normalized over
   the non-zero voxels), event mask = pixels with at least one event.
4. EI-Nexus event extractor (top 1024 keypoints, NMS radius 4, 4 px border, as trained).
5. Keypoints back to RAW sensor coordinates (re-apply the distortion), so the event camera's
   normal OPENCV calibration applies in localization, exactly as for E2VID.
6. Written into the map's local-feature file (hloc format, names <output_dir-relative folder>/
   images/<frame>.png), where localize_queries.py --query einexus_mnn finds them.

Coordinates: EI-Nexus returns keypoints at pixel index + 0.5; hloc stores them with pixel
centres at integers, so 0.5 is subtracted.

EI-Nexus is GPL-3.0: it is cloned to einexus.repo_dir and imported from there, not copied here.
Only its extractor module and its voxel-grid function are imported (not its package __init__,
which would pull in its training dependencies).

Usage (from the repository root; after build_map.py, and after the E2VID queries were localized,
because their retrieval pairs are reused, see einexus.pairs_from):
    python scripts/einexus_features.py --config configs/01_peanuts_light.yaml [--window count:1]
    VAMR_RUN=jan python scripts/localize_queries.py --config configs/01_peanuts_light.yaml \\
        --query einexus_mnn [--window count:1]

Output: features in <output_dir>/<local features>.h5, and <output_dir>/einexus_mnn_<tag>/images/:
<frame>.png (event frame in raw sensor coordinates with the keypoints drawn, for inspection)
and timestamps.txt (EDS format: id t[s] window_duration[ms] num_events filename).
"""
import argparse
import importlib.util
import sys
import time
import types
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from hloc import extract_features

from common import event_window, load_calib, load_config, load_frames, query_name
from event_io import EventFile

KIND = "einexus_mnn"
EINEXUS_DEFAULTS = dict(repo_dir="~/EI-Nexus_official",
                        checkpoint="checkpoints/MVSEC_EI_SP_MNN_Stage1.pth", num_bins=16, top_k=1024)


def load_einexus(repo, checkpoint, top_k, device):
    """EI-Nexus event extractor with its MVSEC weights, and its voxel-grid function."""
    # register core/ and core/modules/ as bare packages: their __init__ imports the full model
    for name, sub in [("core", "core"), ("core.modules", "core/modules")]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(repo / sub)]
            sys.modules[name] = m
    from core.modules.event_extractors.EventExtractors import VGGExtractor
    spec = importlib.util.spec_from_file_location("einexus_representations",
                                                  repo / "datasets" / "representations.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)

    # settings of configs/model/test/EI_SP_MNN.yaml (event_extractor.vgg)
    ex = VGGExtractor(in_channels=16, feat_channels=128, descriptor_dim=256, nms_radius=4,
                      detection_threshold=1.0, detection_top_k=top_k, remove_borders=4,
                      ordering="yx", descriptor_scale_factor=1.0,
                      learnable_descriptor_scale_factor=False, use_batchnorm=True)
    ck = torch.load(repo / checkpoint, map_location="cpu", weights_only=True)
    prefix = "event_extractor.extractor."
    ex.load_state_dict({k[len(prefix):]: v for k, v in ck.items() if k.startswith(prefix)},
                       strict=True)
    return ex.to(device).eval(), rep.events_to_voxel_grid


class Undistorter:
    """Raw event pixel <-> undistorted pixel (same K), for the event camera's OPENCV model."""

    def __init__(self, cam):
        fx, fy, cx, cy, *dist = cam["params"]
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.dist = np.array(dist, dtype=np.float64)
        self.W, self.H = cam["width"], cam["height"]
        # lookup table for every raw pixel (events have integer coordinates)
        u, v = np.meshgrid(np.arange(self.W), np.arange(self.H))
        raw = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)[:, None]
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)   # iterate to convergence
        if hasattr(cv2, "undistortPointsIter"):                               # OpenCV 4
            und = cv2.undistortPointsIter(raw, self.K, self.dist, None, self.K, crit)
        else:                                                                 # OpenCV 5
            und = cv2.undistortPoints(raw, self.K, self.dist, None, None, self.K, crit)
        self.lut = und[:, 0].reshape(self.H, self.W, 2)

    def undistort_events(self, x, y):
        uv = self.lut[y.astype(np.int64), x.astype(np.int64)]
        return uv[:, 0], uv[:, 1]

    def distort_points(self, pts):
        """Undistorted pixel coordinates (N x 2) -> raw sensor pixel coordinates (N x 2)."""
        if len(pts) == 0:
            return pts
        n = (pts - self.K[:2, 2]) / np.diag(self.K)[:2]
        obj = np.concatenate([n, np.ones((len(n), 1))], 1)
        raw, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
        return raw[:, 0]


def check_undistorter(und):
    """Round trip raw -> undistorted -> raw on interior pixels must be exact to << 0.01 px."""
    u, v = np.meshgrid(np.arange(20, und.W - 20, 37), np.arange(20, und.H - 20, 37))
    raw = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)
    back = und.distort_points(und.lut[v.ravel(), u.ravel()])
    err = np.abs(back - raw).max()
    if err > 1e-3:
        raise RuntimeError(f"undistortion round trip error {err:.4f} px")
    return err


def features_for_window(ev, und, extractor, voxel_fn, num_bins, device):
    """Events [n x 4] (t, x, y, p) -> keypoints (raw px, hloc convention), descriptors, scores."""
    W, H = und.W, und.H
    ux, uy = und.undistort_events(ev[:, 1], ev[:, 2])
    inside = (ux >= 0) & (ux <= W - 1) & (uy >= 0) & (uy <= H - 1)
    ux, uy, t, p = ux[inside], uy[inside], ev[inside, 0], ev[inside, 3]
    voxel = voxel_fn(dict(x=ux, y=uy, t=t.astype(np.float64), p=p.astype(np.float64)),
                     (num_bins, H, W))
    mask = np.zeros((H, W), bool)
    mask[np.round(uy).astype(int), np.round(ux).astype(int)] = True
    with torch.no_grad():
        out = extractor(voxel[None].to(device), torch.from_numpy(mask)[None, None].to(device))
    pos = out["sparse_positions"][0].cpu().numpy()         # (y, x, prob), pixel index + 0.5
    desc = out["sparse_descriptors"][0].cpu().numpy()      # N x 256, unit length
    kp_und = pos[:, [1, 0]] - 0.5                          # x, y with pixel centres at integers
    kp = und.distort_points(kp_und)
    ok = (kp[:, 0] >= 0) & (kp[:, 0] <= W - 1) & (kp[:, 1] >= 0) & (kp[:, 1] <= H - 1)
    return kp[ok].astype(np.float32), desc[ok].astype(np.float32), pos[ok, 2].astype(np.float32)


def draw(ev, kp, W, H):
    """Signed event frame in raw sensor coordinates with the keypoints, for inspection."""
    s = np.bincount(ev[:, 2].astype(np.int64) * W + ev[:, 1].astype(np.int64),
                    weights=np.where(ev[:, 3] > 0, 1.0, -1.0), minlength=W * H).reshape(H, W)
    nz = np.abs(s[s != 0])
    scale = np.percentile(nz, 99) if len(nz) else 1.0
    img = np.clip(128 + 127 * s / scale, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y in np.round(kp).astype(int):
        cv2.circle(img, (int(x), int(y)), 2, (0, 200, 0), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--window", help="override events.window: count:<events per pixel> or time:<ms>")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ecfg = {**EINEXUS_DEFAULTS, **(cfg.get("einexus") or {})}
    window = event_window(cfg, args.window)
    out = cfg["output_dir"]
    qdir = out / query_name(KIND, window)
    img_dir = qdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()

    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    queries = sorted((t_of[q], q) for q in (out / "query_list.txt").read_text().split())
    _, ev_cam, _ = load_calib(cfg["calib_file"])
    und = Undistorter(ev_cam)
    print(f"[einexus] undistortion round trip max error {check_undistorter(und):.2e} px")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    repo = Path(ecfg["repo_dir"]).expanduser()
    extractor, voxel_fn = load_einexus(repo, ecfg["checkpoint"], int(ecfg["top_k"]), device)
    feats_path = out / (extract_features.confs[cfg["features"]["local"]]["output"] + ".h5")
    if not feats_path.exists():
        raise FileNotFoundError(f"{feats_path}: run build_map.py first (map features)")
    print(f"[einexus] {ecfg['checkpoint']} on {device}, window {window['tag']}, "
          f"{len(queries)} queries -> {feats_path.name}")

    ef = EventFile(cfg["data_dir"] / "events.h5")
    rows, skipped, n_kp, t0 = [], [], [], time.time()
    with h5py.File(feats_path, "a") as fh:
        for t_s, frame in queries:
            t_q = t_s * 1e6
            if not ef.t_first <= t_q <= ef.t_last:      # no events (EDS events stop before the frames)
                skipped.append(frame)
                continue
            ev = ef.window_before(t_q, window, und.W, und.H)
            if len(ev) < 1000:
                skipped.append(frame)
                continue
            kp, desc, scores = features_for_window(ev, und, extractor, voxel_fn,
                                                   int(ecfg["num_bins"]), device)
            name = str((img_dir / frame).relative_to(out))     # hloc name, as for E2VID
            if name in fh:
                del fh[name]
            g = fh.create_group(name)
            g.create_dataset("keypoints", data=kp)
            g.create_dataset("descriptors", data=desc.T)         # hloc: D x N
            g.create_dataset("scores", data=scores)
            g.create_dataset("image_size", data=np.array([und.W, und.H]))
            cv2.imwrite(str(img_dir / frame), draw(ev, kp, und.W, und.H))
            # window end = image time: the last event for count windows (as for every event method;
            # differs from t_q only in a gap of the event stream), the boundary t_q for time windows
            t_end = t_q if window["mode"] == "time" else ev[-1, 0]
            dur = (window["value"] if window["mode"] == "time" else (t_end - ev[0, 0]) / 1e3)
            rows.append((frame, t_end / 1e6, dur, len(ev)))
            n_kp.append(len(kp))
    ef.close()

    with open(img_dir / "timestamps.txt", "w") as f:
        f.write("#id timestamp[seconds] window_duration[milliseconds] num_events filename\n")
        for frame, t_img, dur, n_ev in rows:
            f.write(f"{Path(frame).stem.split('_')[-1]} {t_img:.6f} {dur:.3f} {n_ev} {frame}\n")
    dur = np.array([r[2] for r in rows])
    print(f"[einexus] {len(rows)} queries in {time.time() - t0:.0f} s, skipped {len(skipped)} {skipped}; "
          f"keypoints median {np.median(n_kp):.0f} (min {min(n_kp)}); window median {np.median(dur):.1f} ms")
    print(f"[done] features in {feats_path}, inspection images in {img_dir}")


if __name__ == "__main__":
    main()
