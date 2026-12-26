"""Figure: two example queries (easy, hard), each as RGB frame, E2VID, event frame and EI-Nexus,
with the PnP inlier matches to the SAME map image.

Selection (deterministic, from the per-query CSVs of the four methods on one sequence):
  easy  all four methods localized with < 1 cm and < 1 deg; the query whose SMALLEST inlier count
        over the four methods is largest
  hard  the RGB frame is accurate (< 2 cm, < 1 deg); the query with the largest median position
        error over the three event methods (a failed method counts as infinitely wrong)
Map image per query: the map image in which the most inliers are observed, maximizing the
smallest count over the four methods (so every panel shows lines), ties broken by the total.
Inlier lines: query keypoint of a PnP inlier -> its 3D point -> that point's observation in the
map image (from the SfM model's tracks). EI-Nexus panel: its inspection image (event frame in
raw sensor coordinates) with all its keypoints in green.

Usage (from the repository root, after localizing frames, e2vid, event_frame, einexus_mnn):
    python scripts/report/figure_examples.py --config configs/01_peanuts_light.yaml
Output: results/figures/<seq>_examples.jpg and the caption in results/figures/<seq>_examples.txt
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
import pickle
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycolmap

from common import event_window, load_config, query_name

METHODS = [("frames", "RGB frame"), ("e2vid", "E2VID"), ("event_frame", "event frame"),
           ("einexus_mnn", "EI-Nexus")]
EVENT = ["e2vid", "event_frame", "einexus_mnn"]


def load(out, kind, window):
    name = query_name(kind, window)
    df = pd.read_csv(out / f"queries_{name}.csv").set_index("frame")
    with open(out / f"results_{name}.txt_logs.pkl", "rb") as f:
        logs = pickle.load(f)["loc"]
    return name, df, logs


def pick_queries(d):
    frames = d["frames"][1].index
    common = [f for f in frames if all(f in d[k][1].index for k, _ in METHODS)]
    t = pd.DataFrame({k: d[k][1].loc[common, "t_err_cm"].where(d[k][1].loc[common, "success"] == 1, np.inf)
                      for k, _ in METHODS})
    r = pd.DataFrame({k: d[k][1].loc[common, "r_err_deg"].where(d[k][1].loc[common, "success"] == 1, np.inf)
                      for k, _ in METHODS})
    inl = pd.DataFrame({k: d[k][1].loc[common, "num_inliers"] for k, _ in METHODS})
    easy_ok = (t < 1).all(1) & (r < 1).all(1)
    easy = inl[easy_ok].min(1).idxmax()
    hard_ok = (t["frames"] < 2) & (r["frames"] < 1)
    hard = t.loc[hard_ok, EVENT].median(1).idxmax()
    return easy, hard, t, r, inl


def inlier_obs(rec, log):
    """PnP inliers of one query: list of (query keypoint xy, 3D point id)."""
    ret = log.get("PnP_ret")
    if ret is None:
        return []
    mask = np.asarray(ret["inlier_mask"])
    kq = np.asarray(log["keypoints_query"])[mask] - 0.5       # hloc logs COLMAP coords (+0.5)
    ids = np.asarray(log["points3D_ids"])[mask]
    return list(zip(kq, ids))


def best_map_image(rec, obs_per_method):
    counts = {}
    for m, obs in obs_per_method.items():
        for _, j in obs:
            for el in rec.points3D[int(j)].track.elements:
                counts.setdefault(el.image_id, dict.fromkeys(obs_per_method, 0))[m] += 1
    return max(counts, key=lambda i: (min(counts[i].values()), sum(counts[i].values()))), counts


def panel(rec, img_id, qimg, obs, map_img, color):
    """Query image | map image with lines for the inliers observed in the map image."""
    im = rec.images[img_id]
    lines = []
    for kq, j in obs:
        for el in rec.points3D[int(j)].track.elements:
            if el.image_id == img_id:
                lines.append((kq, np.asarray(im.points2D[el.point2D_idx].xy) - 0.5))
    if qimg.ndim == 2:
        qimg = cv2.cvtColor(qimg, cv2.COLOR_GRAY2BGR)
    canvas = np.hstack([qimg, map_img])
    W = qimg.shape[1]
    rng = np.random.default_rng(0)
    for kq, km in lines[:: max(1, len(lines) // 60)]:          # at most ~60 lines for readability
        c = tuple(int(x) for x in rng.integers(60, 255, 3))
        cv2.line(canvas, tuple(np.round(kq).astype(int)), (int(round(km[0])) + W, int(round(km[1]))), c, 1,
                 cv2.LINE_AA)
        cv2.circle(canvas, tuple(np.round(kq).astype(int)), 3, color, -1)
        cv2.circle(canvas, (int(round(km[0])) + W, int(round(km[1]))), 3, color, -1)
    return canvas, len(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg["output_dir"]
    window = event_window(cfg)
    rec = pycolmap.Reconstruction(out / "sfm")
    d = {k: load(out, k, window) for k, _ in METHODS}
    easy, hard, t, r, inl = pick_queries(d)
    print("[candidates] hard (RGB frame < 2 cm / 1 deg, largest median event error):")
    hard_ok = (t["frames"] < 2) & (r["frames"] < 1)
    print(t.loc[hard_ok].assign(event_median=t.loc[hard_ok, EVENT].median(1))
          .sort_values("event_median", ascending=False).head(5).round(2).to_string())
    print(f"[pick] easy {easy}, hard {hard}")

    rows = []
    for label, frame in (("easy", easy), ("hard", hard)):
        obs = {k: inlier_obs(rec, d[k][2].get(d[k][1].loc[frame, "name"], {})) for k, _ in METHODS}
        img_id, counts = best_map_image(rec, obs)
        map_name = rec.images[img_id].name
        map_img = cv2.imread(str(cfg["data_dir"] / "images" / map_name))
        cells = []
        for k, title in METHODS:
            if k == "frames":
                q = cv2.imread(str(cfg["data_dir"] / "images" / frame))
            else:
                q = cv2.imread(str(out / query_name(k, window) / "images" / frame))
            canvas, n_lines = panel(rec, img_id, q, obs[k], map_img, (0, 0, 255))
            te, re_ = t.loc[frame, k], r.loc[frame, k]
            err = "failed" if not np.isfinite(te) else f"{te:.2f} cm / {re_:.2f} deg"
            cells.append((canvas, f"{title}: {err}, {inl.loc[frame, k]} inliers ({n_lines} in this map image)"))
        rows.append((label, frame, map_name, cells))

    fig, axes = plt.subplots(4, 2, figsize=(16, 13.5))
    for c, (label, frame, map_name, cells) in enumerate(rows):
        for r_, (canvas, title) in enumerate(cells):
            ax = axes[r_, c]
            ax.imshow(cv2.cvtColor(cv2.resize(canvas, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        axes[0, c].set_title(f"{label.upper()} query {frame} -> map image {map_name}\n" + axes[0, c].get_title(),
                             fontsize=10)
    caption = (f"Example queries of {cfg['sequence']} (window {window['tag']}). Left in each panel: the query "
               f"(RGB frame from cam0; E2VID, event frame and EI-Nexus from the event camera cam1, raw sensor "
               f"coordinates; EI-Nexus: event frame with its 1024 keypoints in green). Right: the same map "
               f"image for all four methods. Lines: PnP inliers whose 3D point is observed in that map image "
               f"(at most ~60 drawn). Selection rule: EASY = all four methods localized with < 1 cm and < 1 deg, "
               f"the query whose smallest inlier count over the four methods is largest; HARD = the RGB frame "
               f"is accurate (< 2 cm, < 1 deg) and the median position error over the three event methods is "
               f"largest (a failed method counts as infinitely wrong). Map image: the one in which the most "
               f"inliers are observed, maximizing the smallest count over the four methods.")
    fig.text(0.01, 0.005, caption, wrap=True, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = Path("results/figures") / f"{cfg['sequence']}_examples.jpg"   # JPEG: photo-like, < 1 MB
    fig.savefig(path, dpi=80, pil_kwargs={"quality": 85})
    path.with_suffix(".txt").write_text(caption + "\n")
    print(f"[done] {path} ({path.stat().st_size / 1e6:.2f} MB), caption in {path.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
