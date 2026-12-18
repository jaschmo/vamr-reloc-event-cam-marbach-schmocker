"""WP2, step 1: reconstruct grayscale images from events with E2VID.

What it does
------------
1. Reads the event stream from <data_dir>/events.h5 in consecutive windows of N events
   (N = width * height * num_events_per_pixel, E2VID's default rule).
2. Runs every window through E2VID: events -> voxel grid (5 time bins) -> recurrent network
   -> image. The network's memory (ConvLSTM state) is carried from window to window, so the
   whole stream has to be processed in order, not only the windows around the queries.
3. For every query frame (query_list.txt from build_map.py) it saves the image of the LAST
   window that ends at or before the query timestamp. The image's own timestamp (time of the
   last event in that window) is written to timestamps.txt; evaluate against the ground truth
   at THAT time, not at the query frame time (they differ by up to one window, ~8 ms).
   Queries before the first complete window or after the last event get no image (skipped,
   reported in the summary); localize_queries.py only uses the images listed in timestamps.txt.

Usage
-----
    python scripts/reconstruct_e2vid.py --config configs/01_peanuts_light.yaml [--preview]

Optional config section (defaults are used if it is missing):
    e2vid:
      repo_dir: ~/rpg_e2vid
      weights: pretrained/E2VID_lightweight.pth.tar   # relative to repo_dir
      num_events_per_pixel: 0.35
      auto_hdr: true

Output (in <output_dir>/e2vid/)
------
    images/<query frame name>.png   one E2VID image per query, same file names as the RGB queries
    images/timestamps.txt           same format as EDS: id t[s] window_duration[ms] num_events filename
    preview.png                     (with --preview) a few E2VID images next to the RGB frames
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch

from common import load_calib, load_config, load_frames

E2VID_DEFAULTS = dict(repo_dir="~/rpg_e2vid", weights="pretrained/E2VID_lightweight.pth.tar",
                      num_events_per_pixel=0.35, auto_hdr=True)


def event_windows(h5_path, n, windows_per_read=50):
    """Yields (events, t_end) for consecutive windows of exactly n events.

    events: float64 array [n x 4] with columns (t [us], x, y, p), the format E2VID expects.
    Reads windows_per_read windows at once from the h5 file (each read decompresses whole chunks,
    so many small reads would be slow).
    """
    with h5py.File(h5_path, "r") as f:
        T, X, Y, P = f["t"], f["x"], f["y"], f["p"]
        total, i = T.shape[0], 0
        while True:
            j = min(i + n * windows_per_read, total)
            num_windows = (j - i) // n            # only full windows
            if num_windows == 0:
                return
            j = i + num_windows * n
            block = np.empty((j - i, 4), dtype=np.float64)   # float64: t in us (~1.6e15) stays exact
            block[:, 0] = T[i:j]
            block[:, 1] = X[i:j]
            block[:, 2] = Y[i:j]
            block[:, 3] = P[i:j]
            for k in range(num_windows):
                w = block[k * n:(k + 1) * n]
                yield w, w[-1, 0]
            i = j


class E2VIDRunner:
    """The grayscale part of E2VID's ImageReconstructor.update_reconstruction, but returning the image."""

    def __init__(self, repo_dir, weights, width, height, auto_hdr):
        sys.path.insert(0, str(repo_dir))   # E2VID is not pip-installable; import it from its folder
        from utils.loading_utils import load_model, get_device
        from utils.inference_utils import (CropParameters, EventPreprocessor, IntensityRescaler,
                                           UnsharpMaskFilter, events_to_voxel_grid_pytorch)
        self.to_voxel = events_to_voxel_grid_pytorch
        self.device = get_device(True)
        self.model = load_model(str(Path(repo_dir) / weights)).to(self.device).eval()
        self.num_bins = self.model.num_bins
        self.width, self.height = width, height

        # same defaults as E2VID's run_reconstruction.py (options/inference_options.py)
        opts = SimpleNamespace(no_normalize=False, hot_pixels_file=None, flip=False,
                               auto_hdr=auto_hdr, auto_hdr_median_filter_size=10, Imin=0.0, Imax=1.0,
                               unsharp_mask_amount=0.3, unsharp_mask_sigma=1.0)
        self.crop = CropParameters(width, height, self.model.num_encoders)   # pad to a size divisible by 2^encoders
        self.preprocess = EventPreprocessor(opts)    # normalizes non-zero voxels to mean 0, std 1
        self.sharpen = UnsharpMaskFilter(opts, device=self.device)
        self.rescale = IntensityRescaler(opts)       # [0,1] -> uint8 (auto_hdr: robust min/max over last frames)
        self.states = None                           # ConvLSTM memory, carried between windows

    @torch.no_grad()
    def __call__(self, events):
        """events [n x 4] (t, x, y, p) -> uint8 image tensor [H x W] (still on the GPU)."""
        voxel = self.to_voxel(events, self.num_bins, self.width, self.height, self.device)   # [bins x H x W]
        voxel = self.preprocess(voxel.unsqueeze(0))                                          # [1 x bins x H x W]
        img, self.states = self.model(self.crop.pad(voxel), self.states)                     # [1 x 1 x H' x W'], in [0,1]
        img = self.rescale(self.sharpen(img))
        c = self.crop
        return img[0, 0, c.iy0:c.iy1, c.ix0:c.ix1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--preview", action="store_true", help="save preview.png (E2VID next to RGB frames)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ecfg = {**E2VID_DEFAULTS, **(cfg.get("e2vid") or {})}
    out = cfg["output_dir"] / "e2vid"
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):       # images of skipped queries must not survive a re-run
        old.unlink()

    # --- queries: names + timestamps, sorted by time --------------------------------------------
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    query_names = (cfg["output_dir"] / "query_list.txt").read_text().split()   # written by build_map.py
    queries = sorted((t_of[q], q) for q in query_names)
    t_query_us = np.array([t for t, _ in queries]) * 1e6        # frames: seconds, events: microseconds

    # --- E2VID ----------------------------------------------------------------------------------
    _, ev_cam, _ = load_calib(cfg["calib_file"])                 # cam1 = event camera
    width, height = ev_cam["width"], ev_cam["height"]
    runner = E2VIDRunner(Path(ecfg["repo_dir"]).expanduser(), ecfg["weights"], width, height,
                         bool(ecfg["auto_hdr"]))
    n = int(width * height * float(ecfg["num_events_per_pixel"]))
    print(f"[e2vid] sensor {width}x{height}, {n} events per window, {len(queries)} queries")

    # Queries after the last event have no event data at all (in EDS the event stream can stop
    # up to ~0.8 s before the last frame); reusing the last image would not test anything new.
    with h5py.File(cfg["data_dir"] / "events.h5", "r") as f:
        t_last_event = float(f["t"][-1])
    no_events = [q for (_, q), tq in zip(queries, t_query_us) if tq > t_last_event]
    queries = [q for q, tq in zip(queries, t_query_us) if tq <= t_last_event]
    t_query_us = t_query_us[t_query_us <= t_last_event]

    # --- run through the stream -----------------------------------------------------------------
    rows, skipped = [], []
    qi = 0
    prev = None            # (image tensor, t_end [us], window duration [ms]) of the last window
    num_windows, t_start, t0_run = 0, None, time.time()
    for events, t_end in event_windows(cfg["data_dir"] / "events.h5", n):
        if t_start is None:
            t_start = events[0, 0]
        # every query before the end of THIS window gets the image of the PREVIOUS window
        while qi < len(queries) and t_query_us[qi] < t_end:
            if prev is None:
                skipped.append(queries[qi][1])      # query before the first complete window
            else:
                rows.append(save(img_dir, queries[qi], prev))
            qi += 1
        if qi == len(queries):
            break
        t_first = events[0, 0]       # read before E2VID: its voxel-grid function overwrites column 0 in place
        img = runner(events)
        prev = (img, t_end, (t_end - t_first) / 1e3)
        num_windows += 1
        if num_windows % 500 == 0:
            print(f"[e2vid] {num_windows} windows, t = {(t_end - t_start) / 1e6:.1f} s, "
                  f"{qi}/{len(queries)} queries saved")
    # queries between the end of the last FULL window and the last event (< one window)
    while qi < len(queries) and prev is not None:
        rows.append(save(img_dir, queries[qi], prev))
        qi += 1

    with open(img_dir / "timestamps.txt", "w") as f:
        f.write("#id timestamp[seconds] window_duration[milliseconds] num_events filename\n")
        for name, t_img, dur in rows:
            f.write(f"{Path(name).stem.split('_')[-1]} {t_img:.6f} {dur:.3f} {n} {name}\n")

    # --- summary --------------------------------------------------------------------------------
    run_s = time.time() - t0_run
    lag_ms = np.array([(t_of[name] - t_img) * 1e3 for name, t_img, _ in rows])
    dur_ms = np.array([d for _, _, d in rows])
    print(f"[e2vid] {num_windows} windows in {run_s:.1f} s ({1e3 * run_s / max(num_windows, 1):.1f} ms per window, "
          f"incl. reading events)")
    print(f"[e2vid] saved {len(rows)} images, skipped {len(skipped)} before the first full window "
          f"{skipped[:3]}, skipped {len(no_events)} after the last event (no events) {no_events}")
    print(f"[e2vid] window duration median {np.median(dur_ms):.1f} ms (min {dur_ms.min():.1f}, max {dur_ms.max():.1f})")
    print(f"[e2vid] query time - image time: median {np.median(lag_ms):.1f} ms, max {lag_ms.max():.1f} ms")
    first = (rows[0][1] - t_start / 1e6) if rows else float("nan")
    print(f"[e2vid] first saved image is {first:.2f} s after the first event "
          f"(E2VID needs some windows to 'fill in' its memory; early queries may look poor)")

    if args.preview and rows:
        make_preview(out / "preview.png", img_dir, cfg["data_dir"] / "images", [r[0] for r in rows])
    print(f"[done] images in {img_dir}")


def save(img_dir, query, prev):
    """Writes the image for one query; returns (name, image time [s], window duration [ms])."""
    (_, name), (img, t_end, dur) = query, prev
    cv2.imwrite(str(img_dir / name), img.cpu().numpy())
    return name, t_end / 1e6, dur


def make_preview(path, e2vid_dir, rgb_dir, names, k=4):
    """Top row: E2VID, bottom row: RGB frame of the same query (grayscale), k queries spread over the sequence."""
    pick = [names[i] for i in np.linspace(len(names) // 10, len(names) - 1, k).astype(int)]
    cols = []
    for name in pick:
        e = cv2.imread(str(e2vid_dir / name), cv2.IMREAD_GRAYSCALE)
        r = cv2.imread(str(rgb_dir / name), cv2.IMREAD_GRAYSCALE)
        r = cv2.resize(r, (e.shape[1], e.shape[0]))
        cols.append(np.vstack([e, r]))
    grid = cv2.resize(np.hstack(cols), None, fx=0.5, fy=0.5)
    cv2.imwrite(str(path), grid)
    print(f"[preview] {path} (top: E2VID, bottom: RGB) for {pick}")


if __name__ == "__main__":
    main()