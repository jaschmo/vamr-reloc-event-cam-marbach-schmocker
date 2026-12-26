"""WP2 baselines: simple event images (no learning) to localize with the same hloc pipeline.

They show how much E2VID's reconstruction is worth: if a plain event frame localizes as well,
the network adds nothing; if it fails, the reconstruction is what makes matching to RGB work.

Representations (one grayscale uint8 image per query, from the event camera, distorted like
the sensor, so the cam1 intrinsics with distortion apply as for E2VID):
  event_frame    signed polarity count per pixel over the window (gray = no events,
                 bright = positive, dark = negative), scaled at the 99th percentile of |count|.
                 Image time = end of the window, as for every event method (one rule; until
                 26.12. it was the mean event time, kept as a sensitivity check in
                 results/time_convention.json).
  time_surface   per pixel the polarity of its LAST event times exp(-(t_end - t_last) / tau),
                 tau = half the window duration (so the oldest events fade to exp(-2) = 0.14).
                 Image time = end of the window.
  highpass       high-pass filtered log intensity from events only (Scheerlinck et al., ACCV 2018,
                 with no frames): L = sum over events of p * exp(-(t_end - t_i) / tau), with the
                 time constant tau = window duration and events from the last 5 tau. Unlike the
                 event frame, an edge that has passed a pixel leaves its intensity step there.
                 Scaled between the 1st and 99th percentile. Image time = end of the window.
                 (The contrast threshold only scales L and cancels in the scaling.)

Window (events.window in the config, or --window), always ENDING at the query frame time, so no
image lags behind its query by up to a window as with E2VID:
  count:<events per pixel>   the last N = width * height * events_per_pixel events
  time:<ms>                  the last <ms> milliseconds
For the time surface and high-pass, the window's duration (measured, for count windows) sets tau.

Usage (from the repository root, after build_map.py):
    python scripts/make_event_images.py --config configs/01_peanuts_light.yaml --kind event_frame
    python scripts/make_event_images.py --config configs/01_peanuts_light.yaml --kind all --window time:20
then localize like E2VID:
    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query event_frame

Output: <output_dir>/<kind>_<window tag>/images/<query frame name>.png + timestamps.txt
(EDS format: id t[s] window_duration[ms] num_events filename), preview.png with --preview.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common import event_window, load_calib, load_config, load_frames, query_name
from event_io import EventFile
from reconstruct_e2vid import make_preview

KINDS = ("event_frame", "time_surface", "highpass")
HIGHPASS_SPAN = 5          # high-pass: use events from the last 5 time constants (exp(-5) < 1 %)


def signed_to_uint8(v, scale):
    """0 -> 128, +-scale -> 255 / 1 (clipped)."""
    return np.clip(128 + 127 * v / max(scale, 1e-9), 0, 255).astype(np.uint8)


def pixel_index(ev, width):
    return ev[:, 2].astype(np.int64) * width + ev[:, 1].astype(np.int64)


def polarity(ev):
    return np.where(ev[:, 3] > 0, 1.0, -1.0)


def event_frame(ev, width, height):
    count = np.bincount(pixel_index(ev, width), weights=polarity(ev), minlength=width * height)
    nz = np.abs(count[count != 0])
    img = signed_to_uint8(count, np.percentile(nz, 99) if len(nz) else 1)
    return img.reshape(height, width), ev[:, 0].mean()


def time_surface(ev, width, height, t_end, tau):
    idx = pixel_index(ev, width)
    # last event per pixel: first occurrence in the time-reversed list
    pix, first_rev = np.unique(idx[::-1], return_index=True)
    last = len(ev) - 1 - first_rev
    ts = np.zeros(width * height)
    ts[pix] = polarity(ev)[last] * np.exp(-(t_end - ev[last, 0]) / tau)
    return signed_to_uint8(ts, 1.0).reshape(height, width), t_end


def highpass(ev, width, height, t_end, tau):
    w = polarity(ev) * np.exp(-(t_end - ev[:, 0]) / tau)
    L = np.bincount(pixel_index(ev, width), weights=w, minlength=width * height)
    lo, hi = np.percentile(L, [1, 99])
    img = np.clip((L - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    return img.reshape(height, width), t_end


def make_image(kind, ef, t_q, window, width, height):
    """Image for the query at t_q [us]: (uint8 image, image time [us], duration [ms], num events)."""
    ev = ef.window_before(t_q, window, width, height)
    if len(ev) == 0:
        return None
    dur = (window["value"] * 1e3 if window["mode"] == "time" else t_q - ev[0, 0])   # [us]
    if kind == "event_frame":
        img, _ = event_frame(ev, width, height)    # returns the mean event time: not used
        t_img = t_q                                # image time = window end, as for all methods
    elif kind == "time_surface":
        img, t_img = time_surface(ev, width, height, t_q, max(dur, 1.0) / 2)
    else:
        tau = max(dur, 1.0)
        ev = ef.window_before(t_q, dict(mode="time", value=HIGHPASS_SPAN * tau / 1e3), width, height)
        img, t_img = highpass(ev, width, height, t_q, tau)
    return img, t_img, dur / 1e3, len(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="per-sequence config, e.g. configs/01_peanuts_light.yaml")
    ap.add_argument("--kind", required=True, choices=KINDS + ("all",))
    ap.add_argument("--window", help="override events.window: count:<events per pixel> or time:<ms>")
    ap.add_argument("--preview", action="store_true", help="save preview.png (images next to RGB frames)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    window = event_window(cfg, args.window)
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    query_names = (cfg["output_dir"] / "query_list.txt").read_text().split()
    queries = sorted((t_of[q], q) for q in query_names)
    _, ev_cam, _ = load_calib(cfg["calib_file"])
    width, height = ev_cam["width"], ev_cam["height"]

    ef = EventFile(cfg["data_dir"] / "events.h5")
    for kind in (KINDS if args.kind == "all" else (args.kind,)):
        out = cfg["output_dir"] / query_name(kind, window)
        img_dir = out / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for old in img_dir.glob("*.png"):       # images of skipped queries must not survive a re-run
            old.unlink()
        rows, skipped = [], []
        for t_s, name in queries:
            t_q = t_s * 1e6
            # outside the event stream (EDS events can stop ~0.8 s before the last frame):
            # skipped, as in reconstruct_e2vid.py
            res = make_image(kind, ef, t_q, window, width, height) if ef.t_first <= t_q <= ef.t_last else None
            if res is None:
                skipped.append(name)
                continue
            img, t_img, dur, n_ev = res
            cv2.imwrite(str(img_dir / name), img)
            rows.append((name, t_img / 1e6, dur, n_ev))
        with open(img_dir / "timestamps.txt", "w") as f:
            f.write("#id timestamp[seconds] window_duration[milliseconds] num_events filename\n")
            for name, t_img, dur, n_ev in rows:
                f.write(f"{Path(name).stem.split('_')[-1]} {t_img:.6f} {dur:.3f} {n_ev} {name}\n")
        dur = np.array([r[2] for r in rows])
        lag = np.array([(t_of[r[0]] - r[1]) * 1e3 for r in rows])
        print(f"[{kind}] window {window['tag']}: {len(rows)} images, skipped {len(skipped)} {skipped}; "
              f"duration median {np.median(dur):.1f} ms ({dur.min():.1f}-{dur.max():.1f}); "
              f"query - image time median {np.median(lag):.2f} ms -> {img_dir}")
        if args.preview and rows:
            make_preview(out / "preview.png", img_dir, cfg["data_dir"] / "images", [r[0] for r in rows],
                         label=kind)
    ef.close()


if __name__ == "__main__":
    main()
