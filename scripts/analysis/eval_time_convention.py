"""Does the image-time convention change the ranking of the query types? (no new localization)

The methods take the ground truth at different times (the time the image "represents"):
  RGB frames    frame timestamp
  E2VID         last event of its window (the window ends up to one window BEFORE the query)
  event frame   MEAN timestamp of its events (its window ends at the query time t_q)
  time surface, high-pass, EI-Nexus   t_q (= end of their window)
The estimated poses stay as they are; only the GT time changes:
  current  the convention above (as in results.csv)
  (a) end  GT at the end of each method's window: changes only the event frame (mean -> t_q);
           E2VID's image time already is its window end, the frames have no window
  (b) best GT at image time + dt, dt in -30..+30 ms (0.5 ms), the dt that minimizes the method's
           median position error per sequence. FITTED ON THE GROUND TRUTH: a diagnostic only
           (how much the convention could matter at most), not a result.
Per sequence, on the queries common to all types (failed = infinitely wrong): median position /
rotation error and recall at 2 cm / 1 deg, raw and after removing the run's mean offset (2-fold CV
of analyze_bias.py), and the ranking of the types by each measure.

Analysis only. Usage (from the repository root):
    python scripts/analysis/eval_time_convention.py
Output: results/time_convention.{json,csv}
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_bias import cv_bias_correction, load_queries, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_config,
                    load_frames, pose_errors)
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
TYPES = {"RGB frames": ("frames", "frames"), "E2VID": ("e2vid", "e2vid_n0.35"),
         "event frame": ("event_frame", "event_frame_n0.35"), "time surface": ("time_surface", "time_surface_n0.35"),
         "high-pass": ("highpass", "highpass_n0.35"), "EI-Nexus": ("einexus_mnn", "einexus_mnn_n0.35")}
DT_MS = np.arange(-30, 30.01, 0.5)


def evaluate(T_est, T_gt, good_from):
    """Raw and offset-removed errors (offset estimated on the good queries of the raw errors)."""
    te, re = pose_errors(T_est, T_gt)
    good = (te < 0.05) & (re < 2) if good_from is None else good_from
    te2, re2 = pose_errors(cv_bias_correction(T_est, T_gt, good, True), T_gt)
    return te * 100, re, te2 * 100, re2


def stats(frames_all, frames_ok, te, re, te2, re2):
    """Over all common queries; queries not successfully localized count as infinitely wrong."""
    s = pd.DataFrame(dict(t=te, r=re, t2=te2, r2=re2), index=frames_ok).reindex(frames_all).fillna(np.inf)
    return dict(median_t_cm=float(np.median(s.t)), median_r_deg=float(np.median(s.r)),
                recall_2cm_1deg=100 * float(np.mean((s.t < 2) & (s.r < 1))),
                off_median_t_cm=float(np.median(s.t2)),
                off_recall_2cm_1deg=100 * float(np.mean((s.t2 < 2) & (s.r2 < 1))))


def main():
    rows, report = [], dict(dt_ms_range=[float(DT_MS[0]), float(DT_MS[-1])], sequences={})
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        names, times = load_frames(cfg["data_dir"])
        t_of = dict(zip(names, times))
        gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
        qf = (out / "query_list.txt").read_text().split()
        loaded = {}
        for lab, (kind, name) in TYPES.items():
            spec = query_spec(kind, cfg, qf, t_of, T_body_rgb, event_window(cfg))
            all_df = pd.read_csv(out / f"queries_{name}.csv")
            df, T_est, _ = load_queries(name, out, s, R_a, t_a)
            loaded[lab] = (spec, all_df, df, T_est)
        common = sorted(set.intersection(*(set(v[1].frame) for v in loaded.values())))
        report["sequences"][seq] = dict(n_common=len(common), types={})
        for lab, (spec, all_df, df, T_est) in loaded.items():
            df = df[df.frame.isin(common)]
            T = T_est[df.index.to_numpy()]
            t_img = df.image_time_s.to_numpy()
            t_end = df.query_time_s.to_numpy() if lab == "event frame" else t_img
            res = {}
            for conv, t in (("current", t_img), ("end", t_end)):
                ok = gt.valid(t)
                te, re, te2, re2 = evaluate(T[ok], gt_camera_poses(gt, t[ok], spec.T_body_cam), None)
                res[conv] = stats(common, list(df.frame[ok]), te, re, te2, re2)
            # (b) best shift relative to the window end, by the median position error
            meds = []
            for dt in DT_MS / 1e3:
                ok = gt.valid(t_end + dt)
                te, _ = pose_errors(T[ok], gt_camera_poses(gt, t_end[ok] + dt, spec.T_body_cam))
                meds.append(np.median(te) if ok.all() else np.inf)
            dt_best = float(DT_MS[int(np.argmin(meds))])
            t = t_end + dt_best / 1e3
            te, re, te2, re2 = evaluate(T, gt_camera_poses(gt, t, spec.T_body_cam), None)
            res["best"] = dict(stats(common, list(df.frame), te, re, te2, re2), dt_ms=dt_best)
            res["mean_end_minus_current_ms"] = float(np.mean(t_end - t_img) * 1e3)
            report["sequences"][seq]["types"][lab] = res
            for conv in ("current", "end", "best"):
                rows.append(dict(sequence=seq, type=lab, convention=conv, **res[conv]))
    df = pd.DataFrame(rows)
    df.to_csv("results/time_convention.csv", index=False)

    # rankings per sequence and measure, and whether they change
    changes = []
    for seq in SEQUENCES:
        print(f"\n=== {seq} ({report['sequences'][seq]['n_common']} common queries)")
        d = df[df.sequence == seq]
        print(d.pivot_table(index="type", columns="convention",
                            values=["median_t_cm", "recall_2cm_1deg", "off_recall_2cm_1deg"], sort=False)
              .reindex(list(TYPES)).round(2).to_string())
        print("  best dt [ms]:", {lab: r["best"]["dt_ms"] for lab, r in report["sequences"][seq]["types"].items()},
              " event frame end - mean time:", round(report["sequences"][seq]["types"]["event frame"]["mean_end_minus_current_ms"], 2), "ms")
        for measure, asc in (("recall_2cm_1deg", False), ("median_t_cm", True), ("off_recall_2cm_1deg", False)):
            rank = {}
            for conv in ("current", "end", "best"):
                x = d[(d.convention == conv) & (d.type != "RGB frames")].set_index("type")[measure]
                rank[conv] = list(x.sort_values(ascending=asc).index)
            ch = {c: rank[c] != rank["current"] for c in ("end", "best")}
            changes.append(dict(sequence=seq, measure=measure, **{f"rank_{c}": rank[c] for c in rank},
                                changed_end=ch["end"], changed_best=ch["best"]))
            print(f"  ranking by {measure}: current {rank['current']}"
                  + ("" if not ch["end"] else f"\n      (a) end  {rank['end']}")
                  + ("" if not ch["best"] else f"\n      (b) best {rank['best']}"))
    report["ranking"] = changes
    Path("results/time_convention.json").write_text(json.dumps(report, indent=2, default=to_json))
    print("\n[done] results/time_convention.{json,csv}  ((b) is fitted on the GT: diagnostic only)")


if __name__ == "__main__":
    main()
