"""Paired comparisons of query variants on the same queries: matchers and EI-Nexus windows.

Study "matchers": {E2VID, event frame, EI-Nexus} x {NN-mutual, LightGlue}, window n0.35, ALL with the
retrieval pairs of E2VID, so only the features and the matcher differ (made with
localize_queries.py --matcher / --pairs-from). Keypoint control: E2VID and event frame also with
only their top 1024 query keypoints by score, as many as EI-Nexus keeps (--max-query-keypoints).
E2VID + LightGlue is the default E2VID run (its own pairs ARE the E2VID pairs); EI-Nexus + NN-mutual
is the default EI-Nexus run.
Study "einexus_window": EI-Nexus (NN-mutual, E2VID pairs) with count:0.35 vs count:1.4.
Study "einexus_pairs": EI-Nexus (NN-mutual, n0.35) with the retrieval pairs of E2VID vs. those of the
event frame (NetVLAD on the event frame): does EI-Nexus need an image reconstruction at all?

Per sequence and variant, on the queries common to all variants of the study:
  raw             median position / rotation error, recall at 2 cm / 1 deg and 5 cm / 2 deg
  offset removed  the same after removing the run's own mean camera-frame offset (rotation and
                  position) with the 2-fold cross-validation of analyze_bias.py (even / odd
                  queries; the offset of one fold is estimated on its good queries and applied to
                  the other fold). On 08 and 09 the forward offset decides whether a query passes
                  2 cm, so the raw recall mostly compares offsets; this compares the rest.
  inliers         median PnP inliers and inlier ratio (inliers / 2D-3D correspondences)
Paired tests between two variants: exact McNemar test on pass/fail at 2 cm / 1 deg (raw and
offset removed). CAVEAT: neighbouring queries are 133 ms apart and not independent, so these
p-values are too optimistic. Block check: the longest block of consecutive queries (in time) that
all favour the winner is removed and the test repeated; a difference is only called CLEAR if
p < 0.05 with and without that block.

Analysis only. Usage (from the repository root):
    python scripts/analysis/compare_variants.py
Output: results/variant_comparison.json, results/variant_comparison.csv,
        results/figures/matcher_comparison.png
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analyze_bias import cv_bias_correction, load_queries, to_json
from common import (GroundTruth, event_window, gt_camera_poses, load_alignment, load_config,
                    load_frames, pose_errors)
from localize_queries import query_spec

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
# variant label -> (query kind, window, output name)
MATCHERS = {
    "E2VID + LightGlue": ("e2vid", "count:0.35", "e2vid_n0.35"),
    "E2VID + NN-mutual": ("e2vid", "count:0.35", "e2vid_n0.35_m-nn_p-e2vid_n0.35"),
    "event frame + LightGlue": ("event_frame", "count:0.35", "event_frame_n0.35_p-e2vid_n0.35"),
    "event frame + NN-mutual": ("event_frame", "count:0.35", "event_frame_n0.35_m-nn_p-e2vid_n0.35"),
    "EI-Nexus + LightGlue": ("einexus_mnn", "count:0.35", "einexus_mnn_n0.35_m-lg"),
    "EI-Nexus + NN-mutual": ("einexus_mnn", "count:0.35", "einexus_mnn_n0.35"),
    # keypoint control: SuperPoint keeps up to 4096 query keypoints, EI-Nexus 1024; these use only
    # the top 1024 by score (localize_queries.py --max-query-keypoints 1024)
    "E2VID (top 1024) + LightGlue": ("e2vid", "count:0.35", "e2vid_n0.35_p-e2vid_n0.35_k1024"),
    "E2VID (top 1024) + NN-mutual": ("e2vid", "count:0.35", "e2vid_n0.35_m-nn_p-e2vid_n0.35_k1024"),
    "event frame (top 1024) + LightGlue": ("event_frame", "count:0.35", "event_frame_n0.35_p-e2vid_n0.35_k1024"),
    "event frame (top 1024) + NN-mutual": ("event_frame", "count:0.35", "event_frame_n0.35_m-nn_p-e2vid_n0.35_k1024"),
}
MATCHER_PAIRS = [("E2VID + LightGlue", "E2VID + NN-mutual"),
                 ("event frame + LightGlue", "event frame + NN-mutual"),
                 ("EI-Nexus + LightGlue", "EI-Nexus + NN-mutual"),
                 ("EI-Nexus + LightGlue", "E2VID + LightGlue"),
                 ("EI-Nexus + NN-mutual", "E2VID + NN-mutual"),
                 ("EI-Nexus + LightGlue", "event frame + LightGlue"),
                 # keypoint control: same features with all vs. the top 1024 keypoints ...
                 ("E2VID (top 1024) + LightGlue", "E2VID + LightGlue"),
                 ("E2VID (top 1024) + NN-mutual", "E2VID + NN-mutual"),
                 ("event frame (top 1024) + LightGlue", "event frame + LightGlue"),
                 ("event frame (top 1024) + NN-mutual", "event frame + NN-mutual"),
                 # ... and EI-Nexus against them at the SAME number of keypoints
                 ("EI-Nexus + LightGlue", "E2VID (top 1024) + LightGlue"),
                 ("EI-Nexus + NN-mutual", "E2VID (top 1024) + NN-mutual"),
                 ("EI-Nexus + LightGlue", "event frame (top 1024) + LightGlue"),
                 ("EI-Nexus + NN-mutual", "event frame (top 1024) + NN-mutual")]
WINDOWS = {"EI-Nexus n0.35": ("einexus_mnn", "count:0.35", "einexus_mnn_n0.35"),
           "EI-Nexus n1.4": ("einexus_mnn", "count:1.4", "einexus_mnn_n1.4")}
WINDOW_PAIRS = [("EI-Nexus n1.4", "EI-Nexus n0.35")]
# retrieval without any image reconstruction: EI-Nexus with the event frame's NetVLAD pairs
EIN_PAIRS = {"EI-Nexus, E2VID pairs": ("einexus_mnn", "count:0.35", "einexus_mnn_n0.35"),
             "EI-Nexus, event frame pairs": ("einexus_mnn", "count:0.35", "einexus_mnn_n0.35_p-event_frame_n0.35")}
EIN_PAIRS_TESTS = [("EI-Nexus, event frame pairs", "EI-Nexus, E2VID pairs")]


def load_variant(cfg, kind, win, out_name):
    """Per frame: raw and offset-removed errors, pass flags, inliers. None if not run."""
    out = cfg["output_dir"]
    if not (out / f"queries_{out_name}.csv").exists():
        return None
    names, times = load_frames(cfg["data_dir"])
    s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
    spec = query_spec(kind, cfg, (out / "query_list.txt").read_text().split(), dict(zip(names, times)),
                      T_body_rgb, event_window(cfg, win))
    all_df = pd.read_csv(out / f"queries_{out_name}.csv")
    df, T_est, logs = load_queries(out_name, out, s, R_a, t_a)       # successful queries only
    gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
    T_gt = gt_camera_poses(gt, df.image_time_s.to_numpy(), spec.T_body_cam)
    dt_max, dr_max = cfg["evaluation"]["thresholds"][1]
    good = ((df.t_err_cm < dt_max * 100) & (df.r_err_deg < dr_max)).to_numpy()
    te, re = pose_errors(cv_bias_correction(T_est, T_gt, good, True), T_gt)
    corr = pd.DataFrame({"frame": df.frame, "t_off_cm": te * 100, "r_off_deg": re})
    inl = pd.DataFrame({"frame": df.frame,
                        "inlier_ratio": [logs[n]["PnP_ret"]["num_inliers"] / max(len(logs[n]["points3D_ids"]), 1)
                                         for n in df.name]})
    v = all_df.merge(corr, on="frame", how="left").merge(inl, on="frame", how="left")
    fail = v.success == 0
    for c in ("t_err_cm", "t_off_cm"):
        v.loc[fail, c] = np.inf
    for c in ("r_err_deg", "r_off_deg"):
        v.loc[fail, c] = np.inf
    v["pass_raw"] = (v.t_err_cm < 2) & (v.r_err_deg < 1)
    v["pass_off"] = (v.t_off_cm < 2) & (v.r_off_deg < 1)
    v["idx"] = [int(Path(f).stem.split("_")[-1]) for f in v.frame]
    return v.set_index("frame")


def summarize(v):
    return dict(n=len(v), median_t_cm=float(np.median(v.t_err_cm)), median_r_deg=float(np.median(v.r_err_deg)),
                recall_2cm_1deg=100 * float(v.pass_raw.mean()),
                recall_5cm_2deg=100 * float(((v.t_err_cm < 5) & (v.r_err_deg < 2)).mean()),
                off_median_t_cm=float(np.median(v.t_off_cm)), off_median_r_deg=float(np.median(v.r_off_deg)),
                off_recall_2cm_1deg=100 * float(v.pass_off.mean()),
                median_inliers=float(np.median(v.num_inliers)),
                median_inlier_ratio=float(np.nanmedian(v.inlier_ratio)))


def mcnemar(a, b, order):
    """Exact McNemar on paired pass flags a, b (Series on the same frames, sorted by time).

    Returns winner, counts, p, and p after removing the longest block of consecutive queries
    that all favour the winner.
    """
    a, b = a.loc[order].to_numpy(), b.loc[order].to_numpy()
    n_ab, n_ba = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(n_ab, n_ab + n_ba, 0.5).pvalue if n_ab + n_ba else 1.0
    fav = (a & ~b) if n_ab >= n_ba else (~a & b)
    best, run, end = 0, 0, -1
    for i, f in enumerate(fav):
        run = run + 1 if f else 0
        if run > best:
            best, end = run, i
    keep = np.ones(len(a), bool)
    if best:
        keep[end - best + 1:end + 1] = False
    a2, b2 = a[keep], b[keep]
    m_ab, m_ba = int(np.sum(a2 & ~b2)), int(np.sum(~a2 & b2))
    p2 = binomtest(m_ab, m_ab + m_ba, 0.5).pvalue if m_ab + m_ba else 1.0
    clear = p < 0.05 and p2 < 0.05 and (m_ab - m_ba) * (n_ab - n_ba) > 0
    return dict(first_only=n_ab, second_only=n_ba, p=p, longest_block=best,
                p_without_block=p2, clear=bool(clear),
                better="first" if n_ab > n_ba else ("second" if n_ba > n_ab else "tie"))


def study(name, variants, pairs, sequences):
    print(f"\n######## {name}")
    res, rows = {}, []
    for seq in sequences:
        cfg = load_config(f"configs/{seq}.yaml")
        vs = {lab: load_variant(cfg, *spec) for lab, spec in variants.items()}
        vs = {k: v for k, v in vs.items() if v is not None}
        if len(vs) < 2:
            continue
        common = sorted(set.intersection(*(set(v.index) for v in vs.values())),
                        key=lambda f: int(Path(f).stem.split("_")[-1]))
        vs = {k: v.loc[common] for k, v in vs.items()}
        res[seq] = dict(n_common=len(common), variants={}, tests={})
        print(f"\n== {seq} ({len(common)} common queries)")
        print(f"  {'variant':<25} {'median raw':>17} {'2cm/1deg':>9} {'5cm/2deg':>9} | {'median offset-rem.':>19} "
              f"{'2cm/1deg':>9} | {'inliers':>8} {'ratio':>6}")
        for lab, v in vs.items():
            sm = summarize(v)
            res[seq]["variants"][lab] = sm
            rows.append(dict(study=name, sequence=seq, variant=lab, **sm))
            print(f"  {lab:<25} {sm['median_t_cm']:6.2f} cm {sm['median_r_deg']:5.2f}° {sm['recall_2cm_1deg']:8.1f}% "
                  f"{sm['recall_5cm_2deg']:8.1f}% | {sm['off_median_t_cm']:7.2f} cm {sm['off_median_r_deg']:5.2f}° "
                  f"{sm['off_recall_2cm_1deg']:8.1f}% | {sm['median_inliers']:8.0f} {sm['median_inlier_ratio']:6.2f}")
        for a, b in pairs:
            if a not in vs or b not in vs:
                continue
            t_raw = mcnemar(vs[a].pass_raw, vs[b].pass_raw, common)
            t_off = mcnemar(vs[a].pass_off, vs[b].pass_off, common)
            res[seq]["tests"][f"{a} vs {b}"] = dict(raw=t_raw, offset_removed=t_off)
            f = lambda t: (f"{t['first_only']}:{t['second_only']} p={t['p']:.3g} (without block of "
                           f"{t['longest_block']}: p={t['p_without_block']:.3g}) {'CLEAR' if t['clear'] else 'not clear'}")
            print(f"  {a} vs {b}:\n      raw  {f(t_raw)}\n      off. {f(t_off)}")
    return res, rows


def main():
    res_m, rows_m = study("matchers", MATCHERS, MATCHER_PAIRS, SEQUENCES)
    res_w, rows_w = study("einexus_window", WINDOWS, WINDOW_PAIRS, SEQUENCES)
    res_p, rows_p = study("einexus_pairs", EIN_PAIRS, EIN_PAIRS_TESTS, SEQUENCES)
    # window durations of EI-Nexus per sequence (timestamps.txt of the feature run)
    durations = {}
    for seq in SEQUENCES:
        out = load_config(f"configs/{seq}.yaml")["output_dir"]
        for tag in ("n0.35", "n1.4"):
            p = out / f"einexus_mnn_{tag}" / "images" / "timestamps.txt"
            if p.exists():
                d = [float(l.split()[2]) for l in open(p) if not l.startswith("#")]
                durations.setdefault(seq, {})[tag] = float(np.median(d))
    print(f"\nEI-Nexus window duration (median ms): {durations}")
    note = ("McNemar p-values are too optimistic: neighbouring queries are 133 ms apart and not "
            "independent. CLEAR = p < 0.05 with and without the longest block of consecutive queries "
            "favouring the winner.")
    Path("results/variant_comparison.json").write_text(json.dumps(
        dict(matchers=res_m, einexus_window=res_w, einexus_pairs=res_p, einexus_window_ms=durations, note=note),
        indent=2, default=to_json))
    pd.DataFrame(rows_m + rows_w + rows_p).to_csv("results/variant_comparison.csv", index=False)

    # figure: recall at 2 cm / 1 deg, raw and offset removed, per sequence and matcher variant
    fig, axes = plt.subplots(1, len(res_m), figsize=(6.5 * len(res_m), 5), sharey=True)
    labs = list(MATCHERS)
    colors = ["tab:blue", "tab:cyan", "tab:green", "lightgreen", "tab:red", "salmon",
              "navy", "lightsteelblue", "darkgreen", "palegreen"]
    for ax, (seq, r) in zip(np.atleast_1d(axes), res_m.items()):
        x = np.arange(len(labs))
        raw = [r["variants"].get(l, {}).get("recall_2cm_1deg", np.nan) for l in labs]
        off = [r["variants"].get(l, {}).get("off_recall_2cm_1deg", np.nan) for l in labs]
        ax.bar(x - 0.2, raw, 0.4, color=colors, edgecolor="k", label="raw")
        ax.bar(x + 0.2, off, 0.4, color=colors, edgecolor="k", hatch="//", alpha=.6, label="offset removed")
        ax.set_xticks(x, [l.replace(" + ", "\n").replace(" (top 1024)", "\ntop1024") for l in labs],
                      fontsize=6)
        ax.set_title(f"{seq} ({r['n_common']} queries)", fontsize=9); ax.grid(alpha=.3, axis="y")
    np.atleast_1d(axes)[0].set_ylabel("recall at 2 cm / 1 deg [%]")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Features x matcher, same retrieval pairs (E2VID), window n0.35: plain = raw, hatched = "
                 "mean offset removed (2-fold CV)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/figures/matcher_comparison.png", dpi=90)
    print(f"\n{note}\n[done] results/variant_comparison.{{json,csv}}, results/figures/matcher_comparison.png")


if __name__ == "__main__":
    main()
