"""LaTeX tables for the report, from run=elias outputs (common queries per sequence).

  main_table.tex        6 methods x 4 sequences: median position / rotation error, recall at
                        2 cm / 1 deg, 5 cm / 2 deg, 10 cm / 5 deg; largest difference to Jan's numbers
                        (results/per_sequence/<seq>/comparison.csv, his runs on the same maps)
  maps.tex              per sequence: map images, registered, 3D points, mean reprojection error,
                        alignment residuals (Sim(3) + hand-eye, from alignment.json)
  speeds.tex            median and 95th percentile of the GT linear and angular speed at the
                        common query times
  time_sensitivity.tex  event frame evaluated at the window end (main table) vs. at its mean event
                        time (until 26.12.; results/time_convention.json, column "current")
Every event method is evaluated at the END of its window (one rule). Default runs: own NetVLAD
retrieval + LightGlue for the image types, E2VID pairs + mutual nearest neighbour for EI-Nexus,
window n0.35. Failed queries count as infinitely wrong. Jan's event frame used the mean event time,
so its difference is computed against Elias's mean-time numbers (same convention).

Usage (from the repository root):  python scripts/report/make_latex_tables.py
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_bias import SPEED_H, camera_speeds
from common import GroundTruth, load_alignment, load_config, load_frames

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
SHORT = {"00_peanuts_dark": "00 dark", "01_peanuts_light": "01 light", "08_peanuts_running": "08 running",
         "09_ziggy_flying_pieces": "09 ziggy"}
METHODS = [("RGB frames", "frames"), ("E2VID", "e2vid_n0.35"), ("event frame", "event_frame_n0.35"),
           ("time surface", "time_surface_n0.35"), ("high-pass", "highpass_n0.35"),
           ("EI-Nexus", "einexus_mnn_n0.35")]
OUT = Path("results/latex")


def load_errors(out, name):
    d = pd.read_csv(out / f"queries_{name}.csv").set_index("frame")
    d.loc[d.success == 0, ["t_err_cm", "r_err_deg"]] = np.inf
    return d


def metrics(d):
    t, r = d.t_err_cm, d.r_err_deg
    return dict(n=len(d), median_t_cm=float(np.median(t)), median_r_deg=float(np.median(r)),
                r2=100 * float(np.mean((t < 2) & (r < 1))), r5=100 * float(np.mean((t < 5) & (r < 2))),
                r10=100 * float(np.mean((t < 10) & (r < 5))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tc = json.loads(Path("results/time_convention.json").read_text())   # mean-time numbers (sensitivity)
    rows, speeds, maps, sens = [], [], [], []
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        errs = {lab: load_errors(out, name) for lab, name in METHODS}
        common = sorted(set.intersection(*(set(d.index) for d in errs.values())))
        jan = pd.read_csv(f"results/per_sequence/{seq}/comparison.csv").set_index("name")
        for lab, name in METHODS:
            m = metrics(errs[lab].loc[common])
            ref = m
            if lab == "event frame":     # Jan used the mean event time: compare at that convention
                c = tc["sequences"][seq]["types"]["event frame"]["current"]
                ref = dict(m, median_t_cm=c["median_t_cm"], r2=c["recall_2cm_1deg"])
            j = jan.loc[name] if name in jan.index else None
            if j is not None:
                d_rec = max(abs(ref["r2"] - j.recall_2cm_1deg), abs(m["r5"] - j.recall_5cm_2deg),
                            abs(m["r10"] - j.recall_10cm_5deg))
                d_med = abs(ref["median_t_cm"] - j.median_t_cm)
                n_jan = int(j.num_queries)
            else:
                d_rec = d_med = n_jan = np.nan
            rows.append(dict(sequence=seq, method=lab, **m, d_recall_pp=d_rec, d_median_cm=d_med, n_jan=n_jan))
        ef_end = metrics(errs["event frame"].loc[common])
        c = tc["sequences"][seq]["types"]["event frame"]["current"]
        sens.append(dict(sequence=seq, end_t=ef_end["median_t_cm"], end_r2=ef_end["r2"],
                         mean_t=c["median_t_cm"], mean_r2=c["recall_2cm_1deg"],
                         end_off=None, shift_ms=tc["sequences"][seq]["types"]["event frame"]["mean_end_minus_current_ms"]))
        # speeds at the common query times (GT of the RGB camera, the rig)
        names, times = load_frames(cfg["data_dir"])
        t_of = dict(zip(names, times))
        gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        T_body_rgb = load_alignment(out / "alignment.json")[3]
        tq = np.array([t_of[f] for f in common])
        ok = gt.valid(tq - SPEED_H) & gt.valid(tq + SPEED_H)
        v, w = camera_speeds(gt, tq[ok], T_body_rgb)
        speeds.append(dict(sequence=seq, n=int(ok.sum()), v_med=np.median(v), v95=np.percentile(v, 95),
                           w_med=np.median(w), w95=np.percentile(w, 95)))
        a = json.loads((out / "alignment.json").read_text())
        maps.append(dict(sequence=seq, **a))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "main_table.csv", index=False)

    # ---- main table ------------------------------------------------------------------------------
    L = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         r"sequence & method & $N$ & \multicolumn{2}{c}{median error} & \multicolumn{3}{c}{recall [\%]} "
         r"& \multicolumn{2}{c}{max.\ diff.\ to Jan} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r" & & & [cm] & [$^\circ$] & 2\,cm/1$^\circ$ & 5\,cm/2$^\circ$ & 10\,cm/5$^\circ$ & recall [pp] & median [cm] \\",
         r"\midrule"]
    for seq in SEQUENCES:
        d = df[df.sequence == seq]
        for i, r in enumerate(d.itertuples()):
            first = rf"\multirow{{{len(d)}}}{{*}}{{{SHORT[seq]}}}" if i == 0 else ""
            L.append(f"{first} & {r.method} & {r.n} & {r.median_t_cm:.2f} & {r.median_r_deg:.2f} & {r.r2:.1f} & "
                     f"{r.r5:.1f} & {r.r10:.1f} & {r.d_recall_pp:.1f} & {r.d_median_cm:.2f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (OUT / "main_table.tex").write_text(
        "% run=elias, common queries per sequence, every event method evaluated at the end of its window.\n"
        "% max. diff. to Jan: largest |difference| over the three recalls [percentage points] and |difference| of\n"
        "% the median position error, vs results/per_sequence/<seq>/comparison.csv (Jan's common query sets:\n"
        f"% {dict((s, int(df[(df.sequence == s)].n_jan.iloc[0])) for s in SEQUENCES)}). Event frame compared at Jan's\n"
        "% convention (mean event time).\n" + "\n".join(L) + "\n")

    # ---- maps ------------------------------------------------------------------------------------
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"sequence & map images & registered & 3D points & reproj.\ error & \multicolumn{2}{c}{alignment position [cm]} "
         r"& \multicolumn{2}{c}{alignment rotation [$^\circ$]} \\",
         r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r" & & & & [px] & median & max & median & max \\", r"\midrule"]
    for m in maps:
        L.append(f"{SHORT[m['sequence']]} & {m['num_map_images']} & {m['num_registered']} & {m['num_points3D']} & "
                 f"{m['mean_reproj_error_px']:.2f} & {100 * m['pos_err_median_m']:.2f} & {100 * m['pos_err_max_m']:.2f} & "
                 f"{m['rot_err_median_deg']:.2f} & {m['rot_err_max_deg']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "maps.tex").write_text("% alignment residuals: registered map images with valid GT after the joint Sim(3) + hand-eye fit\n"
                                  + "\n".join(L) + "\n")

    # ---- speeds ----------------------------------------------------------------------------------
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"sequence & $N$ & \multicolumn{2}{c}{linear speed [m/s]} & \multicolumn{2}{c}{angular speed [$^\circ$/s]} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r" & & median & 95th pct. & median & 95th pct. \\", r"\midrule"]
    for s in speeds:
        L.append(f"{SHORT[s['sequence']]} & {s['n']} & {s['v_med']:.2f} & {s['v95']:.2f} & {s['w_med']:.0f} & {s['w95']:.0f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "speeds.tex").write_text("% GT speed of the RGB camera (rig) at the common query times, central differences over +-10 ms\n"
                                    + "\n".join(L) + "\n")

    # ---- time sensitivity (event frame) ----------------------------------------------------------
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"sequence & window end $-$ mean time & \multicolumn{2}{c}{median error [cm]} & \multicolumn{2}{c}{recall 2\,cm/1$^\circ$ [\%]} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r" & [ms] & window end & mean time & window end & mean time \\", r"\midrule"]
    for s in sens:
        L.append(f"{SHORT[s['sequence']]} & {s['shift_ms']:.1f} & {s['end_t']:.2f} & {s['mean_t']:.2f} & {s['end_r2']:.1f} & {s['mean_r2']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "time_sensitivity.tex").write_text("% event frame: GT at the window end (main table) vs at the mean event time (sensitivity)\n"
                                              + "\n".join(L) + "\n")

    for f in OUT.glob("*.tex"):          # packages needed by every table
        t = f.read_text()
        if not t.startswith("% needs"):
            f.write_text("% needs \\usepackage{booktabs,multirow}\n" + t)
    print(df[["sequence", "method", "n", "median_t_cm", "median_r_deg", "r2", "r5", "r10", "d_recall_pp", "d_median_cm", "n_jan"]]
          .round(2).to_string(index=False))
    print(pd.DataFrame(speeds).round(2).to_string(index=False))
    print(pd.DataFrame(sens).round(2).to_string(index=False))
    print("[done] results/latex/{main_table,maps,speeds,time_sensitivity}.tex, main_table.csv")


if __name__ == "__main__":
    main()
