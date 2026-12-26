"""EI-Nexus without image reconstruction: E2VID's retrieval pairs vs. the event frame's.

EI-Nexus has no retrieval of its own; in the main runs it reuses E2VID's NetVLAD pairs, so its
realistic runtime includes E2VID. Here EI-Nexus (mutual nearest neighbour, n0.35) is also run with
the event frame's NetVLAD pairs (localize_queries.py --query einexus_mnn --pairs-from event_frame_n0.35).

Criterion, fixed BEFORE the run: "similar" = recall at 2 cm / 1 deg AND at 5 cm / 2 deg differ by at
most 3 percentage points on EVERY sequence; otherwise "worse" or "better" (by the sign of the
largest difference), with the queries whose pass/fail changes listed.

Retrieval quality of both sources: share of queries whose TRUE nearest map image (the registered map
image whose aligned camera centre is closest to the query's GT camera position; RGB rig at the query
time) is among the 10 retrieved map images, and among the top 1.

Analysis only. Usage (from the repository root):  python scripts/analysis/compare_retrieval.py
Output: results/einexus_pairs.json
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

from common import (GroundTruth, cam_from_world, gt_camera_poses, load_alignment, load_config, load_frames,
                    sfm_to_world)

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
RUNS = {"E2VID pairs": "einexus_mnn_n0.35", "event frame pairs": "einexus_mnn_n0.35_p-event_frame_n0.35"}
PAIRS = {"E2VID pairs": "pairs-query-e2vid_n0.35.txt", "event frame pairs": "pairs-query-event_frame_n0.35.txt"}
TOL = 3.0


def read_pairs(path):
    by_frame = {}
    for line in open(path):
        q, db = line.split()
        by_frame.setdefault(Path(q).name, []).append(db)       # in retrieval order
    return by_frame


def main():
    report = dict(criterion=f"similar = |delta recall| <= {TOL} pp at 2 cm/1 deg and 5 cm/2 deg on every sequence",
                  sequences={})
    verdicts = []
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        d = {k: pd.read_csv(out / f"queries_{n}.csv").set_index("frame") for k, n in RUNS.items()}
        common = sorted(set(d["E2VID pairs"].index) & set(d["event frame pairs"].index))
        res = dict(n=len(common))
        passed = {}
        for k, df in d.items():
            x = df.loc[common]
            ok = x.success == 1
            p2 = ok & (x.t_err_cm < 2) & (x.r_err_deg < 1)
            p5 = ok & (x.t_err_cm < 5) & (x.r_err_deg < 2)
            passed[k] = (p2, p5)
            res[k] = dict(recall_2cm_1deg=100 * p2.mean(), recall_5cm_2deg=100 * p5.mean(),
                          median_t_cm=float(np.median(np.where(ok, x.t_err_cm, np.inf))),
                          median_r_deg=float(np.median(np.where(ok, x.r_err_deg, np.inf))))
        d2 = res["event frame pairs"]["recall_2cm_1deg"] - res["E2VID pairs"]["recall_2cm_1deg"]
        d5 = res["event frame pairs"]["recall_5cm_2deg"] - res["E2VID pairs"]["recall_5cm_2deg"]
        res["delta_pp"] = dict(recall_2cm_1deg=d2, recall_5cm_2deg=d5)
        res["differing_queries"] = {
            thr: dict(only_E2VID_pairs=[f for f in common if passed["E2VID pairs"][i][f] and not passed["event frame pairs"][i][f]],
                      only_event_frame_pairs=[f for f in common if passed["event frame pairs"][i][f] and not passed["E2VID pairs"][i][f]])
            for i, thr in enumerate(("2cm_1deg", "5cm_2deg"))}
        verdicts.append((d2, d5))

        # retrieval: is the true nearest map image among the retrieved ones?
        names, times = load_frames(cfg["data_dir"])
        t_of = dict(zip(names, times))
        gt = GroundTruth(cfg["data_dir"] / "stamped_groundtruth.txt", cfg["gt"]["max_gap_s"])
        s, R_a, t_a, T_body_rgb = load_alignment(out / "alignment.json")
        rec = pycolmap.Reconstruction(out / "sfm")
        mnames, C = [], []
        for im in rec.images.values():
            c = cam_from_world(im)
            mnames.append(im.name)
            C.append(sfm_to_world(c.rotation.matrix(), np.asarray(c.translation), s, R_a, t_a)[:3, 3])
        C = np.array(C)
        P = gt_camera_poses(gt, np.array([t_of[f] for f in common]), T_body_rgb)[:, :3, 3]
        nearest = [mnames[int(np.argmin(np.linalg.norm(C - p, axis=1)))] for p in P]
        for k, f in PAIRS.items():
            pr = read_pairs(out / f)
            top10 = np.mean([nn in pr.get(q, [])[:10] for q, nn in zip(common, nearest)])
            top1 = np.mean([bool(pr.get(q)) and pr[q][0] == nn for q, nn in zip(common, nearest)])
            res[k]["nearest_map_image_in_top10_percent"] = 100 * float(top10)
            res[k]["nearest_map_image_top1_percent"] = 100 * float(top1)
        report["sequences"][seq] = res
        print(f"== {seq} ({len(common)} queries)")
        for k in RUNS:
            r = res[k]
            print(f"   {k:<18} recall 2cm/1deg {r['recall_2cm_1deg']:5.1f} %, 5cm/2deg {r['recall_5cm_2deg']:5.1f} %, "
                  f"median {r['median_t_cm']:.2f} cm / {r['median_r_deg']:.2f} deg | nearest map image in top 10: "
                  f"{r['nearest_map_image_in_top10_percent']:.1f} %, top 1: {r['nearest_map_image_top1_percent']:.1f} %")
        print(f"   delta (event frame - E2VID pairs): {d2:+.1f} pp at 2cm/1deg, {d5:+.1f} pp at 5cm/2deg")
        for thr, v in res["differing_queries"].items():
            if v["only_E2VID_pairs"] or v["only_event_frame_pairs"]:
                print(f"   {thr}: pass only with E2VID pairs {[f[6:16] for f in v['only_E2VID_pairs']]}; "
                      f"only with event frame pairs {[f[6:16] for f in v['only_event_frame_pairs']]}")
    worst = max((abs(a), a) for v in verdicts for a in v)[1]
    verdict = "similar" if all(abs(a) <= TOL and abs(b) <= TOL for a, b in verdicts) else ("worse" if worst < 0 else "better")
    report["verdict"] = verdict
    Path("results/einexus_pairs.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nverdict (criterion fixed before the run): event frame pairs are {verdict.upper()} than E2VID pairs")
    print("[done] results/einexus_pairs.json")


if __name__ == "__main__":
    main()
