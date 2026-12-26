"""Which queries lie in or shortly after a phase at the event camera's readout limit, or in a gap?

At 01 frame 1755 the event rate sits on a flat plateau of ~48.7 million events/s (the sensor's
readout limit) during a fast roll, followed by 234 ms without any event. This script measures the
event rate in 10 ms bins over every sequence and lists, for every query, whether the last
LOOKBACK_MS before it contain bins at the limit (>= 90 % of that plateau) or empty bins, with the
errors of all methods at that query (run=elias default runs, window n0.35).

Analysis only. Usage (from the repository root):  python scripts/analysis/check_readout_limit.py
Output: results/readout_limit.{json,csv}
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import load_config, load_frames

SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "08_peanuts_running", "09_ziggy_flying_pieces")
PLATEAU = 487_000             # events per 10 ms on the plateau before 01 frame 1755
LIMIT = 0.9 * PLATEAU
LOOKBACK_MS = 300
METHODS = {"RGB": "frames", "E2VID": "e2vid_n0.35", "event frame": "event_frame_n0.35",
           "time surface": "time_surface_n0.35", "high-pass": "highpass_n0.35", "EI-Nexus": "einexus_mnn_n0.35"}


def main():
    report, rows = {}, []
    for seq in SEQUENCES:
        cfg = load_config(f"configs/{seq}.yaml")
        out = cfg["output_dir"]
        with h5py.File(cfg["data_dir"] / "events.h5") as f:
            T = f["t"]
            t0, t1 = int(T[0]), int(T[-1])
            edges = np.arange(t0, t1 + 10_000, 10_000)
            hist = np.zeros(len(edges) - 1, np.int64)
            for i in range(0, T.shape[0], 20_000_000):
                hist += np.histogram(T[i:i + 20_000_000], bins=edges)[0]
        sat = hist >= LIMIT
        names, times = load_frames(cfg["data_dir"])
        t_of = dict(zip(names, times))
        errs = {m: pd.read_csv(out / f"queries_{n}.csv").set_index("frame") for m, n in METHODS.items()}
        n_q = 0
        for q in (out / "query_list.txt").read_text().split():
            tq = t_of[q] * 1e6
            if not t0 <= tq <= t1:
                continue
            n_q += 1
            b = int((tq - t0) // 10_000)
            lo = max(0, b - LOOKBACK_MS // 10)
            w, z = sat[lo:b + 1], hist[lo:b + 1] == 0
            if not (w.any() or z.any()):
                continue
            r = dict(sequence=seq, frame=q, limit_bins=int(w.sum()), empty_bins=int(z.sum()),
                     ms_since_limit=int((b - (lo + np.flatnonzero(w)[-1])) * 10) if w.any() else None)
            for m, d in errs.items():
                if q in d.index:
                    x = d.loc[q]
                    r[m] = float(x.t_err_cm) if x.success == 1 else float("inf")
            rows.append(r)
        report[seq] = dict(max_events_per_10ms=int(hist.max()), limit_bins=int(sat.sum()),
                           limit_share_percent=float(100 * sat.mean()), empty_bins=int((hist == 0).sum()),
                           queries=n_q, queries_affected=sum(r["sequence"] == seq for r in rows))
        print(f"{seq}: max {hist.max() / 1e4:.1f} M events/s; bins at the limit {sat.sum()} "
              f"({100 * sat.mean():.2f} %), empty bins {(hist == 0).sum()}; queries with the limit or an empty "
              f"bin in the last {LOOKBACK_MS} ms: {report[seq]['queries_affected']} of {n_q}")
    df = pd.DataFrame(rows)
    df.to_csv("results/readout_limit.csv", index=False)
    Path("results/readout_limit.json").write_text(json.dumps(dict(plateau_events_per_10ms=PLATEAU, limit=LIMIT,
                                                                  lookback_ms=LOOKBACK_MS, sequences=report), indent=2))
    if len(df):
        print("\nposition error [cm] at the affected queries (inf = failed):")
        print(df.round(2).to_string(index=False))
    print("[done] results/readout_limit.{json,csv}")


if __name__ == "__main__":
    main()
