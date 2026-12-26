"""Runtime per query and stage for all query types, on ONE machine, repeated in several runs.

Why: earlier runtimes came from different hardware (CPU, Colab GPU, a power-limited laptop GPU)
and are not comparable. This script times every method with the same models, the same map and
the same queries, and logs the GPU's power limit, power draw, P-state, temperature and clock
event (throttle) reasons throughout.

Methods: the six of the main table (frames, e2vid, event_frame, time_surface, highpass,
einexus_mnn, all at the config's window) and two EI-Nexus variants:
  einexus_mnn_n1.4             EI-Nexus with 1.4 events per pixel (retrieval: E2VID's pairs, as in
                               the pipeline)
  einexus_mnn_p-event_frame    EI-Nexus with its own retrieval, end to end: the event frame of the
                               same window is built and NetVLAD runs on it (as localize_queries.py
                               --pairs-from event_frame_n0.35); no E2VID needed

Per query and method, the stages (same models and settings as hloc / our scripts):
  file_read      frames: read + decode the PNG; event types: read the window's events from
                 events.h5. Reported in its own column and NOT part of the method total (in an
                 online system the image or the events come from the sensor).
  representation event frame / time surface / high-pass: build the image from the events (CPU);
                 EI-Nexus: undistort the events, voxel grid (16 bins) + event mask (CPU), for
                 einexus_mnn_p-event_frame plus the event frame for retrieval;
                 E2VID: measured separately per window (it must process EVERY window, see below)
  local features SuperPoint (hloc superpoint_aachen) on the image; EI-Nexus: its event extractor
  global + retr. NetVLAD descriptor + similarity to the map's descriptors, top 10 map images.
                 einexus_mnn and einexus_mnn_n1.4 reuse E2VID's pairs (no retrieval of their own),
                 so their total is given without and with the E2VID + NetVLAD cost.
  matching       LightGlue (superpoint+lightglue) on the 10 pairs, one pair at a time as in hloc;
                 EI-Nexus: mutual nearest neighbour (hloc NN-mutual)
  pnp            2D-3D correspondences as hloc's pose_from_cluster builds them + pycolmap
                 estimate_and_refine_absolute_pose (RANSAC threshold of the config), CPU
Time surface and high-pass decay relative to the window end (time of the last event), as in
make_event_images.py. The map (its features, 3D points, NetVLAD descriptors) and the models are
loaded once before timing, as in an online system; reading the map per pair from h5 (as hloc
does) is not timed. GPU stages are timed with torch.cuda.synchronize(). The first WARMUP
queries of every method in every run are not counted.

E2VID: the recurrent network must run on every window of the stream, not only on the windows at
the queries. Timed on a contiguous stretch of windows (reading events and network separately):
ms per window, real-time factor = processing time / stream time covered (< 1: faster than real
time), and the cost per query interval (number of windows between two queries x ms per window).

Runs: --runs N with --pause seconds between them (GPU cools down). Per run: median over the
queries per method and stage; over the runs: median of the run medians and their spread
(min, max, max - min).

Run it ALONE, with nothing else on the GPU. Usage (from the repository root):
    python scripts/analysis/benchmark_runtime.py --config configs/01_peanuts_light.yaml \
        --queries 50 --runs 3 --pause 300
    python scripts/analysis/benchmark_runtime.py --config configs/01_peanuts_light.yaml \
        --queries 2 --runs 2 --pause 5 --e2vid-windows 20 --out-dir /tmp/bench_test   # quick test
Output (in --out-dir, default results/): runtime_benchmark.json (machine, per run, over runs),
runtime_benchmark.csv (per run, method, query and stage), runtime_power_log.csv (nvidia-smi
samples, every 200 ms, also during the pauses)
"""
import sys, pathlib  # pipeline modules (scripts/) and shared analysis code on the import path
_S = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_S), str(_S / "analysis"), str(_S / "report")]
import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pycolmap
import torch
from hloc import extract_features, extractors, match_features, matchers
from hloc.utils.base_model import dynamic_load
from hloc.utils.io import read_image

from common import event_window, load_calib, load_config, load_frames, query_name
from einexus_features import EINEXUS_DEFAULTS, Undistorter, load_einexus
from event_io import EventFile, sequential_windows
from make_event_images import HIGHPASS_SPAN, event_frame, highpass, time_surface
from reconstruct_e2vid import E2VID_DEFAULTS, E2VIDRunner

WARMUP = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Timer:
    """Records (method, query, stage, ms, device, wall start, wall end)."""

    def __init__(self):
        self.rows = []

    def run(self, method, query, stage, device, fn, *a, **kw):
        if device == "cuda":
            torch.cuda.synchronize()
        w0, t0 = time.time(), time.perf_counter()
        out = fn(*a, **kw)
        if device == "cuda":
            torch.cuda.synchronize()
        self.rows.append(dict(method=method, query=query, stage=stage, ms=(time.perf_counter() - t0) * 1e3,
                              device=device, wall_start=w0, wall_end=time.time()))
        return out


class PowerLog:
    """nvidia-smi samples every 200 ms in the background: power limit, draw, P-state, clocks,
    temperature and the clock event reasons (bit mask, e.g. 0x4 = software power cap)."""
    # enforced.power.limit = the ceiling actually applied (minimum of all limiters); power.limit
    # (the software-requested limit) is N/A on this laptop driver
    FIELDS = ("timestamp,enforced.power.limit,power.draw,pstate,clocks.sm,utilization.gpu,temperature.gpu,"
              "clocks_event_reasons.active")

    def __init__(self, path):
        self.path = path
        self.f = open(path, "w")
        self.f.write(self.FIELDS + "\n")
        self.f.flush()
        self.p = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits",
                                   "-lms", "200"], stdout=self.f, stderr=subprocess.DEVNULL)

    def stop(self):
        self.p.terminate()
        self.p.wait()
        self.f.close()
        df = pd.read_csv(self.path, skipinitialspace=True)
        df["wall"] = [datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() for s in df.timestamp]
        for c in ("enforced.power.limit", "power.draw", "clocks.sm", "utilization.gpu", "temperature.gpu"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["reasons"] = [int(str(s).strip(), 16) if str(s).strip().startswith("0x") else 0
                         for s in df["clocks_event_reasons.active"]]
        return df


def to_tensor_gray(img_u8):
    return torch.from_numpy(img_u8.astype(np.float32)[None, None] / 255.0).to(DEVICE)


def to_tensor_rgb(img_rgb_u8):
    return torch.from_numpy(img_rgb_u8.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(DEVICE)


class Pipeline:
    """Models and the map, loaded once."""

    def __init__(self, cfg):
        out = cfg["output_dir"]
        fc, lc = cfg["features"], cfg["localization"]
        self.cfg, self.out = cfg, out
        lconf = extract_features.confs[fc["local"]]
        gconf = extract_features.confs[fc["global"]]
        self.sp = dynamic_load(extractors, lconf["model"]["name"])(lconf["model"]).eval().to(DEVICE)
        self.vlad = dynamic_load(extractors, gconf["model"]["name"])(gconf["model"]).eval().to(DEVICE)
        mconf = match_features.confs[fc["matcher"]]
        self.lg = dynamic_load(matchers, mconf["model"]["name"])(mconf["model"]).eval().to(DEVICE)
        nconf = match_features.confs["NN-mutual"]
        self.nn = dynamic_load(matchers, nconf["model"]["name"])(nconf["model"]).eval().to(DEVICE)
        self.k = lc["num_retrieved"]
        self.ransac = lc["ransac_thresh_px"]

        self.rec = pycolmap.Reconstruction(out / "sfm")
        self.map_names = [im.name for im in self.rec.images.values()]
        self.img_by_name = {im.name: im for im in self.rec.images.values()}
        self.map_feats, self.p3d = {}, {}
        with h5py.File(out / (lconf["output"] + ".h5"), "r") as f:
            for n in self.map_names:
                g = f[n]
                self.map_feats[n] = {k: torch.from_numpy(g[k][()]).float()[None].to(DEVICE)
                                     for k in ("keypoints", "descriptors", "scores")}
                self.map_feats[n]["image_size"] = g["image_size"][()]
                im = self.img_by_name[n]
                self.p3d[n] = np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D])
        with h5py.File(out / (gconf["output"] + ".h5"), "r") as f:
            self.map_vlad = torch.from_numpy(np.stack([f[n]["global_descriptor"][()] for n in self.map_names])
                                             ).float().to(DEVICE)
        self.xyz = {j: p.xyz for j, p in self.rec.points3D.items()}

    @torch.no_grad()
    def superpoint(self, img_u8):
        p = self.sp({"image": to_tensor_gray(img_u8)})
        return {k: v[0] for k, v in p.items()}          # keypoints N x 2, descriptors D x N, scores N

    @torch.no_grad()
    def retrieve(self, img_rgb_u8):
        d = self.vlad({"image": to_tensor_rgb(img_rgb_u8)})["global_descriptor"]
        sim = d @ self.map_vlad.T
        idx = torch.topk(sim[0], self.k).indices.cpu().numpy()
        return [self.map_names[i] for i in idx]

    @torch.no_grad()
    def match(self, feats, size_wh, dbs, model):
        out = []
        for n in dbs:
            m = self.map_feats[n]
            data = {"keypoints0": feats["keypoints"][None], "descriptors0": feats["descriptors"][None],
                    "scores0": feats["scores"][None], "image0": torch.empty((1, 1, size_wh[1], size_wh[0])),
                    "keypoints1": m["keypoints"], "descriptors1": m["descriptors"], "scores1": m["scores"],
                    "image1": torch.empty((1, 1) + tuple(m["image_size"])[::-1])}
            pred = model(data)
            out.append(pred["matches0"][0].cpu().numpy())
        return out

    def pnp(self, kpq, matches, dbs, camera):
        """As hloc's pose_from_cluster + QueryLocalizer (keypoints +0.5 for COLMAP)."""
        kpq = kpq + 0.5
        kp3d = {}
        for n, m0 in zip(dbs, matches):
            p3 = self.p3d[n]
            for i in np.flatnonzero(m0 > -1):
                j = p3[m0[i]]
                if j != -1:
                    kp3d.setdefault(i, [])
                    if j not in kp3d[i]:
                        kp3d[i].append(j)
        idx = [i for i in kp3d for _ in kp3d[i]]
        ids = [j for i in kp3d for j in kp3d[i]]
        if not idx:
            return None
        return pycolmap.estimate_and_refine_absolute_pose(
            kpq[idx], [self.xyz[j] for j in ids], camera,
            estimation_options={"ransac": {"max_error": self.ransac}})


def colmap_camera(cam):
    return pycolmap.Camera(model=cam["model"], width=cam["width"], height=cam["height"], params=cam["params"])


def gray_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


# clock event reasons (NVML bit mask, nvidia-smi clocks_event_reasons.active)
REASON_BITS = dict(sw_power_cap=0x4, hw_slowdown=0x8 | 0x80, thermal=0x20 | 0x40)
STAGES = ["file_read", "representation", "local_features", "global_retrieval", "matching", "pnp"]
METHOD_STAGES = STAGES[1:]               # the method total leaves out file_read


def gpu_summary(pw):
    """GPU state during one stretch of the power log."""
    if not len(pw):
        return {}
    lim = pw["enforced.power.limit"].dropna()
    g = dict(power_limit_W_min=float(lim.min()), power_limit_W_median=float(lim.median()),
             power_limit_W_max=float(lim.max()),
             power_draw_median_W=float(pw["power.draw"].median()), power_draw_max_W=float(pw["power.draw"].max()),
             pstates=sorted(pw.pstate.astype(str).str.strip().unique().tolist()),
             temperature_median_C=float(pw["temperature.gpu"].median()), temperature_max_C=float(pw["temperature.gpu"].max()),
             sm_clock_median_MHz=float(pw["clocks.sm"].median()), samples=len(pw))
    for k, bits in REASON_BITS.items():
        g[f"share_{k}"] = float(((pw["reasons"] & bits) > 0).mean())   # share of samples with this reason
    return g


def spread(values):
    v = np.asarray(values, float)
    return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                spread=float(v.max() - v.min()), runs=[float(x) for x in v])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--queries", type=int, default=50, help="timed queries per method (plus WARMUP)")
    ap.add_argument("--e2vid-windows", type=int, default=600, help="contiguous windows timed for E2VID")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--pause", type=float, default=300, help="seconds between runs")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["output_dir"]
    window = event_window(cfg)
    rgb_cam, ev_cam, _ = load_calib(cfg["calib_file"])
    W, H = ev_cam["width"], ev_cam["height"]
    names, times = load_frames(cfg["data_dir"])
    t_of = dict(zip(names, times))
    e2vid_dir = out / query_name("e2vid", window) / "images"
    have = {l.split()[4] for l in open(e2vid_dir / "timestamps.txt") if not l.startswith("#")}
    qall = [n for n in (out / "query_list.txt").read_text().split() if n in have]
    pick = np.linspace(0, len(qall) - 1, args.queries + WARMUP).astype(int)
    queries = [qall[i] for i in pick]
    # EI-Nexus variants: (window, retrieval); "e2vid" = reuse E2VID's pairs, "own" = NetVLAD on the event frame
    einexus = {"einexus_mnn": (window, "e2vid"),
               "einexus_mnn_n1.4": (event_window(cfg, "count:1.4"), "e2vid"),
               "einexus_mnn_p-event_frame": (window, "own")}
    methods = ("frames", "e2vid", "event_frame", "time_surface", "highpass") + tuple(einexus)
    print(f"[bench] {len(queries)} queries ({WARMUP} warm-up) of {cfg['sequence']}, device {DEVICE}, "
          f"{args.runs} runs, {args.pause:.0f} s pauses", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    power = PowerLog(out_dir / "runtime_power_log.csv")
    time.sleep(1.0)
    t_begin = time.time()
    pl = Pipeline(cfg)
    ef = EventFile(cfg["data_dir"] / "events.h5")
    und = Undistorter(ev_cam)
    ecfg = {**EINEXUS_DEFAULTS, **(cfg.get("einexus") or {})}
    ein, voxel_fn = load_einexus(Path(ecfg["repo_dir"]).expanduser(), ecfg["checkpoint"], int(ecfg["top_k"]), DEVICE)
    erepo = {**E2VID_DEFAULTS, **(cfg.get("e2vid") or {})}
    cam_rgb, cam_ev = colmap_camera(rgb_cam), colmap_camera(ev_cam)
    q_interval_s = float(np.median(np.diff(sorted(t_of[n] for n in qall))))

    def run_once(r):
        T = Timer()
        e2vid_pairs, ok = {}, {m: 0 for m in methods}
        for method in methods:
            print(f"[run {r}] {method}", flush=True)
            for q in queries:
                t_q = t_of[q] * 1e6
                if method == "frames":
                    img = T.run(method, q, "file_read", "cpu", cv2.imread, str(cfg["data_dir"] / "images" / q), cv2.IMREAD_COLOR)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    cam = cam_rgb
                elif method == "e2vid":
                    # the image is produced by the E2VID stage (timed separately); read it outside timing
                    gray = cv2.imread(str(e2vid_dir / q), cv2.IMREAD_GRAYSCALE)
                    rgb, cam = gray_to_rgb(gray), cam_ev
                elif method in ("event_frame", "time_surface", "highpass"):
                    ev = T.run(method, q, "file_read", "cpu", ef.window_before, t_q, window, W, H)
                    t_end = ev[-1, 0]                        # window end = last event (make_event_images.py)
                    dur = t_end - ev[0, 0]
                    if method == "event_frame":
                        gray, _ = T.run(method, q, "representation", "cpu", event_frame, ev, W, H)
                    elif method == "time_surface":
                        gray, _ = T.run(method, q, "representation", "cpu", time_surface, ev, W, H, t_end, max(dur, 1.0) / 2)
                    else:
                        tau = max(dur, 1.0)
                        ev2 = T.run(method, q, "file_read", "cpu", ef.window_before, t_end,
                                    dict(mode="time", value=HIGHPASS_SPAN * tau / 1e3), W, H)
                        gray, _ = T.run(method, q, "representation", "cpu", highpass, ev2, W, H, t_end, tau)
                    rgb, cam = gray_to_rgb(gray), cam_ev
                if method not in einexus:
                    feats = T.run(method, q, "local_features", DEVICE, pl.superpoint, gray)
                    dbs = T.run(method, q, "global_retrieval", DEVICE, pl.retrieve, rgb)
                    if method == "e2vid":
                        e2vid_pairs[q] = dbs
                    m = T.run(method, q, "matching", DEVICE, pl.match, feats, gray.shape[::-1], dbs, pl.lg)
                    kpq = feats["keypoints"].cpu().numpy()
                else:
                    win, retrieval = einexus[method]
                    ev = T.run(method, q, "file_read", "cpu", ef.window_before, t_q, win, W, H)
                    if retrieval == "own":               # event frame of the same events -> NetVLAD
                        efr, _ = T.run(method, q, "representation", "cpu", event_frame, ev, W, H)
                        dbs = T.run(method, q, "global_retrieval", DEVICE, pl.retrieve, gray_to_rgb(efr))
                    else:
                        dbs = e2vid_pairs[q]             # reused retrieval pairs, as in the pipeline

                    def rep(ev=ev):
                        ux, uy = und.undistort_events(ev[:, 1], ev[:, 2])
                        inside = (ux >= 0) & (ux <= W - 1) & (uy >= 0) & (uy <= H - 1)
                        ux, uy, t, p = ux[inside], uy[inside], ev[inside, 0], ev[inside, 3]
                        vox = voxel_fn(dict(x=ux, y=uy, t=t.astype(np.float64), p=p.astype(np.float64)),
                                       (int(ecfg["num_bins"]), H, W))
                        mask = np.zeros((H, W), bool)
                        mask[np.round(uy).astype(int), np.round(ux).astype(int)] = True
                        return vox, mask

                    vox, mask = T.run(method, q, "representation", "cpu", rep)

                    @torch.no_grad()
                    def extract(vox=vox, mask=mask):
                        o = ein(vox[None].to(DEVICE), torch.from_numpy(mask)[None, None].to(DEVICE))
                        pos = o["sparse_positions"][0].cpu().numpy()
                        desc = o["sparse_descriptors"][0]
                        kp = und.distort_points(pos[:, [1, 0]] - 0.5)
                        keep = (kp[:, 0] >= 0) & (kp[:, 0] <= W - 1) & (kp[:, 1] >= 0) & (kp[:, 1] <= H - 1)
                        kt = torch.from_numpy(keep).to(desc.device)
                        return {"keypoints": torch.from_numpy(kp[keep]).float().to(DEVICE),
                                "descriptors": desc[kt].T.contiguous(), "scores": torch.from_numpy(pos[keep, 2]).float().to(DEVICE)}

                    feats = T.run(method, q, "local_features", DEVICE, extract)
                    m = T.run(method, q, "matching", DEVICE, pl.match, feats, (W, H), dbs, pl.nn)
                    kpq = feats["keypoints"].cpu().numpy()
                ret = T.run(method, q, "pnp", "cpu", pl.pnp, kpq, m, dbs, cam)
                ok[method] += ret is not None
            print(f"[run {r}] {method}: PnP succeeded on {ok[method]}/{len(queries)}", flush=True)

        # ---- E2VID: contiguous windows from the first benchmark query on ----------------------
        print(f"[run {r}] e2vid windows", flush=True)
        runner = E2VIDRunner(Path(erepo["repo_dir"]).expanduser(), erepo["weights"], W, H, bool(erepo["auto_hdr"]))
        gen = sequential_windows(ef, window, W, H)
        t_start_q = t_of[queries[0]] * 1e6
        read_ms, net_ms, t_first, t_last, n_done = [], [], None, None, 0
        w0 = None
        while True:
            t0 = time.perf_counter()
            evw, t_end = next(gen)
            r_ms = (time.perf_counter() - t0) * 1e3
            if t_end < t_start_q:
                continue
            w0 = time.time() if w0 is None else w0
            t_begin_w = evw[0, 0]
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            t1 = time.perf_counter()
            runner(evw)
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            n_ms = (time.perf_counter() - t1) * 1e3
            n_done += 1
            if n_done <= 20:                       # warm-up windows
                continue
            t_first = t_begin_w if t_first is None else t_first
            t_last = t_end
            read_ms.append(r_ms); net_ms.append(n_ms)
            if len(net_ms) >= args.e2vid_windows:
                break
        e2vid_wall = (w0, time.time())
        del runner
        stream_s = (t_last - t_first) / 1e6
        win_per_s = len(net_ms) / stream_s
        e2vid = dict(windows=len(net_ms), stream_seconds=float(stream_s), windows_per_stream_second=float(win_per_s),
                     ms_per_window_network=float(np.median(net_ms)), ms_per_window_network_mean=float(np.mean(net_ms)),
                     ms_per_window_file_read=float(np.mean(read_ms)),   # mean: events are read in large blocks
                     real_time_factor_network=float(np.sum(net_ms) / 1e3 / stream_s),
                     real_time_factor_incl_file_read=float((np.sum(net_ms) + np.sum(read_ms)) / 1e3 / stream_s),
                     query_interval_s=q_interval_s,
                     windows_per_query_interval=float(win_per_s * q_interval_s),
                     ms_per_query_interval_network=float(win_per_s * q_interval_s * np.mean(net_ms)),
                     ms_per_query_interval_incl_file_read=float(win_per_s * q_interval_s * (np.mean(net_ms) + np.mean(read_ms))))
        rows = pd.DataFrame(T.rows)
        rows["run"] = r
        return rows, ok, e2vid, e2vid_wall

    results = []
    for r in range(1, args.runs + 1):
        if r > 1:
            print(f"[bench] pause {args.pause:.0f} s", flush=True)
            time.sleep(args.pause)
        t_r = time.time()
        results.append(run_once(r) + (t_r, time.time()))
        print(f"[bench] run {r} took {results[-1][-1] - t_r:.0f} s", flush=True)
    power_df = power.stop()
    ef.close()

    # ---- summary per run ---------------------------------------------------------------------
    per_run, all_q = [], []
    for r, (rows, ok, e2vid, e2vid_wall, t0, t1) in enumerate(results, 1):
        df = rows[~rows["query"].isin(queries[:WARMUP])]
        per_q = df.groupby(["run", "method", "query", "stage", "device"], as_index=False)["ms"].sum()
        all_q.append(per_q)
        summ = {}
        for method in methods:
            d = per_q[per_q.method == method]
            st = {s: dict(median_ms=float(d[d.stage == s].ms.median()), mean_ms=float(d[d.stage == s].ms.mean()),
                          device=d[d.stage == s].device.iloc[0]) for s in STAGES if (d.stage == s).any()}
            tot = d[d.stage.isin(METHOD_STAGES)].groupby("query").ms.sum()
            tot_read = d.groupby("query").ms.sum()
            wd = df[df.method == method]
            summ[method] = dict(stages=st, total_median_ms=float(tot.median()), total_mean_ms=float(tot.mean()),
                                total_incl_file_read_median_ms=float(tot_read.median()),
                                pnp_success=f"{ok[method]}/{len(queries)}",
                                gpu=gpu_summary(power_df[(power_df.wall >= wd.wall_start.min()) & (power_df.wall <= wd.wall_end.max())]))
        e2vid["gpu"] = gpu_summary(power_df[(power_df.wall >= e2vid_wall[0]) & (power_df.wall <= e2vid_wall[1])])
        e = summ["e2vid"]
        e["e2vid_stage"] = e2vid
        e["total_median_ms_incl_reconstruction"] = e["total_median_ms"] + e2vid["ms_per_query_interval_network"]
        for v in ("einexus_mnn", "einexus_mnn_n1.4"):
            summ[v]["total_median_ms_incl_e2vid_retrieval"] = (summ[v]["total_median_ms"] + e["stages"]["global_retrieval"]["median_ms"]
                                                               + e2vid["ms_per_query_interval_network"])
        per_run.append(dict(run=r, wall_start=t0, wall_seconds=t1 - t0,
                            gpu=gpu_summary(power_df[(power_df.wall >= t0) & (power_df.wall <= t1)]), methods=summ))

    # ---- over runs: median of the run medians and their spread -------------------------------
    over = {}
    for method in methods:
        ms = [pr["methods"][method] for pr in per_run]
        o = dict(stages={s: spread([m["stages"][s]["median_ms"] for m in ms]) | dict(device=ms[0]["stages"][s]["device"])
                         for s in STAGES if s in ms[0]["stages"]},
                 total_median_ms=spread([m["total_median_ms"] for m in ms]),
                 total_incl_file_read_median_ms=spread([m["total_incl_file_read_median_ms"] for m in ms]),
                 pnp_success=[m["pnp_success"] for m in ms])
        for k in ("total_median_ms_incl_reconstruction", "total_median_ms_incl_e2vid_retrieval"):
            if k in ms[0]:
                o[k] = spread([m[k] for m in ms])
        over[method] = o
    e2 = [pr["methods"]["e2vid"]["e2vid_stage"] for pr in per_run]
    over["e2vid"]["e2vid_stage"] = {k: spread([x[k] for x in e2]) for k in e2[0] if k not in ("gpu", "windows", "query_interval_s")}

    machine = dict(
        cpu=subprocess.run("lscpu | grep 'Model name' | cut -d: -f2", shell=True, capture_output=True, text=True).stdout.strip(),
        gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, torch=torch.__version__,
        torch_threads=torch.get_num_threads(), python=platform.python_version(),
        on_ac=open("/sys/class/power_supply/AC/online").read().strip() == "1" if Path("/sys/class/power_supply/AC/online").exists() else None,
        gpu_whole_benchmark=gpu_summary(power_df), wall_seconds=time.time() - t_begin)
    res = dict(machine=machine, sequence=cfg["sequence"], n_queries=args.queries, warmup=WARMUP, runs=args.runs,
               pause_s=args.pause, window=window["tag"], e2vid_windows=args.e2vid_windows,
               note="method totals leave out file_read; over_runs = median of the per-run medians, spread = max - min",
               over_runs=over, per_run=per_run)
    (out_dir / "runtime_benchmark.json").write_text(json.dumps(res, indent=2))
    pd.concat(all_q).to_csv(out_dir / "runtime_benchmark.csv", index=False)

    print(f"\n[machine] {machine}")
    print(f"median over {args.runs} runs of the per-run medians [ms], (spread = max - min over runs)")
    print(f"{'method':<26}" + "".join(f"{s:>22}" for s in STAGES) + f"{'total':>20}")
    for method in methods:
        st = over[method]["stages"]
        print(f"{method:<26}" + "".join(f"{st[s]['median']:9.1f} ({st[s]['spread']:5.1f}) {st[s]['device']:<4}" if s in st
                                        else f"{'-':>22}" for s in STAGES)
              + f"{over[method]['total_median_ms']['median']:10.1f} ({over[method]['total_median_ms']['spread']:5.1f})")
    for k in ("ms_per_window_network", "ms_per_window_file_read", "real_time_factor_network", "real_time_factor_incl_file_read",
              "ms_per_query_interval_network"):
        x = over["e2vid"]["e2vid_stage"][k]
        print(f"[e2vid] {k}: {x['median']:.3f} (runs {', '.join(f'{v:.3f}' for v in x['runs'])})")
    for k, method in (("total_median_ms_incl_reconstruction", "e2vid"), ("total_median_ms_incl_e2vid_retrieval", "einexus_mnn"),
                      ("total_median_ms_incl_e2vid_retrieval", "einexus_mnn_n1.4")):
        x = over[method][k]
        print(f"[{method}] {k}: {x['median']:.1f} ms (spread {x['spread']:.1f})")
    for pr in per_run:
        g = pr["gpu"]
        print(f"[run {pr['run']}] {pr['wall_seconds']:.0f} s, power limit {g['power_limit_W_min']:.1f}-{g['power_limit_W_max']:.1f} W, "
              f"draw {g['power_draw_median_W']:.1f} (max {g['power_draw_max_W']:.1f}) W, {g['pstates']}, "
              f"{g['temperature_median_C']:.0f} (max {g['temperature_max_C']:.0f}) C, "
              f"power cap {g['share_sw_power_cap']:.0%}, thermal {g['share_thermal']:.0%}, hw slowdown {g['share_hw_slowdown']:.0%}")
    print(f"[done] {out_dir}/runtime_benchmark.{{json,csv}}, {out_dir}/runtime_power_log.csv")


if __name__ == "__main__":
    main()
