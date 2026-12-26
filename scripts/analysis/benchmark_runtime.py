"""Runtime per query and stage for all query types, on ONE machine in ONE run.

Why: earlier runtimes came from different hardware (CPU, Colab GPU, a power-limited laptop GPU)
and are not comparable. This script times every method with the same models, the same map and
the same queries, and logs the GPU's power limit, power draw and P-state throughout.

Per query and method, the stages of our pipeline (same models and settings as hloc / our scripts):
  input          frames: read the PNG (decode); event types: read the window's events from events.h5
  representation event frame / time surface / high-pass: build the image from the events (CPU);
                 EI-Nexus: undistort the events, voxel grid (16 bins) + event mask (CPU);
                 E2VID: measured separately per window (it must process EVERY window, see below)
  local features SuperPoint (hloc superpoint_aachen) on the image; EI-Nexus: its event extractor
  global + retr. NetVLAD descriptor + similarity to the map's descriptors, top 10 map images.
                 EI-Nexus has no retrieval of its own: in our pipeline it reuses E2VID's pairs, so
                 its total is given without and with the E2VID + NetVLAD cost.
  matching       LightGlue (superpoint+lightglue) on the 10 pairs, one pair at a time as in hloc;
                 EI-Nexus: mutual nearest neighbour (hloc NN-mutual)
  pnp            2D-3D correspondences as hloc's pose_from_cluster builds them + pycolmap
                 estimate_and_refine_absolute_pose (RANSAC threshold of the config), CPU
The map (its features, 3D points, NetVLAD descriptors) is loaded once before timing, as in an
online system; reading it per pair from h5 (as hloc does) is not timed. GPU stages are timed with
torch.cuda.synchronize(). The first WARMUP queries of every method are not counted.

E2VID: the recurrent network must run on every window of the stream, not only on the windows at
the queries. Timed on a contiguous stretch of windows (reading events and network separately):
ms per window, real-time factor = processing time / stream time covered, and the cost per query
interval (number of windows between two queries x ms per window).

Run it ALONE, with nothing else on the GPU. Usage (from the repository root):
    python scripts/analysis/benchmark_runtime.py --config configs/01_peanuts_light.yaml [--queries 50]
Output: results/runtime_benchmark.json, results/runtime_benchmark.csv (per query and stage),
        results/runtime_power_log.csv (nvidia-smi samples)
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
METHODS = ("frames", "e2vid", "event_frame", "time_surface", "highpass", "einexus_mnn")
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
    """nvidia-smi samples every 200 ms in the background: power limit, draw, P-state, clocks."""
    # enforced.power.limit = the ceiling actually applied (minimum of all limiters); power.limit
    # (the software-requested limit) is N/A on this laptop driver
    FIELDS = "timestamp,enforced.power.limit,power.draw,pstate,clocks.sm,utilization.gpu,temperature.gpu"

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--e2vid-windows", type=int, default=600, help="contiguous windows timed for E2VID")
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
    print(f"[bench] {len(queries)} queries ({WARMUP} warm-up) of {cfg['sequence']}, device {DEVICE}")

    log_dir = Path("results")
    power = PowerLog(log_dir / "runtime_power_log.csv")
    time.sleep(1.0)
    t_begin = time.time()
    pl = Pipeline(cfg)
    ef = EventFile(cfg["data_dir"] / "events.h5")
    und = Undistorter(ev_cam)
    ecfg = {**EINEXUS_DEFAULTS, **(cfg.get("einexus") or {})}
    ein, voxel_fn = load_einexus(Path(ecfg["repo_dir"]).expanduser(), ecfg["checkpoint"], int(ecfg["top_k"]), DEVICE)
    cam_rgb, cam_ev = colmap_camera(rgb_cam), colmap_camera(ev_cam)
    T = Timer()
    e2vid_pairs, ok = {}, {m: 0 for m in METHODS}

    for method in METHODS:
        print(f"[bench] {method}")
        for q in queries:
            t_q = t_of[q] * 1e6
            if method == "frames":
                img = T.run(method, q, "input", "cpu", cv2.imread, str(cfg["data_dir"] / "images" / q), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                cam = cam_rgb
            elif method == "e2vid":
                # the image is produced by the E2VID stage (timed separately); read it outside timing
                gray = cv2.imread(str(e2vid_dir / q), cv2.IMREAD_GRAYSCALE)
                rgb, cam = gray_to_rgb(gray), cam_ev
            elif method in ("event_frame", "time_surface", "highpass"):
                ev = T.run(method, q, "input", "cpu", ef.window_before, t_q, window, W, H)
                dur = t_q - ev[0, 0]
                if method == "event_frame":
                    gray, _ = T.run(method, q, "representation", "cpu", event_frame, ev, W, H)
                elif method == "time_surface":
                    gray, _ = T.run(method, q, "representation", "cpu", time_surface, ev, W, H, t_q, max(dur, 1.0) / 2)
                else:
                    tau = max(dur, 1.0)
                    ev2 = T.run(method, q, "input", "cpu", ef.window_before, t_q,
                                dict(mode="time", value=HIGHPASS_SPAN * tau / 1e3), W, H)
                    gray, _ = T.run(method, q, "representation", "cpu", highpass, ev2, W, H, t_q, tau)
                rgb, cam = gray_to_rgb(gray), cam_ev
            if method != "einexus_mnn":
                feats = T.run(method, q, "local_features", DEVICE, pl.superpoint, gray)
                dbs = T.run(method, q, "global_retrieval", DEVICE, pl.retrieve, rgb)
                if method == "e2vid":
                    e2vid_pairs[q] = dbs
                m = T.run(method, q, "matching", DEVICE, pl.match, feats, gray.shape[::-1], dbs, pl.lg)
                kpq = feats["keypoints"].cpu().numpy()
            else:
                ev = T.run(method, q, "input", "cpu", ef.window_before, t_q, window, W, H)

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
                dbs = e2vid_pairs[q]                 # reused retrieval pairs, as in the pipeline
                m = T.run(method, q, "matching", DEVICE, pl.match, feats, (W, H), dbs, pl.nn)
                kpq = feats["keypoints"].cpu().numpy()
            ret = T.run(method, q, "pnp", "cpu", pl.pnp, kpq, m, dbs, cam)
            ok[method] += ret is not None
        print(f"[bench] {method}: PnP succeeded on {ok[method]}/{len(queries)}")

    # ---- E2VID: contiguous windows from the first benchmark query on ------------------------
    erepo = {**E2VID_DEFAULTS, **(cfg.get("e2vid") or {})}
    runner = E2VIDRunner(Path(erepo["repo_dir"]).expanduser(), erepo["weights"], W, H, bool(erepo["auto_hdr"]))
    gen = sequential_windows(ef, window, W, H)
    t_start_q = t_of[queries[0]] * 1e6
    read_ms, net_ms, t_first, t_last, n_done = [], [], None, None, 0
    w0 = time.time()
    while True:
        t0 = time.perf_counter()
        evw, t_end = next(gen)
        r_ms = (time.perf_counter() - t0) * 1e3
        if t_end < t_start_q:
            continue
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
    ef.close()
    stream_s = (t_last - t_first) / 1e6
    win_per_s = len(net_ms) / stream_s
    q_interval_s = np.median(np.diff(sorted(t_of[n] for n in qall)))
    e2vid = dict(windows=len(net_ms), stream_seconds=stream_s, windows_per_stream_second=win_per_s,
                 ms_per_window_network=float(np.median(net_ms)), ms_per_window_network_mean=float(np.mean(net_ms)),
                 ms_per_window_read=float(np.mean(read_ms)),   # mean: events are read in large blocks
                 real_time_factor=float((np.sum(net_ms) + np.sum(read_ms)) / 1e3 / stream_s),
                 real_time_factor_network_only=float(np.sum(net_ms) / 1e3 / stream_s),
                 query_interval_s=float(q_interval_s),
                 windows_per_query_interval=float(win_per_s * q_interval_s),
                 ms_per_query_interval=float(win_per_s * q_interval_s * (np.mean(net_ms) + np.mean(read_ms))))
    power_df = power.stop()

    # ---- summary ---------------------------------------------------------------------------------
    df = pd.DataFrame(T.rows)
    df = df[~df["query"].isin(queries[:WARMUP])]
    per_q = df.groupby(["method", "query", "stage", "device"], as_index=False)["ms"].sum()
    stages = ["input", "representation", "local_features", "global_retrieval", "matching", "pnp"]
    summary = {}
    for method in METHODS:
        d = per_q[per_q.method == method]
        st = {}
        for s in stages:
            x = d[d.stage == s]
            if len(x):
                st[s] = dict(median_ms=float(x.ms.median()), mean_ms=float(x.ms.mean()), device=x.device.iloc[0])
        tot = d.groupby("query").ms.sum()
        summary[method] = dict(stages=st, total_median_ms=float(tot.median()), total_mean_ms=float(tot.mean()),
                               pnp_success=f"{ok[method]}/{len(queries)}")
        # power during this method's stages
        wd = df[df.method == method]
        pw = power_df[(power_df.wall >= wd.wall_start.min()) & (power_df.wall <= wd.wall_end.max())]
        summary[method]["gpu"] = dict(power_limit_W=sorted(pw["enforced.power.limit"].dropna().unique().tolist()),
                                      power_draw_median_W=float(pw["power.draw"].median()),
                                      power_draw_max_W=float(pw["power.draw"].max()),
                                      pstates=sorted(pw.pstate.str.strip().unique().tolist()),
                                      sm_clock_median_MHz=float(pw["clocks.sm"].median()))
    summary["e2vid"]["e2vid_stage"] = e2vid
    summary["e2vid"]["total_median_ms_incl_reconstruction"] = summary["e2vid"]["total_median_ms"] + e2vid["ms_per_query_interval"]
    ee = summary["einexus_mnn"]
    ee["total_median_ms_incl_e2vid_retrieval"] = (ee["total_median_ms"] + summary["e2vid"]["stages"]["global_retrieval"]["median_ms"]
                                                  + e2vid["ms_per_query_interval"])
    pw = power_df[(power_df.wall >= e2vid_wall[0]) & (power_df.wall <= e2vid_wall[1])]
    e2vid["gpu"] = dict(power_limit_W=sorted(pw["enforced.power.limit"].dropna().unique().tolist()),
                        power_draw_median_W=float(pw["power.draw"].median()), power_draw_max_W=float(pw["power.draw"].max()),
                        pstates=sorted(pw.pstate.str.strip().unique().tolist()), sm_clock_median_MHz=float(pw["clocks.sm"].median()))
    lim = power_df["enforced.power.limit"].dropna()
    machine = dict(
        cpu=subprocess.run("lscpu | grep 'Model name' | cut -d: -f2", shell=True, capture_output=True, text=True).stdout.strip(),
        gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, torch=torch.__version__,
        torch_threads=torch.get_num_threads(), python=platform.python_version(),
        on_ac=open("/sys/class/power_supply/AC/online").read().strip() == "1" if Path("/sys/class/power_supply/AC/online").exists() else None,
        power_limit_W_min=float(lim.min()), power_limit_W_max=float(lim.max()),
        pstates_seen=sorted(power_df.pstate.str.strip().unique().tolist()),
        power_samples=len(power_df), wall_seconds=time.time() - t_begin)
    res = dict(machine=machine, sequence=cfg["sequence"], n_queries=args.queries, warmup=WARMUP,
               window=window["tag"], methods=summary)
    Path("results/runtime_benchmark.json").write_text(json.dumps(res, indent=2))
    per_q.to_csv("results/runtime_benchmark.csv", index=False)

    print(f"\n[machine] {machine}")
    print(f"{'method':<13}" + "".join(f"{s:>17}" for s in stages) + f"{'total':>10}  power limit / draw / P-state")
    for method in METHODS:
        st = summary[method]["stages"]
        g = summary[method]["gpu"]
        print(f"{method:<13}" + "".join(f"{st[s]['median_ms']:9.1f} ms {st[s]['device']:<4}" if s in st else f"{'-':>17}"
                                        for s in stages)
              + f"{summary[method]['total_median_ms']:8.1f} ms  {g['power_limit_W']} W / {g['power_draw_median_W']:.1f} "
                f"(max {g['power_draw_max_W']:.1f}) W / {g['pstates']}")
    print(f"[e2vid] {e2vid}")
    print(f"[einexus] total incl. E2VID retrieval: {ee['total_median_ms_incl_e2vid_retrieval']:.1f} ms")
    print("[done] results/runtime_benchmark.{json,csv}, results/runtime_power_log.csv")


if __name__ == "__main__":
    main()
