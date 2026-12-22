"""Shared helpers: config, calibration, frames, ground truth, Sim(3) alignment."""
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


def _merge(base, override):
    """Recursive dict merge: values in override win, nested dicts are merged key by key."""
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_yaml_with_base(path):
    """A config may name `base: <file>` (relative to itself); its own keys override the base."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    return _merge(_load_yaml_with_base(path.parent / base), cfg) if base else cfg


def load_config(path):
    """Load a per-sequence config (e.g. configs/01_peanuts_light.yaml) merged onto its base."""
    cfg = _load_yaml_with_base(path)
    missing = [k for k in ("sequence", "data_dir", "calib_file", "output_dir") if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing {missing} (use a per-sequence config, not base.yaml)")
    cfg["config_file"] = Path(path)
    cfg["data_dir"] = Path(cfg["data_dir"]).expanduser()
    cfg["calib_file"] = Path(cfg["calib_file"]).expanduser()
    cfg["output_dir"] = Path(cfg["output_dir"]).expanduser()
    return cfg


def load_calib(calib_file):
    """Returns (rgb_cam, event_cam, T_ev_rgb).

    Each camera is a dict in COLMAP OPENCV convention:
    params = [fx, fy, cx, cy, k1, k2, p1, p2] (Kalibr 'radtan' maps 1:1 to OPENCV).
    T_ev_rgb (4x4) maps points from RGB-camera coordinates to event-camera coordinates
    (Kalibr's T_cn_cnm1 of cam1).
    """
    with open(calib_file) as f:
        c = yaml.safe_load(f)

    def cam(d):
        fx, fy, cx, cy = d["intrinsics"]
        k1, k2, p1, p2 = d["distortion_coeffs"]
        w, h = d["resolution"]
        return dict(model="OPENCV", width=int(w), height=int(h),
                    params=[fx, fy, cx, cy, k1, k2, p1, p2])

    T_ev_rgb = np.array(c["cam1"]["T_cn_cnm1"], dtype=float)
    return cam(c["cam0"]), cam(c["cam1"]), T_ev_rgb


WINDOW_DEFAULT = dict(mode="count", events_per_pixel=0.35)


def event_window(cfg, override=None):
    """Event window setting -> dict(mode, value, tag).

    From the config section events.window, or from a command-line override:
        count:<events per pixel>   e.g. count:0.35  -> N = width * height * 0.35 events (tag n0.35)
        time:<milliseconds>        e.g. time:10     -> fixed 10 ms windows               (tag t10ms)
    The tag names the output folder and the results row, so every window setting is kept apart.
    """
    if override:
        mode, _, value = override.partition(":")
        w = {"mode": mode, "events_per_pixel" if mode == "count" else "duration_ms": float(value)}
    else:
        w = dict(cfg.get("events", {}).get("window") or WINDOW_DEFAULT)
    if w["mode"] == "count":
        v = float(w["events_per_pixel"])
        return dict(mode="count", value=v, tag=f"n{v:g}")
    if w["mode"] == "time":
        v = float(w["duration_ms"])
        return dict(mode="time", value=v, tag=f"t{v:g}ms")
    raise ValueError(f"unknown window mode {w['mode']!r} (use count:<events per pixel> or time:<ms>)")


def query_name(kind, window=None):
    """Name of one query setting, used for its folder and files: 'frames' or e.g. 'e2vid_n0.35'."""
    return kind if kind == "frames" else f"{kind}_{window['tag']}"


def load_frames(data_dir):
    """Frame names and timestamps [s] from images/timestamps.txt."""
    names, times = [], []
    with open(Path(data_dir) / "images" / "timestamps.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            times.append(float(parts[1]))
            names.append(parts[4])
    return names, np.array(times)


class GroundTruth:
    """Interpolates stamped_groundtruth.txt (t px py pz qx qy qz qw).

    Returns T_world_body as 4x4 matrices (body = whatever frame the GT refers to;
    build_map.py checks whether this is the RGB camera).
    """

    def __init__(self, path, max_gap_s=0.05):
        d = np.loadtxt(path, comments="#")
        order = np.argsort(d[:, 0])
        d = d[order]
        self.t = d[:, 0]
        self.p = d[:, 1:4]
        self.rot = Rotation.from_quat(d[:, 4:8])  # scipy: scalar-last (x, y, z, w)
        self.slerp = Slerp(self.t, self.rot)
        self.max_gap = max_gap_s

    def valid(self, t):
        t = np.atleast_1d(t)
        inside = (t >= self.t[0]) & (t <= self.t[-1])
        idx = np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1)
        gap = self.t[idx] - self.t[idx - 1]
        return inside & (gap <= self.max_gap)

    def __call__(self, t):
        t = np.atleast_1d(t).astype(float)
        if not np.all(self.valid(t)):
            raise ValueError("Some timestamps have no valid ground truth; filter with .valid() first.")
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = self.slerp(t).as_matrix()
        for k in range(3):
            T[:, k, 3] = np.interp(t, self.t, self.p[:, k])
        return T


def umeyama(src, dst):
    """Similarity transform with dst ~= s * R @ src + t (src, dst: Nx3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return s, R, t


def refine_sim3_handeye(sfm_C, sfm_Rwc, T_gt, s0, R0, t0, R_bc0, rot_weight=0.2, f_scale=0.02):
    """Jointly estimate Sim(3) (SfM -> world) and the fixed transform T_body_cam.

    Model per image i:  S * T_sfm_cam_i  =  T_world_body_i * T_body_cam
      position:  s R C_i + t      = p_body_i + R_world_body_i t_bc
      rotation:  R R_sfm_cam_i    = R_world_body_i R_bc
    rot_weight converts radians into metres for the residual (0.2 m/rad -> 1 deg ~ 3.5 mm).
    A robust (Huber) loss keeps a few bad images from pulling the estimate.
    Returns s, R, t, T_body_cam (4x4), per-image position errors [m], rotation errors [deg].
    """
    from scipy.optimize import least_squares

    R_gt, p_gt = T_gt[:, :3, :3], T_gt[:, :3, 3]

    def unpack(x):
        R = Rotation.from_rotvec(x[0:3]).as_matrix()
        t = x[3:6]
        s = np.exp(x[6])
        R_bc = Rotation.from_rotvec(x[7:10]).as_matrix()
        t_bc = x[10:13]
        return s, R, t, R_bc, t_bc

    def residuals(x):
        s, R, t, R_bc, t_bc = unpack(x)
        pos = s * (R @ sfm_C.T).T + t - (p_gt + R_gt @ t_bc)
        R_pred = R @ sfm_Rwc                       # camera orientation from SfM
        R_meas = R_gt @ R_bc                       # camera orientation from GT
        rot = Rotation.from_matrix(np.einsum("nji,njk->nik", R_meas, R_pred)).as_rotvec()
        return np.concatenate([pos.ravel(), rot_weight * rot.ravel()])

    x0 = np.concatenate([Rotation.from_matrix(R0).as_rotvec(), t0, [np.log(s0)],
                         Rotation.from_matrix(R_bc0).as_rotvec(), np.zeros(3)])
    sol = least_squares(residuals, x0, loss="huber", f_scale=f_scale)
    s, R, t, R_bc, t_bc = unpack(sol.x)

    T_bc = np.eye(4)
    T_bc[:3, :3], T_bc[:3, 3] = R_bc, t_bc
    pos_err = np.linalg.norm(s * (R @ sfm_C.T).T + t - (p_gt + R_gt @ t_bc), axis=1)
    rot_err = rotation_angle_deg(np.einsum("nji,njk->nik", R_gt @ R_bc, R @ sfm_Rwc))
    return s, R, t, T_bc, pos_err, rot_err


def gt_camera_poses(gt, t, T_body_cam):
    """Ground-truth camera poses T_world_cam = T_world_body * T_body_cam."""
    return gt(t) @ T_body_cam


def pose_errors(T_est, T_gt):
    """Translation [m] and rotation [deg] errors between camera-to-world poses (Nx4x4)."""
    t_err = np.linalg.norm(T_est[:, :3, 3] - T_gt[:, :3, 3], axis=1)
    r_err = rotation_angle_deg(np.einsum("nji,njk->nik", T_gt[:, :3, :3], T_est[:, :3, :3]))
    return t_err, r_err


def summarize(t_err, r_err, thresholds):
    """Median errors and recall at thresholds. Failed queries must be passed as np.inf."""
    out = dict(num_queries=int(len(t_err)),
               num_localized=int(np.isfinite(t_err).sum()),
               median_t_cm=float(np.median(t_err) * 100),
               median_r_deg=float(np.median(r_err)))
    for dt, dr in thresholds:
        out[f"recall_{dt*100:g}cm_{dr:g}deg"] = float(np.mean((t_err < dt) & (r_err < dr)) * 100)
    return out


RESULT_KEY = ("run", "experiment", "sequence", "query", "window", "global_feat", "local_feat",
              "matcher", "map_stride")


def run_label():
    """Who/where produced a result: environment variable VAMR_RUN, e.g. elias, jan, jan_colab.

    Part of the results key, so a run only ever replaces its OWN earlier rows, never those of
    another person or machine. Required: no result row without a label.
    """
    import os
    label = os.environ.get("VAMR_RUN", "").strip()
    if not label or any(c in label for c in ", \t\n"):
        raise RuntimeError("set VAMR_RUN to a short label of who/where runs this (e.g. "
                           "`export VAMR_RUN=jan`); it goes into the `run` column of results.csv")
    return label


def upsert_results_row(csv_path, row, key=RESULT_KEY):
    """Write one experiment to the results CSV, replacing an earlier row with the same key.

    The key includes `run`, so only rows of the same run label are ever replaced; rows of other
    people/machines are kept. Re-runs don't duplicate. A replaced row keeps its position; a new
    row is appended. Creates the file on first use.
    """
    import csv
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], list(row.keys())
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            r = csv.DictReader(f)
            rows = [x for x in r if any(v for v in x.values())]   # drop empty lines
            fields = list(r.fieldnames or []) + [k for k in row if k not in (r.fieldnames or [])]
    new = {k: str(v) for k, v in row.items()}
    same = [i for i, x in enumerate(rows) if all(x.get(k) == new[k] for k in key)]
    if same:
        rows[same[0]] = new
        rows = [x for i, x in enumerate(rows) if i not in same[1:]]
    else:
        rows.append(new)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def load_alignment(path):
    """Read alignment.json from build_map.py -> (s, R, t, T_body_cam)."""
    import json
    a = json.loads(Path(path).read_text())
    return a["scale"], np.array(a["R"]), np.array(a["t"]), np.array(a["T_body_cam"])


def sfm_to_world(cam_from_world_R, cam_from_world_t, s, R, t):
    """Convert one SfM pose (world-to-camera in SfM frame) to a camera-to-world 4x4 in the GT frame."""
    C = -cam_from_world_R.T @ cam_from_world_t
    T = np.eye(4)
    T[:3, :3] = R @ cam_from_world_R.T
    T[:3, 3] = s * R @ C + t
    return T


def rotation_angle_deg(R):
    """Angle of a rotation matrix (or stack of them) in degrees."""
    R = np.asarray(R)
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)))


def cam_from_world(image):
    """pycolmap compatibility: cam_from_world is a property in older and a method in newer versions."""
    cfw = image.cam_from_world
    return cfw() if callable(cfw) else cfw
