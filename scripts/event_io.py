"""Reading the EDS event stream (events.h5: datasets t [us], x, y, p, sorted by t).

The whole stream does not fit in memory (01_peanuts_light: 340 M events, 2.7 GB of timestamps
alone), so EventFile reads slices and finds times by binary search on the h5 dataset.
"""
import h5py
import numpy as np


class EventFile:
    def __init__(self, path):
        self.f = h5py.File(path, "r")
        self.t, self.x, self.y, self.p = (self.f[k] for k in ("t", "x", "y", "p"))
        self.n = self.t.shape[0]
        self.t_first, self.t_last = int(self.t[0]), int(self.t[-1])

    def index(self, t_us, side="left"):
        """Like np.searchsorted(t, t_us, side) on the whole stream (about 30 single reads)."""
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            v = self.t[mid]
            if v < t_us or (side == "right" and v == t_us):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def read(self, i, j):
        """Events i..j-1 as float64 [n x 4] (t [us], x, y, p), the format E2VID expects."""
        ev = np.empty((j - i, 4), dtype=np.float64)   # float64: t in us (~1.6e15) stays exact
        for c, d in enumerate((self.t, self.x, self.y, self.p)):
            ev[:, c] = d[i:j]
        return ev

    def window_before(self, t_end_us, window, width, height):
        """Events of the window that ends at t_end_us (inclusive).

        count mode: the last N = width * height * events_per_pixel events up to t_end_us.
        time mode:  all events in (t_end_us - duration, t_end_us].
        """
        j = self.index(t_end_us, "right")
        if window["mode"] == "count":
            i = max(0, j - int(width * height * window["value"]))
        else:
            i = self.index(t_end_us - window["value"] * 1e3, "right")
        return self.read(i, j)

    def close(self):
        self.f.close()


def sequential_windows(ef, window, width, height, block=5_000_000):
    """Yields (events [n x 4], t_end [us]) for consecutive windows over the whole stream.

    count mode: windows of exactly N events, t_end = time of the last event in the window.
    time mode:  windows (t0 + k*dt, t0 + (k+1)*dt], t_end = the window boundary; empty windows
                are skipped (nothing to feed to E2VID). The last, incomplete window is dropped.
    Reads `block` events at a time (each h5 read decompresses whole chunks; small reads are slow).
    """
    if window["mode"] == "count":
        n = int(width * height * window["value"])
        per_read = max(1, block // n)
        i = 0
        while i + n <= ef.n:
            k = min(per_read, (ef.n - i) // n)
            ev = ef.read(i, i + k * n)
            for m in range(k):
                w = ev[m * n:(m + 1) * n]
                yield w, w[-1, 0]
            i += k * n
        return

    dt = window["value"] * 1e3
    t_end = ef.t_first + dt
    buf, i = np.empty((0, 4)), 0          # buf: events read but not yet yielded
    while t_end <= ef.t_last:
        while (len(buf) == 0 or buf[-1, 0] <= t_end) and i < ef.n:
            j = min(i + block, ef.n)
            buf = np.vstack([buf, ef.read(i, j)])
            i = j
        k = np.searchsorted(buf[:, 0], t_end, side="right")
        if k:
            yield buf[:k], t_end
        buf = buf[k:]
        t_end += dt
