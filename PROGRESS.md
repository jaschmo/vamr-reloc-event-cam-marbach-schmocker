# Progress log

Newest entry first. Short and factual; details are in the scripts' docstrings and in `results/`.

## 2026-12-26 (Elias, final runtime benchmark)

01, 50 queries (+3 warm-up), 3 runs with 5 min pauses, RTX 3050 Ti Laptop; `results/runtime_benchmark.json`.
Median of the run medians [ms], spread (max - min) between runs in brackets; total without file reading.

| method | file read | repr. | features | retrieval | matching | PnP | total |
|---|---|---|---|---|---|---|---|
| RGB frames | 19.6 (60.3) | – | 19.7 | 70.2 | 235.7 (23.8) | 9.1 | 335.1 (21.0) |
| E2VID (without reconstruction) | – | – | 19.5 | 70.4 | 240.2 (8.2) | 9.2 | 340.2 (8.8) |
| event frame | 20.1 (21.3) | 3.3 | 19.6 | 70.0 | 236.5 (22.0) | 10.1 | 335.9 (24.3) |
| time surface | 18.2 | 9.3 | 19.9 | 70.4 | 249.4 (29.8) | 10.3 | 358.5 (30.1) |
| high-pass | 49.7 (28.2) | 12.5 | 20.1 | 70.0 | 270.5 (22.8) | 11.0 | 382.6 (24.9) |
| EI-Nexus n0.35 (E2VID pairs) | 20.8 | 27.6 | 102.3 | – | 13.7 | 17.8 | 168.3 (2.2) |
| EI-Nexus n1.4 (E2VID pairs) | 38.4 | 99.7 (10.7) | 105.5 | – | 14.3 | 15.1 | 238.9 (12.1) |
| EI-Nexus, event-frame retrieval (end to end) | 21.3 | 32.7 | 103.5 | 70.3 | 13.2 | 26.3 | 254.1 (3.6) |

- E2VID incl. reconstruction (network): 999.8 ms; EI-Nexus incl. E2VID + its retrieval: 898.4 (n0.35),
  970.1 ms (n1.4).
- **E2VID: 54.7 ms per window (median; mean 55.3), 89.5 windows per second of stream -> 4.95x slower
  than real time** (network only, = total network time / stream time, i.e. the mean; 5.7x with
  reading the events). 11.9 windows per query interval -> 660 ms per query. (The 114 windows/s
  mentioned in chat came from the 20-window test run and is wrong.)
- EI-Nexus n1.4 costs +71 ms over n0.35, almost all in the voxel grid (28 -> 100 ms).
- Run 1 read files slower (frames 80 vs 20 ms): most likely the cold disk cache.
- GPU: software power cap active in 61-70 % of the samples in every run, power limit 24.6-45.9 W, draw
  median 37-39 W, 69-70 C (max 74), thermal 2 % of samples in run 1 only, no HW slowdown. The numbers
  are from a power-limited laptop GPU.
- Script: two EI-Nexus variants, `--runs/--pause` with spread, `file_read` outside the total,
  temperature and clock event reasons logged, `--out-dir`; time surface / high-pass decay relative to
  the window end as in make_event_images.py.

## 2026-12-26 (Elias, repository cleanup for hand-in)

- **Scripts sorted** (git mv, no method code changed): main pipeline stays in `scripts/`, analyses
  are in `scripts/analysis/`, tables and figures for the report in `scripts/report/`. Commands in
  older entries below use the old paths: `scripts/<name>.py` is now `scripts/analysis/<name>.py`
  or `scripts/report/<name>.py` for the moved scripts (`analyze_bias.py`, `benchmark_runtime.py`,
  `make_latex_tables.py`, `make_paper_figures.py`, ...).
- **Check:** `--help` or an import test passes for every script; `make_latex_tables.py` and
  `make_paper_figures.py` (a–e) regenerate the stored tables and figures identically (PDFs up to
  their creation date). `benchmark_runtime.py` ran end to end on 2 queries of 01 (outputs not kept).
- Colab notebook clones `master`.
- README rewritten: overview, installation, data, one command per sequence, and a table
  "result in the report → command → output". Its former project plan is kept here:

#### Work packages (original project plan, as in the README until 26.12)

- **WP1 — RGB map + upper reference.** Build a 3D map from the RGB frames (hloc/COLMAP SfM), align
  it to the mocap ground truth (Sim(3) + hand-eye), and localize held-out RGB frames in it.
- **WP2 — Images from events.** Reconstruct images from the events (E2VID) and localize them in the
  same RGB map. The B3 baselines (event frame, time surface, high-pass integration) belong here:
  simpler event representations fed through the same `--query` pipeline, to show how much the
  reconstruction quality matters.
- **WP3 — Direct event-image matching.** Localize directly from events, without image
  reconstruction, using the event-image matcher of reference [6] (paper not yet received; candidate:
  EI-Nexus). Part of the project, not optional (supervisor's FAQ: "WP1 to WP4 are the project").
- **WP4 — Evaluation and analysis.** Compare all query types against ground truth (position/rotation
  error, recall at thresholds, failures, runtime) across sequences (lighting 00 vs 01, fast motion
  08 vs 01, other scene 09), and analyze when and why methods fail (e.g. the calibration offset of
  the event camera).

## 2026-12-26 (Elias, late)

All `run=elias`, window n0.35 unless noted, common queries per sequence.

### Rule: "window end" = time of the LAST event, for every event method
- E2VID already used it; event frame, time surface, high-pass and EI-Nexus used t_q. Both agree
  within microseconds except in a gap of the event stream: **01 frame 1755 (122 ms) and 1595
  (13 ms)** are the only affected queries. Time surface / high-pass images change there (decay
  reference); those runs were re-localized, everything else re-evaluated with the new
  `localize_queries.py --evaluate-only` (same poses, new image times). Sweep outputs too.
- Changes (01 only): time surface 5 cm 84.4 → 85.0 %; high-pass 1.59 → 1.56 cm, 2 cm 68.9 →
  69.4 %; EI-Nexus 2 cm 83.9 → 84.4 %; matcher table 01 rows +0.5…+1.1 pp. No conclusion changes.
- The example figure's rule now picks frame 1715 as the hard query (1755 is no longer hard for
  EI-Nexus).

### 01 frame 1755: a gap in the event stream
Map frames 1750 / 1760 are registered (216 / 271 3D points); the RGB query retrieves them first
(roll vs. them +5.6° / −6.4°). Before the query the event rate sits on a flat **~48.7 million
events/s plateau (readout limit)** during a fast roll (114 °/s at the query, almost all about the
optical axis; up to 255 °/s at 1740), then **no events for 234 ms** (122 ms before to 112 ms after the
query). All event methods see the scene of 122 ms earlier. E2VID (GT at its last event) 0.67 cm;
EI-Nexus was 10.2 cm / 12.4° with GT at t_q = almost exactly the motion during the gap, now 1.48 cm
under the new rule. The event frame fails for another reason: its own NetVLAD retrieval misses all
nearby map images (8 inliers); why is not clear (its image is sharp).

### Readout limit — `scripts/check_readout_limit.py`, `results/readout_limit.{json,csv}`
Bins at ≥ 90 % of the plateau: 01 77 bins (3.2 % of the sequence) + 26 empty bins, 08 6 bins, 00 / 09
none. Queries with the limit or a gap in the last 300 ms: **01: 24 of 180 (all frames 1515–1785),
08: 5 of 502**. 01 frames 1515–1605: all methods fail, RGB too (weak map region and saturation
coincide); 01 1615–1785: RGB fine, event frame / time surface fail sporadically, E2VID / high-pass /
EI-Nexus mostly ≤ 2 cm; 08: no effect (≤ 2.7 cm).

### Window sweep (all 5 event methods) — `results/window_sweep_elias.csv`, `figures/paper/window_sweep.pdf`
Median position error [cm] / recall 2 cm / 1° [%] / recall 5 cm / 2° [%]:

| 01 (180) | n0.1 | n0.35 | n0.7 | n1.4 |
|---|---|---|---|---|
| E2VID | 1.37 / 74.4 / 92.8 | 1.35 / 74.4 / 92.2 | 1.40 / 73.9 / 92.8 | 1.36 / 76.1 / 93.3 |
| event frame | 3.39 / 30.6 / 56.1 | 1.69 / 60.6 / 91.1 | 1.74 / 61.1 / 92.2 | 1.54 / 67.2 / 90.0 |
| time surface | 9.06 / 23.9 / 45.6 | 1.67 / 53.9 / 85.0 | 1.62 / 63.9 / 87.8 | 1.66 / 61.7 / 90.0 |
| high-pass | 1.74 / 57.2 / 83.3 | 1.56 / 69.4 / 91.1 | 1.53 / 71.7 / 90.6 | 1.51 / 73.3 / 93.3 |
| EI-Nexus | 1.11 / 78.9 / 91.1 | 1.05 / 84.4 / 93.9 | 0.96 / 86.7 / 92.8 | 0.97 / 89.4 / 93.3 |

| 08 (496) | n0.35 | n0.7 | n1.4 |
|---|---|---|---|
| E2VID | 1.84 / 53.6 / 97.6 | 1.79 / 52.8 / 98.0 | 1.78 / 55.2 / 97.8 |
| event frame | 2.03 / 47.8 / 92.5 | 2.03 / 46.8 / 95.6 | 1.96 / 49.6 / 95.6 |
| time surface | 2.19 / 41.5 / 87.9 | 2.09 / 44.0 / 92.7 | 2.10 / 44.0 / 93.1 |
| high-pass | 1.98 / 48.4 / 95.4 | 1.94 / 49.0 / 97.4 | 1.96 / 48.6 / 97.4 |
| EI-Nexus | 1.63 / 60.1 / 97.0 | 1.65 / 60.1 / 98.2 | 1.58 / 61.9 / 97.6 |

- **E2VID barely depends on the window** (01: 1.35–1.40 cm; its recurrent state carries information
  across windows). n0.1 (~3 ms) is too short for every memoryless method. On 08 all methods are
  flat (the forward offset dominates the 2 cm recall). EI-Nexus gains up to n0.7–1.4 on 01.
- One step (08 EI-Nexus n0.7) crashed on an HDF5 file lock between parallel jobs and was repeated.

### High-pass with Scheerlinck's constant tau = 1/(2π) s ≈ 159 ms (`highpass_ct`)
Median / 2 cm / 1° / 5 cm / 2°, constant tau vs. our tau = window duration: 00 0.93 / 79.4 / 92.8 vs
0.83 / 94.8 / 99.0; 01 1.64 / 66.1 / 83.9 vs 1.56 / 69.4 / 91.1; 08 2.29 / 41.1 / 82.9 vs 1.98 / 48.4 /
95.4; 09 2.47 / 23.7 / 100 vs 2.53 / 25.2 / 100. **The constant tau is worse or equal: our high-pass
baseline is not unfairly weak.**

### EI-Nexus with the event frame's retrieval pairs — `scripts/compare_retrieval.py`, `results/einexus_pairs.json`
Criterion fixed before the run: "similar" = recall at 2 cm / 1° and 5 cm / 2° within 3 pp on every sequence.
Δ (event frame pairs − E2VID pairs): 00 −5.2 / −4.1 pp, 01 −2.2 / −2.2, 08 −3.0 / −1.0, 09 −0.7 / 0.0 →
**"worse"** (00 exceeds 3 pp; differing queries listed in the JSON). The true nearest map image is
among the 10 retrieved: E2VID pairs 80 / 91 / 64 / 93 %, event frame pairs 65 / 67 / 43 / 75 %
(00 / 01 / 08 / 09). Runtime with event frame pairs ≈ 265 ms instead of 1066 ms.

### Exploratory calibration test (the idea came from the data) — `results/selfcal_sessions.json`
Hypothesis: the focal length changed between sessions (00 / 01: 13.02., 08: 17.02., 09: 21.02.).
cam1 intrinsics from each sequence alone (E2VID, no GT), applied to all four:

| forward offset [cm] / recall 2 cm / 1° [%] | → 00 | → 01 | → 08 | → 09 |
|---|---|---|---|---|
| official | +0.39 / 97.9 | +0.94 / 73.9 | +1.71 / 53.4 | +2.21 / 27.4 |
| from 00 (Δfx +4.96 px) | −0.74 / 93.8 | −0.70 / 87.8 | +0.52 / 90.5 | +0.73 / 90.4 |
| from 01 (Δfx +4.16 px) | −0.66 / 96.9 | −0.52 / 87.8 | +0.62 / 89.5 | +0.91 / 90.4 |
| from 08 (Δfx +8.27 px) | −1.81 / 55.7 | −2.27 / 27.8 | −0.73 / 96.8 | −0.63 / 91.9 |
| from 09 (Δfx +7.56 px) | −1.55 / 72.2 | −2.02 / 42.8 | −0.50 / 97.2 | −0.42 / 91.1 |

Prediction (fixed before the run): P1 Δfx(00, 01) < Δfx(08, 09) by > 0.73 px — **holds**; P3 no
transfer across the pairs — **holds**; P2 transfer within the pairs (|forward| ≤ 0.5 cm and recall
within 5 pp) — **fails** in 3 of 4 directions, only on the forward criterion (−0.52…−0.70 cm; recall
within the pairs as good as the own estimate). **The prediction does not hold.** Even the in-sample
estimates overshoot to −0.4…−0.7 cm.
cam0 with free intrinsics (bundle adjustment on map copies `outputs/<seq>/sfm_ba_free_cam0/`): fx
+0.40 / +0.05 / −0.35 / −0.52 %, principal point +15…+22 px, reprojection error −0.01 px: the
principal point is not determined, fx shows no session pattern (00 and 01 differ by 0.35 %) — no
evidence for a cam0 change. **No more calibration tests.**

### GT frame: event camera or RGB camera? — `scripts/check_gt_frame.py`, `results/gt_frame_check.json`
T_EC (cam1 `T_cn_cnm1`): rotvec (1.52, −0.87, 0.09)°, t (−0.50, −0.09, −1.77) cm. Fitted T_BC: rotvec
(1.47…1.88, −0.77…−1.12, −0.18…−0.50)°, t (−1.6…−2.8, +0.5…+1.5, +0.3…+1.2) cm. **D = T_BC inv(T_EC):
rotation 0.36–0.61°, translation 2.8–4.0 cm.** Predicted effect of D if B = E (forward −2.1…−3.0 cm,
rotation about y −0.10…+0.25°) does not match the measured offsets (+0.4…+2.4 cm, +0.29…+0.46°).
B = E with the current Sim(3): everything worse (RGB too). B = E with the Sim(3) refitted for
T_BC = T_EC: alignment residuals worse (0.82–1.08 cm / 0.74–1.18° vs 0.53–0.64 cm / 0.22–0.45°), RGB
recall 78 / 82 / 50 / 28 %, event methods worse. B = RGB (T_BC = I): clearly rejected (alignment
rotation 2.2–2.7°). The event offsets RELATIVE to RGB are the same under every hypothesis (T_EC links
both cameras), so the GT frame does not explain them. The free hand-eye fit stays; main table unchanged.

## 2026-12-26 (Elias, evening)

### One rule for the evaluation time: every event method at the END of its window
- `make_event_images.py`: the event frame's image time is now the window end t_q (was the mean
  event time). E2VID (last event of its window), time surface, high-pass and EI-Nexus (t_q) already
  followed this rule. All 20 `run=elias` event frame rows (default + matcher / keypoint variants, 4
  sequences) were re-localized and replaced; nothing else changed. The mean-time numbers stay as a
  sensitivity check: `results/time_convention.json` ("current") and `results/latex/time_sensitivity.tex`.
- Event frame, window end vs mean time (recall 2 cm / 1°): 00 95.9 vs 93.8 %, 01 60.6 vs 70.0 %,
  08 47.8 vs 44.2 %, 09 17.0 vs 27.4 %; its median rotation error grows on 01 / 09 (0.61 / 0.64°).
- **Two afternoon statements change** (they depended on this convention): on 08, event frame
  LightGlue vs NN is still clear raw but no longer offset-removed (83.7 vs 82.1 %); EI-Nexus vs event
  frame offset-removed on 08 is no longer clear (86.1 vs 83.7 %). All other conclusions stand.
  Re-run with the rule: `variant_comparison`, `speed_bins`, `dark_analysis`, example figure.

### LaTeX tables for the report — `scripts/make_latex_tables.py` → `results/latex/`
`run=elias`, common queries per sequence, official calibration, need `booktabs` + `multirow`.
- `main_table.tex`: 6 methods × 4 sequences, medians, recall at 2 / 5 / 10 cm, and the largest
  difference to Jan's `comparison.csv`: ≤ 3.7 percentage points and ≤ 0.11 cm everywhere except 09
  (event frame 7.4 pp, EI-Nexus 5.9 pp at 2 cm / 1°; on 09 most queries lie near 2 cm because of the
  forward offset, and one query = 0.74 pp). The event frame is compared at Jan's mean-time convention.
- `maps.tex`: registered 104/104, 184/186, 503/503, 138/138; mean reprojection error 1.28–1.40 px;
  alignment residuals median 0.53–0.64 cm / 0.22–0.45°.
- `speeds.tex`: GT speed at the query times, median / 95th percentile: 00 0.64 / 1.18 m/s,
  33 / 129 °/s; 01 0.88 / 1.21, 35 / 175; 08 0.86 / 2.33, 48 / 170; 09 0.74 / 1.20, 36 / 67.
- `time_sensitivity.tex`, `selfcal.tex` (below).

### Self-calibration test of cam1 (no ground truth) — `scripts/selfcal_intrinsics.py`
E2VID's PnP inlier matches (≤ 150 per query), map points fixed, one shared set of OPENCV intrinsics +
all query poses, Huber 2 px, sequences weighted equally; leave one sequence out, then PnP re-run on
the held-out sequence. One run, no tuning. `results/selfcal_intrinsics.json`, `results/latex/selfcal.tex`.

Estimated change of the cam1 intrinsics (4 folds): **fx +5.2…+7.0 px (+1.0–1.3 %)**, fy +4.0…+5.7,
**cx −0.06…+0.12 px** (formal σ 0.5–0.7), cy +0.42…+0.60, k1 +0.018…+0.020, k2 −0.050…−0.059.
Formal σ of fx 0.13–0.19 px, but the fold-to-fold spread is 0.73 px: **the formal uncertainties are
~5× too small.** Correlations: fx–fy 0.82, fx–k1 −0.74, k1–k2 −0.96, **cx–p2 0.95**, cy–p1 0.77;
**cx vs. each query's rotation about y: median |corr| 0.63–0.80.**

Before → after on the held-out sequence (official extrinsics in the GT):

| held out | E2VID forward offset | E2VID rotation about y | E2VID recall 2 cm/1° | EI-Nexus recall | event frame recall |
|---|---|---|---|---|---|
| 00 | +0.39 → −1.38 cm | 0.33 → 0.30° | 97.9 → 79.4 % | 82.5 → 57.7 % | 95.9 → 84.5 % |
| 01 | +0.95 → −1.79 cm | 0.36 → 0.34° | 74.4 → 52.8 % | 84.4 → 34.4 % | 60.6 → 51.7 % |
| 08 | +1.71 → +0.26 cm | 0.32 → 0.31° | 53.4 → 95.0 % | 60.7 → 94.8 % | 47.4 → 89.9 % |
| 09 | +2.21 → +0.24 cm | 0.29 → 0.27° | 27.4 → 91.1 % | 48.1 → 92.6 % | 17.8 → 81.5 % |

Control cam0 (RGB queries): fx +0.22 px, cx +0.03…+0.08 ± 0.65–0.87 px, errors unchanged (biased
towards the official values, because the maps were triangulated with them; it only shows the
procedure creates no spurious change).
- **Rotation about y: it does not disappear** (−0.01…−0.09°) and cx stays at ~0 → by the rule
  agreed beforehand, the **extrinsics are the likely cause, not cx**. Caveat: cx is strongly
  correlated with the per-query rotation (0.63–0.80) and with p2 (0.95), and the formal σ_cx is
  probably ~5× too small, so a +3.5 px cx error is not strictly excluded: this leans towards the
  extrinsics but is not decisive.
- **Forward offset: one shared cam1 intrinsic set does not explain it.** A ~1.2 % larger focal
  length removes it on 08 and 09 (and does so for all three methods, i.e. also for the independent
  EI-Nexus and event frame matches), but overshoots on 00 and 01 (−1.4…−2.3 cm, recall down). The
  reprojection-optimal intrinsics are not the GT-optimal ones on 00 / 01. **Inconclusive about the
  cause; cam1's intrinsics alone are ruled out as the explanation for all sequences.** Observation,
  not tested: the two sequences it fixes (08: 17.02., 09: 21.02.) were recorded on other days than
  00 / 01 (13.02.), all with `calib_01`. Possible next step: self-calibrate on 00 + 01 only vs 08 + 09 only.
- The main table keeps the official calibration.

## 2026-12-26 (Elias, afternoon)

All `run=elias`, window n0.35 unless noted, common queries per sequence. Event frame still evaluated
at its MEAN event time here (changed to the window end afterwards, see the next entry). McNemar
p-values are too optimistic (queries 133 ms apart are not independent); "clear" = p < 0.05 with and
without the longest block of consecutive queries favouring the winner (`scripts/compare_variants.py`).

### Matcher comparison: {E2VID, event frame, EI-Nexus} x {NN-mutual, LightGlue}, all with E2VID's pairs
`results/variant_comparison.{json,csv}`, `results/figures/matcher_comparison.png`. New options in
`localize_queries.py`: `--matcher`, `--pairs-from`, `--max-query-keypoints` (output files get a suffix;
defaults unchanged). Recall 2 cm / 1°, raw | mean offset removed (2-fold CV):

| | 00 | 01 | 08 | 09 |
|---|---|---|---|---|
| E2VID + LightGlue | 97.9 \| 97.9 | 74.4 \| 88.3 | 53.6 \| 87.5 | 27.4 \| 94.8 |
| E2VID + NN | 97.9 \| 96.9 | 75.6 \| 88.3 | 52.2 \| 86.5 | 26.7 \| 94.1 |
| event frame + LightGlue | 95.9 \| 95.9 | 73.9 \| 86.7 | 45.6 \| 79.0 | 30.4 \| 91.1 |
| event frame + NN | 90.7 \| 95.9 | 71.7 \| 84.4 | 39.1 \| 76.0 | 19.3 \| 86.7 |
| EI-Nexus + LightGlue | 96.9 \| 94.8 | 81.1 \| 90.0 | 56.9 \| 86.1 | 41.5 \| 97.0 |
| EI-Nexus + NN | 79.4 \| 85.6 | 83.9 \| 89.4 | 60.1 \| 84.9 | 46.7 \| 95.6 |

- **EI-Nexus's weakness in the dark is the matcher**: with LightGlue 96.9 % on 00 (clear vs NN, raw
  and offset-removed), as good as E2VID. On 01 / 08 / 09 LightGlue does not help EI-Nexus.
- E2VID: matcher makes no difference. Event frame: LightGlue clearly better on 08.
- **EI-Nexus vs E2VID (same matcher, same pairs): raw clearly better on 01, 08, 09, offset-removed
  never clearly different.** Its raw lead comes from its smaller forward offset, not from better matches.
- **Keypoint control** (top 1024 query keypoints, as EI-Nexus): E2VID images never have more than
  1024 SuperPoint keypoints (median 544–617, max 873), so nothing changes; event frame (30–79 % of the
  queries above 1024): no clear change anywhere. No conclusion changes.

### EI-Nexus count:1.4 on 08 and 09 (sequences not used to choose the window)
Decision rule fixed before the run: better if raw recall is higher on both AND McNemar p < 0.05 on
at least one. 08: 60.1 → 61.9 % (p = 0.18), 09: 46.7 → 52.6 % (p = 0.057): **no clear difference**.
Offset-removed partly disagrees: 08 84.9 → 88.3 % (clear), 09 95.6 → 97.8 % (p = 0.25). Window
durations at n1.4: 08 33.5 ms, 09 71.8 ms. (00: 79.4 → 95.9 %, clear.)

### Recall and errors vs. GT speed — `scripts/analyze_speed.py`
`results/speed_bins.{csv,json}`, `results/figures/speed_bins.png`, `speed_bins_per_sequence.png`
(queries per bin in the tables and tick labels).
- No consistent speed dependence of the recall within the sequences. The pooled drop above 150 °/s
  (RGB frames too) comes from 01's weak map region (all 9 RGB failures among 01's fast queries are in
  frames 1485–1615); 08 stays at 91–98 % (5 cm / 2°) above 150 °/s.
- Real effect: rotation error above 150 °/s in 08 (n = 43) for all methods: RGB 0.2 → 0.43°, event
  frame → 0.86° (largest), E2VID → 0.59° (smallest).

### Failure cases 08, frames 2955–3005 — `scripts/failure_cases.py`
`results/figures/failure_08_peanuts_running_2955-3005.jpg`. **Not matching failures**: 540–920 inliers,
correct retrieval (nearest map image ≤ 6 cm), slower than the surroundings, RGB 0.4 cm. The error is
almost purely forward (z ≈ +5 cm) while the camera looks across the room (inliers at ~5.3 m, the
deepest part of 08); when the depth drops to 1.8 m (~frame 3060) z falls to ~2 cm. All event methods
are affected similarly (E2VID 6/6 above 5 cm, EI-Nexus 3/6, event frame 3/6): **the 18.12. "E2VID-only
failures" are the forward offset crossing the 5 cm threshold.**

### Time-convention check — `scripts/eval_time_convention.py`
`results/time_convention.{json,csv}` (current = mean time for the event frame). Moving the event frame
to its window end changes its raw recall by up to 10 points (01: 70.0 → 60.6 %, 09: 27.4 → 17.0 %,
00 / 08 up); the ranking only changes inside the middle group (event frame / high-pass / time
surface). Best fitted shifts (diagnostic only): E2VID −1.5…+6 ms, EI-Nexus −2.5…+6.5 ms.

## 2026-12-26 (Elias)

### Setup on Elias's machine
- `VAMR_RUN=elias` in `~/.bashrc`. Links in all 4 output folders: `e2vid_n0.35 -> e2vid` (Jan's
  21.12. step 3) plus links for the renamed files (`queries_`, `results_`, `pairs-query-`,
  `bias_analysis_` with `e2vid_n0.35`), so the new scripts find the 18.12. E2VID outputs. Nothing
  recomputed.
- EI-Nexus cloned (README step 5); checkpoint SHA-256 matches the Colab notebook's.
- New `run=elias` rows in `results.csv`: EI-Nexus 00 (n0.35, n0.7, n1.4) and 01 (n0.35), event
  frame 00 and 01 (n0.35). All other rows unchanged. Elias's EI-Nexus / event frame numbers agree
  with Jan's within noise (GPU vs CPU, RANSAC): EI-Nexus 00 79.4 vs 81.4 %, 01 83.9 vs 86.6 %;
  event frame 00 93.8 vs 95.9 %, 01 70.0 vs 69.3 % at 2 cm / 1°.

### 1. Leave-one-sequence-out rotation correction (E2VID) — `scripts/loso_rotation.py`
Offset for the held-out sequence = equal-weight mean of the other three sequences' mean rotation
error (good queries), applied as a corrected cam1 extrinsic rotation (Kalibr translation kept).
Median rotation error (`results/loso_rotation_e2vid_n0.35.json`):

| held out | offset from other 3 (x, y, z) | frames | before | LOSO | in-sequence 2-fold |
|---|---|---|---|---|---|
| 00 | 0.05, 0.32, 0.11° | 0.35° | 0.50° | **0.37°** | 0.38° |
| 01 | 0.02, 0.32, 0.12° | 0.29° | 0.51° | **0.33°** | 0.28° |
| 08 | 0.06, 0.33, 0.08° | 0.22° | 0.49° | **0.32°** | 0.31° |
| 09 | 0.10, 0.34, 0.09° | 0.44° | 0.47° | **0.46°** | 0.39° |

- **The rotation about y (0.29–0.36° in every sequence) transfers to unseen sequences**: on 00 and
  08 the held-out correction is as good as the one fitted on the sequence itself. On 01 it is only
  partial (01 has an extra 0.18° about x the others do not have). **09 is inconclusive** (its frames
  are at 0.44° themselves, so the 0.3° offset hardly moves the median).
- The x / z parts differ between sequences by up to 0.2°: not a shared calibration error.
  Transferring only the y part is not better than the full offset.
- Position changes by ≤ 0.010 cm (GT camera centre moves ≤ 0.011 cm), as expected from the
  1.84 cm baseline.

### 2. EI-Nexus in the dark (00 vs 01) — `scripts/analyze_dark.py`
`results/dark_analysis.json`, `results/figures/dark_analysis.png`, `dark_examples.png`. Medians, n0.35:

| | recall 2 cm/1° | PnP inliers | inlier ratio | inlier grid coverage | rotation scatter after mean offset | window |
|---|---|---|---|---|---|---|
| E2VID 00 / 01 | 97.9 / 74.4 % | 381 / 467 | 0.88 / 0.90 | 0.67 / 0.71 | 0.38 / 0.27° | 6.5 / 11.0 ms |
| event frame 00 / 01 | 93.8 / 70.0 % | 360 / 461 | 0.85 / 0.86 | 0.60 / 0.66 | 0.40 / 0.30° | 6.7 / 11.3 ms |
| EI-Nexus 00 / 01 | 79.4 / 83.9 % | 157 / 443 | 0.24 / 0.45 | 0.38 / 0.65 | 0.47 / 0.29° | 6.7 / 11.3 ms |
| EI-Nexus 00, n0.7 / n1.4 | 91.8 / 95.9 % | 193 / 234 | 0.29 / 0.35 | 0.44 / 0.44 | 0.43 / 0.37° | 13.3 / 26.1 ms |

- **Longer windows recover EI-Nexus's recall on 00** (79 → 92 → 96 %, the event frame's level).
- **But the window alone does not explain the weaker matches**: at n0.7 the 00 window (13.3 ms) is
  already longer than 01's (11.3 ms), and EI-Nexus still has fewer than half the inliers at a lower
  ratio. The event frame, with the same 6.6 ms window, keeps 360 inliers at ratio 0.85: the window
  contains enough scene structure.
- **What the data suggests: noisier events in the dark.** Event rate 1.7× higher despite less light
  (16.2 vs 9.6 events/ms), twice the share of isolated events (3.1 vs 1.4 %), fine grain over the
  whole dark image. EI-Nexus matches with plain mutual nearest neighbour, i.e. only on descriptor
  quality; its inlier ratio halves in the dark while LightGlue's (E2VID, event frame) does not.
- **Inconclusive**: noise vs. domain gap (MVSEC, 0.4 s windows) cannot be separated with this data,
  and E2VID / event frame vs EI-Nexus also differ in the matcher (next: matcher comparison).

### 3. Runtime per query and stage — `scripts/benchmark_runtime.py`
01, 50 queries (+3 warm-up), all methods in one run, alone on the GPU, on AC. i7-11370H, RTX 3050 Ti
Laptop. Median ms per query (`results/runtime_benchmark.{json,csv}`, power log `runtime_power_log.csv`):

| method | input | representation | local features | NetVLAD + retrieval | matching (10 pairs) | PnP | total |
|---|---|---|---|---|---|---|---|
| RGB frame | 81.5 cpu (PNG read) | – | 19.5 gpu | 69.7 gpu | 224.9 gpu | 8.4 cpu | 402 |
| E2VID | – | 804 gpu (12 windows) | 19.6 gpu | 69.9 gpu | 225.9 gpu | 9.2 cpu | 1129 |
| event frame | 19.6 cpu | 3.3 cpu | 19.6 gpu | 70.2 gpu | 227.5 gpu | 10.1 cpu | 350 |
| time surface | 18.2 cpu | 9.3 cpu | 19.8 gpu | 70.2 gpu | 257.4 gpu | 10.0 cpu | 383 |
| high-pass | 81.9 cpu (5 tau of events) | 12.4 cpu | 20.1 gpu | 70.2 gpu | 266.9 gpu | 11.5 cpu | 478 |
| EI-Nexus | 20.5 cpu | 33.4 cpu | 104.2 gpu | (E2VID's pairs) | 14.7 gpu (MNN) | 18.6 cpu | 192 (1066 incl. E2VID retrieval) |

- **E2VID: 54.8 ms per window (network) + 12.2 ms reading events; 89 windows per stream second on
  01 → real-time factor 6.0** (4.9 network only), ~12 windows = 804 ms per query interval. It must
  process every window, not only those at queries.
- LightGlue on 10 pairs (~23 ms per pair) dominates all image-based methods.
- Power during the run: P0 throughout under load; the **enforced power limit varied between 32 and
  46 W** (45.9 W most of the time), draw median 40 W (5–95 %: 15–47 W), max 71 °C.
- **This corrects the 18.12. hardware note:** the 16 W cap was real then (P5 under load,
  265 ms per E2VID window), but it is a power state, not a fixed property of the laptop. In the
  state above E2VID is ~4.8× faster. Report the benchmark numbers with this power state.

### 4. Figure with example queries — `scripts/figure_examples.py`
`results/figures/01_peanuts_light_examples.jpg` (caption with the selection rule in the figure and in
`01_peanuts_light_examples.txt`). Easy: frame 1275 (all four methods < 0.9 cm). Hard: frame 1755
(RGB frame 0.64 cm, E2VID 0.67 cm, event frame fails with 8 inliers, EI-Nexus 10 cm).

## 2026-12-24 (Jan)

### Done since 22.12.
- **All four sequences now have every method on the same map and the same queries:** RGB frames,
  E2VID, event frame, time surface, high-pass (WP2) and EI-Nexus + mutual nearest neighbour
  (WP3), all with the window n0.35. 01, 09, 00: Jan's machine, CPU (`run=jan`); 08: Colab GPU
  (`run=jan_colab`).
- **Window sweep on 01 (WP4):** `scripts/sweep_windows.sh` (event images + EI-Nexus; E2VID left
  out, ~1 h per window on a CPU).
- `run_sequence.sh` now also runs EI-Nexus (`EINEXUS=0` skips it) and the bias analyses of all
  event types.
- `scripts/collect_results.sh`: copies the small result files of `outputs/<seq>/` (not in git)
  to `results/per_sequence/<seq>/`: `comparison.{csv,png}`, `bias_analysis_*.{json,png}`,
  `errors_*.png`, previews of the event images. **Use these for the report.**
- Colab notebook: data and weights can come from Drive (`MyDrive/vamr/data/`, `.../weights/`;
  the EDS server stopped answering Colab), SHA-256 check of the weights, archives unpacked into
  the sequence folder, progress output of the Drive copies.

### Results: all sequences (window n0.35, common queries per sequence)
Median position / rotation error, recall at 2 cm / 1° and at 5 cm / 2°. Sources:
`results/per_sequence/<seq>/comparison.csv` (08: Colab run, its files are on Jan's Drive).

| sequence | frames | E2VID | **EI-Nexus** | event frame | high-pass | time surface |
|---|---|---|---|---|---|---|
| 00 dark (97) | 0.53 cm / 0.37°, 99.0 / 100 % | **0.87 cm**, 97.9 / 100 % | 0.97 cm, 81.4 / 96.9 % | 0.89 cm, 95.9 / 99.0 % | **0.82 cm**, 94.8 / 100 % | 1.11 cm, 75.3 / 88.7 % |
| 01 light (179) | 0.57 cm / 0.29°, 88.3 / 91.6 % | 1.40 cm, 76.0 / 92.2 % | **1.02 cm, 86.6 / 93.9 %** | 1.47 cm, 69.3 / 88.8 % | 1.51 cm, 71.5 / 91.6 % | 1.78 cm, 57.5 / 82.7 % |
| 08 running (496) | 0.67 cm / 0.22°, 98.0 / 100 % | 1.83 cm, 52.8 / 97.4 % | **1.64 cm, 58.5 / 97.6 %** | 2.08 cm, 42.9 / 92.1 % | 1.97 cm, 48.0 / 95.6 % | 2.24 cm, 41.9 / 86.5 % |
| 09 ziggy (135) | 0.57 cm / 0.43°, 96.3 / 100 % | 2.48 cm, 25.9 / 100 % | **2.06 cm, 40.7 / 100 %** | 2.49 cm, 20.0 / 98.5 % | 2.51 cm, 22.2 / 100 % | 2.53 cm, 23.7 / 94.1 % |

Mean offset of the good queries (rotation about camera y / forward z), from `bias_analysis_*.json`:

| sequence | E2VID | EI-Nexus | event frame | high-pass | time surface |
|---|---|---|---|---|---|
| 00 | +0.33° / +0.40 cm | +0.37° / +0.10 cm | +0.32° / +0.35 cm | +0.33° / +0.43 cm | +0.31° / +0.45 cm |
| 01 | ≈ +0.33° / +0.95 cm (Elias) | +0.39° / +0.64 cm | +0.34° / +1.06 cm | +0.40° / +1.19 cm | +0.39° / +1.26 cm |
| 09 | +0.29° / +2.22 cm | +0.32° / +1.75 cm | +0.23° / +2.28 cm | +0.33° / +2.39 cm | +0.34° / +2.35 cm |

- **EI-Nexus is the best event method on 01, 08 and 09, but not on 00 (dark)**: there it is behind
  E2VID, high-pass and event frame (81 % vs 98 % at 2 cm / 1°). Cause still open (fewer or worse
  keypoints in the dark? domain gap?); see the open tasks.
- **Every event method has the rotation offset of about +0.3–0.4° about y in every sequence;**
  the frames do not. This confirms the cam1 calibration as the cause (see the 21.12. findings).
- **The forward offset depends on the sequence, not on the method** (00 ≈ +0.4, 01 ≈ +1, 08 ≈
  +1.7, 09 ≈ +2.3 cm). EI-Nexus has the smallest one everywhere, which explains much of its lead at
  2 cm. On 08 and 09 almost all event queries are within 5 cm / 2°, so the 2 cm recall there
  mostly measures this offset, not the feature method.
- Our frames and E2VID numbers agree with Elias's runs of 18.12. within RANSAC noise (e.g. 09
  E2VID 2.48 vs 2.41 cm, 00 0.87 vs 0.83 cm).

Window sweep on 01 (median position error / recall at 2 cm / 1°, 179 common queries; n = events
per pixel, n0.35 ≈ 11 ms median here):

| method | n0.1 | n0.35 | n0.7 | n1.4 | t20ms |
|---|---|---|---|---|---|
| EI-Nexus | 1.18 cm / 81.6 % | 1.02 / 86.6 | 1.02 / 87.2 | 1.03 / 89.9 | 1.10 / 86.0 |
| high-pass | 1.68 / 58.1 | 1.51 / 71.5 | 1.49 / 69.3 | 1.47 / 72.1 | 1.54 / 67.0 |
| event frame | 3.08 / 35.2 | 1.47 / 69.3 | 1.49 / 68.2 | 2.43 / 31.8 | 1.47 / 63.7 |
| time surface | 5.29 / 27.9 | 1.78 / 57.5 | 1.60 / 68.2 | 1.58 / 63.7 | 1.65 / 64.2 |

- n0.1 (~3 ms) is too short for all methods; the event frame smears at n1.4; EI-Nexus barely
  depends on the window; a fixed time window is not better than a fixed event count.
- One sequence only and chosen on the test data: 1 % ≈ 2 queries. A check on 09 or 00 with a
  window fixed in advance (e.g. n0.7) is still open.

### For Elias: what is left to finish the project and the report

**1. Merge branch `wp2-baselines-colab` into `master`.** Follow "For Elias: ... how to merge"
in the 21.12. entry below; it is still valid. Two differences:
- You do not need to re-run anything: all results are in `results/results.csv` and
  `results/per_sequence/`. Steps 3–4 there (links and the test on 09) are only needed if you want
  to run scripts on your own outputs.
- To run EI-Nexus yourself, do setup step 5 of the README first (clone + checkpoint).
After the merge, set `BRANCH = "master"` in the first code cell of `colab/run_sequence.ipynb`
and commit.

**2. Which numbers to use in the report**
- One consistent set, every method on the same map and queries: `run=jan` for 00, 01, 09 and
  `run=jan_colab` for 08, window `n0.35`. Main table = the table above
  (`results/per_sequence/<seq>/comparison.csv`, common queries).
- Your `run=elias` rows (frames + E2VID, 18.12.) stay in `results.csv`; they agree within noise
  and can be mentioned as a repeatability check.
- Figures: `results/per_sequence/<seq>/` (comparison, bias analyses, error plots, previews of
  every event representation) and your `results/figures/`.

**3. Write the report** (we hand in one report together). Proposed structure, with what each part
must contain:

| section | content | where to find it |
|---|---|---|
| Introduction | task, EDS dataset, the four sequences and why (dark, light, fast motion, other scene) | README, your 18.12. entry |
| WP1 map + frame localization | hloc pipeline (NetVLAD retrieval, SuperPoint, LightGlue, PnP-RANSAC), **interleaved map/query split (map every 10th frame, queries halfway) and that it is optimistic** (Pablo), alignment to mocap: joint Sim(3) + hand-eye `T_body_cam` (`refine_sim3_handeye`), **our own hand-eye estimate** (Pablo: fine, describe it) | `build_map.py`, `common.py` |
| WP2 event images | E2VID run continuously, **only past events** (Pablo: say so); baselines event frame, time surface, high-pass (Scheerlinck 2018); window definition (events per pixel, ending at the query time); cam1 intrinsics, GT of the event camera | `reconstruct_e2vid.py`, `make_event_images.py`, `event_io.py` |
| WP3 EI-Nexus | event extractor distilled from SuperPoint, so its descriptors match our map directly (checked: identical image SuperPoint weights); voxel grid with 16 bins, undistorted events, MVSEC checkpoint, mutual nearest neighbour, E2VID retrieval pairs; **domain gap** (Pablo: report it): MVSEC/DAVIS346 346×260 and 0.4 s windows vs. EDS 640×480 and ~11 ms | `einexus_features.py`, 22.12. entry |
| Evaluation | metrics (median errors, recall at 2 cm / 1°, 5 cm / 2°, 10 cm / 5°), common query sets, queries without events skipped | `localize_queries.py`, `compare_queries.py` |
| Results | main table (all sequences × methods), window sweep, bias table, example images | tables above |
| Discussion | calibration offset about y (all event methods, all sequences; Kalibr σ ±0.025°, so ~13σ); sequence-dependent forward offset; EI-Nexus best except in the dark; when E2VID pays off; limits: optimistic split, one window chosen on 01, runtimes not representative (CPU / 16 W GPU / Colab) | 21.12. and 18.12. findings |
| Conclusion | event images localize in an RGB map at ~1–2.5 cm / ~0.5°; a learned direct event matcher (EI-Nexus) is the best on 3 of 4 sequences without any training on EDS; the remaining gap to the frames is mostly a systematic calibration offset | |

**4. Still open (agree with Jan who takes what; in order of value for the report)**
1. **00: why EI-Nexus is weaker in the dark.** Compare its inspection images
   (`outputs/00_peanuts_dark/einexus_mnn_n0.35/images/`, on Jan's machine; or run EI-Nexus on your
   own 00 outputs, ~5 min CPU) and inlier counts with 01; one or two sentences and a figure are
   enough.
2. **Leave-one-sequence-out rotation correction** (your earlier suggestion): estimate the y offset
   on three sequences, apply it to the fourth. If it transfers, the calibration explanation is
   confirmed.
3. **Window check on 09 or 00** with a window fixed in advance:
   `scripts/sweep_windows.sh configs/09_ziggy_flying_pieces.yaml count:0.7` (~45 min CPU).
4. **08 failures** around frames 2955–3005: look at the E2VID and EI-Nexus images.
5. Optional: WP3 step 2 (EI-Nexus fine-tuned LightGlue, needs undistorted map images); comparison
   with the EDS hand-eye result. Otherwise mention them as future work.

## 2026-12-22 (Jan)

### Supervisor's answers (Pablo, by email)
These answer the questions listed under "Open" and "Decisions (until Pablo answers)" in Elias's
entry of 2026-12-18.

| Question | Answer | What it means for us |
|---|---|---|
| References [1]-[3] | Our guesses are right. | none |
| Reference [6] for WP3 | **EI-Nexus** (Yi et al., WACV 2025, https://arxiv.org/abs/2410.21743). Code and pretrained checkpoints: https://github.com/ZhonghuaYi/EI-Nexus_official. Trained on MVSEC/EC, not EDS: expect a domain gap and report it. | WP3 can start. The report must discuss the domain gap (sensor DAVIS346 at 346x260 vs. EDS event camera at 640x480, other scenes, other event rate). |
| Hand-eye (body-to-camera) | Our own estimate is fine; describe it in the report. | Describe the joint Sim(3) + T_body_cam fit (`refine_sim3_handeye` in `common.py`) in the method section. The comparison with the EDS hand-eye result is optional. |
| Continuous E2VID | Fine if it only uses past events; say which we used. | Ours only uses past events: each query gets the image of the last window that ends before the query time. The baselines (event frame, time surface, high-pass) also use only the window ending at the query time. State this in the report. |
| Map/query split | The interleaved split is fine; mention in the report that it is optimistic. | Report: every query lies halfway between two map frames (map every 10th frame, queries offset 5), so viewpoints are always close to the map: an optimistic setting. |
| Choice of sequences | Good choice (00, 01, 08, 09). | Keep them. |

### WP3: first facts about EI-Nexus (from the paper and the repository)
- Code and checkpoints are public (GPL-3.0: clone and import from its own folder, as for E2VID;
  do not copy its files into our repository). Relevant checkpoints: `MVSEC_EI_SP_MNN_Stage1.pth`
  (event extractor, nearest-neighbour matching) and `MVSEC_EI_SP_LG_ft_Stage2.pth` (with
  fine-tuned LightGlue, the paper's best variant).
- Its image side is the original SuperPoint (`superpoint_v1.pth`), probably the same weights as
  our map's hloc `superpoint_aachen` (still to check by comparing the files). If so, the event
  descriptors are trained to match the descriptors in our map.
- Event input: voxel grid with 16 time bins, normalized over the pixels with events; window 0.4 s
  on MVSEC. Keypoints: top 1024, NMS radius 4, 4 px border. Expects undistorted (rectified)
  events and images.
- Planned: step 1 = event features + nearest-neighbour matching against the existing map (no new
  map); step 2 = fine-tuned LightGlue with SuperPoint on the undistorted map images and new 3D
  points triangulated on the existing poses; step 3 = same evaluation as WP2.

### WP3 step 1 done: EI-Nexus + mutual nearest neighbour (01, Jan's machine, CPU)
- **Checked: EI-Nexus's image extractor is exactly our map's SuperPoint** (all 24 weight tensors
  of the checkpoint's `image_extractor` identical to hloc's `superpoint_v1.pth`). So its event
  descriptors are matched directly against the existing map; no new map.
- `scripts/einexus_features.py`: per query, events of the window ending at the query time
  (past only) -> undistorted (cam1 calibration, same K; EI-Nexus was trained on rectified events)
  -> EI-Nexus voxel grid (16 bins) + event mask -> event extractor (MVSEC checkpoint
  `MVSEC_EI_SP_MNN_Stage1.pth`, top 1024) -> keypoints back to raw sensor coordinates -> written
  into the map's feature file. Inspection images (events + keypoints) in
  `outputs/<seq>/einexus_mnn_<tag>/images/`. ~3 s per query on the CPU.
- `localize_queries.py --query einexus_mnn`: new generic hook in `QuerySpec`
  (`features_given`, `pairs_from`, `matcher`): features already in the file, retrieval pairs of
  E2VID reused (`einexus.pairs_from` in `base.yaml`, so only the matching differs from WP2),
  hloc `NN-mutual` matcher. Results row: `WP3_einexus`, `local_feat=einexus_sp_mvsec`,
  `global_feat=pairs:e2vid_n0.35`.
- EI-Nexus is cloned to `~/EI-Nexus_official` (GPL-3.0, not copied into our repository); only
  its extractor module and voxel-grid function are imported. Setup:
  `git clone https://github.com/ZhonghuaYi/EI-Nexus_official ~/EI-Nexus_official`, checkpoint
  from its GitHub release `v1.0,0` into `~/EI-Nexus_official/checkpoints/`.

All query types on the same map and the same 180 queries of 01 (window n0.35 for all event types):

| query | median | 2 cm / 1° | 5 cm / 2° | 10 cm / 5° | rotation about y (bias) |
|---|---|---|---|---|---|
| frames | 0.58 cm / 0.29° | 88.3 % | 91.7 % | 94.4 % | +0.07° |
| **EI-Nexus + MNN (WP3)** | **1.02 cm / 0.54°** | **86.1 %** | **93.3 %** | 94.4 % | +0.39° |
| E2VID (WP2) | 1.40 cm / 0.51° | 76.1 % | 92.2 % | 95.0 % | ≈ +0.33° |
| high-pass | 1.52 cm / 0.54° | 71.1 % | 91.1 % | 93.3 % | +0.40° |
| event frame | 1.48 cm / 0.53° | 68.9 % | 88.3 % | 90.6 % | +0.34° |
| time surface | 1.79 cm / 0.55° | 57.2 % | 82.2 % | 86.1 % | +0.39° |

- **EI-Nexus beats E2VID on 01** despite the domain gap (trained on MVSEC, DAVIS346), with the
  simplest matcher and a window it was not trained for (0.35 events per pixel, ~11 ms, vs. 0.4 s
  on MVSEC). Its 2 cm / 1° recall is close to the RGB frames'.
- **The +0.39° rotation about y is there too**: all five event methods have it, the frames do
  not. This makes the event camera's calibration (extrinsic rotation or cx ≈ +3.7 px) the cause.
  Removing the constant offset (2-fold CV) gives 0.86 cm / 0.31°.
- Gross errors: 11 of 12 are frames 1515–1605 and 1725, where the RGB frames fail too (map); only
  frame 1755 fails for EI-Nexus alone.

### Next for WP3
- Window sweep (`--window count:1`, `count:3`, `time:50`, ...): the trained window was 0.4 s on
  MVSEC; the right amount of events per pixel for EDS is open.
- Step 2: fine-tuned LightGlue (`MVSEC_EI_SP_LG_ft_Stage2.pth`), needs the undistorted map.
- Sequences 00, 08, 09 on Colab: `colab/run_sequence.ipynb` now also clones EI-Nexus, downloads
  the checkpoint and runs `einexus_features` -> `localize_einexus_mnn` -> `analyze_bias_einexus_mnn`
  (setting `EINEXUS = True`). For 08, whose other steps are done, only these steps run.

## 2026-12-21 (Jan)

### Done
- **Event window is now a setting:** `events.window` in `configs/base.yaml` (`count` with events
  per pixel, or `time` with ms), overridable with `--window count:0.35` / `--window time:20` in
  every event script. Its tag is in the output folder (`outputs/<seq>/e2vid_n0.35/`), in all file
  names (`queries_e2vid_n0.35.csv`, `bias_analysis_e2vid_n0.35.json`, ...) and in the new `window`
  column of `results.csv` (part of the row key), so window sweeps for WP4 don't overwrite each
  other. Existing rows got `n0.35` (E2VID) / empty (frames).
- **`scripts/make_event_images.py`: the WP2 baselines** event frame, time surface and high-pass
  (Scheerlinck 2018, events only), one image per query from the window ENDING at the query time.
  ~40 s for all three on 01 (only the events before each query are read). Localized with
  `localize_queries.py --query event_frame|time_surface|highpass`.
- `scripts/event_io.py`: reads `events.h5` by time (binary search), so no full load (01 has 340 M
  events). Checked: consecutive time windows lose/duplicate no events.
- `scripts/compare_queries.py`: all query types of a sequence on the SAME queries (E2VID skips the
  queries after the event stream) -> `comparison.{csv,png}`.
- `analyze_bias.py --query <kind> [--window ...]` works for every event type.
- `run_sequence.sh` also runs the baselines and the comparison.

### For Elias: what changes for you and how to merge branch `wp2-baselines-colab`
The branch is based on your last commit `e9b0b40`. Your scripts are edited, not replaced: same
names, same options. Three things work differently, see below.

**Your work is kept**
- `results.csv` has a new column `run` (who/where produced a row), and it is part of the row key.
  All your rows have `run=elias` and the same values as before. A run only replaces its OWN
  earlier rows; Jan's 01 E2VID run is a separate row (`run=jan`). Colab rows (`run=jan_colab`)
  are added with `scripts/merge_results.py`, which never changes or removes rows of another run.
- Your output folders and files are not renamed or deleted; new runs write next to them.

**1. Look at the branch**

    git fetch origin
    git checkout wp2-baselines-colab
    git diff master --stat

**2. Set your run label.** It is now required: without it, `localize_queries.py` and
`run_sequence.sh` stop before doing any work.

    export VAMR_RUN=elias        # best in ~/.bashrc

**3. Connect your existing E2VID images to the new names** (a link only; nothing is recomputed
or deleted). New names: `e2vid/` -> `e2vid_n0.35/`, `queries_e2vid.csv` ->
`queries_e2vid_n0.35.csv`, `bias_analysis.json` -> `bias_analysis_e2vid_n0.35.json`.

    for s in 00_peanuts_dark 01_peanuts_light 08_peanuts_running 09_ziggy_flying_pieces; do
        ln -s e2vid outputs/$s/e2vid_n0.35
    done

**4. Test on one sequence**

    python scripts/localize_queries.py  --config configs/09_ziggy_flying_pieces.yaml --query e2vid
    python scripts/make_event_images.py --config configs/09_ziggy_flying_pieces.yaml --kind all --preview
    for k in event_frame time_surface highpass; do
        python scripts/localize_queries.py --config configs/09_ziggy_flying_pieces.yaml --query $k
    done
    python scripts/compare_queries.py   --config configs/09_ziggy_flying_pieces.yaml
    python scripts/analyze_bias.py      --config configs/09_ziggy_flying_pieces.yaml

The E2VID numbers should be very close to your row (2.41 cm, 27.4 %): same map, same images,
only RANSAC can change them slightly. If they differ clearly, something is broken: tell Jan.

**5. Merge**

    git checkout master
    git pull
    git merge --no-ff wp2-baselines-colab
    git push

If you committed to `master` after `e9b0b40`, there may be conflicts:
- PROGRESS.md: keep both entries, newest first.
- results/results.csv: keep the branch version (with the `run` and `window` columns) and add
  your new rows with `run=elias` (and `window=n0.35` for E2VID).

**Smaller changes to know about**
- `bias_analysis_*.json`: keys renamed `only_e2vid` -> `only_events` and
  `e2vid_minus_frames_gap` -> `events_minus_frames_gap`.
- The config key `e2vid.num_events_per_pixel` is replaced by `events.window` (default
  unchanged: 0.35).
- `reconstruct_e2vid.py` now reads events through `scripts/event_io.py`. For count windows the
  logic is the same; not compared byte for byte with your images (E2VID takes 52 min per
  sequence on Jan's CPU).
- `run_sequence.sh` now also runs the baselines and the comparison; not yet tested start to
  finish.
- `colab/run_sequence.ipynb` clones the branch `wp2-baselines-colab` by default (`BRANCH` in its
  first code cell). After the merge, set `BRANCH = "master"` there and commit that.

### Results (01 only; Jan's machine has only this sequence, CPU only)
Same map as before (frames 0.58 cm / 0.29°, 88 % at 2 cm / 1°). Common 180 queries, window n0.35:

| query | median | 2 cm / 1° | 5 cm / 2° | mean rotation about y | mean z offset |
|---|---|---|---|---|---|
| frames | 0.58 cm / 0.29° | 88.3 % | 91.7 % | +0.07° | −0.06 cm |
| event_frame | 1.48 cm / 0.53° | 68.9 % | 88.3 % | +0.34° | +1.06 cm |
| highpass | 1.52 cm / 0.54° | 71.1 % | 91.1 % | +0.40° | +1.19 cm |
| time_surface | 1.79 cm / 0.55° | 57.2 % | 82.2 % | +0.39° | +1.26 cm |
| E2VID (Elias, 18.12.) | 1.35 cm / 0.51° | 74.4 % | 92.2 % | ≈ +0.33° | +0.95 cm |

### Findings
- **The rotation offset about y and the forward offset are NOT caused by E2VID.** The three
  baselines have no network and show the same offsets (+0.34–0.40° about y, +1.1–1.3 cm in z).
  So they come from the event camera's geometry (cam1 calibration: extrinsics rotation, or
  cx ≈ +3–4 px), or from something every event image shares, but not from the reconstruction.
- Kalibr's own uncertainty for this calibration (`results-cam-...txt`) is ±0.025° for the
  rotation about y and ±0.11 px for cx: the measured offset is ~13 sigma / ~30 sigma of that.
  Kalibr's sigmas are known to be optimistic, but this is worth one sentence in the report.
  The camchain in `01_calib_results.zip` (IMU calibration) has the identical cam0-cam1 transform,
  so it is no independent check.
- On slow, well-lit 01, a plain event frame / high-pass image is almost as good as E2VID
  (1.48–1.52 vs 1.35 cm). Whether E2VID pays off under fast motion (08) or in the dark (00) is
  the next question: run `run_sequence.sh` for 00, 08, 09.
- After removing the constant offset (2-fold CV), the baselines reach 0.95–1.09 cm / 0.29–0.33°.

## 2026-12-18 (Elias)

### Done
- `scripts/reconstruct_e2vid.py`: E2VID images from the event stream, one per RGB query, saved
  under the query's file name in `outputs/<seq>/e2vid/images/` together with an EDS-style
  `timestamps.txt` that holds the **image time** (time of the last event in the window).
  Queries after the end of the event stream get no image.
- **`localize_frames.py` was renamed to `localize_queries.py`. The old file name no longer
  exists.** Use `--query frames` (the WP1 behaviour, reproduced query by query) or `--query e2vid`.
  Per query type it uses cam0 or cam1 intrinsics, and GT of the RGB camera at frame time or of the
  event camera at image time. Everything else is shared.
- `scripts/analyze_bias.py`: systematic-error analysis of E2VID vs. frames → `bias_analysis.{json,png}`.
- Per-sequence configs `configs/<seq>.yaml` on top of a shared `configs/base.yaml`; `config.yaml`
  is gone and `--config` is now required.
- `scripts/run_sequence.sh <config>`: full pipeline with a log in the output dir.
- 3 new sequences: 00_peanuts_dark, 08_peanuts_running, 09_ziggy_flying_pieces (plus 01 re-run
  with the same code).

### Results
Median position / rotation error and recall at 2 cm / 1°. "Offset removed" = constant
camera-frame offset removed with 2-fold cross-validation (even/odd queries). It is estimated from
the sequence's own GT, so it is a diagnostic and not a usable correction. Full numbers are in
`results/results.csv` and `outputs/<seq>/bias_analysis.json`; figures are in `results/figures/`.

| sequence | frames | E2VID | E2VID, offset removed |
|---|---|---|---|
| 00 peanuts_dark | 103/103, 0.47 cm / 0.35°, 99 % | 97/97, 0.83 cm / 0.50°, 98 % | 0.62 cm / 0.38°, 98 % |
| 01 peanuts_light | 186/186, 0.56 cm / 0.29°, 89 % | 180/180, 1.35 cm / 0.51°, 74 % | 0.90 cm / 0.28°, 88 % |
| 08 peanuts_running | 497/497, 0.61 cm / 0.22°, 99 % | 496/496, 1.83 cm / 0.49°, 54 % | 1.11 cm / 0.31°, 88 % |
| 09 ziggy_flying_pieces | 138/138, 0.54 cm / 0.44°, 96 % | 135/135, 2.41 cm / 0.47°, 27 % | 0.87 cm / 0.39°, 95 % |

- **Queries without an E2VID image:** 00: 6, 01: 6, 08: 1, 09: 3. All of them come after the end
  of the event stream, which stops 0.74 / 0.76 / 0.07 / 0.40 s before the last RGB frame. They
  are skipped, not counted as failures, so the E2VID numbers cover slightly fewer queries than
  the frames.
- 08 additionally loses 6 of its 503 queries (for both types) to 3 mocap dropouts (94–406 ms).
- 01 E2VID changed from 186 queries / 1.32 cm to 180 / 1.35 cm, because these tail queries used to
  reuse the last image.

### Findings
- **E2VID error = three parts** (from `analyze_bias.py`, queries without gross errors):
  1. **A constant rotation offset of about 0.33° about the camera y axis, the same in all four
     sequences** (0.29–0.36°; 7–19× its standard error; frames ≤ 0.09°). This points to the cam1
     calibration: either the extrinsics rotation, or cx being about +3 px off. This data can't tell
     the two apart. Removing it closes the rotation gap to the frames in every sequence.
  2. **A forward offset (camera z) of 0.4–2.2 cm that differs per sequence**
     (00: +0.39, 01: +0.95, 08: +1.71, 09: +2.21 cm). The cause is open. It is not a shared
     focal-length error: the slope against scene depth differs per sequence (−0.15 to +0.41 cm/m).
     It is the main reason for 09's low 2 cm recall.
  3. **The rest is noise at about the frames' level:** after removing the offsets, E2VID is
     0.15–0.50 cm and ≤ 0.09° behind the frames.
- **No clock offset between events and frames/mocap:** the best time shifts are inconsistent
  (+6 / −4 / +2 / +2 ms; median error −13 % in 00, ≤ 4 % elsewhere). The sensors share one
  hardware clock, so these can't come from a real clock offset.
- **Failures:** in 01, frames 1515–1615 fail for **both** query types (map/scene problem, not
  E2VID). 08 has 12 **E2VID-only** failures, including frames 2955–3005 in a row. 00 and 09 have
  no gross errors.
- **Low light (00) and fast motion (08) do NOT make the RGB frames fail** in these sequences. The
  frames reach 0.47–0.61 cm everywhere, so the RGB frames remain the upper reference.

### Decisions (until Pablo answers)
- E2VID runs continuously over the whole event stream, with the recurrent state carried along.
- Interleaved map/query split: every 10th frame goes into the map; the queries are the frames
  halfway in between (offset 5, stride 10).
- We use our own hand-eye estimate (joint Sim(3) + T_body_cam in `build_map.py`). It still has to
  be compared with the EDS `02_hand_eye_vrpn_results.zip`.

### Hardware note
Surface Laptop Studio: the RTX 3050 Ti is capped at 16 W by the platform. E2VID takes about 265 ms
per window (it ran ~39 min for 08), so the **runtimes are not representative**.

### Open
- Pablo has not answered yet: reference [6] for WP3, hand-eye, E2VID usage, split, choice of
  sequences.

### Next steps (suggested for Jan)
1. WP3 feasibility: is there public code + weights for the event-image matcher (e.g. EI-Nexus)?
2. Leave-one-sequence-out rotation correction: estimate the 0.33° offset on 3 sequences and apply
   it to the 4th. This would confirm that it is calibration and transferable.
3. z offset vs. image position of the PnP inliers (distortion hypothesis for the forward offset).
4. Look at the E2VID images of 08 around frames 2955–3005 (`outputs/08_peanuts_running/e2vid/images/`).
5. Then the B3 baselines (event frame, time surface, high-pass) via `--query`. See "Adding a query
   type" in the README.
