# Progress log

Newest entry first. Short and factual; details are in the scripts' docstrings and in `results/`.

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
