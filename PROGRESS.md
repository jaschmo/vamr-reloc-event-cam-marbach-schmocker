# Progress log

Newest entry first. Short and factual; details are in the scripts' docstrings and in `results/`.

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
