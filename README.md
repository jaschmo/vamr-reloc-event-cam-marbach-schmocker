# Relocalizing an Event Camera in a Map Built from Ordinary Images

VAMR mini-project (ETH Zurich). Goal: localize an **event camera** in a 3D map that was built only
from ordinary **RGB images**, and measure how accurate this is against motion-capture ground truth.
Dataset: [EDS](https://rpg.ifi.uzh.ch/eds.html) (RGB camera = cam0, event camera = cam1, beam
splitter, hardware-synchronized, mocap ground truth).

Current state and results: see **[PROGRESS.md](PROGRESS.md)** (dated log, newest first).

## Work packages

- **WP1 — RGB map + upper reference.** Build a 3D map from the RGB frames (hloc/COLMAP SfM), align
  it to the mocap ground truth (Sim(3) + hand-eye), and localize held-out RGB frames in it.
- **WP2 — Images from events.** Reconstruct images from the events (E2VID) and localize them in the
  same RGB map. The B3 baselines (event frame, time surface, high-pass integration) belong here:
  simpler event representations fed through the same `--query` pipeline, to show how much the
  reconstruction quality matters.
- **WP3 — Direct event-image matching (research/optional).** Localize directly from events, without
  image reconstruction, using a learned event-image matcher (reference [6], not yet confirmed by our
  supervisor; candidate: EI-Nexus).
- **WP4 — Evaluation and analysis.** Compare all query types against ground truth (position/rotation
  error, recall at thresholds, failures, runtime) across sequences (lighting 00 vs 01, fast motion
  08 vs 01, other scene 09), and analyze when and why methods fail (e.g. the calibration offset of
  the event camera).

## Setup

Tested on Windows 11 + **WSL2 (Ubuntu 24.04)**, NVIDIA RTX 3050 Ti Laptop GPU (CUDA through WSL).

1. **Conda env `vamr`** (Python 3.11). Known-working versions: torch 2.16 (CUDA 13.2), pycolmap
   4.2.1, numpy 2.4, opencv 5.1, h5py, pandas, scipy, matplotlib, pyyaml. If `conda activate vamr`
   is not available in your shell, call `~/miniconda3/envs/vamr/bin/python` directly.
2. **hloc**, installed editable from `~/Hierarchical-Localization` (with submodules):

       git clone --recursive https://github.com/cvg/Hierarchical-Localization ~/Hierarchical-Localization
       cd ~/Hierarchical-Localization && pip install -e .

3. **E2VID** in `~/rpg_e2vid` (not pip-installable; `reconstruct_e2vid.py` imports it from there):

       git clone https://github.com/uzh-rpg/rpg_e2vid ~/rpg_e2vid
       wget "http://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar" \
            -O ~/rpg_e2vid/pretrained/E2VID_lightweight.pth.tar

   Location and weights can be changed with an optional `e2vid:` section in the config
   (see the docstring of `scripts/reconstruct_e2vid.py`).
4. **Weights fix for torch >= 2.6.** `torch.load` now defaults to `weights_only=True` and refuses two
   old checkpoints: `superpoint_v1.pth` (hloc, pre-1.6 pickle format) and
   `E2VID_lightweight.pth.tar`. Load each once with `weights_only=False` (only for these trusted
   files) and save it again in the current format, keeping a backup:

       python - <<'EOF'
       import os, shutil, torch
       for p in ["~/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork/models/weights/superpoint_v1.pth",
                 "~/rpg_e2vid/pretrained/E2VID_lightweight.pth.tar"]:
           p = os.path.expanduser(p)
           shutil.copy(p, p.replace(".pth", "_orig.pth"))
           torch.save(torch.load(p, map_location="cpu", weights_only=False), p)
       EOF

   Weights are never committed (`*.pth`, `*.pth.tar` are in `.gitignore`).

## Data

    ~/data/eds/
        calib_01/      camchain-...kalibr.yaml   (calibration used for ALL sequences below)
        00_peanuts_dark/  01_peanuts_light/  08_peanuts_running/  09_ziggy_flying_pieces/
            images/          frame_*.png + timestamps.txt (RGB frames)
            events.h5        event stream (t [us], x, y, p)
            stamped_groundtruth.txt   mocap poses
            ...

All four sequences belong to calibration `calib_01` (stated on the EDS website).
Data and outputs stay out of git (`data/`, `outputs/` in `.gitignore`).

## Running

Full pipeline for one sequence (map, E2VID, localization of RGB frames and of E2VID images):

    scripts/run_sequence.sh configs/01_peanuts_light.yaml
    PYTHON=~/miniconda3/envs/vamr/bin/python scripts/run_sequence.sh configs/08_peanuts_running.yaml

It runs `build_map.py` -> `reconstruct_e2vid.py --preview` -> `localize_queries.py --query frames`
-> `localize_queries.py --query e2vid`, stops at the first error and writes a log to
`<output_dir>/run_sequence_<date-time>.log`. Single steps and the analysis:

    python scripts/build_map.py         --config configs/01_peanuts_light.yaml
    python scripts/reconstruct_e2vid.py --config configs/01_peanuts_light.yaml --preview
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query frames
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query e2vid
    python scripts/analyze_bias.py      --config configs/01_peanuts_light.yaml

`--config` is required. Summary results go to `results/results.csv`: one row per
(experiment, sequence, query type, features); a re-run replaces its row.

## Repository structure

    configs/
        base.yaml               settings shared by all sequences (calib, split, features, evaluation)
        <sequence>.yaml         per sequence: base + sequence, data_dir, output_dir
    scripts/
        common.py               config, calibration, frames, ground truth, Sim(3), metrics, results.csv
        build_map.py            WP1: split, features, SfM map, Sim(3) + hand-eye alignment to GT
        reconstruct_e2vid.py    WP2: E2VID images, one per query, with image timestamps
        localize_queries.py     WP1/WP2: localize any query type (--query frames|e2vid) + evaluation
        analyze_bias.py         analysis: systematic E2VID errors (bias, speed, clock, depth, correction)
        run_sequence.sh         full pipeline for one config, with log
    results/
        results.csv             summary numbers of all experiments (tracked)
        figures/                small key figures (E2VID previews, bias analysis) per sequence
    outputs/<sequence>/         everything generated (maps, features, images, per-query CSVs); not in git
    PROGRESS.md                 dated progress log

Adding a query type (e.g. `time_surface`): write its images to `outputs/<sequence>/<type>/images/`
with the RGB query file names plus an EDS-style `timestamps.txt`, and add the type to `EVENT_KINDS`
in `localize_queries.py`.
