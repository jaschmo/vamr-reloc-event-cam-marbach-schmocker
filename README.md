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
- **WP3 — Direct event-image matching.** Localize directly from events, without image
  reconstruction, using the event-image matcher of reference [6] (paper not yet received; candidate:
  EI-Nexus). Part of the project, not optional (supervisor's FAQ: "WP1 to WP4 are the project").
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

5. **EI-Nexus** (WP3) in `~/EI-Nexus_official` (GPL-3.0; imported from its folder, not copied),
   with the MVSEC checkpoint from its GitHub release:

       git clone https://github.com/ZhonghuaYi/EI-Nexus_official ~/EI-Nexus_official
       mkdir -p ~/EI-Nexus_official/checkpoints
       wget "https://github.com/ZhonghuaYi/EI-Nexus_official/releases/download/v1.0%2C0/MVSEC_EI_SP_MNN_Stage1.pth" \
            -O ~/EI-Nexus_official/checkpoints/MVSEC_EI_SP_MNN_Stage1.pth

   Only its event extractor module and voxel-grid function are imported; no extra packages
   beyond kornia are needed. Location and checkpoint: `einexus:` in `configs/base.yaml`.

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

    VAMR_RUN=jan scripts/run_sequence.sh configs/01_peanuts_light.yaml
    VAMR_RUN=elias PYTHON=~/miniconda3/envs/vamr/bin/python scripts/run_sequence.sh configs/08_peanuts_running.yaml

It runs `build_map.py` -> `reconstruct_e2vid.py --preview` -> `localize_queries.py --query frames`
-> `localize_queries.py --query e2vid` -> `make_event_images.py --kind all` -> localization of
the event frame, time surface and high-pass images -> `compare_queries.py`, stops at the first
error and writes a log to `<output_dir>/run_sequence_<date-time>.log`. Single steps and the analysis:

    python scripts/build_map.py         --config configs/01_peanuts_light.yaml
    python scripts/reconstruct_e2vid.py --config configs/01_peanuts_light.yaml --preview
    python scripts/make_event_images.py --config configs/01_peanuts_light.yaml --kind all --preview
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query frames
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query e2vid
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query time_surface
    python scripts/compare_queries.py   --config configs/01_peanuts_light.yaml
    python scripts/analyze_bias.py      --config configs/01_peanuts_light.yaml [--query time_surface]

WP3 (EI-Nexus, after the E2VID queries were localized, because their retrieval pairs are reused):

    python scripts/einexus_features.py  --config configs/01_peanuts_light.yaml
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query einexus_mnn

`--config` is required, and so is the environment variable `VAMR_RUN` (who/where runs it, e.g.
`export VAMR_RUN=jan`). Summary results go to `results/results.csv`: one row per (run, experiment,
sequence, query type, window, features). A re-run replaces only its own row; rows of other runs
(other people, Colab) are kept. Rows from another machine are added with
`python scripts/merge_results.py <their csv>`, which never removes other runs' rows.

### On a Colab GPU

`colab/run_sequence.ipynb` runs the same steps for one sequence on a Google Colab GPU: works on
the runtime's local disk, saves the outputs to Google Drive after every step and skips finished
steps after a disconnect, records the package versions per sequence (and refuses a later session
with other versions), and clones this private repository with a read-only token from Colab
Secrets. Instructions are in its first cell. It never pushes and labels its rows `run=jan_colab`:
add them locally with `python scripts/merge_results.py results_jan_colab.csv` and commit there.

### Event window

All event query types use the window in `events.window` of `configs/base.yaml` (default: count
windows of 0.35 events per pixel, E2VID's rule). Every event script also takes `--window`:

    --window count:0.5     # windows of 640 * 480 * 0.5 events
    --window time:20       # windows of 20 ms

The window's tag (`n0.5`, `t20ms`) is part of the output folder (`outputs/<seq>/e2vid_t20ms/`), of
all file names (`queries_e2vid_t20ms.csv`, ...) and of the `window` column in `results.csv`, so
the settings of a sweep never overwrite each other. Use the same `--window` for making the images
and for localizing them:

    python scripts/reconstruct_e2vid.py --config configs/01_peanuts_light.yaml --window time:20
    python scripts/localize_queries.py  --config configs/01_peanuts_light.yaml --query e2vid --window time:20

E2VID processes the whole stream for every window setting (recurrent state); the simple event
images only read the events right before each query (seconds per sequence).

## Repository structure

    configs/
        base.yaml               settings shared by all sequences (calib, split, features, evaluation)
        <sequence>.yaml         per sequence: base + sequence, data_dir, output_dir
    scripts/
        common.py               config, calibration, frames, ground truth, Sim(3), metrics, results.csv
        build_map.py            WP1: split, features, SfM map, Sim(3) + hand-eye alignment to GT
        event_io.py             reading events.h5: binary search by time, window readers
        reconstruct_e2vid.py    WP2: E2VID images, one per query, with image timestamps
        make_event_images.py    WP2 baselines: event frame, time surface, high-pass images per query
        einexus_features.py     WP3: EI-Nexus features directly from events, into the map's feature file
        localize_queries.py     WP1/WP2: localize any query type (--query frames|e2vid|...) + evaluation
        compare_queries.py      all query types of one sequence on the same queries (table + curves)
        merge_results.py        add result rows from another machine (Colab) to results.csv
        analyze_bias.py         analysis: systematic errors of an event query type (bias, speed,
                                clock, depth, correction)
        run_sequence.sh         full pipeline for one config, with log
    colab/
        run_sequence.ipynb      one sequence on a Colab GPU (resumable, outputs on Drive)
    results/
        results.csv             summary numbers of all experiments, column `run` = who/where (tracked)
        figures/                small key figures (E2VID previews, bias analysis) per sequence
    outputs/<sequence>/         everything generated (maps, features, images, per-query CSVs); not in git
    PROGRESS.md                 dated progress log

Adding a query type: write its images to `outputs/<sequence>/<type>_<window tag>/images/` with
the RGB query file names plus an EDS-style `timestamps.txt` (`id t[s] duration[ms] num_events
filename`; t = the time the image represents, where the ground truth is taken), and add the type
to `EVENT_KINDS` in `localize_queries.py`.
