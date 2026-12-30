# Relocalizing an Event Camera in a Map Built from Ordinary Images

VAMR mini-project (ETH Zurich). An **event camera** is localized in a 3D map that was built only
from ordinary **RGB images**, and the poses are compared with motion-capture ground truth.
Dataset: [EDS](https://rpg.ifi.uzh.ch/eds.html) (RGB camera cam0 and event camera cam1 behind a
beam splitter, hardware-synchronized, mocap ground truth), sequences 00, 01, 08 and 09.

Pipeline (hloc/COLMAP): SfM map from the RGB frames, aligned to the ground truth (Sim(3) +
hand-eye) → per query an image or features from the events → NetVLAD retrieval (top 10 map
images) → SuperPoint + LightGlue (or NN-mutual) → PnP-RANSAC → error against the ground truth.
Query types:

| query type | `--query` | what it is |
|---|---|---|
| RGB frames | `frames` | held-out RGB frames: upper reference |
| E2VID | `e2vid` | images reconstructed from events (recurrent network) |
| event frame | `event_frame` | events of the window accumulated per pixel |
| time surface | `time_surface` | exponentially decaying time of the last event |
| high-pass | `highpass` | high-pass filtered log intensity (Scheerlinck et al.) |
| EI-Nexus | `einexus_mnn` | features directly from events (no image), matched by NN-mutual |

Every event query uses a count window of 0.35 events per pixel (107,520 events) ending at the
query time. The image time is the time of the last event in the window. The ground truth is
taken at that time.

The dated working log with all intermediate results and decisions is in
**[PROGRESS.md](PROGRESS.md)** (newest first).

## Installation

Tested on WSL2 (Ubuntu 24.04), NVIDIA RTX 3050 Ti Laptop GPU.

1. **Conda env `vamr`** (Python 3.11): torch 2.16 (CUDA 13.2), pycolmap 4.2.1, numpy 2.4,
   opencv 5.1, h5py, pandas, scipy, matplotlib, pyyaml, kornia. Without `conda activate`, call
   `~/miniconda3/envs/vamr/bin/python` directly (or set `PYTHON=` for the shell scripts).
2. **hloc** (editable, with submodules):

       git clone --recursive https://github.com/cvg/Hierarchical-Localization ~/Hierarchical-Localization
       cd ~/Hierarchical-Localization && pip install -e .

3. **E2VID** in `~/rpg_e2vid` (not pip-installable, imported from its folder):

       git clone https://github.com/uzh-rpg/rpg_e2vid ~/rpg_e2vid
       wget "https://download.ifi.uzh.ch/rpg/web/data/E2VID/models/E2VID_lightweight.pth.tar" \
            -O ~/rpg_e2vid/pretrained/E2VID_lightweight.pth.tar

4. **EI-Nexus** in `~/EI-Nexus_official` (GPL-3.0, imported from its folder, not copied), with
   the MVSEC checkpoint:

       git clone https://github.com/ZhonghuaYi/EI-Nexus_official ~/EI-Nexus_official
       mkdir -p ~/EI-Nexus_official/checkpoints
       wget "https://github.com/ZhonghuaYi/EI-Nexus_official/releases/download/v1.0%2C0/MVSEC_EI_SP_MNN_Stage1.pth" \
            -O ~/EI-Nexus_official/checkpoints/MVSEC_EI_SP_MNN_Stage1.pth

   Locations and checkpoints can be changed in `configs/base.yaml` (`e2vid:`, `einexus:`).
5. **torch ≥ 2.6:** `torch.load` refuses two old checkpoints (`superpoint_v1.pth` of hloc and
   `E2VID_lightweight.pth.tar`). Load each once with `weights_only=False` (trusted files only)
   and save it again, keeping a backup:

       python - <<'EOF'
       import os, shutil, torch
       for p in ["~/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork/models/weights/superpoint_v1.pth",
                 "~/rpg_e2vid/pretrained/E2VID_lightweight.pth.tar"]:
           p = os.path.expanduser(p)
           shutil.copy(p, p.replace(".pth", "_orig.pth"))
           torch.save(torch.load(p, map_location="cpu", weights_only=False), p)
       EOF

6. **Run label:** every script that writes results needs `VAMR_RUN` (who/where, e.g.
   `export VAMR_RUN=elias`). It is the `run` column of `results/results.csv`.

## Data

Download the four sequences and their calibration from the EDS server (about 9 GB in total,
08 alone 5.1 GB). The sequence archives have no top folder, so each is unpacked into its own
folder:

    mkdir -p ~/data/eds && cd ~/data/eds
    EDS=https://download.ifi.uzh.ch/rpg/eds/dataset
    wget $EDS/16_calibration/01_calib/01_calib_results.zip
    unzip -q 01_calib_results.zip -d calib_01
    for s in 00_peanuts_dark 01_peanuts_light 08_peanuts_running 09_ziggy_flying_pieces; do
        wget -c $EDS/$s/$s.tgz
        mkdir -p $s && tar xzf $s.tgz -C $s
    done

This gives the layout the configs expect:

    ~/data/eds/
        calib_01/                     camchain-...kalibr.yaml (calibration of all four sequences)
        00_peanuts_dark/  01_peanuts_light/  08_peanuts_running/  09_ziggy_flying_pieces/
            images/                   frame_*.png + timestamps.txt (RGB frames)
            events.h5                 event stream (t [us], x, y, p)
            stamped_groundtruth.txt   mocap poses

`configs/base.yaml` holds the shared settings, and `configs/<sequence>.yaml` the data and output
folder of each sequence. Data and `outputs/` are not in git.

## Full pipeline on one sequence

    VAMR_RUN=elias scripts/run_sequence.sh configs/01_peanuts_light.yaml

The script runs these steps for one sequence and stops at the first error:
1. Map and alignment (`build_map.py`).
2. E2VID (`reconstruct_e2vid.py`).
3. Localization of the RGB frames and the E2VID images.
4. Event frame, time surface and high-pass images (`make_event_images.py`), and their localization.
5. EI-Nexus features (`einexus_features.py`) and their localization. `EINEXUS=0` skips this step.
6. Comparison (`compare_queries.py`) and the bias analyses (`analysis/analyze_bias.py`).

Everything goes to `outputs/<sequence>/`, with a log. The summary rows go to
`results/results.csv`: one row per run, experiment, sequence, query type, window, features and
matcher. A re-run replaces only its own rows. `colab/run_sequence.ipynb` runs the same steps on a
Colab GPU; its first cell has the instructions. Its rows are added locally with
`python scripts/merge_results.py <csv>`.

Single steps take `--config` (and the event steps `--window count:<events per pixel>|time:<ms>`;
the window tag, e.g. `n0.35`, is part of every output name):

    python scripts/localize_queries.py --config configs/01_peanuts_light.yaml --query time_surface

## Which command produces which result

Run all commands from the repository root. They read `outputs/` of all four sequences, so first
run `run_sequence.sh` on 00, 01, 08 and 09 (and the extra runs below where noted). Unless noted,
an analysis only reads files and writes the listed output.

| result in the report | command | output |
|---|---|---|
| main table (all methods, 4 sequences), map alignment, GT speeds, time sensitivity | `python scripts/report/make_latex_tables.py` (time sensitivity needs `eval_time_convention.py` first) | `results/latex/{main_table,maps,speeds,time_sensitivity}.tex`, `main_table.csv` |
| Fig. recall vs. position threshold | `python scripts/report/make_paper_figures.py --only a` | `results/figures/paper/recall_vs_threshold.pdf` |
| Fig. window sweep (01, 08) | window runs ①, then `make_paper_figures.py --only b` | `results/figures/paper/window_sweep.pdf`, `results/window_sweep_elias.csv` |
| Fig. recall vs. speed | `python scripts/analysis/analyze_speed.py`, then `make_paper_figures.py --only c` | `results/figures/paper/recall_vs_speed.pdf`; `results/speed_bins.{csv,json}`, `results/figures/speed_bins*.png` |
| Fig. forward offset per method | `make_paper_figures.py --only d` | `results/figures/paper/forward_offset.pdf`, `results/forward_offset_elias.csv` |
| Fig. example queries (01, easy and hard) | `make_paper_figures.py --only e` (not in the default `a,b,c,d`) | `results/figures/paper/example_queries.pdf` |
| matcher comparison, keypoint control, EI-Nexus window and pairs | variant runs ②, then `python scripts/analysis/compare_variants.py` | `results/variant_comparison.{json,csv}`, `results/figures/matcher_comparison.png` |
| nearest map image in the top 10 (E2VID vs. event frame pairs) | `python scripts/analysis/compare_retrieval.py` | `results/einexus_pairs.json` |
| runtime table (per stage, all methods + EI-Nexus n1.4 and with event-frame retrieval; E2VID per window and real-time factor; GPU power, P-state, temperature) | `python scripts/analysis/benchmark_runtime.py --config configs/01_peanuts_light.yaml --queries 50 --runs 3 --pause 300` (alone on the GPU, ~20 min) | `results/runtime_benchmark.json` (`over_runs`: median of the run medians + spread; `per_run`), `results/runtime_benchmark.csv` (per run, query, stage), `results/runtime_power_log.csv` |
| rotation offset, leave-one-sequence-out | `python scripts/analysis/loso_rotation.py` | `results/loso_rotation_e2vid_n0.35.json` |
| bias analysis per sequence and method | part of `run_sequence.sh` (`analysis/analyze_bias.py`); copy with `scripts/collect_results.sh` | `results/per_sequence/<seq>/bias_analysis_*.{json,png}` |
| dark sequence (00): event statistics | `python scripts/analysis/analyze_dark.py` | `results/dark_analysis.json`, `results/figures/dark_*.png` |
| failure cases 08, frames 2955–3005 | `python scripts/analysis/failure_cases.py --config configs/08_peanuts_running.yaml --first 2955 --last 3005` | `results/failure_08_peanuts_running_2955-3005.{csv,json}`, `results/figures/failure_*.jpg` |
| time convention (mean event time vs. window end) | `python scripts/analysis/eval_time_convention.py` | `results/time_convention.{csv,json}` |
| sensor readout limit | `python scripts/analysis/check_readout_limit.py` | `results/readout_limit.{csv,json}` |
| GT frame check (event camera vs. RGB camera) | `python scripts/analysis/check_gt_frame.py` | `results/gt_frame_check.json` |
| cam1 self-calibration (exploratory) | `python scripts/analysis/selfcal_intrinsics.py [--part persequence\|cam0ba]` (re-localizes in memory, writes no results.csv rows) | `results/selfcal_intrinsics.json`, `results/selfcal_sessions.json`, `results/latex/selfcal.tex` |
| report checks (EI-Nexus offset, offset-removed recall, T_BC) | `python scripts/analysis/report_checks.py` | `results/report_checks.json` |
| high-pass with constant τ = 159 ms | `make_event_images.py --kind highpass_ct` + `localize_queries.py --query highpass_ct` per sequence | row in `results/results.csv` |

**Extra localization runs** (per sequence `S`, after `run_sequence.sh`):

① Window sweep: `VAMR_RUN=elias scripts/sweep_windows.sh configs/S.yaml count:0.1 count:0.7 count:1.4`
(event images and EI-Nexus), plus E2VID per window:
`reconstruct_e2vid.py --config configs/S.yaml --window count:0.7` and
`localize_queries.py --config configs/S.yaml --query e2vid --window count:0.7`.

② Variants, all with E2VID's retrieval pairs:

    C="--config configs/S.yaml"
    python scripts/localize_queries.py $C --query e2vid       --matcher NN-mutual --pairs-from e2vid_n0.35
    python scripts/localize_queries.py $C --query event_frame --pairs-from e2vid_n0.35
    python scripts/localize_queries.py $C --query event_frame --matcher NN-mutual --pairs-from e2vid_n0.35
    python scripts/localize_queries.py $C --query einexus_mnn --matcher superpoint+lightglue
    python scripts/localize_queries.py $C --query einexus_mnn --pairs-from event_frame_n0.35
    # keypoint control: the same E2VID / event frame runs with --max-query-keypoints 1024

## Repository structure

    configs/                  base.yaml (shared settings) and one config per sequence
    scripts/                  main pipeline
        run_sequence.sh         full pipeline for one sequence (calls the scripts below)
        build_map.py            map: split, features, SfM, Sim(3) + hand-eye alignment to GT
        reconstruct_e2vid.py    E2VID images, one per query
        make_event_images.py    event frame, time surface, high-pass images per query
        einexus_features.py     EI-Nexus features directly from events
        localize_queries.py     localization and evaluation of any query type
        compare_queries.py      all query types of one sequence on the same queries
        common.py, event_io.py  config, calibration, GT, Sim(3), metrics, results.csv; event reading
        sweep_windows.sh        window sweep for one sequence
        merge_results.py        add result rows from another machine (Colab)
        collect_results.sh      copy small per-sequence outputs into results/per_sequence/
    scripts/analysis/         analyses (read outputs/, write results/); analyze_bias.py is also a module
    scripts/report/           LaTeX tables and paper figures (figure_examples.py is also a module)
    colab/run_sequence.ipynb  the pipeline on a Colab GPU
    results/                  results.csv, analysis results, latex/, figures/ (paper/ = report figures)
    PROGRESS.md               dated working log

The scripts in `scripts/analysis/` and `scripts/report/` put `scripts/`, `scripts/analysis/` and
`scripts/report/` on their import path, so all scripts run as `python scripts/<folder>/<name>.py`
from the repository root.
