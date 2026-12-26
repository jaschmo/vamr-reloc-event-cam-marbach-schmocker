#!/usr/bin/env bash
# Full pipeline for one sequence: map -> E2VID -> localize RGB frames -> localize E2VID images
# -> simple event images (event frame, time surface, high-pass) and their localization
# -> EI-Nexus features and their localization (WP3; EINEXUS=0 skips it) -> comparison -> bias analyses.
# All event types use the window of events.window in the config.
#
# Usage (from anywhere):
#     VAMR_RUN=jan scripts/run_sequence.sh configs/01_peanuts_light.yaml
#     VAMR_RUN=elias PYTHON=~/miniconda3/envs/vamr/bin/python scripts/run_sequence.sh configs/00_peanuts_dark.yaml
#
# Stops at the first failing step. Everything (stdout + stderr) is also written to
# <output_dir>/run_sequence_<date-time>.log. The config path is taken relative to the repository
# root, which is also where the scripts are run (output_dir in the configs is relative to it).
set -Eeuo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <config, e.g. configs/01_peanuts_light.yaml>" >&2
    exit 2
fi
CONFIG=$1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
[[ -f $CONFIG ]] || { echo "config not found: $CONFIG (relative to $REPO)" >&2; exit 2; }

PYTHON=${PYTHON:-python}
if ! "$PYTHON" -c "import hloc, pycolmap, torch" 2>/dev/null; then
    echo "'$PYTHON' cannot import hloc/pycolmap/torch: activate the vamr env or set" >&2
    echo "PYTHON=~/miniconda3/envs/vamr/bin/python" >&2
    exit 2
fi
if [[ -z ${VAMR_RUN:-} ]]; then
    echo "set VAMR_RUN to a short label of who/where runs this, e.g. VAMR_RUN=jan $0 $CONFIG" >&2
    echo "(the run column of results/results.csv: a run only replaces its own rows)" >&2
    exit 2
fi
export PYTHONUNBUFFERED=1    # keep python output and step headers in order in the log

OUT=$("$PYTHON" -c "import sys; sys.path.insert(0, 'scripts'); from common import load_config; \
print(load_config(sys.argv[1])['output_dir'])" "$CONFIG")
mkdir -p "$OUT"
LOG="$OUT/run_sequence_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

STEP="setup"
trap 'rc=$?; echo; echo "!!! FAILED in step \"$STEP\" (exit code $rc) after $((SECONDS / 60)) min; log: $LOG"' ERR

echo "=== run_sequence.sh $CONFIG"
echo "    started   $(date '+%Y-%m-%d %H:%M:%S')"
echo "    git       $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' (with uncommitted changes)')"
echo "    python    $(command -v "$PYTHON")"
echo "    run       $VAMR_RUN"
echo "    output    $OUT"
echo "    log       $LOG"

run_step() {
    STEP=$1
    shift
    echo
    echo "=== [$(date +%H:%M:%S)] $STEP: $*"
    local t0=$SECONDS
    "$@"
    echo "=== [$(date +%H:%M:%S)] $STEP done in $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s"
}

run_step "build_map"         "$PYTHON" scripts/build_map.py         --config "$CONFIG"
run_step "reconstruct_e2vid" "$PYTHON" scripts/reconstruct_e2vid.py --config "$CONFIG" --preview
run_step "localize_frames"   "$PYTHON" scripts/localize_queries.py  --config "$CONFIG" --query frames
run_step "localize_e2vid"    "$PYTHON" scripts/localize_queries.py  --config "$CONFIG" --query e2vid
run_step "event_images"      "$PYTHON" scripts/make_event_images.py --config "$CONFIG" --kind all --preview
for KIND in event_frame time_surface highpass; do
    run_step "localize_$KIND" "$PYTHON" scripts/localize_queries.py --config "$CONFIG" --query $KIND
done
# WP3: EI-Nexus event features matched against the map (needs the clone and checkpoint of README
# setup step 5, and the E2VID retrieval pairs from localize_e2vid). EINEXUS=0 skips it.
if [[ ${EINEXUS:-1} != 0 ]]; then
    run_step "einexus_features"     "$PYTHON" scripts/einexus_features.py --config "$CONFIG"
    run_step "localize_einexus_mnn" "$PYTHON" scripts/localize_queries.py --config "$CONFIG" --query einexus_mnn
fi
run_step "compare"           "$PYTHON" scripts/compare_queries.py   --config "$CONFIG"
BIAS_KINDS="e2vid event_frame time_surface highpass"
if [[ ${EINEXUS:-1} != 0 ]]; then BIAS_KINDS="$BIAS_KINDS einexus_mnn"; fi
for KIND in $BIAS_KINDS; do
    run_step "analyze_bias_$KIND" "$PYTHON" scripts/analysis/analyze_bias.py --config "$CONFIG" --query $KIND
done

echo
echo "=== all steps done in $((SECONDS / 60)) min $((SECONDS % 60)) s"
grep -h "^\[result\] [a-z0-9_.]*: localized" "$LOG" || true
