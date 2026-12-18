#!/usr/bin/env bash
# Full pipeline for one sequence: map -> E2VID -> localize RGB frames -> localize E2VID images.
#
# Usage (from anywhere):
#     scripts/run_sequence.sh configs/01_peanuts_light.yaml
#     PYTHON=~/miniconda3/envs/vamr/bin/python scripts/run_sequence.sh configs/00_peanuts_dark.yaml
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

echo
echo "=== all steps done in $((SECONDS / 60)) min $((SECONDS % 60)) s"
grep -h "^\[result\] [a-z0-9_]*: localized" "$LOG" || true
