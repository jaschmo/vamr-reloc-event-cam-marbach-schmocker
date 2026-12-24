#!/usr/bin/env bash
# Event window sweep for one sequence (WP4): for every window, the simple event images
# (event frame, time surface, high-pass) and the EI-Nexus features (WP3) are made and localized.
# E2VID is left out (about 1 h per window on a CPU). Needs the map, the frame localization and
# pairs-query-e2vid_n0.35.txt (EI-Nexus reuses its retrieval pairs) from run_sequence.sh.
#
# Usage (from anywhere):
#     VAMR_RUN=jan scripts/sweep_windows.sh configs/01_peanuts_light.yaml
#     VAMR_RUN=jan scripts/sweep_windows.sh configs/01_peanuts_light.yaml count:0.2 time:10
# Default windows: count 0.1 0.2 0.35 0.7 1.4 events per pixel, time 5 10 20 50 ms.
#
# A failing step is reported and the sweep goes on with the next one. Settings that already have
# their queries_<name>.csv are skipped (delete it to redo one). At the end compare_queries.py
# tabulates all query settings of the sequence on their common frames. Log:
# <output_dir>/sweep_windows_<date-time>.log
set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <config> [window ...]   (window: count:<events per pixel> or time:<ms>)" >&2
    exit 2
fi
CONFIG=$1
shift
WINDOWS=("$@")
[[ ${#WINDOWS[@]} -gt 0 ]] || WINDOWS=(count:0.1 count:0.2 count:0.35 count:0.7 count:1.4
                                       time:5 time:10 time:20 time:50)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
[[ -f $CONFIG ]] || { echo "config not found: $CONFIG (relative to $REPO)" >&2; exit 2; }
PYTHON=${PYTHON:-python}
if [[ -z ${VAMR_RUN:-} ]]; then
    echo "set VAMR_RUN, e.g. VAMR_RUN=jan $0 $CONFIG" >&2
    exit 2
fi
export PYTHONUNBUFFERED=1

OUT=$("$PYTHON" -c "import sys; sys.path.insert(0, 'scripts'); from common import load_config; \
print(load_config(sys.argv[1])['output_dir'])" "$CONFIG")
LOG="$OUT/sweep_windows_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== sweep_windows.sh $CONFIG: ${WINDOWS[*]}"
echo "    run $VAMR_RUN, git $(git rev-parse --short HEAD), log $LOG"

FAILED=()
step() {            # step <label> <command...>: run, time and report; never stops the sweep
    local label=$1 t0=$SECONDS
    shift
    echo
    echo "=== [$(date +%H:%M:%S)] $label"
    if "$@"; then
        echo "=== [$(date +%H:%M:%S)] $label done in $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s"
        return 0
    fi
    echo "!!! [$(date +%H:%M:%S)] $label FAILED"
    FAILED+=("$label")
    return 1
}
tag() {             # window -> tag, as common.event_window names it
    "$PYTHON" -c "import sys; sys.path.insert(0, 'scripts'); from common import event_window; \
print(event_window({}, sys.argv[1])['tag'])" "$1"
}
done_already() { [[ -f $OUT/queries_$1.csv ]] && echo "    $1: queries_$1.csv exists, skipped"; }

for W in "${WINDOWS[@]}"; do
    T=$(tag "$W") || { FAILED+=("window $W"); continue; }
    echo
    echo "##### window $W ($T)"
    if ! (done_already event_frame_$T && done_already time_surface_$T && done_already highpass_$T); then
        if step "event_images $T" "$PYTHON" scripts/make_event_images.py --config "$CONFIG" --kind all \
                --window "$W" --preview; then
            for KIND in event_frame time_surface highpass; do
                done_already ${KIND}_$T || step "localize ${KIND}_$T" "$PYTHON" scripts/localize_queries.py \
                    --config "$CONFIG" --query $KIND --window "$W"
            done
        fi
    fi
    if ! done_already einexus_mnn_$T; then
        step "einexus_features $T" "$PYTHON" scripts/einexus_features.py --config "$CONFIG" --window "$W" &&
            step "localize einexus_mnn_$T" "$PYTHON" scripts/localize_queries.py --config "$CONFIG" \
                --query einexus_mnn --window "$W"
    fi
done

step "compare" "$PYTHON" scripts/compare_queries.py --config "$CONFIG"
echo
echo "=== sweep done in $((SECONDS / 60)) min; failed: ${FAILED[*]:-none}"
grep -h "^\[result\] [a-z0-9_.]*: localized" "$LOG" || true
