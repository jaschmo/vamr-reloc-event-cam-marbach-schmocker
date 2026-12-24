#!/usr/bin/env bash
# Copy the small per-sequence result files (outputs/ is not in git) into
# results/per_sequence/<seq>/ so they can be committed and used for the report:
# comparison.{csv,png}, bias_analysis_*.{json,png}, errors_*.png, and the previews of the event
# images (renamed <kind>_preview.png). Existing files there are overwritten by the newer ones of
# outputs/; nothing else in results/ is touched.
#
# Usage: scripts/collect_results.sh [sequence ...]   (default: every folder in outputs/)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
SEQS=("$@")
[[ ${#SEQS[@]} -gt 0 ]] || SEQS=($(ls outputs))

for SEQ in "${SEQS[@]}"; do
    SRC=outputs/$SEQ
    [[ -d $SRC ]] || { echo "skip $SEQ: no $SRC"; continue; }
    DST=results/per_sequence/$SEQ
    mkdir -p "$DST"
    shopt -s nullglob
    files=("$SRC"/comparison.csv "$SRC"/comparison.png "$SRC"/bias_analysis_*.json "$SRC"/bias_analysis_*.png
           "$SRC"/errors_*.png)
    [[ ${#files[@]} -gt 0 ]] && cp "${files[@]}" "$DST"/
    for p in "$SRC"/*/preview.png; do
        cp "$p" "$DST/$(basename "$(dirname "$p")")_preview.png"
    done
    shopt -u nullglob
    echo "$SEQ: $(ls "$DST" | wc -l) files in $DST ($(du -sh "$DST" | cut -f1))"
done
