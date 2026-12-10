#!/bin/bash
# Copy the summary result CSVs out of Plots/ into results/, which is committed
# so that someone cloning the repo gets the numbers without re-running days of
# compute. Re-run after new experiments to refresh.
#
# Included (small, and the basis of every figure and table):
#   *_extended_results.csv                 sweep curves, 100%-of-class baselines,
#                                          matched-gene-count runs
#   *_curves.csv                           annotation-method results
#   random_train_test_split_results_*.csv  per-split classifier results
#   *class_wise_dist.csv                   class balance per dataset
#
# Excluded on purpose:
#   *_random_subset_selected_features.csv  the drawn gene subsets — 34 MB, and
#                                          exactly regenerable with
#                                          export_subsets.py (the draws are
#                                          deterministic)
#
#   ./collect_summary_results.sh [--dry-run]
set -eu
cd "$(dirname "$0")/.."   # repo root

SRC=Plots
DEST=results
DRY=${1:-}

[ -d "$SRC" ] || { echo "no $SRC directory here" >&2; exit 1; }

n=0
while IFS= read -r -d '' f; do
    out="$DEST/${f#$SRC/}"
    if [ "$DRY" = "--dry-run" ]; then
        echo "would copy $f"
    else
        mkdir -p "$(dirname "$out")"
        cp "$f" "$out"
    fi
    n=$((n + 1))
done < <(find "$SRC" \( -name '*_extended_results.csv' \
                    -o -name '*_curves.csv' \
                    -o -name 'random_train_test_split_results_*.csv' \
                    -o -name '*class_wise_dist.csv' \) -print0)

if [ "$DRY" = "--dry-run" ]; then
    echo "$n files would be copied to $DEST/"
else
    echo "$n files copied to $DEST/ ($(du -sh "$DEST" | cut -f1))"
fi
