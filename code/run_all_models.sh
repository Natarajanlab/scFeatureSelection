#!/bin/bash
# Run the experiment suite across models × gene classes without editing config.yaml.
# Per-run overrides (see fs_utils.py): MODEL_NAME, GENE_GROUP, CONFIG_OVERRIDES.
# Results land in Plots/<dataset>/<MODEL>/<group>/ so runs never collide.
#
# Usage:
#   ./run_all_models.sh                          # all models × {hvgs, non_hvgs, hk, uc}
#   ./run_all_models.sh LR SVM XGB               # subset of models
#   GENE_GROUPS="hvgs hk" ./run_all_models.sh Ridge   # subset of gene classes
#   GENE_GROUPS="all" ./run_all_models.sh             # all-genes baseline runs
#   JOBS=3 ./run_all_models.sh                   # 3 runs concurrently
#   RUN_TIMEOUT=4h ./run_all_models.sh           # abandon any single run that
#                                                # exceeds this, and carry on
#
# To keep it alive after logout:
#   tmux new -d -s allmodels "./run_all_models.sh"

set -u
cd "$(dirname "$0")/.."   # repo root


MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    # ordered smallest/fastest first so cheap models finish (and fail) early
    MODELS=(Ridge SGD LR DT SVM HistGB XGB ET MLP GBM)
fi

GENE_GROUPS="${GENE_GROUPS:-hvgs non_hvgs hk uc}"
read -r -a GROUP_ARR <<< "$GENE_GROUPS"

JOBS="${JOBS:-1}"
# prefer the project venv so runs don't depend on the caller's PATH
PYTHON="${PYTHON:-python3}"   # override with PYTHON=/path/to/python
export PYTHON
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
# runs happen in xargs subshells, so failures are recorded in a file rather
# than a variable; the exit status below is derived from it
FAILFILE="logs/${STAMP}.failures"
: > "$FAILFILE"

run_one() {
    local m="$1" g="$2"
    local log="logs/${STAMP}_${m}_${g}.log"
    local overrides=""
    if [ "$g" != "all" ]; then
        # the all-features sections are gene-class-independent; skip them in
        # group runs so they aren't redone identically for every class
        overrides="run_with_all_features=0 run_var_random_subsets_of_all_features=0 run_var_perc_random_subset_of_all_features=0 run_sel_perc_random_subset_of_all_feature=0"
    fi
    # e.g. EXTRA_OVERRIDES="dataset=... filepath=..." to switch datasets per invocation
    overrides="$overrides ${EXTRA_OVERRIDES:-}"
    # a single leg can outlast any reasonable budget (the non-HVG sweeps on the
    # large datasets run for hours); RUN_TIMEOUT abandons one and carries on
    local runner=("$PYTHON" code/runner_scRNA_Seq.py)
    [ -n "${RUN_TIMEOUT:-}" ] && runner=(timeout "$RUN_TIMEOUT" "${runner[@]}")
    echo ">>> [${m}/${g}] started  $(date '+%F %T')  (log: ${log})"
    if MODEL_NAME="$m" GENE_GROUP="$g" CONFIG_OVERRIDES="$overrides" "${runner[@]}" > "$log" 2>&1; then
        echo "<<< [${m}/${g}] finished $(date '+%F %T')"
    else
        status=$?
        if [ "$status" -eq 124 ]; then
            echo "--- [${m}/${g}] ABANDONED after ${RUN_TIMEOUT}"
            echo "${m}/${g} (timeout)" >> "$FAILFILE"
        else
            echo "!!! [${m}/${g}] FAILED — see ${log}"
            echo "${m}/${g}" >> "$FAILFILE"
        fi
    fi
}
export -f run_one
export STAMP FAILFILE RUN_TIMEOUT

for m in "${MODELS[@]}"; do
    for g in "${GROUP_ARR[@]}"; do
        printf '%s %s\n' "$m" "$g"
    done
done | xargs -P "$JOBS" -n 2 bash -c 'run_one "$@"' _

echo
n_failed=$(wc -l < "$FAILFILE" | tr -d ' ')
if [ "$n_failed" -gt 0 ]; then
    echo "FAILED: ${n_failed} run(s) — $(tr '\n' ' ' < "$FAILFILE")"
    echo "Per-run logs in logs/${STAMP}_<MODEL>_<GROUP>.log"
    exit 1
fi
rm -f "$FAILFILE"
echo "All done. Per-run logs in logs/${STAMP}_<MODEL>_<GROUP>.log"
echo "Results under Plots/<dataset>/<MODEL>/<group>/"
