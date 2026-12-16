#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID

run_id=${BENCHMARK2_RUN_ID:-extra_20261213_190308}
gpu0=${BENCHMARK2_GPU0:-0}
gpu1=${BENCHMARK2_GPU1:-1}
datasets=(phosphatase enzyme405 p450 terpene d04_random0)
results="benchmark2/results/$run_id"
models=(dlkcat unikp dekp catpred tmprot netsolp)
gpu0_models=(dlkcat dekp)
gpu1_models=(unikp catpred tmprot)
if [[ ${BENCHMARK2_ALL_MODELS:-0} == 1 ]]; then
    models+=(ezhit enzymecage ezspecificity)
    gpu0_models=(ezhit enzymecage "${gpu0_models[@]}")
    gpu1_models=(ezspecificity "${gpu1_models[@]}")
fi

task_status() {
    local dataset=$1 model=$2 work="$results/$1/$2"
    local output="$work/scores.csv"
    case "$dataset/$model" in
        d04_random0/ezspecificity) output="$work/predictions.csv" ;;
        d04_random0/enzymecage|*/ezspecificity) echo unsupported; return ;;
        */enzymecage) output="$work/provenance.json" ;;
    esac
    if [[ -s "$work/metrics.json" && -s "$output" ]]; then
        echo complete
    elif [[ "$dataset/$model" == terpene/dekp ]]; then
        echo no_verified_structures
    elif [[ -s "$output" ]]; then
        echo evaluate
    elif [[ -d "$work" ]]; then
        echo incomplete_directory
    else
        echo pending
    fi
}

if [[ ${1:-} == --plan ]]; then
    for dataset in "${datasets[@]}"; do
        for model in "${models[@]}"; do
            printf '%-14s %-9s %s\n' "$dataset" "$model" "$(task_status "$dataset" "$model")"
        done
    done
    exit 0
fi
if (( $# )); then
    echo "Usage: bash benchmark2/run_extra_all.sh [--plan]" >&2
    exit 2
fi

if ! nvidia-smi -L > /dev/null; then
    echo "CUDA devices are unavailable. Run this batch on the GPU server." >&2
    exit 1
fi

log_dir="$results/logs/backfill_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"
printf 'Results: %s\nLogs: %s\n' "$results" "$log_dir"

run_task() {
    local gpu=$1 model=$2 dataset=$3 status
    status=$(task_status "$dataset" "$model")
    printf '[%s] %s / %s (%s)\n' "$(date '+%F %T')" "$model" "$dataset" "$status"
    case "$status" in
        complete|unsupported|no_verified_structures) return 0 ;;
        incomplete_directory)
            echo "Existing incomplete task directory: $results/$dataset/$model" >&2
            return 1 ;;
        pending)
            CUDA_VISIBLE_DEVICES="$gpu" python -B benchmark2/infer.py \
                "$model" "$dataset" --run-id "$run_id" || return 1 ;;
    esac
    python -B benchmark2/evaluate.py --model "$model" --dataset "$dataset" --run-id "$run_id"
}

run_queue() {
    local gpu=$1 dataset model failed=0
    shift
    for dataset in "${datasets[@]}"; do
        for model in "$@"; do
            if ! run_task "$gpu" "$model" "$dataset"; then
                printf '[FAILED] %s / %s\n' "$model" "$dataset" >&2
                failed=1
            fi
        done
    done
    return "$failed"
}

run_queue "$gpu0" "${gpu0_models[@]}" > "$log_dir/gpu0.log" 2>&1 &
pid0=$!
run_queue "$gpu1" "${gpu1_models[@]}" > "$log_dir/gpu1.log" 2>&1 &
pid1=$!
run_queue "" netsolp > "$log_dir/cpu.log" 2>&1 &
pid_cpu=$!

failed=0
for pid in "$pid0" "$pid1" "$pid_cpu"; do
    wait "$pid" || failed=1
done

for dataset in "${datasets[@]}"; do
    compatible=()
    for model in ezhit enzymecage ezspecificity; do
        if [[ $(task_status "$dataset" "$model") == complete ]]; then
            compatible+=("$model")
        fi
    done
    if [[ ${#compatible[@]} -ge 2 ]]; then
        python -B benchmark2/evaluate.py --dataset "$dataset" --run-id "$run_id" \
            --compare "${compatible[@]}" || failed=1
    fi
    ready=()
    for model in dlkcat unikp catpred dekp; do
        if [[ $(task_status "$dataset" "$model") == complete ]]; then
            ready+=("$model")
        fi
        if [[ "$model" == catpred && ${#ready[@]} -ge 2 ]]; then
            python -B benchmark2/evaluate.py --dataset "$dataset" --run-id "$run_id" \
                --compare "${ready[@]}" || failed=1
        fi
    done
    if [[ ${#ready[@]} -ge 2 && ${ready[-1]} == dekp ]]; then
        python -B benchmark2/evaluate.py --dataset "$dataset" --run-id "$run_id" \
            --compare "${ready[@]}" || failed=1
    fi
done
exit "$failed"
