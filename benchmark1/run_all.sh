#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

prep_python=${BENCHMARK1_PYTHON:-python}
if [[ -d "$PWD/.deps" ]]; then
    export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
fi
envs=${BENCHMARK1_ENVS:-/data1/sjx/conda/envs}
models_root=${BENCHMARK1_MODELS:-../public_models}
cache_root=${BENCHMARK1_CACHE:-/data1/sjx/cache}
gpu0=${BENCHMARK1_GPU0:-0}
gpu1=${BENCHMARK1_GPU1:-1}
feature_dir=${BENCHMARK1_FEATURES:-features.local}
config=${BENCHMARK1_CONFIG:-models.local.json}
references=${BENCHMARK1_REFERENCES:-references.local.csv}

datasets=(A00 A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A11 A12 A13 A14 A15 B01 B02 B03 B04)
if ! "$prep_python" -B -c 'import xlrd' > /dev/null 2>&1; then
    datasets=(A00 A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A11 A12 A13 A15 B01 B02 B03 B04)
    echo "待补 A14。当前准备环境缺少 xlrd。" >&2
fi
if [[ ${1:-} == --plan ]]; then
    printf '数据集 %s\n' "${datasets[*]}"
    printf 'GPU %s · EzHit、DLKcat、EnzymeCAGE、DEKP\n' "$gpu0"
    printf 'GPU %s · UniKP、CatPred、TmProt、EZSpecificity\n' "$gpu1"
    echo 'CPU · NetSolP'
    for model in enzymecage ezspecificity dekp; do
        if [[ ! -f "$config" || ! -s "$feature_dir/$model.csv" ]]; then
            printf '待补 %s · 需要 %s 和 %s/%s.csv\n' "$model" "$config" "$feature_dir" "$model"
        fi
    done
    exit 0
fi
if (( $# )); then
    echo 'Usage: bash benchmark1/run_all.sh [--plan]' >&2
    exit 2
fi

batch="runs/benchmark1_$(date '+%Y%m%d_%H%M%S')_$$"
mkdir -p "$batch/logs"
if [[ ! -f "$config" ]]; then
    config="$batch/models.json"
    "$prep_python" -B - "$config" "$cache_root" <<'PY'
import json
import sys
from pathlib import Path

destination = Path(sys.argv[1])
cache = Path(sys.argv[2]).resolve()
configuration = {
    "prott5": str(cache / "pretrained/prot_t5_xl_half_uniref50-enc"),
    "esm2": str(cache / "pretrained/esm2_t33_650M_UR50D"),
    "huggingface_cache": str(cache / "huggingface"),
    "torch_cache": str(cache / "torch"),
    "threads": 4,
}
destination.write_text(json.dumps(configuration, indent=2) + "\n")
PY
fi

reference_args=()
if [[ -f "$references" ]]; then
    reference_args=(--references "$references")
fi
printf '结果目录 %s/%s\n' "$PWD" "$batch"
"$prep_python" -B -m enzbench prepare --data . --dataset "${datasets[@]}" \
    "${reference_args[@]}" --out "$batch/data" > "$batch/logs/prepare.log" 2>&1 || {
    printf '数据准备失败，查看 %s/logs/prepare.log\n' "$batch" >&2
    exit 1
}
observations="$batch/data/observations.csv"

run_model() {
    local gpu=$1 model=$2
    local -a feature_args=()
    printf '[%s] %s\n' "$(date '+%F %T')" "$model"
    case "$model" in
        enzymecage|ezspecificity|dekp)
            if [[ ! -s "$feature_dir/$model.csv" ]]; then
                printf '[待补] %s · 缺少 %s/%s.csv\n' "$model" "$feature_dir" "$model"
                return 0
            fi
            if ! "$prep_python" -B - "$config" "$model" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
required = {
    "enzymecage": (("enzymecage_feature_sets", "enzymecage_features"),),
    "ezspecificity": (("ezspecificity_config",),),
    "dekp": (("dekp_t5_feature_sets", "dekp_t5_features"),
             ("dekp_smiles_feature_sets", "dekp_smiles_features")),
}
missing = ["/".join(group) for group in required[sys.argv[2]]
           if not any(config.get(name) for name in group)]
if missing:
    print("待补配置：" + ", ".join(missing))
    sys.exit(1)
PY
            then
                return 0
            fi
            feature_args=(--features "$feature_dir/$model.csv")
            ;;
    esac
    if [[ -n "$gpu" ]] && ! CUDA_VISIBLE_DEVICES="$gpu" \
        "$envs/$model/bin/python" -B -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
        printf '[待补] %s · GPU %s 不可用\n' "$model" "$gpu" >&2
        return 1
    fi
    if ! CUDA_VISIBLE_DEVICES="$gpu" "$envs/$model/bin/python" -B -m enzbench infer \
        --observations "$observations" --models "$models_root" --model "$model" \
        --config "$config" "${feature_args[@]}" --out "$batch/$model" \
        > "$batch/logs/$model.log" 2>&1; then
        printf '[失败] %s · %s/logs/%s.log\n' "$model" "$batch" "$model" >&2
        return 1
    fi
    if ! "$prep_python" -B -m enzbench evaluate --observations "$observations" \
        --runs "$batch/$model" --out "$batch/$model/metrics.csv"; then
        printf '[评估失败] %s\n' "$model" >&2
        return 1
    fi
    "$prep_python" -B - "$batch/$model/run.json" "$model" <<'PY'
import json
import sys
from pathlib import Path

count = json.loads(Path(sys.argv[1]).read_text())["n_unique_inputs"]
status = "已输出评估" if count else "无匹配输入"
print(f"[{status}] {sys.argv[2]} · {count} 条唯一输入")
PY
}

run_queue() {
    local gpu=$1 model failed=0
    shift
    for model in "$@"; do
        run_model "$gpu" "$model" || failed=1
    done
    return "$failed"
}

run_queue "$gpu0" ezhit dlkcat enzymecage dekp > "$batch/logs/gpu0.log" 2>&1 &
pid0=$!
run_queue "$gpu1" unikp catpred tmprot ezspecificity > "$batch/logs/gpu1.log" 2>&1 &
pid1=$!
run_queue "" netsolp > "$batch/logs/cpu.log" 2>&1 &
pid_cpu=$!

failed=0
for pid in "$pid0" "$pid1" "$pid_cpu"; do
    wait "$pid" || failed=1
done
runs=()
for model in ezhit dlkcat enzymecage dekp unikp catpred tmprot ezspecificity netsolp; do
    if [[ -s "$batch/$model/metrics.csv" ]]; then
        runs+=("$batch/$model")
    fi
done
if (( ${#runs[@]} )); then
    "$prep_python" -B -m enzbench evaluate --observations "$observations" \
        --runs "${runs[@]}" --out "$batch/metrics.csv" || failed=1
fi
printf '队列结束。结果和日志位于 %s\n' "$batch"
exit "$failed"
