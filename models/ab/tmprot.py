
"""
EnzLoop TmProt v4 unlabelled inference wrapper.

Validated model:
    TmProt 1.0
    ESM-2 650M + LoRA
    6 epochs, seed 42

Inference follows the official predict_dataset.py pipeline.
No experimental labels are read or injected into the model.
All predictions are linear temperatures in degrees Celsius.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import tempfile
from pathlib import Path


from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
V4_ROOT = WORK_DIR

# ============================================================
# Validated TmProt resources
# ============================================================

MODEL_ROOT = Path(
    str(MODELS_DIR / '09_TmProt')
)

SOURCE_ROOT = MODEL_ROOT / "source/TmProt-HEAD"

ADAPTER_DIR = (
    SOURCE_ROOT / "tmprot-1.0/src/tmprot/model"
)

CONFIG_PATH = (
    SOURCE_ROOT / "conf/training/esm_lora.yaml"
)

BASE_MODEL_DIR = Path(
    str(CACHE_DIR / 'pretrained/esm2_t33_650M_UR50D')
)

BASE_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

CHECKPOINT_ID = "esm2_lora_1024_6ep_s42"

EXPECTED_MAX_LENGTH = 1024

DEFAULT_BATCH_SIZE = 8

OUTPUT_FIELDS = [
    "prediction_key",
    "model_name",
    "endpoint",
    "y_pred_raw",
    "raw_scale",
    "y_pred_value",
    "prediction_unit",
    "y_pred_score",
    "prediction_status",
    "error_code",
    "checkpoint_id",
]


def sha256_file(path):
    """Calculate a file fingerprint without modifying the file."""
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def check_file(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(str(path))

    if path.stat().st_size == 0:
        raise ValueError(f"Empty file: {path}")

    return path


def make_result(key, value=None, error_code=""):
    """Preserve the existing EnzLoop output schema."""

    ok = value is not None and math.isfinite(value)

    return {
        "prediction_key": key,
        "model_name": "TmProt",
        "endpoint": "tm",
        "y_pred_raw": value if ok else "",
        "raw_scale": "degC",
        "y_pred_value": value if ok else "",
        "prediction_unit": "degC",
        "y_pred_score": value if ok else "",
        "prediction_status": "OK" if ok else "FAILED",
        "error_code": "" if ok else error_code,
        "checkpoint_id": CHECKPOINT_ID,
    }


def main():

    p = argparse.ArgumentParser(
        description="TmProt 1.0 validated unlabelled inference"
    )

    # Preserve the original wrapper arguments.
    p.add_argument(
        "--source-root",
        default=str(SOURCE_ROOT)
    )

    p.add_argument(
        "--model-dir",
        default=str(ADAPTER_DIR)
    )

    p.add_argument(
        "--config",
        default=str(CONFIG_PATH)
    )

    p.add_argument(
        "--base-model",
        default=str(BASE_MODEL_DIR)
    )

    p.add_argument("--input", default="")
    p.add_argument("--output", default="")

    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    p.add_argument("--pilot", action="store_true")

    a = p.parse_args()

    if a.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    if a.batch_size != DEFAULT_BATCH_SIZE:
        print(
            "[WARNING] Batch size differs from the "
            "validated default of 8.",
            flush=True,
        )

    # ========================================================
    # Input and output paths
    # ========================================================

    inp_path = (
        Path(a.input)
        if a.input
        else V4_ROOT / "model_inputs_v4" / (
            "TmProt_pilot.csv"
            if a.pilot
            else "TmProt_v4.csv"
        )
    ).resolve()

    out_path = (
        Path(a.output)
        if a.output
        else V4_ROOT / (
            "pilot_predictions_v4"
            if a.pilot
            else "server_predictions_v4"
        ) / "TmProt" / "tm.csv"
    ).resolve()

    if inp_path == out_path:
        raise ValueError(
            "Input and output paths must be different."
        )

    check_file(inp_path)
    input_sha256 = sha256_file(inp_path)

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    source = Path(a.source_root).resolve()
    model_dir = Path(a.model_dir).resolve()
    config_path = Path(a.config).resolve()

    if a.base_model in ("", BASE_MODEL_NAME):
        base_model = BASE_MODEL_DIR.resolve()
    else:
        base_model = Path(a.base_model).resolve()

    # ========================================================
    # Lock validated model resources
    # ========================================================

    if source != SOURCE_ROOT.resolve():
        raise ValueError(
            f"Unexpected source root: {source}\n"
            f"Expected: {SOURCE_ROOT}"
        )

    if model_dir != ADAPTER_DIR.resolve():
        raise ValueError(
            f"Unexpected LoRA adapter: {model_dir}\n"
            f"Expected: {ADAPTER_DIR}"
        )

    if config_path != CONFIG_PATH.resolve():
        raise ValueError(
            f"Unexpected model config: {config_path}\n"
            f"Expected: {CONFIG_PATH}"
        )

    if base_model != BASE_MODEL_DIR.resolve():
        raise ValueError(
            f"Unexpected base model: {base_model}\n"
            f"Expected: {BASE_MODEL_DIR}"
        )

    required_files = [
        source / "src/scripts/predict_dataset.py",
        source / "src/models/lora.py",
        source / "src/data/tokenization.py",
        source / "src/training/configs.py",
        source / "src/utils/helpers.py",
        config_path,
        model_dir / "adapter_config.json",
        model_dir / "adapter_model.safetensors",
        base_model / "config.json",
        base_model / "model.safetensors",
        base_model / "vocab.txt",
        base_model / "tokenizer_config.json",
        base_model / "special_tokens_map.json",
    ]

    for path in required_files:
        check_file(path)

    # ========================================================
    # Offline execution environment
    # ========================================================

    os.environ["HF_HOME"] = (
        str(CACHE_DIR / 'huggingface')
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    os.environ.setdefault(
        "TOKENIZERS_PARALLELISM",
        "false"
    )

    os.chdir(source)
    sys.path.insert(0, str(source))

    # Import only after the environment has been configured.
    import torch
    import transformers
    import peft
    import numpy as np

    if torch.cuda.device_count() > 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES to match reproduction.")

    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    from src.models.lora import load_model
    from src.training.configs import ESMTrainerConfig
    from src.utils.helpers import load_config, set_seed

    # Reuse the official inference collator.
    from src.scripts.predict_dataset import build_collator

    # ========================================================
    # Read inputs without experimental labels
    # ========================================================

    inputs = []

    with inp_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        required_columns = {
            "prediction_key",
            "sequence"
        }

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Input CSV must contain "
                "prediction_key and sequence."
            )

        for row in reader:

            # Only these two fields enter the inference wrapper.
            inputs.append({
                "prediction_key": row.get(
                    "prediction_key", ""
                ),
                "sequence": row.get(
                    "sequence", ""
                ),
            })

    if not inputs:
        raise ValueError(
            f"No inputs in {inp_path}"
        )

    seen_keys = set()

    for row in inputs:
        key = row["prediction_key"]

        if not key or not key.strip():
            raise ValueError(
                "Missing prediction_key."
            )

        if key != key.strip():
            raise ValueError(f"Whitespace in prediction_key: {key!r}")

        if key in seen_keys:
            raise ValueError(
                f"Duplicate prediction_key: {key}"
            )

        seen_keys.add(key)

    # Do not modify, truncate or replace residues manually.
    # The original tokenizer handles the sequence itself.

    valid_inputs = []
    results = {}

    for row in inputs:
        key = row["prediction_key"]
        seq = row["sequence"]

        if seq is None or not seq.strip():
            results[key] = make_result(
                key,
                error_code="EMPTY_SEQUENCE"
            )
        else:
            valid_inputs.append(row)

    # ========================================================
    # Load the validated config and model
    # ========================================================

    cfg = load_config(
        ESMTrainerConfig,
        str(config_path),
        []
    )

    if cfg.model_name != BASE_MODEL_NAME:
        raise ValueError(
            f"Unexpected cfg.model_name: "
            f"{cfg.model_name}"
        )

    if int(cfg.max_length) != EXPECTED_MAX_LENGTH:
        raise ValueError(
            f"Unexpected max_length: "
            f"{cfg.max_length}"
        )

    # Same seed initialization as official predict_dataset.py.
    set_seed(cfg.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[TmProt] Source: {source}",
        flush=True
    )

    print(
        f"[TmProt] Base model: {base_model}",
        flush=True
    )

    print(
        f"[TmProt] Adapter: {model_dir}",
        flush=True
    )

    print(
        f"[TmProt] Checkpoint: {CHECKPOINT_ID}",
        flush=True
    )

    print(
        f"[TmProt] Device: {device}",
        flush=True
    )

    print(
        f"[TmProt] Batch size: {a.batch_size}",
        flush=True
    )

    print(
        f"[TmProt] Max token length: {cfg.max_length}",
        flush=True
    )

    model, tokenizer = load_model(
        str(base_model),
        str(model_dir),
        device
    )

    model.eval()

    # ========================================================
    # Official Trainer-based inference
    # ========================================================

    collator = build_collator(tokenizer)

    t0 = time.time()

    failure_log = []

    with tempfile.TemporaryDirectory(
        prefix="tmprot_inference_",
        dir=str(out_path.parent)
    ) as temp_dir:

        # Match the official TrainingArguments.
        # Do not add FP16/BF16 or other precision overrides.
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=temp_dir,
                per_device_eval_batch_size=a.batch_size,
                report_to="none",
            ),
            data_collator=collator,
            processing_class=tokenizer,
        )

        def predict_rows(rows):
            """
            Same tokenization settings as the official
            create_dataset(), except labels are omitted.
            """

            if not rows:
                return

            try:

                tokenized = tokenizer(
                    [r["sequence"] for r in rows],
                    max_length=cfg.max_length,
                    padding=False,
                    truncation=True,
                    is_split_into_words=False,
                )

                # Unlabelled dataset:
                # no dummy Tm and no experimental Tm.
                dataset = Dataset.from_dict(
                    dict(tokenized)
                )

                predictions = trainer.predict(
                    dataset
                ).predictions

                predictions = np.asarray(
                    predictions
                ).reshape(-1)

                if len(predictions) != len(rows):
                    raise RuntimeError(
                        "Prediction count mismatch: "
                        f"{len(predictions)} vs "
                        f"{len(rows)}"
                    )

            except torch.cuda.OutOfMemoryError as exc:

                # Isolate failures instead of silently
                # dropping samples or losing the entire batch.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if len(rows) > 1:
                    middle = len(rows) // 2

                    predict_rows(rows[:middle])
                    predict_rows(rows[middle:])

                else:
                    key = rows[0]["prediction_key"]

                    results[key] = make_result(
                        key,
                        error_code="INFERENCE_ERROR"
                    )

                    failure_log.append({
                        "prediction_key": key,
                        "error": repr(exc),
                    })

                return

            for row, value in zip(rows, predictions):

                key = row["prediction_key"]
                value = float(value)

                if math.isfinite(value):
                    results[key] = make_result(
                        key,
                        value=value
                    )
                else:
                    results[key] = make_result(
                        key,
                        error_code="NONFINITE_OUTPUT"
                    )

        # Process manageable blocks while maintaining the
        # official per-device evaluation batch size.
        block_size = a.batch_size * 40

        for start in range(
            0,
            len(valid_inputs),
            block_size
        ):

            chunk = valid_inputs[
                start:start + block_size
            ]

            predict_rows(chunk)

            done = min(
                start + block_size,
                len(valid_inputs)
            )

            print(
                f"[TmProt] {done}/{len(valid_inputs)} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True
            )

    # ========================================================
    # Preserve original input order and identity
    # ========================================================

    if len(results) != len(inputs):
        raise RuntimeError(
            "Incomplete inference results: "
            f"{len(results)}/{len(inputs)}"
        )

    ordered_results = [
        results[row["prediction_key"]]
        for row in inputs
    ]

    if sha256_file(inp_path) != input_sha256:
        raise RuntimeError("Input changed during inference; results not committed.")

    n_ok = sum(r["prediction_status"] == "OK" for r in ordered_results)
    if n_ok == 0:
        raise RuntimeError(f"No successful predictions. First errors: {failure_log[:3]}")

    tmp_output = out_path.with_name(
        out_path.name + ".tmp"
    )

    with tmp_output.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_FIELDS
        )

        writer.writeheader()
        writer.writerows(ordered_results)

    os.replace(tmp_output, out_path)

    # ========================================================
    # Record model provenance and execution settings
    # ========================================================

    n_ok = sum(
        r["prediction_status"] == "OK"
        for r in ordered_results
    )

    metadata = {
        "model_name": "TmProt",
        "model_version": "1.0",
        "wrapper_version": "v4",
        "dataset_version": "v4",
        "run_mode": "pilot" if a.pilot else "full",
        "output_sha256": sha256_file(out_path),
        "checkpoint_id": CHECKPOINT_ID,
        "source_root": str(source),
        "adapter_dir": str(model_dir),
        "base_model": str(base_model),
        "config_path": str(config_path),
        "input_path": str(inp_path),
        "output_path": str(out_path),
        "prediction_endpoint": "tm",
        "prediction_scale": "linear",
        "prediction_unit": "degC",
        "experimental_labels_used": False,
        "batch_size": a.batch_size,
        "max_token_length": cfg.max_length,
        "seed": cfg.seed,
        "device": str(device),
        "model_dtype": str(
            next(model.parameters()).dtype
        ),
        "tokenizer_truncation_side": (
            tokenizer.truncation_side
        ),
        "tokenizer_padding_side": (
            tokenizer.padding_side
        ),
        "trainer_fp16": trainer.args.fp16,
        "trainer_bf16": trainer.args.bf16,
        "torch_version": torch.__version__,
        "transformers_version": (
            transformers.__version__
        ),
        "peft_version": peft.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "total_inputs": len(inputs),
        "successful_predictions": n_ok,
        "failed_predictions": len(inputs) - n_ok,
        "elapsed_seconds": time.time() - t0,
        "file_sha256": {
            str(path): sha256_file(path)
            for path in required_files
        },
        "input_sha256": input_sha256,
        "sequence_sha256_by_key": {
            r["prediction_key"]: hashlib.sha256((r["sequence"] or "").encode("utf-8")).hexdigest()
            for r in inputs
        },
    }

    meta_path = out_path.with_suffix(".meta.json")

    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    with tmp_meta.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            ensure_ascii=False
        )

    os.replace(tmp_meta, meta_path)

    if failure_log:
        error_path = out_path.with_suffix(
            ".errors.json"
        )

        with error_path.open(
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                failure_log,
                f,
                indent=2,
                ensure_ascii=False
            )

    else:
        out_path.with_suffix(".errors.json").unlink(missing_ok=True)

    print("\n========== TmProt Summary ==========")
    print(f"Checkpoint : {CHECKPOINT_ID}")
    print(f"Total      : {len(inputs)}")
    print(f"Successful : {n_ok}")
    print(f"Failed     : {len(inputs) - n_ok}")
    print(f"Output     : {out_path}")
    print(f"Metadata   : {meta_path}")

    if valid_inputs and n_ok == 0:
        raise RuntimeError(
            "All valid inputs failed inference. "
            "Inspect the error log before continuing."
        )


if __name__ == "__main__":
    main()
