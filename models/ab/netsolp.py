"""NetSolP v4 audited batch inference wrapper (official_release ESM1b ONNX, SU mode).

Input FASTA headers must be prediction_key; joins strictly by sid == prediction_key.
"""
import argparse
import csv
import math
import subprocess
import sys
import os
import tempfile
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from pathlib import Path

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
V4_ROOT = WORK_DIR
SERVER_ROOT = Path(str(MODELS_DIR / '10_NetSolP'))
OFFICIAL_SOURCE = SERVER_ROOT / "official_release/Data_and_Code/PredictionServer/predict.py"
OFFICIAL_MODELS = SERVER_ROOT / "official_release/models"


def fasta_records(path):
    records = {}
    key = None
    lines = []
    def save():
        if key is not None:
            if not any(line.strip() for line in lines):
                raise ValueError(f"Empty FASTA sequence: {key}")
            records[key] = tuple(lines)
    with path.open(encoding="utf-8", newline="") as f:
        for number, line in enumerate(f, 1):
            if line.startswith(">"):
                save()
                key = line[1:].strip()
                if not key or any(c.isspace() for c in key) or key in records:
                    raise ValueError(f"Invalid/duplicate FASTA key at line {number}: {key!r}")
                lines = []
            elif key is None:
                if line.strip():
                    raise ValueError(f"Sequence before header at line {number}")
            else:
                lines.append(line)
    save()
    if not records:
        raise ValueError("Empty FASTA")
    return records


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        except BaseException:
            tmp.unlink()
            raise
    try:
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def validate_raw(path, expected, mode):
    rows = read_csv(path)
    if not rows or not ({"sid", "predicted_solubility"} | ({"predicted_usability"} if mode == "SU" else set())).issubset(rows[0]):
        raise ValueError("Official output empty or missing SU columns")
    by_sid = {row["sid"]: row for row in rows}
    if len(by_sid) != len(rows) or set(by_sid) != set(expected):
        raise ValueError("Official output ID mismatch")
    for key, row in by_sid.items():
        probability(row, "predicted_solubility", key)
        if mode == "SU":
            probability(row, "predicted_usability", key)
    return by_sid


def atomic_csv(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=str(path.parent), delete=False) as f:
        temp = Path(f.name)
        try:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            f.flush()
        except BaseException:
            temp.unlink()
            raise
    try:
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def probability(row, field, key):
    try:
        value = float(row[field])
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"Missing/invalid {field} for {key}") from e
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {field}={value} for {key}")
    return value


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(OFFICIAL_SOURCE), help="Path to official_release/Data_and_Code/PredictionServer/predict.py")
    p.add_argument("--models-path", default=str(OFFICIAL_MODELS), help="Path to official_release/models")
    p.add_argument("--subset", choices=["pilot", "b02", "all"], default="all")
    p.add_argument("--fasta", default="")
    p.add_argument("--meta-csv", default="")
    p.add_argument("--output", default="")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=0, help="0: single official invocation; positive: resumable chunks")
    p.add_argument("--no-dedup", action="store_true", help="Keep every original FASTA record for regression checks")
    p.add_argument("--no-resume", action="store_true", help="Ignore saved chunks")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--gpus", default="", help="Physical GPU IDs, comma-separated; one worker per GPU by default")
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument("--prediction-type", choices=["S", "SU"], default="S")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.device == "cuda":
        gpu_ids = a.gpus.split(",") if a.gpus else []
        if not gpu_ids or any(not g.isdigit() for g in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            p.error("CUDA requires unique numeric --gpus IDs")
        if a.workers > len(gpu_ids) and not a.allow_shared_gpu:
            p.error("More workers than GPUs; use --allow-shared-gpu only after memory testing")
    else:
        if a.gpus or a.allow_shared_gpu:
            p.error("GPU options require --device cuda")
        gpu_ids = [""]
    tasks = ("Solubility", "Usability") if a.prediction_type == "SU" else ("Solubility",)
    checkpoint = "ESM1b_%s_5fold" % a.prediction_type
    if a.workers > 1 and not a.chunk_size:
        a.chunk_size = 512
    if a.chunk_size < 0:
        p.error("--chunk-size must be nonnegative")
    if a.num_threads < 1:
        p.error("--num-threads must be positive")

    defaults = {
        "pilot": ("NetSolP_pilot.fasta", "NetSolP_pilot.csv", "pilot_predictions_v4/NetSolP/solubility.csv"),
        "b02": ("NetSolP_v4_b02.fasta", "NetSolP_v4_b02.csv", "server_predictions_v4/NetSolP/solubility_b02.csv"),
        "all": ("NetSolP_v4_all.fasta", "NetSolP_v4_all.csv", "server_predictions_v4/NetSolP/solubility_all.csv"),
    }
    def_fasta, def_csv, def_out = defaults[a.subset]
    fasta_path = Path(a.fasta) if a.fasta else (V4_ROOT / "model_inputs_v4" / def_fasta)
    meta_path = Path(a.meta_csv) if a.meta_csv else (V4_ROOT / "model_inputs_v4" / def_csv)
    out_path = Path(a.output) if a.output else (V4_ROOT / def_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    src = Path(a.source).resolve()
    models_dir = Path(a.models_path).resolve()
    if not src.is_file() or not models_dir.is_dir():
        raise FileNotFoundError(f"Missing NetSolP official_release source or models dir: {src} / {models_dir}")

    # Explicit provider selection is the only change to the official code.
    # Copy into the same directory to preserve official imports and __file__ paths.
    # CPU uses the untouched official source and hides GPUs.
    if a.device == "cuda":
        original = src.read_text(encoding="utf-8")
        old = "onnxruntime.InferenceSession(mp, sess_options=opts)"
        if original.count(old) != 2:
            raise ValueError("Expected exactly two original InferenceSession calls; inspect source, use original predict.py")
        patched = "import torch\n" + original.replace(old, 'onnxruntime.InferenceSession(mp, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])')
        compile(patched, "predict_cuda", "exec")
        patched_path = src.parent / ("predict_cuda_" + hashlib.sha256(patched.encode()).hexdigest()[:16] + ".py")
        if not patched_path.exists():
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(src.parent), delete=False) as f:
                f.write(patched)
                temp = f.name
            os.replace(temp, str(patched_path))
        if patched_path.read_text(encoding="utf-8") != patched:
            raise ValueError("CUDA source mismatch")
        src = patched_path
    # The reproduced ESM1b ensemble requires all five weights for each endpoint.
    missing = [
        str(models_dir / f"{task}_ESM1b_{fold}_quantized.onnx")
        for task in tasks for fold in range(5)
        if not (models_dir / f"{task}_ESM1b_{fold}_quantized.onnx").is_file()
        or (models_dir / f"{task}_ESM1b_{fold}_quantized.onnx").stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError("Missing/empty official weights:\n" + "\n".join(missing))

    rec = read_csv(meta_path)
    if not rec or "prediction_key" not in rec[0]:
        raise ValueError("Metadata must contain nonempty prediction_key records")
    keys = [r["prediction_key"] for r in rec]
    if any(not k or any(c.isspace() for c in k) for k in keys):
        raise ValueError("Metadata prediction_key must be nonempty and whitespace-free")
    expected_keys = set(keys)
    if len(keys) != len(expected_keys):
        raise ValueError("Duplicate metadata prediction_key; provide one row per prediction key")
    records = fasta_records(fasta_path)
    actual_fasta_keys = set(records)
    if actual_fasta_keys != expected_keys:
        raise ValueError(f"FASTA/metadata mismatch: missing={len(expected_keys-actual_fasta_keys)}, extra={len(actual_fasta_keys-expected_keys)}")
    representative = {}
    seen = {}
    for key, lines in records.items():
        representative[key] = key if a.no_dedup else seen.setdefault(lines, key)
    unique = [k for k in records if representative[k] == k]
    lengths = [sum(len(line.strip()) for line in records[k]) for k in unique]
    print(f"[NetSolP] Input keys={len(keys)}; exact unique blocks={len(unique)}; max sequence chars={max(lengths)}; total unique sequence chars={sum(lengths)}", flush=True)
    print(f"[NetSolP] Python: {sys.executable}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    # Full input and model identity binds the cache to this run. Hash weights once.
    weight_files = [models_dir / f"{task}_ESM1b_{fold}_quantized.onnx" for task in tasks for fold in range(5)]
    code_files = sorted(src.parent.glob("*.py"))
    alphabet_files = sorted(set(models_dir.glob("*alphabet*.pkl")) | set((src.parent / "models").glob("*alphabet*.pkl")))
    import importlib.metadata as im
    versions = {}
    for name in ("torch", "onnxruntime", "onnxruntime-gpu", "numpy", "pandas", "fair-esm"):
        try:
            versions[name] = im.version(name)
        except im.PackageNotFoundError:
            versions[name] = None
    print("[NetSolP] Fingerprinting official weights and code (disk reads only)", flush=True)
    config = {"protocol": "netsolp_v4_parallel_2", "subset": a.subset,
              "fasta_sha256": sha256(fasta_path), "metadata_sha256": sha256(meta_path),
              "files_sha256": {str(f.resolve()): sha256(f) for f in weight_files + code_files + alphabet_files},
              "wrapper_sha256": sha256(Path(__file__)), "source": str(src), "models_dir": str(models_dir),
              "checkpoint_id": checkpoint, "model_type": "ESM1b", "prediction_type": a.prediction_type,
              "device_requested": a.device, "gpu_ids": gpu_ids, "workers": a.workers,
              "threads": a.num_threads, "chunk_size": a.chunk_size, "dedup": not a.no_dedup,
              "python": sys.executable, "python_version": sys.version, "versions": versions,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "ld_library_path": os.environ.get("LD_LIBRARY_PATH")}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    raw_out = V4_ROOT / "raw_predictions_v4" / f"NetSolP_{a.subset}_official.csv"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    cache = raw_out.parent / "netsolp_chunks" / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    size = a.chunk_size or len(unique)
    chunks = [unique[i:i+size] for i in range(0, len(unique), size)]
    unique_preds = {}
    started = time.monotonic()
    slots = Queue()
    for i in range(a.workers):
        slots.put(gpu_ids[i % len(gpu_ids)])
    def run_chunk(idx, chunk):
        gpu = slots.get()
        try:
            return execute_chunk(idx, chunk, gpu)
        finally:
            slots.put(gpu)
    def execute_chunk(idx, chunk, gpu):
        saved = cache / f"chunk_{idx:05d}.csv"
        print(f"[NetSolP] Chunk {idx+1}/{len(chunks)} ({len(chunk)} sequences)", flush=True)
        part = None
        if saved.is_file() and not a.no_resume:
            try:
                part = validate_raw(saved, chunk, a.prediction_type)
                print("[NetSolP] Reusing completed chunk", flush=True)
            except (ValueError, OSError, KeyError):
                print("[NetSolP] Invalid saved chunk; rerunning", flush=True)
        if part is None:
            with tempfile.TemporaryDirectory(prefix="netsolp_", dir=str(cache)) as tmp_dir:
                tmp_raw = Path(tmp_dir) / "official.csv"
                tmp_fasta = Path(tmp_dir) / "input.fasta"
                with tmp_fasta.open("w", encoding="utf-8", newline="") as f:
                    for key in chunk:
                        f.write(">" + key + "\n")
                        f.writelines(records[key])
                        if not records[key][-1].endswith(("\n", "\r")):
                            f.write("\n")
                cmd = [sys.executable, "-u", str(src), "--FASTA_PATH", str(tmp_fasta.resolve()),
                       "--OUTPUT_PATH", str(tmp_raw.resolve()), "--MODELS_PATH", str(models_dir),
                       "--MODEL_TYPE", "ESM1b", "--PREDICTION_TYPE", a.prediction_type, "--NUM_THREADS", str(a.num_threads)]
                print("[NetSolP] Running:", " ".join(cmd), flush=True)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu
                for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[var] = str(a.num_threads)
                log = cache / f"chunk_{idx:05d}.log"
                print(f"[NetSolP] Chunk {idx+1}: device={a.device}, GPU={gpu!r}, log={log}", flush=True)
                with log.open("w", encoding="utf-8") as lf:
                    subprocess.run(cmd, check=True, cwd=str(src.parent), env=env, stdout=lf, stderr=subprocess.STDOUT)
                part = validate_raw(tmp_raw, chunk, a.prediction_type)
                os.replace(str(tmp_raw), str(saved))
        return part
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_chunk, idx, chunk) for idx, chunk in enumerate(chunks)]
        for future in as_completed(futures):
            try:
                unique_preds.update(future.result())
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
            print(f"[NetSolP] Completed {len(unique_preds)}/{len(unique)} unique inputs; elapsed={time.monotonic()-started:.1f}s", flush=True)
    by_sid = {key: dict(unique_preds[representative[key]], sid=key) for key in records}
    atomic_csv(raw_out, [by_sid[key] for key in records])

    result = []
    for x in rec:
        row = by_sid[x["prediction_key"]]
        sol = probability(row, "predicted_solubility", x["prediction_key"])
        usab = probability(row, "predicted_usability", x["prediction_key"]) if a.prediction_type == "SU" else ""
        result.append({
            "prediction_key": x["prediction_key"],
            "model_name": "NetSolP",
            "endpoint": "solubility",
            "y_pred_raw": sol,
            "raw_scale": "sigmoid_probability",
            "y_pred_value": sol,
            "prediction_unit": "unitless",
            "y_pred_score": sol,
            "predicted_usability": usab,
            "prediction_status": "OK",
            "error_code": "",
            "checkpoint_id": checkpoint,
        })

    atomic_csv(out_path, result)
    manifest = dict(config, fingerprint=fingerprint, prediction_sha256=sha256(out_path),
                    prediction_rows=len(result), unique_inference_rows=len(unique),
                    raw_prediction_file=str(raw_out.resolve()), raw_prediction_sha256=sha256(raw_out),
                    actual_provider_verified=False)
    atomic_json(Path(str(out_path) + ".manifest.json"), manifest)
    print(f"[NetSolP] Saved {out_path} (n={len(result)})", flush=True)


if __name__ == "__main__":
    main()
