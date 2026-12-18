"""DLKcat v4 batch inference wrapper (full-precision log2(kcat) + physical s^-1).

Reuses the official DLKcat prediction_for_input.py, five dictionaries, and frozen checkpoint.
Caches unique SMILES graph features and unique protein 3-mer encodings for fast batch inference.
"""
import argparse
import hashlib
import json
from functools import lru_cache
import csv
import importlib.util
import math
import os
import sys
import time
from pathlib import Path

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
REPO = Path(str(MODELS_DIR / '05_DLKcat/source/DLKcat-HEAD/DeeplearningApproach'))
CHECKPOINT = REPO / "Results/output/all--radius2--ngram3--dim20--layer_gnn3--window11--layer_cnn3--layer_output3--lr1e-3--lr_decay0.5--decay_interval10--weight_decay1e-6--iteration50"

def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()

V4_ROOT = WORK_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--official-example-dir", default=str(REPO / "Code/example"))
    p.add_argument("--checkpoint", default=str(CHECKPOINT))
    p.add_argument("--input", default="", help="Input CSV with prediction_key,substrate_smiles,sequence")
    p.add_argument("--output", default="", help="Output CSV path")
    p.add_argument("--pilot", action="store_true", help="Run the supplied incremental input as a pilot; isolated output")
    p.add_argument("--incremental", action="store_true", help="Run the v4 incremental input as a formal prediction")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    a = p.parse_args()
    if a.pilot and a.incremental:
        p.error("--pilot and --incremental are mutually exclusive")

    inp_path = Path(a.input) if a.input else (
        V4_ROOT / "model_inputs_v4" / ("DLKcat_v4_incr_new_kcat.csv" if (a.pilot or a.incremental) else "DLKcat_v4_kcat.csv")
    )
    out_path = Path(a.output) if a.output else (
        V4_ROOT / ("pilot_predictions_v4" if a.pilot else "server_predictions_v4") / "DLKcat" / ("kcat_incr_new.csv" if a.incremental else "kcat.csv")
    )
    inp_path = inp_path.resolve()
    out_path = out_path.resolve()
    if inp_path == out_path:
        raise ValueError("Input and output must differ")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = Path(a.official_example_dir).resolve()
    src = base / "prediction_for_input.py"
    ckpt = Path(a.checkpoint).resolve()
    if base != (REPO / "Code/example").resolve() or ckpt != CHECKPOINT.resolve():
        raise ValueError("Source/checkpoint must match the reproduced server version")
    if not src.is_file() or not ckpt.is_file():
        raise FileNotFoundError(f"Missing official DLKcat source or checkpoint: {src} / {ckpt}")

    with inp_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"prediction_key", "substrate_smiles", "sequence"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing required CSV columns")
        inputs = list(reader)
    if not inputs:
        raise ValueError(f"No inputs in {inp_path}")

    keys = [x["prediction_key"] for x in inputs]
    if any(not k or not k.strip() for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("prediction_key must be nonempty and unique")
    sys.path.insert(0, str(base))
    import torch
    from rdkit import Chem
    import model as offmodel

    # Official script loads five dictionaries relative to example/
    os.chdir(base)
    spec = importlib.util.spec_from_file_location("dlkcat_official_prediction", src)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)

    if Path(offmodel.__file__).resolve() != (base / "model.py").resolve():
        raise RuntimeError("Unexpected model module")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    print(f"Device: {device}", flush=True)
    import pickle
    import numpy as np
    import rdkit
    data = REPO / "Data/input"
    dictionaries = {}
    for name in ("fingerprint", "sequence", "atom", "bond", "edge"):
        path = data / f"{name}_dict.pickle"
        with path.open("rb") as f:
            dictionaries[name] = pickle.load(f)
    for name, attr in (("fingerprint", "fingerprint_dict"), ("sequence", "word_dict"), ("atom", "atom_dict"), ("bond", "bond_dict"), ("edge", "edge_dict")):
        if dict(getattr(off, attr)) != dict(dictionaries[name]):
            raise RuntimeError(f"Dictionary mismatch: {name}")
    manifest = {
        "checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt),
        "source_sha256": {name: sha256(base / name) for name in ("model.py", "prediction_for_input.py")},
        "dictionary_sha256": {name: sha256(data / f"{name}_dict.pickle") for name in dictionaries},
        "python": sys.version, "torch": torch.__version__, "rdkit": rdkit.__version__,
        "numpy": np.__version__, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_version": "v4", "pilot": a.pilot, "incremental": a.incremental,
        "input": str(inp_path), "input_sha256": sha256(inp_path),
        "radius": 2, "ngram": 3, "dim": 20, "layer_gnn": 3, "window": 11,
        "layer_cnn": 3, "layer_output": 3, "raw_scale": "log2_s^-1",
    }
    net = offmodel.KcatPrediction(device, len(dictionaries["fingerprint"]), len(dictionaries["sequence"]), 20, 3, 11, 3, 3).to(device)
    net.load_state_dict(torch.load(str(ckpt), map_location=device), strict=True)
    net.eval()


    @lru_cache(maxsize=128)
    def get_smi_tensors(smi: str):
        if not smi or "." in smi:
            raise ValueError("unsupported/missing or multi-component SMILES")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError("RDKit failed to parse SMILES")
        mol = Chem.AddHs(mol)
        atoms = off.create_atoms(mol)
        bonds = off.create_ijbonddict(mol)
        fp = off.extract_fingerprints(atoms, bonds, 2)
        adj = off.create_adjacency(mol)
        if len(fp) == 0 or adj.shape != (len(fp), len(fp)):
            raise ValueError("Invalid graph feature shapes")
        if min(fp) < 0 or max(fp) >= net.embed_fingerprint.num_embeddings:
            raise ValueError("Fingerprint index outside checkpoint vocabulary")
        return torch.as_tensor(fp, dtype=torch.long), torch.as_tensor(adj, dtype=torch.float32)

    @lru_cache(maxsize=256)
    def get_seq_tensor(seq: str):
        if not seq or not seq.strip() or any(c.isspace() for c in seq):
            raise ValueError("Missing sequence or whitespace in sequence")
        words = off.split_sequence(seq, 3)
        if len(words) == 0 or min(words) < 0 or max(words) >= net.embed_word.num_embeddings:
            raise ValueError("Sequence index outside checkpoint vocabulary")
        return torch.as_tensor(words, dtype=torch.long)

    t0 = time.time()
    result = []
    ok = 0
    failed = 0
    with torch.inference_mode():
        for idx, x in enumerate(inputs, 1):
            status = "OK"
            err = ""
            z = ""
            value = ""
            try:
                fp_t, adj_t = get_smi_tensors(x["substrate_smiles"])
                word_t = get_seq_tensor(x["sequence"])
                z = float(net.forward([fp_t.to(device), adj_t.to(device), word_t.to(device)]).item())
                if not math.isfinite(z):
                    raise ValueError("nonfinite raw log2 output")
                value = 2.0 ** z
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Invalid physical kcat")
                ok += 1
            except Exception as e:
                status = "FAILED"
                err = f"{type(e).__name__}:{str(e)[:160]}"
                z = value = ""
                failed += 1
            result.append({
                "prediction_key": x["prediction_key"],
                "model_name": "DLKcat",
                "endpoint": "kcat",
                "y_pred_raw": z,
                "raw_scale": "log2_s^-1",
                "y_pred_value": value,
                "prediction_unit": "s^-1",
                "y_pred_score": z,
                "prediction_status": status,
                "error_code": err,
                "checkpoint_id": ckpt.name,
            })
            if idx % 5000 == 0 or idx == len(inputs):
                dt = time.time() - t0
                print(f"[DLKcat] {idx}/{len(inputs)} ok={ok} failed={failed} smi_cache={get_smi_tensors.cache_info().currsize} seq_cache={get_seq_tensor.cache_info().currsize} elapsed={dt:.1f}s", flush=True)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0].keys()))
        w.writeheader()
        w.writerows(result)
    manifest.update({"n_total": len(inputs), "n_success": ok, "n_failed": failed,
                     "output_sha256": sha256(out_path)})
    manifest_path = out_path.with_suffix(out_path.suffix + ".run_config.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DLKcat] Saved {out_path} (OK={ok}, FAILED={failed})")


if __name__ == "__main__":
    main()
