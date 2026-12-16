"""Benchmark 2 inference using the frozen model releases and original score schema."""

import argparse
import math
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from common import CACHE, EZHIT, EZHIT_FLAGS, MODELS, read_csv, sha256, write_csv, write_json
from extra_models import RAW_FIELDS

PROTT5 = CACHE / "prot_t5_xl_half_uniref50-enc"
DLKCAT_CHECKPOINT = ("all--radius2--ngram3--dim20--layer_gnn3--window11--layer_cnn3--"
                     "layer_output3--lr1e-3--lr_decay0.5--decay_interval10--weight_decay1e-6--iteration50")
RECIPES = {
    "ezhit": ("EzHit", "reaction_compatibility", "sigmoid_ensemble_probability", "unitless",
              "|".join(f"binarycls_best_val_seed{i}.pt" for i in range(40, 45))),
    "catpred": ("CatPred", "kcat", "log10", "s^-1", "CatPred-1.0.1/reproduce_checkpoints/kcat/seed0"),
    "dlkcat": ("DLKcat", "kcat", "log2_s^-1", "s^-1", DLKCAT_CHECKPOINT),
    "unikp": ("UniKP", "kcat", "log10", "s^-1", "UniKP/official_release/UniKP for kcat.pkl"),
    "dekp": ("DEKP", "kcat", "log10", "s^-1", "DEKP/custom/kcat/seed3407_bs256/best+ET_latent"),
    "tmprot": ("TmProt", "tm", "degC", "degC", "esm2_lora_1024_6ep_s42"),
    "netsolp": ("NetSolP", "solubility", "sigmoid_probability", "unitless", "ESM1b_S_5fold"),
}


def run_script(script, *args, env=None, log=None):
    command = [sys.executable, "-u", str(script), *map(str, args)]
    if log:
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(command, cwd=script.parent, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(command, cwd=script.parent, env=env, check=True)


def import_source(path):
    sys.path.insert(0, str(path))
    os.chdir(path)


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def index_native(path, expected, key="prediction_key", identity=()):
    rows = {}
    for row in read_csv(path):
        identifier = row[key]
        if identifier not in expected or identifier in rows:
            raise ValueError(f"Unexpected or duplicate prediction key in {path}: {identifier}")
        if any(row.get(field) != expected[identifier][field] for field in identity):
            raise ValueError(f"Input identity changed in {path}: {identifier}")
        rows[identifier] = row
    return rows


def ezhit(work, inputs):
    source = EZHIT / "source/EzHit-HEAD/predict.py"
    weights = [EZHIT / "weights" / name for name in RECIPES["ezhit"][-1].split("|")]
    raw = work / "scores_official.csv"
    run_script(source, "--input_csv", work / "input.csv", "--seq_col", "sequence",
               "--rxn_col", "reaction_smiles", "--output_csv", raw, "--ckpt_paths", *weights,
               "--prott5_model", PROTT5, *EZHIT_FLAGS)
    scores = index_native(raw, inputs, identity=("sequence", "reaction_smiles"))
    if scores.keys() != inputs.keys():
        raise ValueError("EzHit native predictions do not cover the screened inputs")
    return {key: float(row["EZHit_probability"]) for key, row in scores.items()}, {}, [source, *weights]


def catpred(work, inputs):
    root = MODELS / "08_CatPred"
    source = root / "source/CatPred-1.0.1/predict.py"
    weights = root / "training/data/pretrained/reproduce_checkpoints/kcat/seed0"
    members = sorted(weights.rglob("model.pt"))
    if len(members) != 10:
        raise ValueError(f"Expected ten CatPred seed-0 checkpoints in {weights}")
    raw = work / "scores_official.csv"
    env = dict(os.environ, PYTHONPATH=str(source.parent), CATPRED_CACHE_PATH=str(work / "cache"))
    env.pop("CLEAR_CACHE", None)
    env.pop("PROTEIN_EMBED_USE_CPU", None)
    import torch
    options = []
    if not torch.cuda.is_available():
        env.update(CUDA_VISIBLE_DEVICES="", PROTEIN_EMBED_USE_CPU="1")
        options.append("--no_cuda")
    run_script(source, "--test_path", work / "input.csv", "--protein_records_path",
               work / "protein_records.json.gz", "--smiles_columns", "SMILES", "--preds_path", raw,
               "--checkpoint_dir", weights, "--individual_ensemble_predictions", "--batch_size", 16,
               *options, env=env)
    native = index_native(raw, inputs, identity=("sequence", "SMILES", "pdbpath"))
    predictions, errors = {}, {}
    for key, row in native.items():
        try:
            mean = float(row["log10kcat_max"])
            scores = [float(row[f"log10kcat_max_model_{i}"]) for i in range(10)]
        except ValueError:
            errors[key] = "INVALID_NATIVE_PREDICTION"
            continue
        if not math.isclose(mean, math.fsum(scores) / 10, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"CatPred ensemble mean mismatch: {key}")
        predictions[key] = mean
    return predictions, errors, [source, *members]


def dlkcat(work, inputs):
    import torch
    from rdkit import Chem

    root = MODELS / "05_DLKcat/source/DLKcat-HEAD/DeeplearningApproach"
    source = root / "Code/example"
    import_source(source)
    import prediction_for_input as native
    from model import KcatPrediction

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = root / "Results/output" / DLKCAT_CHECKPOINT
    model = KcatPrediction(device, len(native.fingerprint_dict), len(native.word_dict),
                           20, 3, 11, 3, 3).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device), strict=True)
    model.eval()

    @lru_cache(maxsize=128)
    def ligand(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("INVALID_SMILES")
        mol = Chem.AddHs(mol)
        fp = native.extract_fingerprints(native.create_atoms(mol), native.create_ijbonddict(mol), 2)
        adj = native.create_adjacency(mol)
        if not len(fp) or min(fp) < 0 or max(fp) >= model.embed_fingerprint.num_embeddings:
            raise ValueError("FINGERPRINT_OUTSIDE_CHECKPOINT_VOCABULARY")
        return torch.as_tensor(fp, dtype=torch.long), torch.as_tensor(adj, dtype=torch.float32)

    @lru_cache(maxsize=256)
    def protein(sequence):
        words = native.split_sequence(sequence, 3)
        if not len(words) or min(words) < 0 or max(words) >= model.embed_word.num_embeddings:
            raise ValueError("SEQUENCE_OUTSIDE_CHECKPOINT_VOCABULARY")
        return torch.as_tensor(words, dtype=torch.long)

    values, errors = {}, {}
    with torch.inference_mode():
        for key, row in inputs.items():
            try:
                features = (*ligand(row["substrate_smiles"]), protein(row["sequence"]))
                values[key] = model.forward([tensor.to(device) for tensor in features]).item()
            except (KeyError, ValueError) as exc:
                errors[key] = str(exc)
    return values, errors, [checkpoint, source / "model.py", source / "prediction_for_input.py",
                            *sorted((root / "Data/input").glob("*_dict.pickle"))]


def unikp(work, inputs):
    import numpy as np
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    root = MODELS / "06_UniKP"
    source = root / "source/UniKP-HEAD"
    import_source(source)
    from build_vocab import WordVocab
    from pretrain_trfm import TrfmSeq2seq
    from utils import split
    sys.modules["__main__"].WordVocab = WordVocab
    vocab = WordVocab.load_vocab(str(source / "vocab.pkl"))
    smiles_encoder = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    smiles_encoder.load_state_dict(torch.load(source / "trfm_12_23000.pkl", map_location="cpu"))
    smiles_encoder.eval()

    def ligand_tokens(smiles):
        parts = split(smiles).split()
        if len(parts) > 218:
            parts = parts[:109] + parts[-109:]
        ids = [3, *(vocab.stoi.get(token, 1) for token in parts), 2]
        return ids + [0] * (220 - len(ids))

    tokenizer = T5Tokenizer.from_pretrained(str(PROTT5), do_lower_case=False, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = T5EncoderModel.from_pretrained(str(PROTT5), local_files_only=True).to(device).eval()
    proteins = {}
    with torch.no_grad():
        for seq in dict.fromkeys(row["sequence"] for row in inputs.values()):
            short = seq[:500] + seq[-500:] if len(seq) > 1000 else seq
            spaced = " ".join(short.translate(str.maketrans("UZOB", "XXXX")))
            tokens = tokenizer.batch_encode_plus([spaced], add_special_tokens=True, padding=True,
                                                  return_tensors="pt").to(device)
            features = encoder(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
                               ).last_hidden_state[0, :-1].cpu().numpy()
            proteins[seq] = features.mean(axis=0, dtype=np.float64)
    smiles = list(dict.fromkeys(row["substrate_smiles"] for row in inputs.values()))
    ligands = {}
    for chunk in batches(smiles, 100):
        tokens = torch.tensor([ligand_tokens(value) for value in chunk]).t()
        ligands.update(zip(chunk, smiles_encoder.encode(tokens)))
    checkpoint = root / "weights/UniKP for kcat.pkl"
    with checkpoint.open("rb") as stream:
        regressor = pickle.load(stream)
    if regressor.n_features_in_ != 2048 or regressor.n_estimators != 100:
        raise ValueError("Unexpected UniKP regressor")
    matrix = np.stack([np.concatenate((ligands[row["substrate_smiles"]], proteins[row["sequence"]]))
                       for row in inputs.values()])
    return dict(zip(inputs, regressor.predict(matrix))), {}, [
        checkpoint, *(source / name for name in ("vocab.pkl", "trfm_12_23000.pkl",
                       "build_vocab.py", "pretrain_trfm.py", "utils.py")),
        *sorted(p for p in PROTT5.iterdir() if p.is_file())]


def tmprot(work, inputs):
    from datasets import Dataset
    import torch
    from transformers import Trainer, TrainingArguments

    source = MODELS / "09_TmProt/source/TmProt-HEAD"
    import_source(source)
    from src.models.lora import load_model
    from src.scripts.predict_dataset import build_collator
    from src.training.configs import ESMTrainerConfig
    from src.utils.helpers import load_config, set_seed

    config = source / "conf/training/esm_lora.yaml"
    adapter = source / "tmprot-1.0/src/tmprot/model"
    backbone = CACHE / "esm2_t33_650M_UR50D"
    cfg = load_config(ESMTrainerConfig, str(config), [])
    if cfg.model_name != "facebook/esm2_t33_650M_UR50D" or int(cfg.max_length) != 1024:
        raise ValueError("Unexpected TmProt backbone or token limit")
    set_seed(cfg.seed)
    model, tokenizer = load_model(str(backbone), str(adapter),
                                  torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    trainer = Trainer(model=model, args=TrainingArguments(output_dir=str(work / "trainer"),
                      per_device_eval_batch_size=8, report_to="none"),
                      data_collator=build_collator(tokenizer), processing_class=tokenizer)
    values, errors = {}, {}

    def predict(block):
        try:
            encoded = tokenizer([row["sequence"] for row in block], truncation=True,
                                max_length=cfg.max_length)
            predictions = trainer.predict(Dataset.from_dict(dict(encoded))).predictions.reshape(-1)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(block) == 1:
                errors[block[0]["prediction_key"]] = "CUDA_OUT_OF_MEMORY"
            else:
                middle = len(block) // 2
                predict(block[:middle])
                predict(block[middle:])
            return
        if len(predictions) != len(block):
            raise ValueError("Unexpected TmProt prediction count")
        values.update(zip((r["prediction_key"] for r in block), predictions))

    for block in batches(list(inputs.values()), 320):
        predict(block)
    return values, errors, [config, *sorted(adapter.glob("adapter_*")),
                            *sorted(p for p in backbone.iterdir() if p.is_file())]


def netsolp(work, inputs):
    root = MODELS / "10_NetSolP/official_release"
    source = root / "Data_and_Code/PredictionServer/predict.py"
    models = root / "models"
    checkpoints = [models / f"Solubility_ESM1b_{fold}_quantized.onnx" for fold in range(5)]
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.update({key: "4" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                     "NUMEXPR_NUM_THREADS")})

    def chunk(job):
        i, keys = job
        folder = work / f"chunk_{i:04d}"
        folder.mkdir()
        fasta, raw = folder / "input.fasta", folder / "official.csv"
        fasta.write_text("".join(f">{key}\n{inputs[key]['sequence']}\n" for key in keys))
        run_script(source, "--FASTA_PATH", fasta, "--OUTPUT_PATH", raw, "--MODELS_PATH", models,
                   "--MODEL_TYPE", "ESM1b", "--PREDICTION_TYPE", "S", "--NUM_THREADS", 4,
                   env=env, log=folder / "inference.log")
        native = index_native(raw, set(keys), key="sid")
        if native.keys() != set(keys):
            raise ValueError(f"Incomplete native output: {raw}")
        return {key: float(row["predicted_solubility"]) for key, row in native.items()}

    values = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scores in pool.map(chunk, enumerate(batches(list(inputs), 512))):
            values.update(scores)
    return values, {}, [source, *checkpoints]


def score_row(model, key, value, error):
    name, endpoint, scale, unit, checkpoint = RECIPES[model]
    raw = physical = ""
    if value is not None:
        try:
            raw = float(value)
            physical = 2.0 ** raw if model == "dlkcat" else 10.0 ** raw if scale == "log10" else raw
            if not math.isfinite(raw) or not math.isfinite(physical):
                raise ValueError()
            if ((unit == "s^-1" and physical <= 0)
                    or (unit == "unitless" and not 0 <= physical <= 1)):
                raise ValueError()
        except (OverflowError, ValueError, TypeError):
            raw = physical = ""
            error = "INVALID_NATIVE_PREDICTION"
    return dict(prediction_key=key, model_name=name, endpoint=endpoint, y_pred_raw=raw,
                raw_scale=scale, y_pred_value=physical, prediction_unit=unit, y_pred_score=raw,
                prediction_status="OK" if physical != "" else "FAILED", error_code=error,
                checkpoint_id=checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RECIPES)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    input_file = work / "input.csv"
    rows = read_csv(input_file)
    inputs = {row["prediction_key"]: row for row in rows}
    if not inputs or "" in inputs or len(inputs) != len(rows):
        raise ValueError("Model inputs must have nonempty unique keys")
    output = work / "scores.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    input_hash = sha256(input_file)
    if args.model == "dekp":
        from native_dekp import dekp
        adapter = dekp
    else:
        adapter = ADAPTERS[args.model]
    values, errors, assets = adapter(work, inputs)
    if (values.keys() | errors.keys()) - inputs.keys() or sha256(input_file) != input_hash:
        raise ValueError("Model input identity changed during inference")
    result = [score_row(args.model, key, values.get(key), errors.get(key, "" if key in values else "MODEL_FILTERED"))
              for key in inputs]
    hashes = {str(path): sha256(path) for path in assets}
    write_csv(output, RAW_FIELDS, result)
    write_json(work / "scores.manifest.json", dict(input_sha256=input_hash, prediction_sha256=sha256(output),
               resources_sha256=hashes, n_rows=len(result),
               n_success=sum(row["prediction_status"] == "OK" for row in result)))
    print(f"{output}: {len(result)} input rows, {sum(row['prediction_status'] == 'OK' for row in result)} successful")


ADAPTERS = {fn.__name__: fn for fn in (ezhit, catpred, dlkcat, unikp, tmprot, netsolp)}

if __name__ == "__main__":
    main()
