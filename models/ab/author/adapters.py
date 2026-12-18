"""Adapters for trusted local releases and reproduced checkpoints."""

import gzip
import json
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from .feature_adapters import dekp, ezspecificity, unikp
from .io import digest, records, write_csv, write_json

KINETIC = {
    "dlkcat": {"kcat"}, "unikp": {"kcat", "km", "kcat_km"},
    "dekp": {"kcat", "km"}, "catpred": {"kcat", "km"},
}
MODELS = tuple(KINETIC) + ("ezhit", "enzymecage", "ezspecificity", "tmprot", "netsolp")
def module_path(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path))


def run_native(command, cwd, log, overrides=None):
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    environment.update(overrides or {})
    with log.open("w", encoding="utf-8") as stream:
        outcome = subprocess.run([sys.executable, *map(str, command)], cwd=cwd, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT)
    if outcome.returncode:
        raise RuntimeError(f"Native inference failed. See {log}")


def read_values(path, key, value, *, scale=1):
    result = {}
    for row in records(path):
        identifier = row[key]
        estimate = float(row[value]) * scale
        if identifier in result or not math.isfinite(estimate):
            raise ValueError(f"Duplicate ID or nonfinite prediction in {path}")
        result[identifier] = estimate
    return result


def ezhit(inputs, assets, work, config):
    from drfp import DrfpEncoder
    source = assets / "01_EzHit/source/EzHit-HEAD"
    module_path(source)
    from predict import standardize_reaction_smiles

    @lru_cache(maxsize=None)
    def failure(reaction):
        normalized = standardize_reaction_smiles(reaction, uncharge=True, filter_charged_single_atom=True)
        if not normalized:
            return "empty standardized reaction"
        try:
            DrfpEncoder.encode([normalized], n_folded_length=2048)
        except (ValueError, IndexError, RuntimeError):
            return "reaction fingerprint failed"
        return ""

    errors = {r["prediction_id"]:failure(r["reaction"]) for r in inputs}
    rows = [dict(prediction_id=r["prediction_id"], sequence=r["sequence"], reaction=r["reaction"])
            for r in inputs if not errors[r["prediction_id"]]]
    if not rows:
        return {}, errors
    inp, out = work / "native_input.csv", work / "native_scores.csv"
    write_csv(inp, tuple(rows[0]), rows)
    checkpoints = [assets / "01_EzHit/weights" / f"binarycls_best_val_seed{i}.pt" for i in range(40,45)]
    run_native([source/"predict.py","--input_csv",inp,"--seq_col","sequence","--rxn_col","reaction",
                "--output_csv",out,"--ckpt_paths",*checkpoints,"--prott5_model",config["prott5"],
                "--standardize_smiles","--uncharge","--filter_charged_single_atom",
                "--drfp_failure_mode","strict"], source, work/"inference.log")
    return read_values(out,"prediction_id","EZHit_probability"), errors


def dlkcat(inputs, assets, work, config):
    import torch
    from rdkit import Chem

    root = assets / "05_DLKcat/source/DLKcat-HEAD/DeeplearningApproach"
    source = root / "Code/example"
    module_path(source)
    from model import KcatPrediction
    original = Path.cwd()
    try:
        os.chdir(source)
        import prediction_for_input as native
    finally:
        os.chdir(original)
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint, = (root / "Results/output").glob("all--radius2--ngram3--dim20--layer_gnn3--window11--layer_cnn3--layer_output3--lr1e-3--lr_decay0.5--decay_interval10--weight_decay1e-6--iteration50")
    net = KcatPrediction(device, len(native.fingerprint_dict), len(native.word_dict), 20,3,11,3,3)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    net.to(device).eval()

    @lru_cache(maxsize=256)
    def ligand(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("unparseable substrate")
        mol = Chem.AddHs(mol)
        fp = native.extract_fingerprints(native.create_atoms(mol), native.create_ijbonddict(mol), 2)
        adjacency = native.create_adjacency(mol)
        if not len(fp) or min(fp) < 0 or max(fp) >= net.embed_fingerprint.num_embeddings:
            raise ValueError("fingerprint outside checkpoint vocabulary")
        return torch.as_tensor(fp, dtype=torch.long), torch.as_tensor(adjacency, dtype=torch.float32)

    @lru_cache(maxsize=512)
    def sequence(text):
        return torch.as_tensor(native.split_sequence(text, 3), dtype=torch.long)

    results, errors = {}, {}
    with torch.inference_mode():
        for row in inputs:
            key = row["prediction_id"]
            try:
                fp, graph = ligand(row["substrate"])
                words = sequence(row["sequence"])
                # The released __call__ expects a trailing training label.
                tensors = [fp.to(device), graph.to(device), words.to(device)]
                results[key] = float(net.forward(tensors).item()) * math.log10(2)
            except (KeyError, ValueError) as exc:
                errors[key] = str(exc)
    return results, errors


def netsolp(inputs, assets, work, config):
    root = assets / "10_NetSolP/official_release"
    source = root / "Data_and_Code/PredictionServer"
    data, output = work/"input.fasta", work/"native_scores.csv"
    data.write_text("".join(f">{r['prediction_id']}\n{r['sequence']}\n" for r in inputs))
    run_native([source/"predict.py","--FASTA_PATH",data,"--OUTPUT_PATH",output,
                "--MODELS_PATH",root/"models","--MODEL_TYPE","ESM1b","--PREDICTION_TYPE","S",
                "--NUM_THREADS",config.get("threads",4)], source, work/"inference.log",
               {"CUDA_VISIBLE_DEVICES":""})
    return read_values(output,"sid","predicted_solubility"), {}


def tmprot(inputs, assets, work, config):
    import torch
    from .feature_adapters import batches

    source = assets / "09_TmProt/source/TmProt-HEAD"
    module_path(source)
    from src.models.lora import load_model
    from src.scripts.predict_dataset import build_collator
    from src.training.configs import ESMTrainerConfig
    from src.utils.helpers import load_config, set_seed

    cfg = load_config(ESMTrainerConfig, str(source/"conf/training/esm_lora.yaml"), [])
    set_seed(cfg.seed)
    device = torch.device(config.get("device","cuda" if torch.cuda.is_available() else "cpu"))
    adapter = source/"tmprot-1.0/src/tmprot/model"
    model, tokenizer = load_model(config["esm2"],str(adapter),device)
    model.eval()
    collate = build_collator(tokenizer)
    results = {}
    with torch.inference_mode():
        for batch in batches(inputs,8):
            encoded = [tokenizer(row["sequence"],truncation=True,max_length=cfg.max_length)
                       for row in batch]
            predictions = model(**collate(encoded).to(device)).logits.flatten().cpu().tolist()
            results.update(zip((r["prediction_id"] for r in batch),predictions))
    return results, {}


def by_endpoint(inputs):
    groups = defaultdict(list)
    for row in inputs:
        groups[row["endpoint"]].append(row)
    return groups.items()


def by_feature_set(inputs):
    groups = defaultdict(list)
    for row in inputs:
        groups[row.get("feature_set", "")].append(row)
    return groups.items()


def catpred(inputs, assets, work, config):
    from rdkit import Chem, rdBase

    root = assets / "08_CatPred"
    source = root / "source/CatPred-1.0.1"
    results, errors = {}, {}

    @lru_cache(maxsize=None)
    def valid_substrate(smiles):
        with rdBase.BlockLogs():
            return Chem.MolFromSmiles(smiles) is not None

    for endpoint, batch in by_endpoint(inputs):
        records_gz = work / f"{endpoint}_proteins.json.gz"
        path, raw = work/f"{endpoint}_input.csv", work/f"{endpoint}_native.csv"
        proteins = {}
        rows = []
        for row in batch:
            if not valid_substrate(row["substrate"]):
                errors[row["prediction_id"]] = "unparseable substrate"
                continue
            protein = digest(row["sequence"]) + ".pdb"
            proteins[protein] = {"name":protein,"seq":row["sequence"]}
            rows.append(dict(prediction_id=row["prediction_id"], sequence=row["sequence"],
                             SMILES=row["substrate"], pdbpath=protein))
        log = work / f"{endpoint}.log"
        print(f"CatPred {endpoint}: {len(rows)} inputs, {len(proteins)} sequences, "
              f"{len(batch) - len(rows)} unparseable substrates. Native log: {log}", flush=True)
        if not rows:
            continue
        with gzip.open(records_gz,"wt",encoding="utf-8") as stream:
            json.dump(proteins,stream)
        write_csv(path,tuple(rows[0]),rows)
        checkpoint = root/"training/data/pretrained/reproduce_checkpoints"/endpoint/"seed0"
        if len(list(checkpoint.rglob("model.pt"))) != 10:
            raise ValueError(f"Expected ten published seed-0 members in {checkpoint}")
        run_native([source/"predict.py","--test_path",path,"--protein_records_path",records_gz,
                    "--smiles_columns","SMILES","--preds_path",raw,"--checkpoint_dir",checkpoint,
                    "--individual_ensemble_predictions","--batch_size",16], source,
                   log, {"PYTHONPATH": str(source), "PYTHONUNBUFFERED": "1",
                         "CATPRED_CACHE_PATH": str(work / "cache")})
        field = {"kcat":"log10kcat_max", "km":"log10km_mean"}[endpoint]
        results.update(read_values(raw,"prediction_id",field))
    return results, errors


def enzymecage(inputs, assets, work, config):
    results = {}
    for name, group in by_feature_set(inputs):
        folder = work / (name or "default")
        folder.mkdir()
        feature_paths = (config["enzymecage_feature_sets"][name] if name
                         else config["enzymecage_features"])
        results.update(cage_feature_set(group, assets, folder, feature_paths))
    return results, {}


def cage_feature_set(inputs, assets, work, feature_paths):
    source = assets / "02_EnzymeCAGE/source/EnzymeCAGE-HEAD"
    fields = ("rxn_fp", "mol_conformation", "reaction_center", "protein_gvp_feat",
              "esm_mean_feature", "esm_node_feature")
    native = {field:str(Path(feature_paths[field]).resolve(strict=True)) for field in fields}
    # Native inference may refresh its graph cache in the conformer directory.
    conformers = work / "conformers"
    conformers.mkdir()
    for item in Path(native["mol_conformation"]).iterdir():
        if item.name == "mol_graph_dict.pt":
            shutil.copy2(item, conformers / item.name)
        elif item.name == "mol2id.csv" or item.suffix == ".sdf":
            (conformers / item.name).symlink_to(item.resolve())
    native["mol_conformation"] = str(conformers)
    path = work/"input.csv"
    write_csv(path,("prediction_id","UniprotID","sequence","CANO_RXN_SMILES","Label"),(
        dict(prediction_id=r["prediction_id"],UniprotID=r["feature_id"],sequence=r["sequence"],
             CANO_RXN_SMILES=r["reaction"],Label=0) for r in inputs))
    seed_scores=[]
    for seed in range(40,45):
        folder=work/f"seed_{seed}"
        options=dict(native,model="EnzymeCAGE",interaction_method="geo-enhanced-interaction",
                     rxn_inner_interaction=True,pocket_inner_interaction=True,use_prods_info=False,
                     use_structure=True,use_drfp=True,use_esm=True,esm_model="ESM-C_600M",
                     batch_size=256,model_list=["epoch_19.pth"],data_path=str(path),
                     ckpt_dir=str(source/f"checkpoints/pretrain/seed_{seed}"), result_dir=str(folder))
        if not (Path(options["ckpt_dir"])/"epoch_19.pth").is_file():
            raise FileNotFoundError(options["ckpt_dir"])
        settings=folder/"config.json"
        write_json(settings,options)
        run_native([source/"infer.py","--config",settings],work,folder/"inference.log")
        seed_scores.append(read_values(folder/"input_epoch_19.csv","prediction_id","pred"))
    common=set.intersection(*(set(seed) for seed in seed_scores))
    return {key:mean(seed[key] for seed in seed_scores) for key in common}


ADAPTERS = {adapter.__name__:adapter for adapter in
            (ezhit, enzymecage, ezspecificity, dlkcat, unikp, dekp, catpred, tmprot, netsolp)}
