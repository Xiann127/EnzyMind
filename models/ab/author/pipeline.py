"""Prepare observations and run one model without an earlier benchmark checkout."""

import importlib.util
import json
import math
import os
import re
from collections import Counter

from .adapters import ADAPTERS, KINETIC
from .io import OBSERVATION_FIELDS, SCORE_FIELDS, digest, file_hash, records, write_csv, write_json
from .sources import place, source_rows, unique_lookup

MAP_FIELDS = ("observation_id", "prediction_id", "reference_prediction_id", "assessment", "reason")
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
MISSING_SUBSTRATES = {"", "nan", "none", "null", "na", "n/a", "<na>"}
NATIVE_KINETICS = {"kcat":"s^-1", "km":"mM", "kcat_km":"s^-1 mM^-1"}
ACTIVITY_TASKS = {"Activity - Classical", "Activity + Stability - Conversion",
                  "Activity + Stability - Product Formation"}
MODEL_RECIPES = {
    "ezhit": "general_seed40-44",
    "enzymecage": "epoch19_seed40-44",
    "ezspecificity": "zenodo_v6_checkpoint_v2",
    "dlkcat": "official_radius2_ngram3",
    "unikp": "released_extra_trees",
    "dekp": "seed3407_best_et_latent",
    "catpred": "1.0.1_seed0_ensemble",
    "tmprot": "esm2_lora_seed42",
    "netsolp": "esm1b_solubility_five_fold",
}


def prepare(data, datasets, references, output):
    if "A14" in datasets and importlib.util.find_spec("xlrd") is None:
        raise RuntimeError("A14 requires xlrd. Install requirements-prepare.txt or select other datasets.")
    seqs = unique_lookup(records(references),"enzyme","sequence") if references else {}
    counts, labels, sources = Counter(), Counter(), set()

    def observations():
        for dataset in datasets:
            for row in source_rows(data,dataset,seqs):
                counts[dataset] += 1
                labels[row["label_type"]] += 1
                sources.add(row["source"].split("::",1)[0])
                yield row

    path = output/"observations.csv"
    write_csv(path,OBSERVATION_FIELDS,observations())
    auxiliary = []
    if "A00" in datasets:
        auxiliary.extend(place(data,"A00").glob("uniprot_snapshots/*.json"))
    if {"A05","A06","B02"}.intersection(datasets):
        raw = place(data,"B02")/"raw"
        auxiliary.extend(raw/name for name in ("oc9b00835_si_005.xlsx","cdx_to_smiles.xlsx"))
    if "A11" in datasets:
        folder = place(data,"A11")/"experiment"
        auxiliary.extend(folder/name for name in ("enzymes.csv","reactions.csv","id.csv","data.csv"))
    if "A12" in datasets:
        raw = place(data,"A12")/"raw"
        auxiliary.extend(raw.glob("SI_EnzymeTable*.xlsx"))
        auxiliary.extend(raw.glob("SI_SubstrateTable*.xlsx"))
    if "A13" in datasets:
        auxiliary.append(place(data,"A13")/"mendeley_v2/IRED_sequences_cavities.csv")
    if "A15" in datasets:
        auxiliary.append(place(data,"A15")/"reactivity_wells.tsv")
    if "B01" in datasets:
        auxiliary.append(place(data,"B01")/"PpEST_sequences.csv")
    sources.update(path.relative_to(data).as_posix() for path in auxiliary)
    manifest = {"datasets":dict(counts),"label_types":dict(labels),
                "sources":{name:file_hash(data/name) for name in sorted(sources)},
                "observations_sha256":file_hash(path)}
    if references:
        manifest["reference_sequences_sha256"] = file_hash(references)
    write_json(output/"observations.json",manifest)


def classify(row, model):
    task = row["task"]
    if task in NATIVE_KINETICS:
        if task in KINETIC.get(model, set()) and row["unit"] == NATIVE_KINETICS[task]:
            return task, "native"
        return "", ""
    if task == "tm":
        return ("tm", "native") if model == "tmprot" and row["unit"] == "°C" else ("","")
    if task == "solubility":
        return ("solubility","native") if model == "netsolp" else ("","")
    if task == "thermostability":
        return ("tm","proxy") if model == "tmprot" else ("","")
    if task in {"observed_reaction", "mean_activity"}:
        return "", ""
    if row["dataset"] == "B03" and task not in ACTIVITY_TASKS:
        return "", ""
    if row["dataset"] == "B04" and row["label_type"] == "unknown":
        return "", ""
    if model in KINETIC:
        return "kcat","proxy"
    if model in {"ezhit","enzymecage","ezspecificity"} and task != "octanoate_preference":
        return "compatibility","proxy"
    return "", ""


def read_features(path, model):
    if not path:
        return {}
    result = {}
    with path.open(encoding="utf-8-sig") as stream:
        import csv
        reader = csv.DictReader(stream)
        for row in reader:
            key = [row["sequence"]]
            if model == "ezspecificity":
                key.append(row["substrate"])
            if model == "enzymecage" and "reaction" in row:
                key.append(row["reaction"])
            if model == "dekp" and row.get("endpoint") and row.get("substrate"):
                key.extend((row["endpoint"], row["substrate"]))
            key = tuple(key)
            if key in result:
                raise ValueError(f"Duplicate {model} feature identity in {path}")
            if row.get("feature_set") and not re.fullmatch(r"[A-Za-z0-9_-]+", row["feature_set"]):
                raise ValueError(f"Invalid feature set name in {path}: {row['feature_set']}")
            if model == "dekp" and row.get("pdb"):
                row["pdb"] = str((path.parent/row["pdb"]).resolve(strict=True))
            result[key] = row
    return result


def model_input(row, model, endpoint, features):
    sequence, substrate, reaction = row["sequence"], row["substrate"], row["reaction"]
    alphabet = AMINO_ACIDS if model == "catpred" else AMINO_ACIDS | set("XUZOB")
    if not sequence or set(sequence) - alphabet:
        return {}, "missing or unsupported sequence"
    if model == "netsolp" and len(sequence) > 1022:
        return {}, "sequence exceeds ESM1b context"
    native = dict(sequence=sequence,endpoint=endpoint)
    if model in {"ezhit","enzymecage"}:
        sides = reaction.split(">>")
        if len(sides)!=2 or not all(sides) or sides[0]==sides[1] or ">" in reaction.replace(">>",""):
            return {}, "missing complete reaction"
        native["reaction"] = reaction
    if model in KINETIC or model == "ezspecificity":
        if substrate.strip().casefold() in MISSING_SUBSTRATES:
            return {}, "missing substrate"
        if any(c in substrate for c in ".>*") or any(c.isspace() for c in substrate):
            return {}, "missing single substrate"
        native["substrate"] = substrate
    feature_fields = {"enzymecage":("feature_id",), "ezspecificity":("enzyme_index","substrate_index","dock_index"),
                      "dekp":("pdb",)}
    if model in feature_fields:
        key = (sequence,substrate) if model=="ezspecificity" else (sequence,)
        if model == "enzymecage":
            feature = features.get((sequence, reaction), features.get(key, {}))
        elif model == "dekp":
            feature = features.get((sequence, endpoint, substrate), features.get(key, {}))
        else:
            feature = features.get(key, {})
        fields = feature_fields[model]
        if not all(feature.get(field) not in ("", None) for field in fields):
            return {}, "missing matched structure features"
        native.update({field:feature[field] for field in fields})
        if feature.get("feature_set"):
            native["feature_set"] = feature["feature_set"]
        if model == "enzymecage" and feature.get("feature_reaction"):
            native["reaction"] = feature["feature_reaction"]
        if model == "ezspecificity":
            # These indices identify the native features, including aliases in the source table.
            native.pop("substrate")
            if feature.get("native_label"):
                native["native_label"] = feature["native_label"]
    return native, ""


def make_mapping(observations, model, features, output):
    jobs = {}

    def register(native):
        key = digest(model,native)
        jobs.setdefault(key,{"prediction_id":key,**native})
        return key

    def rows():
        for row in records(observations):
            endpoint, assessment = classify(row,model) if row["split"] != "train" else ("", "")
            reason = ""
            if not endpoint:
                reason = "author training split" if row["split"] == "train" else "endpoint outside evaluation protocol"
            prediction = reference = ""
            if endpoint:
                native, reason = model_input(row,model,endpoint,features)
                if native and row["reference_substrate"]:
                    comparator, reason = model_input(dict(row,substrate=row["reference_substrate"]),
                                                     model,endpoint,features)
                    if comparator:
                        reference = register(comparator)
                if native and not reason:
                    prediction = register(native)
            yield dict(observation_id=row["observation_id"],prediction_id=prediction,
                       reference_prediction_id=reference,assessment=assessment,reason=reason)
    write_csv(output/"mapping.csv",MAP_FIELDS,rows())
    return list(jobs.values())


def infer(observations, model, assets, config_path, features, output, prepare_only):
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    output.mkdir(parents=True,exist_ok=False)
    config = json.loads(config_path.read_text()) if config_path else {}
    if config_path:
        base = config_path.parent.resolve()
        for field in ("prott5", "esm2", "ezspecificity_config", "dekp_t5_features",
                      "dekp_smiles_features", "huggingface_cache", "torch_cache"):
            if field in config:
                config[field] = str((base / config[field]).resolve())
        for key in ("enzymecage_features", "ezspecificity_feature_sets",
                    "dekp_t5_feature_sets", "dekp_smiles_feature_sets"):
            if key in config:
                config[key] = {name: str((base / path).resolve()) for name, path in config[key].items()}
        if "enzymecage_feature_sets" in config:
            for name, files in config["enzymecage_feature_sets"].items():
                config["enzymecage_feature_sets"][name] = {
                    field: str((base / path).resolve()) for field, path in files.items()
                }
    for field, variable in (("huggingface_cache", "HF_HOME"), ("torch_cache", "TORCH_HOME")):
        if field in config:
            os.environ[variable] = config[field]
    inputs = make_mapping(observations,model,read_features(features,model),output)
    if inputs:
        fields = tuple(dict.fromkeys(key for row in inputs for key in row))
        write_csv(output/"inputs.csv",fields,inputs)
    else:
        write_csv(output/"inputs.csv",("prediction_id",),[])
    manifest = dict(model=model,recipe=MODEL_RECIPES[model],observations_sha256=file_hash(observations),
                    inputs_sha256=file_hash(output/"inputs.csv"),
                    mapping_sha256=file_hash(output/"mapping.csv"),
                    model_assets=str(assets),n_unique_inputs=len(inputs))
    if features:
        manifest["feature_manifest_sha256"] = file_hash(features)
    if config_path:
        manifest["config_sha256"] = file_hash(config_path)
    if prepare_only:
        write_json(output/"prepared.json",manifest)
        return
    values, errors = ADAPTERS[model](inputs,assets,output,config) if inputs else ({},{})
    keys = {row["prediction_id"] for row in inputs}
    if set(values).difference(keys) or set(errors).difference(keys):
        raise ValueError("Native output contains unexpected input IDs")
    write_csv(output/"predictions.csv",SCORE_FIELDS,(
        dict(prediction_id=key,status="ok" if key in values and math.isfinite(values[key]) else "failed",
             value=values[key] if key in values and math.isfinite(values[key]) else "",
             reason="" if key in values and math.isfinite(values[key]) else errors.get(key,"missing native score"))
        for key in sorted(keys)
    ))
    manifest["predictions_sha256"] = file_hash(output/"predictions.csv")
    write_json(output/"run.json",manifest)
