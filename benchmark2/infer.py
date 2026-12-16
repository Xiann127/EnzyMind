"""Run frozen model inference on supported Benchmark 2 uploads."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from common import (ASSETS, BASE, CAGE, ENVS, EZHIT, EZHIT_FLAGS, KINETIC_MODELS, MODEL_DATASETS, REACTION_FIELDS,
                    SEQUENCE_MODELS,
                    TABLES, reference_rows, sha256, write_csv,
                    write_json)
from extra_models import RAW_FIELDS, prepare

SEEDS = range(40, 45)


def run(command, cwd, log, env):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([str(arg) for arg in command], cwd=cwd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{command[1]} exited with status {result.returncode}. See {log}")


def ezhit(dataset, work, python, env, *, prepare_only, resume_prepared):
    inputs = work / "input.csv"
    source = EZHIT / "source/EzHit-HEAD/predict.py"
    if not resume_prepared:
        run([python, BASE / "prepare_ezhit.py", dataset, work],
            work, work / "prepare.log", env)
    audit = json.loads((work / "input_audit.json").read_text())
    resources = {
        "table_sha256": TABLES[dataset], "input_sha256": inputs,
        "rejected_inputs_sha256": work / "rejected_inputs.csv",
        "predict_source_sha256": source, "screen_sha256": BASE / "prepare_ezhit.py",
    }
    if (audit["dataset"] != dataset or audit.get("flags") != list(EZHIT_FLAGS)
            or any(sha256(path) != audit.get(key) for key, path in resources.items())):
        raise ValueError("EzHit prepared inputs or their provenance changed")
    if prepare_only:
        return
    if not audit["n_accepted"]:
        raise ValueError("No EzHit inputs passed reaction standardization")
    for path in (work / "scores.csv", work / "scores_official.csv", work / "scores.manifest.json"):
        if path.exists():
            raise FileExistsError(f"Existing EzHit output: {path}. Use a fresh run ID.")
    run([python, BASE / "native.py", "ezhit", work], work, work / "inference.log", env)


def read_cage_config(path, python, env):
    return json.loads(subprocess.check_output([
        str(python), "-c",
        "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))))",
        str(path),
    ], env=env))


def enzymecage(dataset, work, python, env):
    env = dict(env, PYTHONPATH=os.pathsep.join(map(str, (CAGE / "feature", CAGE))))
    rows = list(reference_rows(dataset))
    native = work / "pairs.csv"
    fields = ("prediction_key", *REACTION_FIELDS)
    write_csv(native, fields, (
        {field: "0" if field == "Label" else row[field] for field in fields}
        for row in rows
    ))
    if dataset == "enzyme405":
        config_file = CAGE / "config/infer/Enzyme-405-local.yaml"
        config = read_cage_config(config_file, python, env)
        if sha256(TABLES[dataset]) != sha256(CAGE / config["data_path"]):
            raise ValueError("Uploaded Enzyme-405 table differs from the cached-feature reference")
        # These are the exact cached features used by the local five-seed reproduction.
        feature_fields = ("rxn_fp", "mol_conformation", "reaction_center",
                          "protein_gvp_feat", "esm_mean_feature", "esm_node_feature")
        for field in feature_fields:
            config[field] = str((CAGE / config[field]).resolve())
    else:
        config_file = CAGE / f"config/infer/external-test-set/{dataset}/wo-finetune.yaml"
        config = read_cage_config(config_file, python, env)
        assets = TABLES[dataset].parent
        protein = ASSETS / "enzymecage" / dataset
        features = json.loads((protein / "features.json").read_text())
        if sha256(TABLES[dataset]) != features["table_sha256"]:
            raise ValueError(f"Test table does not match the frozen {dataset} pocket features")
        reaction = assets / "feature/reaction"
        config.update(
            rxn_fp=str(reaction / "drfp/rxn2fp.pkl"),
            mol_conformation=str(reaction / "molecule_conformation"),
            reaction_center=str(reaction / "reacting_center/reacting_center.pkl"),
            **{name: str(protein / features[name]) for name in
               ("protein_gvp_feat", "esm_mean_feature", "esm_node_feature")},
        )

    for field in ("rxn_fp", "mol_conformation", "reaction_center", "protein_gvp_feat",
                  "esm_mean_feature", "esm_node_feature"):
        if not Path(config[field]).exists():
            raise FileNotFoundError(f"Missing {field}: {config[field]}")
    conformation_source = Path(config["mol_conformation"])
    staged_conformations = work / "conformations"
    staged_conformations.mkdir()
    for item in conformation_source.iterdir():
        if item.name == "mol_graph_dict.pt":
            # Native inference may replace this cache when molecule coverage differs.
            shutil.copy2(item, staged_conformations / item.name)
        elif item.name == "mol2id.csv" or item.suffix == ".sdf":
            (staged_conformations / item.name).symlink_to(item.resolve())
    config["mol_conformation"] = str(staged_conformations)

    checkpoints = {}
    for seed in SEEDS:
        output = work / f"seed_{seed}"
        output.mkdir()
        checkpoint = CAGE / f"checkpoints/pretrain/seed_{seed}/epoch_19.pth"
        checkpoints[str(seed)] = sha256(checkpoint)
        seed_config = dict(config, data_path=str(native), ckpt_dir=str(checkpoint.parent),
                           model_list=[checkpoint.name], result_dir=str(output))
        # The local runs used the same default RNG seed and distinct checkpoint seeds.
        config_path = output / "infer.json"  # JSON is accepted by the native YAML loader.
        write_json(config_path, seed_config)
        run([python, CAGE / "infer.py", "--config", config_path],
            output, output / "inference.log", env)
        if not (output / "pairs_epoch_19.csv").is_file():
            raise RuntimeError(f"Missing native prediction output: {output}")
    write_json(work / "provenance.json", {
        "input_sha256": sha256(TABLES[dataset]), "config_sha256": sha256(config_file),
        "checkpoints": checkpoints, "infer_source_sha256": sha256(CAGE / "infer.py"),
        "conformation_source": str(conformation_source),
        "feature_paths": {key: config[key] for key in ("rxn_fp", "mol_conformation",
                          "reaction_center", "protein_gvp_feat", "esm_mean_feature",
                          "esm_node_feature")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_DATASETS)
    parser.add_argument("dataset", choices=TABLES)
    parser.add_argument("--run-id", default="rerun")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true",
                      help="Write model inputs and row coverage without running prediction")
    mode.add_argument("--resume-prepared", action="store_true",
                      help="Run EzHit with a previously screened input under the same run ID")
    args = parser.parse_args()
    if args.dataset not in MODEL_DATASETS[args.model]:
        parser.error(f"{args.model} has no validated direct pipeline for {args.dataset}")
    if not args.run_id or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.run_id):
        parser.error("--run-id can contain letters, digits, underscores and hyphens")
    if args.run_id == "historical":
        parser.error("historical is reserved for evaluations of saved predictions")
    is_extra = args.model in KINETIC_MODELS + SEQUENCE_MODELS
    if args.prepare_only and not (is_extra or args.model == "ezhit"):
        parser.error("--prepare-only applies to EzHit, kinetics and sequence models")
    if args.resume_prepared and args.model != "ezhit":
        parser.error("--resume-prepared currently applies to EzHit")
    work = BASE / "results" / args.run_id / args.dataset / args.model
    python = ENVS / args.model / "bin/python"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    # The model runners inherit the original CUDA precision and execution path.
    if not args.prepare_only and args.model != "netsolp":
        cuda = subprocess.run([str(python), "-c",
                               "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"],
                              env=env, check=False)
        if cuda.returncode:
            parser.exit(1, f"CUDA unavailable in {python}. Inference has not started.\n")
    if not args.resume_prepared:
        work.mkdir(parents=True, exist_ok=False)
    if is_extra:
        audit = prepare(args.model, args.dataset, work, ENVS / "dlkcat/bin/python", env)
        if not args.prepare_only:
            if audit["n_unique_model_inputs"]:
                run([python, BASE / "native.py", args.model, work],
                    work, work / "inference.log", env)
            else:
                write_csv(work / "scores.csv", RAW_FIELDS, [])
    elif args.model == "ezhit":
        ezhit(args.dataset, work, python, env,
              prepare_only=args.prepare_only, resume_prepared=args.resume_prepared)
    elif args.model == "enzymecage":
        enzymecage(args.dataset, work, python, env)
    else:
        run([python, BASE / "infer_ezspecificity.py", work],
            work, work / "inference.log", env)
    print(work)


if __name__ == "__main__":
    main()
