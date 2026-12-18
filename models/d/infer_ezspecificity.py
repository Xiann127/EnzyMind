"""Run the previously reproduced Zenodo v6 Random Fold 0 configuration."""

import argparse
import os
import sys
from pathlib import Path

from common import ASSETS, D04, EZSPEC, NATIVE_FIELDS, d04_native_rows, sha256, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--external-test", type=Path, help="Prevalidated D02 rows with native ESIBank indices")
    args = parser.parse_args()
    work = args.work.resolve()
    external = args.external_test.resolve(strict=True) if args.external_test else None
    source = EZSPEC / "source"
    features = EZSPEC / "training/ESIBank/brenda"
    model = source / "saved_model/model_v2"
    checkpoint = model / "run_0/models/best-checkpoint.ckpt"
    expected = "8d06328e9cb9d16465f2ff27f1b930ce0f4c6f438e7a36b7087ed30a3eb7d22b"
    if sha256(checkpoint) != expected or list(model.glob("run_*/models/*.ckpt")) != [checkpoint]:
        raise ValueError("Expected exactly the reproduced best-checkpoint-v2 weights")
    quality = ASSETS / "ezspecificity/candidate_quality_ids.txt"
    config_file = source / "saved_model/model/run_0/complete-full-random-all-0-complex.yml"
    for file in (quality, config_file):
        if not file.is_file():
            raise FileNotFoundError(file)

    import numpy as np
    import torch
    from easydict import EasyDict
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for the reproduced EZSpecificity configuration")
    native_source = source / "src"
    os.chdir(work)
    sys.path.insert(0, str(native_source))
    import main_testing
    import Models.ss
    import Datasets.data_representer
    from utils import load_config
    for module in (main_testing, Models.ss, Datasets.data_representer):
        Path(module.__file__).resolve().relative_to(native_source.resolve())

    splits = {}
    for part in ("training", "val", "testing"):
        original = D04 / f"esisplit_random_{part}_datas_0.csv"
        reference = features / f"splits/random/{part}_datas_0.csv"
        if sha256(original) != sha256(reference):
            raise ValueError(f"Uploaded {part} split differs from the reproduced Random Fold 0")
        prepared = work / f"{part}.csv"
        write_csv(prepared, NATIVE_FIELDS, d04_native_rows(original))
        splits[part] = (original, prepared)

    if external:
        splits["testing"] = (external, external)

    config = load_config(str(config_file))
    config.data = EasyDict(
        tag="brenda_random_fold_0_zenodo", representer="structure_sequence",
        log_dir=[str(model)], train_data_path=[str(splits["training"][1])],
        val_data_path=[str(splits["val"][1])], test_data_path=[str(splits["testing"][1])],
        enzyme_lmdb_path=str(features / "enzyme_features.lmdb"),
        reaction_lmdb_path=str(features / "reaction_features.lmdb"),
        grover_path=str(features / "grover_fingerprint.lmdb"),
        morgan_path=str(features / "morgan_fingerprint.npy"),
        structure_processed_path=str(features / "structure_features.lmdb"),
        sequence_processed_path=str(features / "sequence_features.lmdb"),
        pdb_dir=str(features / "Structure/str_tmp_data/pocket"),
        ligand_dir=str(features / "Structure/str_tmp_data/ligand"),
        high_quality_id_path=str(quality), full_data=False, fake_sequence_ratio=0,
        sample_weight=[1.0, 1.0], batch_size=16, max_substrate_length=280,
        max_enzyme_length=1450, features=["morgan", 1024, "grover_mean", 4885],
        atom_features=["grover", 2400],
    )
    config.device = torch.device("cuda:0")
    config.root_dir = str(source)
    np.random.seed(int(config.seed))
    torch.manual_seed(int(config.seed))
    predictions = main_testing.generate_prediction(config)
    predictions.to_csv(work / "predictions.csv", index=False)
    write_json(work / "provenance.json", {
        "checkpoint": str(checkpoint), "checkpoint_sha256": expected,
        "config_sha256": sha256(config_file), "quality_sha256": sha256(quality),
        "quality_mode": "structure_lmdb_candidates",
        "sources": {part: sha256(paths[0]) for part, paths in splits.items()},
        "predict_source_sha256": sha256(native_source / "main_testing.py"),
    })


if __name__ == "__main__":
    main()
