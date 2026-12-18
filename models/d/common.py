"""Shared dataset identities and filesystem layout for Benchmark 2."""

import csv
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
DATA = Path(os.environ.get("BENCHMARK2_DATA", ROOT / "benchmark2/data")).resolve()
UPLOAD = DATA / "dataset"
D04 = DATA / "D04_ESIBank_BRENDA_benchmark_tables"
MODELS = Path(os.environ.get("BENCHMARK2_MODELS", os.environ.get("ENZYMIND_MODELS", ROOT / "public_models"))).resolve()
ASSETS = Path(os.environ.get("BENCHMARK2_ASSETS", ROOT / "benchmark2/assets")).resolve()
CACHE = Path(os.environ.get("BENCHMARK2_PRETRAINED", Path(os.environ.get("ENZYMIND_CACHE", ROOT / "cache")) / "pretrained")).resolve()
ENVS = Path(os.environ.get("BENCHMARK2_ENVS", os.environ.get("ENZYMIND_ENVS", ROOT / "envs"))).resolve()
EZHIT_FLAGS = ("--standardize_smiles", "--uncharge", "--filter_charged_single_atom",
               "--drfp_failure_mode", "strict")
CAGE = MODELS / "02_EnzymeCAGE/source/EnzymeCAGE-HEAD"
EZSPEC = MODELS / "04_EZSpecificity"
EZHIT = MODELS / "01_EzHit"
TABLES = {
    "enzyme405": UPLOAD / "internal-test-set/Enzyme-405/Enzyme-405.csv",
    "p450": UPLOAD / "external-test-set/p450/test_P450.csv",
    "phosphatase": UPLOAD / "external-test-set/phosphatase/test_Phosphatase.csv",
    "terpene": UPLOAD / "external-test-set/terpene/test_Terpene.csv",
    "d04_random0": D04 / "esisplit_random_testing_datas_0.csv",
}
KINETIC_MODELS = ("dlkcat", "unikp", "dekp", "catpred")
SEQUENCE_MODELS = ("tmprot", "netsolp")
MODEL_DATASETS = {
    "ezhit": tuple(TABLES),
    "enzymecage": tuple(name for name in TABLES if name != "d04_random0"),
    "ezspecificity": ("d04_random0",),
    **{model: tuple(TABLES) for model in KINETIC_MODELS + SEQUENCE_MODELS},
}
D04_FIELDS = ("enzyme", "reaction", "label", "ecnumber", "difficulty", "fake_ecnumber", "structure_index")
NATIVE_FIELDS = ("Enzyme Index", "Substrate Index", "Label", "ecnumber", "difficulty", "fake_ecnumber", "Dock Index")
REACTION_FIELDS = ("UniprotID", "sequence", "CANO_RXN_SMILES", "Label")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def d04_native_rows(path):
    for row in read_csv(path):
        yield dict(zip(NATIVE_FIELDS, (row[field] for field in D04_FIELDS)))


def reference_rows(dataset):
    if dataset != "d04_random0":
        for index, row in enumerate(read_csv(TABLES[dataset]), 1):
            yield dict(row, prediction_key=f"{dataset}:{index}")
        return
    enzymes = read_csv(D04 / "esi_brenda_enzymes.csv")
    reactions = read_csv(D04 / "esi_brenda_reaction.csv")
    for index, row in enumerate(d04_native_rows(TABLES[dataset]), 1):
        enzyme = enzymes[int(row["Enzyme Index"])]
        reaction = reactions[int(row["Substrate Index"])]
        yield dict(row, prediction_key=f"{dataset}:{index}",
                   UniprotID=enzyme["uniprots"], sequence=enzyme["sequences"],
                   CANO_RXN_SMILES=reaction["reactions"], substrate=reaction["substrates"])
