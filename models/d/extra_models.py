"""Input adaptation for the reproduced kinetics and sequence models."""

import csv
import gzip
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from common import (ASSETS, KINETIC_MODELS, TABLES, reference_rows, sha256,
                    write_csv, write_json)

STRUCTURED = ASSETS / "dekp/structures.csv"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA3 = dict(zip(
    ("ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
     "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR"), AA))
RAW_FIELDS = ("prediction_key", "model_name", "endpoint", "y_pred_raw", "raw_scale",
              "y_pred_value", "prediction_unit", "y_pred_score", "prediction_status",
              "error_code", "checkpoint_id")
MAP_FIELDS = ("prediction_key", "model_input_key", "substrate", "substrate_source", "reason")


def key_for(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:24]


def substrate_of(dataset, row):
    if dataset == "d04_random0":
        return row["substrate"], "esibank_annotation"
    if dataset == "phosphatase":
        return row["SUBSTRATES"], "author_substrates"
    sides = row["CANO_RXN_SMILES"].split(">>")
    if len(sides) != 2 or not all(sides) or sides[0] == sides[1]:
        return "", "single_reactant"
    return sides[0], "single_reactant"


def canonical_smiles(values, python, env):
    # Import RDKit from the exact local DLKcat conda environment.
    code = """
import json, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
results = {}
for raw in json.load(sys.stdin):
    mol = Chem.MolFromSmiles(raw)
    if mol is not None and len(Chem.GetMolFrags(mol)) == 1:
        results[raw] = Chem.MolToSmiles(mol, isomericSmiles=True)
print(json.dumps(results))
"""
    return json.loads(subprocess.run([str(python), "-c", code], env=env,
                                     input=json.dumps(sorted(values)), text=True,
                                     stdout=subprocess.PIPE, check=True).stdout)


def project_pairs(dataset, rows, rdkit_python, env):
    candidates = {}
    for row in rows:
        smi, source = substrate_of(dataset, row)
        smi = smi.strip()
        valid = bool(smi) and not any(c in smi for c in ".*>") and not any(c.isspace() for c in smi)
        candidates[row["prediction_key"]] = (smi if valid else "", source)
    canonical = canonical_smiles({smi for smi, _ in candidates.values() if smi}, rdkit_python, env)

    labels = defaultdict(set)
    projected, pairs = [], {}
    for row in rows:
        key, sequence = row["prediction_key"], row["sequence"]
        raw, source = candidates[key]
        substrate = canonical.get(raw, "")
        reason = ""
        if not substrate:
            reason = "MISSING_AMBIGUOUS_OR_INVALID_SUBSTRATE"
        elif not sequence or set(sequence) - set(AA):
            reason = "UNSUPPORTED_SEQUENCE"
        pair_key = "" if reason else key_for(sequence, substrate)
        projected.append(dict(prediction_key=key, model_input_key=pair_key,
                              substrate=substrate, substrate_source=source, reason=reason))
        if pair_key:
            labels[pair_key].add(row["Label"])
            pairs.setdefault(pair_key, dict(prediction_key=pair_key, sequence=sequence,
                                            substrate_smiles=raw))

    conflicts = {key for key, values in labels.items() if len(values) > 1}
    for row in projected:
        if row["model_input_key"] in conflicts:
            row.update(reason="CONFLICTING_SUBSTRATE_LABELS")
    return projected, pairs, conflicts


@lru_cache(maxsize=None)
def pdb_sequence(path):
    chains = defaultdict(dict)
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                chains[line[21]][line[22:27]] = AA3.get(line[17:20], "X")
    if len(chains) != 1:
        return ""
    return "".join(next(iter(chains.values())).values())


def verified_structures(sequences):
    if not STRUCTURED.is_file():
        raise FileNotFoundError(f"Provide the Benchmark 2 DEKP structure manifest: {STRUCTURED}")
    paths = {}
    checked = set()
    with STRUCTURED.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            seq = row["sequence"]
            if seq not in sequences or seq in paths:
                continue
            path = Path(row["pdbpath"])
            if not path.is_absolute():
                path = STRUCTURED.parent / path
            identity = (seq, path, row["pdb_sha256"])
            if identity in checked:
                continue
            checked.add(identity)
            if (path.suffix.lower() == ".pdb" and path.is_file() and
                    pdb_sequence(path) == seq and sha256(path) == row["pdb_sha256"]):
                paths[seq] = path
    return paths


def prepare(model, dataset, work, rdkit_python, env, rows=None, projection=None):
    if rows is None:
        rows = list(reference_rows(dataset))
    if model in KINETIC_MODELS:
        mapping, pairs, conflicts = projection or project_pairs(dataset, rows, rdkit_python, env)
        # A model-specific structure exclusion must not modify the shared projection.
        mapping = [dict(row) for row in mapping]
        inputs = {key: dict(value) for key, value in pairs.items() if key not in conflicts}
        fields = ["prediction_key", "sequence", "substrate_smiles"]
        if model == "dekp":
            structures = verified_structures({row["sequence"] for row in inputs.values()})
            inputs = {key: dict(row, pdbpath=str(structures[row["sequence"]]))
                      for key, row in inputs.items() if row["sequence"] in structures}
            fields.append("pdbpath")
            for row in mapping:
                if not row["reason"] and row["model_input_key"] not in inputs:
                    row["reason"] = "NO_VERIFIED_FULL_STRUCTURE"
        if model == "catpred":
            fields = ["prediction_key", "sequence", "SMILES", "pdbpath"]
            proteins = {}
            for row in inputs.values():
                seq = row["sequence"]
                name = f"seqhash_{key_for(seq)}.pdb"
                proteins[name] = {"name": name, "seq": seq}
                row.update(SMILES=row.pop("substrate_smiles"), pdbpath=name)
            if work is not None:
                with gzip.open(work / "protein_records.json.gz", "wt", encoding="utf-8") as stream:
                    json.dump(proteins, stream)
    else:
        inputs = {}
        mapping = []
        fields = ["prediction_key", "sequence"]
        for row in rows:
            seq = row["sequence"]
            reason = ""
            if not seq or set(seq) - set(AA):
                reason = "UNSUPPORTED_SEQUENCE"
            elif model == "netsolp" and len(seq) > 1022:
                reason = "EXCEEDS_ESM1B_CONTEXT"
            key = "" if reason else key_for(seq)
            mapping.append(dict(prediction_key=row["prediction_key"], model_input_key=key,
                                substrate="", substrate_source="", reason=reason))
            if key:
                inputs[key] = dict(prediction_key=key, sequence=seq)
        if model == "netsolp" and work is not None:
            with (work / "input.fasta").open("w", encoding="ascii") as stream:
                for key, row in inputs.items():
                    stream.write(f">{key}\n{row['sequence']}\n")

    counts = Counter(row["reason"] or "READY" for row in mapping)
    audit = {
        "dataset": dataset, "model": model, "table_sha256": sha256(TABLES[dataset]),
        "n_raw": len(rows), "n_unique_model_inputs": len(inputs), "row_counts": dict(counts),
        "n_conflicting_pairs": len(conflicts) if model in KINETIC_MODELS else None,
    }
    if work is not None:
        write_csv(work / "input.csv", fields, inputs.values())
        write_csv(work / "row_map.csv", MAP_FIELDS, mapping)
        audit.update(input_sha256=sha256(work / "input.csv"),
                     row_map_sha256=sha256(work / "row_map.csv"))
        write_json(work / "input_audit.json", audit)
    return audit
