"""Read the uploaded author data into a common observation table."""

import csv
import functools
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .io import number, records, worksheet_records

DATASETS = tuple(f"A{i:02d}" for i in range(16)) + tuple(f"B{i:02d}" for i in range(1, 5))
GOLDMAN = {
    "A01": (("esterase_binary.csv", "activity", "binary"),),
    "A02": (("phosphatase_chiral_binary.csv", "Conversion", "binary"),
            ("phosphatase_chiral.csv", "Conversion", "continuous")),
    "A03": (("aminotransferase_binary.csv", "LogSpActivity", "binary"),
            ("aminotransferase.csv", "LogSpActivity", "continuous")),
    "A04": (("nitrilase_binary.csv", "Conversion", "binary"),),
    "A07": (("olea_binary.csv", "Activity", "binary"), ("olea.csv", "log_slope", "continuous")),
    "A08": (("duf_binary.csv", "Activity", "binary"),),
    "A09": (("gt_donors_chiral_categorical.csv", "Activity", "ordinal"),),
    "A10": (("gt_acceptors_chiral_categorical.csv", "Activity", "ordinal"),),
}
ESTERS = {
    "acetate": "CC(=O)Oc1ccc([N+](=O)[O-])cc1",
    "butyrate": "CCCC(=O)Oc1ccc([N+](=O)[O-])cc1",
    "octanoate": "CCCCCCCC(=O)Oc1ccc([N+](=O)[O-])cc1",
}


def place(root, dataset):
    path, = root.glob(dataset + "_*")
    return path


def observation(dataset, source, locator, task, *, assay="", query="", enzyme="", sequence="",
                substrate="", reaction="", reference_substrate="", raw="", value=None,
                kind="continuous", unit="", raw_unit=None, direction="+", split="evaluation"):
    value = number(raw if value is None and kind not in {"binary", "unknown"} else value)
    if kind == "binary" and value not in (0, 1):
        value = None
    return dict(observation_id=f"{dataset}:{source}:{locator}:{task}", dataset=dataset, task=task,
                assay=assay or task, query=query or substrate or reaction or task, source=source,
                locator=locator, enzyme=enzyme, sequence=str(sequence).strip().upper(),
                substrate=str(substrate).strip(), reaction=str(reaction).strip(),
                reference_substrate=reference_substrate, label_type=kind if value is not None else "unknown",
                label=value, raw_label=raw, unit=unit, raw_unit=unit if raw_unit is None else raw_unit,
                direction=direction, split=split)


def single_reactant(reaction, *, water_is_cosubstrate=False):
    sides = reaction.split(">>")
    if len(sides) != 2 or not all(sides):
        return ""
    candidates = sides[0].split(".")
    if water_is_cosubstrate:
        candidates = [candidate for candidate in candidates if candidate != "O"]
    return candidates[0] if len(candidates) == 1 else ""


def panel(root, dataset):
    directory = place(root, dataset)
    path, = (directory / "project_reproduction").glob("*.json")
    source = path.relative_to(root).as_posix()
    data = json.loads(path.read_text())
    proteins = {}
    for protein in data["proteins"]:
        sequence = protein.get("sequence", "")
        if not sequence and protein.get("snapshot"):
            snapshot = directory / "uniprot_snapshots" / protein["snapshot"]
            sequence = json.loads(snapshot.read_text())["results"][0]["sequence"]["value"]
        proteins[protein["accession"]] = sequence
    for query in data["queries"]:
        reaction = query["reaction_smiles"]
        for enzyme, label in query["observations"].items():
            identity = dict(assay=query["assay"], query=query["id"], enzyme=enzyme,
                            sequence=proteins.get(enzyme, ""), reaction=reaction,
                            substrate=single_reactant(reaction, water_is_cosubstrate=True))
            locator = f"{query['id']}/{enzyme}"
            yield observation(dataset, source, locator, "panel_detection", kind="binary", raw=label,
                              value={"detected": 1, "not_detected": 0}.get(label), **identity)
            for field, task, unit in (("kcat_s_inv", "kcat", "s^-1"),
                                      ("assay_readout", "panel_readout", query.get("assay_readout_unit", ""))):
                if enzyme in query.get(field, {}):
                    context = dict(identity)
                    if task == "kcat":
                        context["assay"] = query.get("kinetics_assay", identity["assay"])
                    yield observation(dataset, source, locator, task, raw=query[field][enzyme],
                                      kind="native" if task == "kcat" else "continuous", unit=unit, **context)


def goldman(root, dataset):
    directory = place(root, dataset) / "goldman_processed"
    for name, field, kind in GOLDMAN[dataset]:
        path = directory / name
        source = path.relative_to(root).as_posix()
        task = f"author_{kind}"
        for index, row in enumerate(records(path), 2):
            raw = row[field]
            value = number(raw)
            if kind == "ordinal" and value not in (1, 2, 3):
                kind_for_row = "unknown"
            else:
                kind_for_row = kind
            yield observation(dataset, source, index, task, sequence=row["SEQ"],
                              substrate=row["SUBSTRATES"], raw=raw, value=value, kind=kind_for_row)
            if kind == "ordinal":
                yield observation(dataset, source, index, "author_binary", sequence=row["SEQ"],
                                  substrate=row["SUBSTRATES"], raw=raw, kind="binary",
                                  value=int(value >= 2) if value in (1, 2, 3) else None)


def unique_lookup(rows, key, value):
    mapping = defaultdict(set)
    for row in rows:
        if row[key].strip() and row[value].strip():
            mapping[row[key].strip()].add(row[value].strip())
    return {key: next(iter(values)) for key, values in mapping.items() if len(values) == 1}


@functools.lru_cache(maxsize=4)
def lewis_assets(root):
    raw = place(root, "B02") / "raw"
    seqs = unique_lookup((r for _, r in worksheet_records(raw / "oc9b00835_si_005.xlsx")), "fdh_id", "sequence")
    smiles = unique_lookup((r for _, r in worksheet_records(raw / "cdx_to_smiles.xlsx")), "SubstrateName", "Smiles")
    return raw, seqs, smiles


def lewis_conversion(root, dataset):
    raw, seqs, smiles = lewis_assets(root)
    path = raw / "oc9b00835_si_004.xlsx"
    halide = {"A05": "NaBr", "A06": "NaCl"}[dataset]
    for i, r in worksheet_records(path):
        if r["halide"] == halide:
            yield observation(dataset, path.relative_to(root).as_posix(), i, "conversion",
                              enzyme=r["fdh_id"], sequence=seqs.get(r["fdh_id"], ""),
                              query=r["substrate"], substrate=smiles.get(r["substrate"], ""),
                              raw=r["conversion"], unit="fraction")


def halos(root, dataset):
    folder = place(root, dataset) / "experiment"
    path = folder / "experiment_label.csv"
    enzymes = list(records(folder / "enzymes.csv"))
    reactions = list(records(folder / "reactions.csv"))
    lookup = defaultdict(set)
    named = list(records(folder / "id.csv"))
    indexed = list(records(folder / "data.csv"))
    if len(named) != len(indexed):
        raise ValueError("HaloS name and input tables differ in length")
    for names, key in zip(named, indexed):
        enzyme, reaction = int(key["enzyme"]), int(key["reaction"])
        if names["enzyme"] != enzymes[enzyme]["uniprots"]:
            raise ValueError("HaloS enzyme identifiers are misaligned")
        lookup[names["reaction"], names["enzyme"]].add((reaction, enzyme))
    seqs = unique_lookup(enzymes, "uniprots", "sequences")
    for i, row in enumerate(records(path), 2):
        enzyme, query = row["enzyme"], row["substrate"]
        options = lookup[query, enzyme]
        substrate = reactions[next(iter(options))[0]]["substrates"] if len(options) == 1 else ""
        yield observation(dataset, path.relative_to(root).as_posix(), i, "specificity", query=query,
                          enzyme=enzyme, sequence=seqs.get(enzyme, ""), substrate=substrate,
                          kind="binary", raw=row["label"], value=number(row["label"]))


def catnip(root, dataset, references):
    raw = place(root, dataset) / "raw"
    substrate_path, = raw.glob("SI_SubstrateTable*.xlsx")
    enzyme_path, = raw.glob("SI_EnzymeTable*.xlsx")
    path, = raw.glob("SI_ReactionTable*.xlsx")
    substrates = {int(r["Substrate ID"]):r["SMILES"] for _, r in worksheet_records(substrate_path)
                  if r["Substrate ID"].isdigit() and r["SMILES"] not in ("N/A", "NA")}
    enzymes = {int(r["Enzyme ID"]):r["Accession ID"] for _, r in worksheet_records(enzyme_path)
               if r["Enzyme ID"].isdigit()}
    for i, r in worksheet_records(path):
        if not r["Rxn ID"].isdigit():
            continue
        enzyme = enzymes.get(int(r["Enzyme"]), "") if r["Enzyme"].isdigit() else ""
        mol = substrates.get(int(r["Substrate"]), "") if r["Substrate"].isdigit() else ""
        label = r["Observed"]
        yield observation(dataset, path.relative_to(root).as_posix(), i, "observed_reaction",
                          enzyme=enzyme, sequence=references.get(enzyme, ""), substrate=mol,
                          assay=r["Reaction Type"], raw=label, value={"T": 1, "F": 0}.get(label),
                          kind="binary", split="test" if r["Test"] == "T" else
                          "train" if r["Train"] == "T" else "evaluation")


def ired(root, dataset):
    folder = place(root, dataset) / "mendeley_v2"
    seqs = unique_lookup(records(folder / "IRED_sequences_cavities.csv", delimiter=";"), "enzyme", "sequence")
    for name, label in (("ov-screen.csv", "act-mean"), ("div-screen_amine.csv", "activity"),
                        ("div-screen_carbonyl.csv", "T-B_exp")):
        path = folder / name
        for i, r in enumerate(records(path, delimiter=";"), 2):
            assay = Path(name).stem
            tested = {"div-screen_amine.csv": "amine_SMILES",
                      "div-screen_carbonyl.csv": "carbonyl_SMILES"}.get(name)
            yield observation(dataset, path.relative_to(root).as_posix(), i, f"{assay}/{label}",
                              assay=f"{assay}/{r['panel']}", enzyme=r["enzyme"],
                              sequence=seqs.get(r["enzyme"], ""), raw=r[label], substrate=r.get(tested, ""),
                              query=f"{r['carbonyl_ID']}/{r['amine_ID']}")
            # Preserve the dual-substrate context through the source key. A single
            # substrate model requires a documented role before it can score this assay.


def openadmet(root, dataset, references):
    raw = place(root, dataset)
    wells = unique_lookup(records(raw / "reactivity_wells.tsv", delimiter="\t"), "ocnt_batch", "standardized_smiles")
    path = raw / "reactivity.tsv"
    for i,r in enumerate(records(path, delimiter="\t"),2):
        yield observation(dataset, path.relative_to(root).as_posix(), i, "percent_remaining",
                          assay=r["enzyme"], enzyme=r["enzyme"], sequence=references.get(r["enzyme"], ""),
                          substrate=wells.get(r["ocnt_batch"], ""), raw=r["pct_remaining"],
                          unit="%", direction="-")


def ppest(root, dataset):
    folder = place(root, dataset)
    seqs = unique_lookup(records(folder / "PpEST_sequences.csv", comments=True), "accession", "sequence")
    tasks = (("mean_activity", "mean"), ("octanoate_preference", "log_ratio"),
             ("thermostability", "log_ratio"))
    for name, label in tasks:
        path = folder / f"PpEST_task_{name}.csv"
        for r in records(path, comments=True):
            enzyme = r["accession"]
            identity = dict(enzyme=enzyme, sequence=seqs.get(enzyme,""))
            main = dict(substrate=ESTERS["octanoate"], reference_substrate=ESTERS["acetate"]) if name == "octanoate_preference" else {}
            yield observation(dataset, path.relative_to(root).as_posix(), enzyme, name,
                              raw=r[label], **main, **identity)
            if name == "mean_activity":
                for substrate, smi in ESTERS.items():
                    yield observation(dataset, path.relative_to(root).as_posix(), enzyme, f"activity_{substrate}",
                                      raw=r[substrate], substrate=smi, **identity)


def lewis_solubility(root, dataset):
    raw, seqs, _ = lewis_assets(root)
    path = raw / "soluble_protein_ids.xlsx"
    positives = {r["soluble_ids"].strip() for _, r in worksheet_records(path) if r["soluble_ids"].strip()}
    # Table S4 is a follow-up with explicit expression/solubility states.
    pdf = raw / "oc9b00835_si_001.pdf"
    try:
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    except FileNotFoundError:
        raise RuntimeError("Install Poppler pdftotext to read B02 Table S4") from None
    section = re.split(r"Table S4\. FDHs selected", text, maxsplit=1)[1].split("Table S5.", 1)[0]
    followup = dict(re.findall(r"(?m)^\s*(\d-[A-H]\d\d)\s+(Not expressed|Insoluble|Soluble)\b", section))
    if not followup:
        raise ValueError("No labeled entries parsed from B02 Table S4")
    for enzyme in sorted({k for k in seqs if re.fullmatch(r"\d-[A-H]\d\d", k)} | positives | followup.keys()):
        raw_label = followup.get(enzyme, "Soluble" if enzyme in positives else "Unknown")
        source = pdf if enzyme in followup else path
        yield observation(dataset, source.relative_to(root).as_posix(), enzyme, "solubility",
                          enzyme=enzyme, sequence=seqs.get(enzyme, ""), kind="binary",
                          raw=raw_label, value={"Soluble":1, "Insoluble":0}.get(raw_label))


def organizyme(root, dataset):
    path = place(root, dataset) / "measurements.csv"
    native_units = {
        "1/s": ("kcat", "s^-1", 1), "1/min": ("kcat", "s^-1", 1/60),
        "mM": ("km", "mM", 1), "microM": ("km", "mM", 0.001),
        "M": ("km", "mM", 1000), "M^-1 * s^-1": ("kcat_km", "s^-1 mM^-1", 0.001),
        "1/(s*M)": ("kcat_km", "s^-1 mM^-1", 0.001),
        "1/(mM * min)": ("kcat_km", "s^-1 mM^-1", 1/60),
    }
    for i, r in enumerate(records(path), 2):
        prop, raw, unit = r["property"], r["measured_value"], r["units"].strip()
        task, kind, value = prop, "continuous", number(raw)
        endpoint = native_units.get(unit) if prop == "Activity - Michaelis-Menten" else None
        if endpoint and value is not None and value > 0:
            task, unit, scale = endpoint
            # Retain all explicit conditions. Assays are compared within a study.
            kind, value = "native", value * scale
        elif prop == "Stability - Tm" and unit == "°C":
            task, kind = "tm", "native"
        assay = "|".join(r[k] for k in ("doi","solvent_name","solvent_concentration",
                                         "solvent_concentration_unit","assay_solution","ph","temperature"))
        assay = f"{assay}|{unit}"
        yield observation(dataset, path.relative_to(root).as_posix(), f"{i}/{r['measurement_id']}", task,
                          assay=assay, enzyme=r["database_id"] or r["enzyme_name"],
                          sequence=r["sequence"], substrate=r["substrate_smiles"], unit=unit, raw_unit=r["units"],
                          raw=raw, value=value, kind=kind, direction="-" if task == "km" else "+")


def enzeng(root, dataset):
    path = place(root, dataset) / "Data.zip"
    with ZipFile(path) as archive:
        metadata = {
            row["experiment_id"]: row for _, row in
            worksheet_records(io.BytesIO(archive.read("Data/meta_data.xlsx")))
            if row["experiment_id"]
        }
        for name in sorted(archive.namelist()):
            if not (name.startswith("Data/") and name.endswith(".csv")):
                continue
            with archive.open(name) as item:
                rows = csv.DictReader(io.TextIOWrapper(item, encoding="utf-8-sig", errors="strict"))
                for i, r in enumerate(rows, 2):
                    if not any(r.values()):
                        continue
                    reaction = r.get("reaction_smiles") or r.get("smiles_reaction") or ""
                    substrate = single_reactant(reaction)
                    raw = r.get("fitness_value", "")
                    metadata_row = metadata.get(Path(name).stem, {})
                    fitness = r.get("fitness_type") or ""
                    is_dms = metadata_row.get("prefix") == "DMSDB"
                    supported = is_dms or bool(re.search(
                        r"\byield\b|\bttn\b|\bton\b|\btof\b|relative activity|fold change|conversion",
                        fitness, re.I))
                    assay = f"{name}/{fitness}/{r.get('reaction_condition', '')}/{reaction}"
                    yield observation(dataset, f"{path.relative_to(root)}::{name}", i, "reported_fitness",
                                      assay=assay, enzyme=r.get("id", ""), sequence=r.get("aa_sequence", ""),
                                      raw=raw, substrate=substrate, reaction=reaction,
                                      kind="continuous" if supported else "unknown")


def source_rows(root, dataset, references):
    handlers = {"A00": panel, "A05": lewis_conversion, "A06": lewis_conversion, "A11": halos,
                "A13": ired, "B01": ppest, "B02": lewis_solubility, "B03": organizyme, "B04": enzeng}
    if dataset in GOLDMAN:
        yield from goldman(root, dataset)
        if dataset in {"A01", "A02"}:
            yield from panel(root, dataset)
    elif dataset in handlers:
        yield from handlers[dataset](root, dataset)
    elif dataset == "A12":
        yield from catnip(root, dataset, references)
    elif dataset == "A15":
        yield from openadmet(root, dataset, references)
    else:
        from .cypstrate import cypstrate
        yield from cypstrate(root, dataset, references)
