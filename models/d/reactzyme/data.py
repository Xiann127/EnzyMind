"""Reconstruct D01 test reactions and freeze an annotation-filtered control per positive."""
import argparse
import csv
import hashlib
import io
import json
import pickle
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE.parents[1] / "data/ReactZyme"
WORK = BASE / "results/d01_reactzyme"
SPLITS = {"enzyme_similarity": "enzyme_smi_split.zip", "reaction_similarity": "reaction_smi_split.zip", "time": "time_split.zip"}


def rows(path, delimiter=","):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def table(path, names, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def key(*values):
    return hashlib.sha256("\0".join(values).encode()).hexdigest()


class PlainPickle(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("The split must contain only primitive values")


def pairs(archive, train):
    with zipfile.ZipFile(archive) as outer:
        member, = [p for p in outer.namelist() if ("_train_val_" if train else "_test_") in p]
        with zipfile.ZipFile(io.BytesIO(outer.read(member))) as inner:
            data, = [p for p in inner.namelist() if p.endswith("/data.pkl")]
            result = PlainPickle(io.BytesIO(inner.read(data))).load()
    return result.values()


def prepare(source=SOURCE, work=WORK):
    meta = json.loads((source/"zenodo-13635807.json").read_text())
    verified = {}
    used = set(SPLITS.values()) | {"rhea_molecules.tsv","uniprot_molecules.tsv","cleaned_uniprot_rhea.tsv","uniprot_rhea.tsv"}
    for f in meta["files"]:
        if f["key"] in used:
            digest = hashlib.md5((source/f["key"]).read_bytes()).hexdigest()
            if f["checksum"] != "md5:"+digest: raise ValueError(f["key"])
            verified[f["key"]] = digest
    if set(verified) != used: raise ValueError("Missing official checksum")
    chemistry = {r["Rhea ID"]:(r["substrate"],r["product"]) for r in rows(source/"rhea_molecules.tsv","\t")}
    bundles = {r["uniprot_id"]:r["molecules"].replace("*","C") for r in rows(source/"uniprot_molecules.tsv","\t")}
    annotated = defaultdict(set)
    mapped = defaultdict(set)
    for name in ("uniprot_rhea.tsv","cleaned_uniprot_rhea.tsv"):
        for r in rows(source/name,"\t"):
            ids = {q.strip() for q in r["Rhea ID"].split(";") if q.strip()}
            seq = r["Sequence"]
            annotated[seq].update(ids)
            if name.startswith("cleaned") and r["Entry"] in bundles:
                mapped[seq,bundles[r["Entry"]]].update(ids)
    known = {s:{chemistry[q] for q in ids if q in chemistry} for s,ids in annotated.items()}
    rids = defaultdict(set)
    for rid,rxn in chemistry.items(): rids[rxn].add(rid)
    def resolve(molecule,seq):
        ids = mapped.get((seq,molecule),set())
        if not ids or not ids<=chemistry.keys(): return None
        options = {chemistry[q] for q in ids}
        return next(iter(options)) if len(options)==1 else None

    stats = {}
    records = []
    proteins = {}
    reactions = {}
    for split, archive in SPLITS.items():
        training = set()
        for m,s in pairs(source/archive, True):
            for rid in mapped.get((s,m),()):
                if rid in chemistry: training.add((chemistry[rid],s))
        test = list(pairs(source/archive,False))
        stats[split] = dict(official_rows=len(test), unique_official_pairs=len(set(test)))
        eligible = set()
        unresolved = overlap = 0
        for m,s in set(test):
            rxn = resolve(m,s)
            if rxn is None: unresolved+=1
            elif (rxn,s) in training: overlap+=1
            else: eligible.add((rxn,s))
        pool = sorted({s for _,s in eligible})
        for (left,right),s in sorted(eligible):
            q = key(left,right)
            positive = key(s)
            start = int(key("D01-v1",split,q,positive),16)%len(pool)
            for offset in range(len(pool)):
                ctrl=pool[(start+offset)%len(pool)]
                if (left,right) not in known[ctrl]: break
            else: continue
            negative = key(ctrl)
            records.append(dict(split=split,query=q,positive=positive,control=negative))
            proteins.update({positive:s,negative:ctrl})
            reactions[q]=(left,right,"|".join(sorted(rids[left,right])))
        stats[split].update(ambiguous_or_unmapped=unresolved,train_overlap=overlap,eligible=len(eligible),
                            comparisons=sum(r["split"]==split for r in records))
    table(work/"design.csv",("split","query","positive","control"),records)
    table(work/"proteins.csv",("protein","sequence"),(dict(protein=k,sequence=v) for k,v in proteins.items()))
    table(work/"reactions.csv",("query","substrate","product","rhea"),(dict(query=q,substrate=a,product=b,rhea=r) for q,(a,b,r) in reactions.items()))
    (work/"design.json").write_text(json.dumps(dict(md5=verified,splits=stats),indent=2))
    print(stats)
if __name__=="__main__": prepare()
