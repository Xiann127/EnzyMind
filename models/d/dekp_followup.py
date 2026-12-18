"""Recover exact full-length chains for D benchmarks and score the frozen DEKP model."""
import argparse
import os
import pickle
import shutil
import sys
from pathlib import Path

from common import ASSETS,BASE,MODELS,read_csv,reference_rows,sha256,write_csv,write_json
from extra_models import pdb_sequence,verified_structures
from evaluate import summarize_proxy
from d03_rerank import evaluate as rank

def prepare(work,index):
    old=BASE/"results/rerun"
    source=MODELS/"07_DEKP/experiments/code"
    datasets=("terpene","enzyme405","d03","p450","phosphatase","d04_random0")
    tables={d:read_csv((work.parent/"d03" if d=="d03" else old/d)/"dlkcat/input.csv") for d in datasets}
    wanted={r["sequence"] for rows in tables.values() for r in rows}
    structures=verified_structures(wanted)
    chain_dir=work/"chains";chain_dir.mkdir(parents=True,exist_ok=True)
    selected=[]
    for r in read_csv(index):
        seq=r["sequence"]
        if seq not in wanted or seq in structures:continue
        p=MODELS/"07_DEKP"/r["relative_path"]
        if not p.exists() or sha256(p)!=r["pdb_sha256"]:continue
        chain=r["chain_id"]
        path=chain_dir/(r["sequence_sha256"]+".pdb")
        with p.open(errors="replace") as f:
            atoms=[line for line in f if line.startswith("ATOM  ") and line[21]==chain]
        path.write_text("".join(atoms)+"TER\nEND\n")
        pdb_sequence.cache_clear()
        if pdb_sequence(path)==seq:
            structures[seq]=path
            selected.append(dict(sequence_sha256=r["sequence_sha256"],source=r["relative_path"],chain=chain,source_sha256=r["pdb_sha256"],chain_sha256=sha256(path)))
    write_csv(work/"recovered_chains.csv",("sequence_sha256","source","chain","source_sha256","chain_sha256"),selected)
    tables={ds:[dict(r,pdbpath=str(structures[r["sequence"]])) for r in rows if r["sequence"] in structures] for ds,rows in tables.items()}
    for ds,rows in tables.items():
        write_csv(work/ds/"input.csv",("prediction_key","sequence","substrate_smiles","pdbpath"),rows)
        write_json(work/ds/"input_audit.json",dict(dataset=ds))
    write_json(work/"coverage.json",{ds:len(rows) for ds,rows in tables.items()})

def embed(work,ds):
    import numpy as np
    import torch
    source=MODELS/"07_DEKP/experiments/code"
    sys.path[:0]=[str(source),str(MODELS/"06_UniKP/source/UniKP-HEAD")]
    os.chdir(source)
    from build_vocab import WordVocab
    from Encode import extract_prott5_feature as protein,extract_smiles_trfm_features as ligand
    sys.modules["__main__"].WordVocab=WordVocab
    rows=read_csv(work/ds/"input.csv")
    target=work/ds/"features";target.mkdir(exist_ok=True)
    for name,field,fn,size in (("t5_by_sequence.pkl","sequence",protein.Seq_to_vec,8),("trfm_by_smiles.pkl","substrate_smiles",ligand.smiles_to_vec,32)):
        needed={r[field] for r in rows}; values={}
        for path in sorted((ASSETS/"dekp").glob("*/"+name))+sorted(work.glob("*/features/"+name)):
            with path.open("rb") as f:bank=pickle.load(f)
            values.update({k:bank[k] for k in needed & bank.keys()})
        missing=sorted(needed-values.keys())
        for i in range(0,len(missing),size):
            keys=missing[i:i+size]
            with torch.no_grad():arr=np.asarray(fn(keys.copy()),dtype=np.float32)
            if arr.shape!=(len(keys),1024) or not np.isfinite(arr).all():raise ValueError("Invalid embedding")
            values.update(zip(keys,arr))
        dest=target/name
        temp=dest.with_suffix(".partial")
        with temp.open("wb") as f:pickle.dump(values,f)
        temp.replace(dest)

def evaluate(work,ds):
    d=work/ds
    if ds=="d03":return rank(d,pair_file=work.parent/"d03/dlkcat/pairs.csv")
    old=BASE/"results/rerun"/ds
    ref={r["prediction_key"]:r for r in reference_rows(ds)}
    mapping={r["prediction_key"]:r for r in read_csv(old/"dlkcat/row_map.csv")}
    scores={r["prediction_key"]:float(r["y_pred_score"]) for r in read_csv(d/"scores.csv") if r["prediction_status"]=="OK"}
    rows={k:scores[r["model_input_key"]] for k,r in mapping.items() if not r["reason"] and r["model_input_key"] in scores}
    write_json(d/"metrics.json",summarize_proxy(ref,rows,mapping,ds))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","embed","evaluate"))
    p.add_argument("work",type=Path)
    p.add_argument("argument")
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.work.resolve(),Path(a.argument))
    else:(embed if a.mode=="embed" else evaluate)(a.work.resolve(),a.argument)
