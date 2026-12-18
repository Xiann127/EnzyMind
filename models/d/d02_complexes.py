"""Match D02 observations to indexed ESIBank complexes and evaluate scored pairs."""
import argparse
import math
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from rdkit import Chem,RDLogger
from common import ASSETS,D04,ENVS,EZSPEC,sha256,NATIVE_FIELDS,read_csv,reference_rows,write_csv,write_json
from extra_models import project_pairs
from evaluate import summarize_proxy

@lru_cache(maxsize=None)
def canon(s):
    mol=Chem.MolFromSmiles(s) if s and not any(c in s for c in ".*>") else None
    return Chem.MolToSmiles(mol,isomericSmiles=True) if mol else ""

def run(work, evaluate):
    for local, native in (("esi_brenda_main.csv","main.csv"),("esi_brenda_enzymes.csv","enzymes.csv"),("esi_brenda_reaction.csv","reaction.csv")):
        if sha256(D04/local)!=sha256(EZSPEC/"training/ESIBank/brenda"/native):
            raise ValueError(f"ESIBank feature table version differs: {local}")
    quality=set((ASSETS/"ezspecificity/candidate_quality_ids.txt").read_text().split())
    enzymes=read_csv(D04/"esi_brenda_enzymes.csv")
    subs=[canon(r["substrates"]) for r in read_csv(D04/"esi_brenda_reaction.csv")]
    index=defaultdict(set)
    native_labels={}
    for r in read_csv(D04/"esi_brenda_main.csv"):
        e,s,k=r["enzyme"],r["reaction"],r["structure_index"]
        if k in quality and subs[int(s)]:
            native_labels[e,s,k]=r["label"]
            index[enzymes[int(e)]["sequences"],subs[int(s)]].add((e,s,k))
    train={(r["enzyme"],r["reaction"]) for part in ("training","val") for r in read_csv(D04/f"esisplit_random_{part}_datas_0.csv")}
    train_identities={(enzymes[int(e)]["sequences"],subs[int(s)]) for e,s in train if subs[int(s)]}
    native={}
    metrics={}
    predicted={}
    if evaluate:
        for r in read_csv(work/"predictions.csv"):
            key=tuple(r[c] for c in ("Enzyme Index","Substrate Index","Dock Index"))
            v=float(r["score"])
            if key in predicted or not math.isfinite(v):raise ValueError("Duplicate or nonfinite native prediction")
            predicted[key]=v
    for ds in ("enzyme405","p450","phosphatase","terpene"):
        ref={r["prediction_key"]:r for r in reference_rows(ds)}
        projected,_,_=project_pairs(ds,list(ref.values()),ENVS/"dlkcat/bin/python",os.environ)
        mapping={r["prediction_key"]:r for r in projected}
        matched={}
        heldout={}
        trace=[]
        for key,r in mapping.items():
            if r["reason"]: continue
            choices=index.get((ref[key]["sequence"],r["substrate"]),())
            if len(choices)!=1: continue
            idx=next(iter(choices))
            e,s,k=idx
            native[idx]=dict(zip(NATIVE_FIELDS,(e,s,native_labels[idx],'','0','',k)))
            trace.append(dict(row=key,pair=r["model_input_key"],enzyme=e,substrate=s,dock=k,train_or_val=int((ref[key]["sequence"],r["substrate"]) in train_identities)))
            if idx in predicted:
                matched[key]=predicted[idx]
                if (ref[key]["sequence"],r["substrate"]) not in train_identities: heldout[key]=predicted[idx]
        write_csv(work/f"{ds}_mapping.csv",("row","pair","enzyme","substrate","dock","train_or_val"),trace)
        metrics[ds]=dict(indexed_rows=len(trace),indexed_pairs=len({r['pair'] for r in trace}))
        if evaluate:
            for name,scores in (("all",matched),("outside_indexed_train_val",heldout)):
                metrics[ds][name]=summarize_proxy(ref,scores,mapping,ds)
    d03=work.parent.parent/"d03"
    d03map=[]
    d03scores=[]
    for r in read_csv(d03/"dlkcat/input.csv"):
        choices=index.get((r["sequence"],canon(r["substrate_smiles"])),())
        if len(choices)!=1:continue
        idx=next(iter(choices))
        e,s,k=idx
        native[idx]=dict(zip(NATIVE_FIELDS,(e,s,native_labels[idx],'','0','',k)))
        d03map.append(dict(prediction_key=r["prediction_key"],enzyme=e,substrate=s,dock=k))
        if idx in predicted:
            d03scores.append(dict(prediction_key=r["prediction_key"],y_pred_score=predicted[idx],prediction_status="OK"))
    write_csv(d03/"ezspecificity/mapping.csv",("prediction_key","enzyme","substrate","dock"),d03map)
    if evaluate:
        from d03_rerank import evaluate as rank
        folder=d03/"ezspecificity"
        write_csv(folder/"scores.csv",("prediction_key","y_pred_score","prediction_status"),d03scores)
        rank(folder,pair_file=d03/"dlkcat/pairs.csv")
    if not evaluate:
        write_csv(work/"external.csv",NATIVE_FIELDS,native.values())
    write_json(work/("metrics.json" if evaluate else "coverage.json"),metrics)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    run(args.work,args.evaluate)
