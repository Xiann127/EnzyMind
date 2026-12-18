"""Score the measured enzyme–reaction endpoint with the substrate-only DEKP proxy."""
import argparse
from collections import defaultdict
from common import BASE,ENVS,read_csv,reference_rows,write_csv,write_json
from extra_models import project_pairs
from evaluate import summary
import os
from pathlib import Path

def run(root,stage):
    folder=root/"terpene_reactions"
    rows=list(reference_rows("terpene"))
    known={r["sequence"]:r["pdbpath"] for r in read_csv(root/"terpene/input.csv")}
    mapped,pairs,_=project_pairs("terpene",rows,ENVS/"dlkcat/bin/python",os.environ)
    inputs=[dict(r,pdbpath=known[r["sequence"]]) for r in pairs.values() if r["sequence"] in known]
    if stage=="prepare":
        write_csv(folder/"input.csv",tuple(inputs[0]),inputs)
        write_json(folder/"input_audit.json",dict(dataset="terpene"))
        return
    scores={r["prediction_key"]:float(r["y_pred_score"]) for r in read_csv(folder/"scores.csv") if r["prediction_status"]=="OK"}
    group=defaultdict(set);keys={}
    for r,p in zip(rows,mapped):
        ident=r["sequence"],r["CANO_RXN_SMILES"]
        group[ident].add(r["Label"])
        keys[ident]=p["model_input_key"]
    ref={k:dict(sequence=k[0],CANO_RXN_SMILES=k[1],Label=next(iter(labels))) for k,labels in group.items() if len(labels)==1}
    out=summary(ref,{k:scores[keys[k]] for k in ref if keys[k] in scores},"terpene")
    out.update(endpoint="unique enzyme and complete reaction; log kcat is a substrate-only proxy",raw_rows=len(rows))
    write_json(folder/"metrics.json",out)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","evaluate"));p.add_argument("root",type=Path)
    args=p.parse_args();run(args.root,args.stage)
