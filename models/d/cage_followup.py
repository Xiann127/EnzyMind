"""Evaluate D03/D04 on candidates with matched frozen EnzymeCAGE features."""
import argparse
import math
import os
import pickle
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
import torch
import yaml
from common import ASSETS,CAGE,BASE,REACTION_FIELDS,read_csv,reference_rows,sha256,write_csv,write_json
from infer import run
from evaluate import summary
from d03_rerank import evaluate as rank

def prepare(work):
    config=yaml.safe_load((CAGE/"config/infer/Enzyme-405-local.yaml").read_text())
    reaction=CAGE/config["mol_conformation"]
    fp=CAGE/config["rxn_fp"]
    center=CAGE/config["reaction_center"]
    molecules={r["SMILES"] for r in read_csv(reaction/"mol2id.csv") if (reaction/(r["ID"]+".sdf")).exists()}
    with fp.open("rb") as f: reactions=set(pickle.load(f))
    with center.open("rb") as f: reactions.intersection_update(pickle.load(f))
    reactions={q for q in reactions if all(s in molecules for s in q.replace(">>",".").split("."))}
    cols=("protein_gvp_feat","esm_node_feature","esm_mean_feature")
    target=[{} for _ in cols]
    byseq={}
    for ds in ("enzyme405","phosphatase","p450","terpene"):
        if ds=="enzyme405": paths=[CAGE/config[k] for k in cols]
        else:
            folder=ASSETS/"enzymecage"/ds
            paths=[folder/n for n in ("gvp_protein_feature.pt","esm_node_feature.pt","seq2feature.pkl")]
        g,n=[torch.load(p,map_location="cpu",weights_only=False) for p in paths[:2]]
        with paths[2].open("rb") as f: m=pickle.load(f)
        for row in reference_rows(ds):
            uid,s=row["UniprotID"],row["sequence"]
            if s in byseq or uid not in g or uid not in n or s not in m or len(g[uid][0])!=len(n[uid]):continue
            alias=ds+"_"+uid
            if alias in target[0]:continue
            byseq[s]=alias
            target[0][alias]=g[uid];target[1][alias]=n[uid];target[2][s]=m[s]
    work.mkdir(parents=True,exist_ok=True)
    for k,obj in zip(cols,target):
        p=work/(k+(".pkl" if k==cols[-1] else ".pt"))
        if k==cols[-1]:
            with p.open("wb") as f:pickle.dump(obj,f)
        else:torch.save(obj,p)
        config[k]=str(p)
    conf=work/"conformations"
    conf.mkdir(exist_ok=True)
    for p in reaction.iterdir():
        dest=conf/p.name
        if dest.exists():continue
        if p.name=="mol_graph_dict.pt":shutil.copyfile(p,dest)
        elif p.suffix==".sdf" or p.name=="mol2id.csv":dest.symlink_to(p.resolve())
    config.update(rxn_fp=str(fp),reaction_center=str(center),mol_conformation=str(conf),batch_size=16)
    counts={}
    for ds in ("d03","d04_random0"):
        folder=work/ds
        rows=(read_csv(work.parent/"d03/ezhit/input.csv") if ds=="d03" else reference_rows(ds))
        keep=[]; c=Counter()
        for r in rows:
            s=r["sequence"]; q=r.get("CANO_RXN_SMILES",r.get("reaction_smiles"))
            c["total"]+=1;c["protein"]+=s in byseq;c["reaction"]+=q in reactions
            if s in byseq and q in reactions:
                keep.append(dict(prediction_key=r["prediction_key"],sequence=s,UniprotID=byseq[s],CANO_RXN_SMILES=q,Label=0))
        c["ready"]=len(keep);counts[ds]=dict(c)
        write_csv(folder/"pairs.csv",("prediction_key",*REACTION_FIELDS),keep)
        write_json(folder/"base.json",dict(config,data_path=str(folder/"pairs.csv")))
    write_json(work/"coverage.json",counts)

def predict(folder):
    import json
    config=json.loads((folder/"base.json").read_text())
    expected={r["prediction_key"] for r in read_csv(folder/"pairs.csv")}
    if not expected:return
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(CAGE/"feature",CAGE))))
    scores={}
    for seed in range(40,45):
        d=folder/f"seed_{seed}"
        d.mkdir(exist_ok=True)
        conf=d/"config.json"
        ckpt=CAGE/f"checkpoints/pretrain/seed_{seed}/epoch_19.pth"
        write_json(conf,dict(config,ckpt_dir=str(ckpt.parent),model_list=[ckpt.name],result_dir=str(d)))
        output=d/"pairs_epoch_19.csv"
        if not output.exists():run([sys.executable,CAGE/"infer.py","--config",conf],d,d/"inference.log",env)
        vals={r["prediction_key"]:float(r["pred"]) for r in read_csv(output)}
        if not all(math.isfinite(v) for v in vals.values()):raise ValueError("Nonfinite EnzymeCAGE score")
        if vals.keys()!=expected:raise ValueError("Candidate identities changed")
        scores[seed]=vals
    vals={k:mean(s[k] for s in scores.values()) for k in expected}
    write_csv(folder/"scores.csv",("prediction_key","y_pred_score","prediction_status"),(dict(prediction_key=k,y_pred_score=v,prediction_status="OK") for k,v in sorted(vals.items())))
    if folder.name=="d03":
        shutil.copyfile(folder.parent.parent/"d03/ezhit/pairs.csv",folder/"pairs.csv.ranking")
        rank(folder,pair_file=folder/"pairs.csv.ranking")
    elif folder.name=="d04_random0":
        ref={r["prediction_key"]:r for r in reference_rows("d04_random0")}
        write_json(folder/"metrics.json",summary(ref,vals,"d04_random0"))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","predict"))
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    (prepare if args.mode=="prepare" else predict)(args.folder.resolve())
