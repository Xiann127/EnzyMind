"""Evaluate single-substrate kcat proxies for Orphan-335 using the D02 projection."""
import argparse
import gzip
import json
import os
from pathlib import Path
from common import ENVS,read_csv,write_csv,write_json
from extra_models import AA,canonical_smiles,key_for
from d03_rerank import evaluate

def prepare(base):
    original=read_csv(base/"ezhit/input.csv")
    substrates={r["reaction_smiles"].split(">>")[0] for r in original}
    canon=canonical_smiles({s for s in substrates if s and not any(c in s for c in ".*>")},ENVS/"dlkcat/bin/python",os.environ)
    inputs={}; mapping={}
    for r in original:
        reaction=r["reaction_smiles"]
        left,right=reaction.split(">>")
        seq=r["sequence"]
        if left not in canon or left==right or set(seq)-set(AA):continue
        k=key_for(seq,canon[left])
        inputs.setdefault(k,dict(prediction_key=k,sequence=seq,substrate_smiles=left))
        mapping[r["prediction_key"]]=k
    pairs=read_csv(base/"ezhit/pairs.csv")
    for r in pairs:r["prediction_key"]=mapping.get(r["prediction_key"],"")
    for model in ("dlkcat","unikp","catpred"):
        d=base/model
        write_csv(d/"pairs.csv",pairs[0],pairs)
        if model=="catpred":
            rows=[];records={}
            for r in inputs.values():
                seq=r["sequence"]
                name=f"seqhash_{key_for(seq)}.pdb"
                records[name]=dict(name=name,seq=seq)
                rows.append(dict(prediction_key=r["prediction_key"],sequence=seq,SMILES=r["substrate_smiles"],pdbpath=name))
            write_csv(d/"input.csv",rows[0],rows)
            with gzip.open(d/"protein_records.json.gz","wt") as f:json.dump(records,f)
        else:write_csv(d/"input.csv",next(iter(inputs.values())),inputs.values())
    write_json(base/"substrate_coverage.json",dict(unique_inputs=len(inputs),unique_proteins=len({r['sequence'] for r in inputs.values()}),queries_with_inputs=len({r["query"] for r in pairs if r["prediction_key"]})))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    prepare(p.parse_args().base)
