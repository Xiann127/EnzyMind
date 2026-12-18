"""Build frozen-model inputs from the same D01 comparisons."""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path
from collections import defaultdict
from data import BASE, WORK, rows, table, key
sys.path.insert(0,str(BASE))
from common import ENVS, ASSETS, D04, write_json, read_csv, NATIVE_FIELDS
from extra_models import AA, canonical_smiles, pdb_sequence, verified_structures


def design():
    proteins={r["protein"]:r["sequence"] for r in rows(WORK/"proteins.csv")}
    reactions={r["query"]:(r["substrate"],r["product"]) for r in rows(WORK/"reactions.csv")}
    identities={(r["query"],r[role]) for r in rows(WORK/"design.csv") for role in ("positive","control")}
    return proteins,reactions,sorted(identities)


def prepare(model, wildcard_only=False):
    proteins,reactions,identities=design()
    folder=WORK/("ezhit_generic" if wildcard_only else model)
    folder.mkdir(parents=True,exist_ok=True)
    mapping=[]
    inputs={}
    history=BASE/"results/d_followup"
    if model=="ezhit":
        from common import EZHIT
        sys.path.insert(0,str(EZHIT/"source/EzHit-HEAD"))
        from predict import standardize_reaction_smiles
        reactions={q:a+">>"+b for q,(a,b) in reactions.items() if a and b and (("*" in a+b) == wildcard_only) and standardize_reaction_smiles(a+">>"+b,preserve_direction=False,uncharge=True,filter_charged_single_atom=True)}
    elif model in ("dlkcat","catpred","unikp","dekp","ezspecificity"):
        raw={a for a,b in reactions.values() if a and b and a!=b and not any(c in a for c in ".*>")}
        canonical=canonical_smiles(raw,ENVS/"dlkcat/bin/python",os.environ)
        substrates={q:canonical[a] for q,(a,b) in reactions.items() if a in canonical and a!=b}
        if model=="dekp":
            structures=verified_structures(set(proteins.values()))
            for p in sorted((history/"dekp").glob("*/input.csv")):
                for r in rows(p):
                    s=r["sequence"]
                    if key(s) in proteins and s not in structures and pdb_sequence(Path(r["pdbpath"]))==s: structures[s]=Path(r["pdbpath"])
            write_json(folder/"input_audit.json",dict(dataset="reactzyme"))
        if model=="ezspecificity":
            from rdkit import Chem,RDLogger
            RDLogger.DisableLog("rdApp.*")
            enzymes=read_csv(D04/"esi_brenda_enzymes.csv")
            ligands=read_csv(D04/"esi_brenda_reaction.csv")
            chem=canonical_smiles({r["substrates"] for r in ligands if r["substrates"] and not any(c in r["substrates"] for c in ".*>")},ENVS/"dlkcat/bin/python",os.environ)
            quality=set((ASSETS/"ezspecificity/candidate_quality_ids.txt").read_text().split())
            docks=defaultdict(dict)
            needed=set(substrates.values())
            for r in rows(D04/"esi_brenda_main.csv"):
                e,s,k=r["enzyme"],r["reaction"],r["structure_index"]
                mol=chem.get(ligands[int(s)]["substrates"])
                if k in quality and mol in needed:
                    docks[enzymes[int(e)]["sequences"],mol][e,s,k]=r["label"]
            native={}
    elif model=="enzymecage":
        import pickle
        cfg=json.loads((history/"cage/d03/base.json").read_text())
        # Recover the exact alias/sequence associations from the original feature-pack inputs.
        from common import reference_rows
        import torch
        nodes=torch.load(cfg["esm_node_feature"],map_location="cpu",weights_only=False)
        aliases={}
        for ds in ("enzyme405","phosphatase","p450","terpene"):
            for r in reference_rows(ds):
                alias=ds+"_"+r["UniprotID"]
                if alias in nodes:aliases.setdefault(r["sequence"],alias)
        del nodes
        with open(cfg["rxn_fp"],"rb") as f: fps=set(pickle.load(f))
        with open(cfg["reaction_center"],"rb") as f: fps.intersection_update(pickle.load(f))
        conf=Path(cfg["mol_conformation"])
        mols={r["SMILES"] for r in rows(conf/"mol2id.csv") if (conf/(r["ID"]+".sdf")).is_file()}
        reactions={q:a+">>"+b for q,(a,b) in reactions.items() if a+">>"+b in fps and all(m in mols for m in (a+"."+b).split("."))}
        write_json(folder/"base.json",dict(cfg,data_path=str(folder/"pairs.csv")))
    for q,p in identities:
        seq=proteins[p]
        if model in ("tmprot","netsolp"):
            k=p
            rec=dict(prediction_key=k,sequence=seq)
        elif model in ("ezhit","enzymecage"):
            if q not in reactions:continue
            k=key(q,p)
            if model=="ezhit":rec=dict(prediction_key=k,sequence=seq,reaction_smiles=reactions[q])
            else:
                if seq not in aliases:continue
                rec=dict(prediction_key=k,sequence=seq,UniprotID=aliases[seq],CANO_RXN_SMILES=reactions[q],Label=0)
        else:
            if q not in substrates or set(seq)-set(AA):continue
            mol=substrates[q]
            k=key(p,mol)
            rec=dict(prediction_key=k,sequence=seq,substrate_smiles=mol)
            if model=="dekp":
                if seq not in structures:continue
                rec["pdbpath"]=str(structures[seq])
            elif model=="catpred":rec=dict(prediction_key=k,sequence=seq,SMILES=mol,pdbpath="seq_"+p+".pdb")
            elif model=="ezspecificity":
                options=docks.get((seq,mol),{})
                if len(options)!=1:continue
                (e,s,d),label=next(iter(options.items()))
                k="|".join((e,s,d))
                rec=dict(zip(NATIVE_FIELDS,(e,s,label,"",0,"",d)))
        inputs[k]=rec
        mapping.append(dict(query=q,protein=p,prediction_key=k))
    dest="pairs.csv" if model=="enzymecage" else "external.csv" if model=="ezspecificity" else "input.csv"
    table(folder/dest,next(iter(inputs.values())).keys() if inputs else ("prediction_key",),inputs.values())
    table(folder/"map.csv",("query","protein","prediction_key"),mapping)
    if model=="catpred":
        with gzip.open(folder/"protein_records.json.gz","wt") as f:
            json.dump({r["pdbpath"]:dict(name=r["pdbpath"],seq=r["sequence"]) for r in inputs.values()},f)
    print(model,len(inputs),len(mapping),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("model")
    parser.add_argument("--wildcard-only",action="store_true")
    args=parser.parse_args()
    prepare(args.model,args.wildcard_only)
