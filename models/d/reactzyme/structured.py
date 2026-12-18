"""Use verified structural assets with a separately declared, feature-matched control."""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from data import BASE, SOURCE, WORK, key, rows, table
from inputs import design
from common import ASSETS, ENVS, EZSPEC, D04, MODELS, NATIVE_FIELDS, read_csv, reference_rows, sha256, write_json
from extra_models import canonical_smiles, verified_structures, pdb_sequence


def build(model):
    proteins, reactions, _ = design()
    folder=WORK/(model+"_matched")
    folder.mkdir(parents=True,exist_ok=True)
    native={}
    records={}
    if model=="enzymecage":
        import torch,pickle
        cfg=json.loads((BASE/"results/d_followup/cage/d03/base.json").read_text())
        valid=set(torch.load(cfg["esm_node_feature"],map_location="cpu",weights_only=False,mmap=True))
        with open(cfg["esm_mean_feature"],"rb") as f:valid_seq=set(pickle.load(f))
        aliases={}
        for ds in ("enzyme405","phosphatase","p450","terpene"):
            for r in reference_rows(ds):
                alias=ds+"_"+r["UniprotID"]; s=r["sequence"]
                if alias in valid and s in valid_seq:aliases.setdefault(key(s),alias)
        with open(cfg["rxn_fp"],"rb") as f:rxkeys=set(pickle.load(f))
        with open(cfg["reaction_center"],"rb") as f:rxkeys.intersection_update(pickle.load(f))
        conf=Path(cfg["mol_conformation"])
        molecules={r["SMILES"] for r in rows(conf/"mol2id.csv") if (conf/(r["ID"]+".sdf")).is_file()}
        remapped={r["query"]:r["native_reaction"] for r in rows(WORK/"cage_reaction_alias.csv")}
        converted={}
        for q,(s,p) in reactions.items():
            for candidate in (s+">>"+p,remapped.get(q)):
                if candidate in rxkeys and all(m in molecules for m in candidate.replace(">>",".").split(".")):
                    converted[q]=candidate;break
        available=set(aliases)&proteins.keys()
        def eligible(q):return available if q in converted else set()
        def entry(q,p):
            k=key(q,p)
            return k,dict(prediction_key=k,sequence=proteins[p],UniprotID=aliases[p],CANO_RXN_SMILES=converted[q],Label=0)
        write_json(folder/"base.json",dict(cfg,data_path=str(folder/"pairs.csv")))
    else:
        raw={s for s,p in reactions.values() if s!=p and s and not any(c in s for c in ".*>")}
        chem=canonical_smiles(raw,ENVS/"dlkcat/bin/python",os.environ)
        ligands={q:chem[s] for q,(s,p) in reactions.items() if s in chem and s!=p}
        if model=="dekp":
            structures=verified_structures(set(proteins.values()))
            for r in rows(BASE/"results/d_followup/dekp/d04_random0/input.csv"):
                seq=r["sequence"]
                if key(seq) in proteins and seq not in structures and pdb_sequence(Path(r["pdbpath"]))==seq:structures[seq]=Path(r["pdbpath"])
            for r in rows(folder/"chain_index.csv"):
                seq=r["sequence"]
                if key(seq) not in proteins or seq in structures:continue
                orig=MODELS/"07_DEKP"/r["relative_path"]
                if not orig.is_file() or sha256(orig)!=r["pdb_sha256"]:continue
                pdb=folder/"chains"/(key(seq)+".pdb")
                pdb.parent.mkdir(exist_ok=True)
                with orig.open(errors="replace") as f:
                    atoms=[line for line in f if line.startswith("ATOM  ") and line[21]==r["chain_id"]]
                pdb.write_text("".join(atoms)+"TER\nEND\n")
                if pdb_sequence(pdb)==seq:structures[seq]=pdb
            available={key(s) for s in structures}
            def eligible(q):return available if q in ligands else set()
            def entry(q,p):
                k=key(p,ligands[q])
                return k,dict(prediction_key=k,sequence=proteins[p],substrate_smiles=ligands[q],pdbpath=str(structures[proteins[p]]))
            write_json(folder/"input_audit.json",dict(dataset="reactzyme"))
        else:
            enzymes=read_csv(D04/"esi_brenda_enzymes.csv")
            subs=read_csv(D04/"esi_brenda_reaction.csv")
            raw={r["substrates"] for r in subs if r["substrates"] and not any(c in r["substrates"] for c in ".*>")}
            mols=canonical_smiles(raw,ENVS/"dlkcat/bin/python",os.environ)
            quality=set((ASSETS/"ezspecificity/candidate_quality_ids.txt").read_text().split())
            ids=[key(r["sequences"]) for r in enzymes];wanted=set(ligands.values())
            docks=defaultdict(dict)
            for r in rows(D04/"esi_brenda_main.csv"):
                e,s,d=r["enzyme"],r["reaction"],r["structure_index"]
                p=ids[int(e)];mol=mols.get(subs[int(s)]["substrates"])
                if p in proteins and mol in wanted and d in quality:docks[mol,p][e,s,d]=r["label"]
            banks=defaultdict(set)
            for (mol,p),opts in docks.items():
                if len(opts)==1:banks[mol].add(p)
            def eligible(q):return banks.get(ligands.get(q),set())
            def entry(q,p):
                opts=docks[ligands[q],p]; (e,s,d),label=next(iter(opts.items()))
                return "|".join((e,s,d)),dict(zip(NATIVE_FIELDS,(e,s,label,"",0,"",d)))
    # Exclude every locally annotated sequence for this chemical reaction, including aliases.
    byid={rid:r["query"] for r in rows(WORK/"reactions.csv") for rid in r["rhea"].split("|")}
    known=defaultdict(set)
    for name in ("uniprot_rhea.tsv","cleaned_uniprot_rhea.tsv"):
        for r in rows(SOURCE/name,"\t"):
            p=key(r["Sequence"])
            if p in proteins:
                for rid in r["Rhea ID"].split(";"):
                    if rid in byid:known[byid[rid]].add(p)
    design_rows=list(rows(WORK/"design.csv")); pool=defaultdict(set)
    for r in design_rows:pool[r["split"]].add(r["positive"])
    controls={}; secondary=[]; mapping={}
    for r in design_rows:
        split,q,p=r["split"],r["query"],r["positive"]
        options=eligible(q)
        if p in options:
            scope=split,q
            if scope not in controls:controls[scope]=sorted((pool[split]&options)-known[q])
            bank=controls[scope]
            if bank:
                c=bank[int(key("D01-structure-v1",model,split,q,p),16)%len(bank)]
                secondary.append(dict(split=split,query=q,positive=p,control=c))
            else:c=None
        else:c=None
        for protein in (p,r["control"],c):
            if protein in options:
                k,data=entry(q,protein)
                native[k]=data;mapping[q,protein]=k
    table(folder/"design.csv",("split","query","positive","control"),secondary)
    table(folder/"map.csv",("query","protein","prediction_key"),(dict(query=q,protein=p,prediction_key=k) for (q,p),k in mapping.items()))
    dest={"enzymecage":"pairs.csv","ezspecificity":"external.csv","dekp":"input.csv"}[model]
    table(folder/dest,next(iter(native.values())).keys() if native else ("prediction_key",),native.values())
    print(model,len(native),len(secondary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=("enzymecage","ezspecificity","dekp"));build(p.parse_args().model)
