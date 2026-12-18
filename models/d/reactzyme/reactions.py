"""Map ReactZyme chemistry to the released RHEA feature spelling, preserving direction."""
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from rdkit import Chem,RDLogger
from data import BASE,WORK,rows,table
import sys
sys.path.insert(0,str(BASE))
from common import UPLOAD

@lru_cache(maxsize=None)
def molecule(smiles):
    mol=Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol,isomericSmiles=True) if mol else ""

@lru_cache(maxsize=None)
def identity(raw):
    sides=raw.split(">>")
    if len(sides)!=2:return None
    parts=[tuple(sorted(molecule(value) for value in side.split("."))) for side in sides]
    return tuple(parts) if all(all(side) for side in parts) else None

def main():
    RDLogger.DisableLog("rdApp.*")
    targets={r["query"]:identity(r["substrate"]+">>"+r["product"]) for r in rows(WORK/"reactions.csv")}
    needed=set(targets.values())-{None}
    representations=defaultdict(set)
    source=UPLOAD/"RHEA/2025-02-05/rhea_rxn2uids.csv"
    seen=set()
    for row in rows(source):
        item=row["SMILES"],row["CANO_RXN_SMILES"]
        if item in seen:continue
        seen.add(item)
        token=identity(item[0])
        if token in needed:
            representations[token].add(item[1])
    result=[dict(query=q,native_reaction=next(iter(representations[t]))) for q,t in targets.items() if len(representations[t])==1]
    table(WORK/"cage_reaction_alias.csv",("query","native_reaction"),result)
    print(len(result))
if __name__=="__main__":main()
