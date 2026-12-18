"""Count exact sequence and stereochemical ligand overlaps with the frozen DEKP split."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from rdkit import Chem,RDLogger
from common import MODELS,read_csv,reference_rows,write_json
from evaluate import summarize_proxy

@lru_cache(maxsize=None)
def canon(value):
    mol=Chem.MolFromSmiles(value) if value else None
    return Chem.MolToSmiles(mol,isomericSmiles=True) if mol else ""

def run(root):
    source=MODELS/"07_DEKP/experiments/kcat/split_seed3407.tsv"
    with source.open() as f:
        training={(r["Sequence"],canon(r["Smiles"])) for r in csv.DictReader(f,delimiter="\t") if r["Set"].lower() in ("train","training","val","valid","validation")}
    if not training:raise ValueError("Unrecognized DEKP split assignments")
    overview={}
    for ds in ("enzyme405","p450","phosphatase","terpene","d04_random0"):
        folder=root/"dekp"/ds
        nid={r["prediction_key"]:(r["sequence"],canon(r["substrate_smiles"])) for r in read_csv(folder/"input.csv")}
        scores={r["prediction_key"]:float(r["y_pred_score"]) for r in read_csv(folder/"scores.csv") if r["prediction_status"]=="OK" and nid[r["prediction_key"]] not in training}
        ref={r["prediction_key"]:r for r in reference_rows(ds)}
        mapping={r["prediction_key"]:r for r in read_csv(root.parent/"rerun"/ds/"dlkcat/row_map.csv")}
        aligned={k:scores[r["model_input_key"]] for k,r in mapping.items() if not r["reason"] and r["model_input_key"] in scores}
        overview[ds]=summarize_proxy(ref,aligned,mapping,ds)
    write_json(root/"dekp/nonoverlap.json",overview)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    RDLogger.DisableLog("rdApp.*");run(p.parse_args().root)
