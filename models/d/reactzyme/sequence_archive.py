"""Match frozen NetSolP five-fold predictions to exact D01 sequences."""
import argparse
import math
from data import BASE, WORK, rows, table, key
from pathlib import Path

def main(model):
    folder=WORK/model
    expected = "ESM1b_S_5fold" if model=="netsolp" else "esm2_lora_1024_6ep_s42"
    wanted={r["protein"] for r in rows(WORK/"proteins.csv")}
    values={}
    sources={}
    for ds in ("enzyme405","p450","phosphatase","terpene","d04_random0"):
        run=BASE/"results/rerun"/ds/model
        scores={r["prediction_key"]:float(r["y_pred_value"]) for r in rows(run/"scores.csv")
                if r["prediction_status"]=="OK" and r["checkpoint_id"]==expected}
        for r in rows(run/"input.csv"):
            k=key(r["sequence"])
            if k not in wanted or r["prediction_key"] not in scores: continue
            v=scores[r["prediction_key"]]
            if not math.isfinite(v) or (model=="netsolp" and not 0<=v<=1): raise ValueError("Invalid probability")
            values.setdefault(k,v)
            sources.setdefault(k,ds)
    table(folder/"archived_scores.csv",("prediction_key","y_pred_score","prediction_status","archive"),
          (dict(prediction_key=k,y_pred_score=v,prediction_status="OK",archive=sources[k]) for k,v in values.items()))
    if model!="netsolp":return
    table(folder/"missing/input.csv",("prediction_key","sequence"),
          (r for r in rows(folder/"input.csv") if r["prediction_key"] not in values))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",nargs="?",default="netsolp",choices=("netsolp","tmprot"))
    main(parser.parse_args().model)
