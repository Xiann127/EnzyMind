"""Run missing NetSolP sequences in restartable batches using the frozen CPU ensemble."""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import BASE, WORK, rows, table, key
sys.path.insert(0,str(BASE))
from common import MODELS, sha256, write_json

FOLDER = WORK/"netsolp"
RELEASE = MODELS/"10_NetSolP/official_release"
PREDICT = RELEASE/"Data_and_Code/PredictionServer/predict.py"
FIELDS = ("prediction_key","y_pred_score","prediction_status")


def predict_batch(item):
    number, batch = item
    job = FOLDER/"missing"/f"batch_{number:04d}"
    job.mkdir(parents=True,exist_ok=True)
    ids = {r["prediction_key"] for r in batch}
    assert all(key(r["sequence"])==r["prediction_key"] for r in batch)
    saved = job/"scores.csv"
    if saved.exists():
        scores=list(rows(saved))
        if {r["prediction_key"] for r in scores}==ids and len(scores)==len(ids):return scores
        raise ValueError(f"Different batch in {job}")
    fasta=job/"input.fasta"
    fasta.write_text("".join(">"+r["prediction_key"]+"\n"+r["sequence"]+"\n" for r in batch))
    output=job/"official.csv"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",NUMEXPR_NUM_THREADS="4")
    with (job/"inference.log").open("w") as log:
        subprocess.run([sys.executable,str(PREDICT),"--FASTA_PATH",str(fasta),"--OUTPUT_PATH",str(output),"--MODELS_PATH",str(RELEASE/"models"),"--MODEL_TYPE","ESM1b","--PREDICTION_TYPE","S","--NUM_THREADS","4"],cwd=PREDICT.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    scores=[]
    for r in rows(output):
        v=float(r["predicted_solubility"])
        if not math.isfinite(v) or not 0<=v<=1:raise ValueError("Invalid NetSolP output")
        scores.append(dict(prediction_key=r["sid"],y_pred_score=v,prediction_status="OK"))
    if {r["prediction_key"] for r in scores}!=ids or len(scores)!=len(ids):raise ValueError(f"Incomplete output in {job}")
    table(saved,FIELDS,scores)
    print(f"Completed batch {number:04d}, {len(batch)} proteins",flush=True)
    return scores


def main():
    data=list(rows(FOLDER/"missing/input.csv"))
    batches=[(i//256,data[i:i+256]) for i in range(0,len(data),256)]
    scores=[{k:r[k] for k in FIELDS} for r in rows(FOLDER/"archived_scores.csv")]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(predict_batch,batches):scores.extend(result)
    target=list(rows(FOLDER/"input.csv"))
    if len(scores)!=len(target) or {r["prediction_key"] for r in scores}!={r["prediction_key"] for r in target}:raise ValueError("Unexpected merged coverage")
    table(FOLDER/"scores.csv",FIELDS,scores)
    assets=[PREDICT]+[RELEASE/"models"/f"Solubility_ESM1b_{i}_quantized.onnx" for i in range(5)]
    write_json(FOLDER/"manifest.json",dict(new=len(data),total=len(scores),resources={p.name:sha256(p) for p in assets}))
if __name__=="__main__":main()
