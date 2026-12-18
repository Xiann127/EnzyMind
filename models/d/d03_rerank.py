"""Prepare Orphan-335 and evaluate frozen-model candidate rankings."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from common import BASE, EZHIT, UPLOAD, read_csv, sha256, write_csv, write_json

GOLD = UPLOAD / "internal-test-set/Orphan-335/Orphan-335.csv"
CANDIDATES = EZHIT / "training/csv/internal-training-test-set/Orphan-335_retrievel_cands.csv"


def prepare(work):
    gold = {r["CANO_RXN_SMILES"]: r for r in read_csv(GOLD)}
    sequences = defaultdict(set)
    for row in read_csv(CANDIDATES):
        query = row["reaction"]
        sequences[query, row["UniprotID"]].add(row["sequence"].strip())
    pairs = []
    inputs = {}
    for (query, uid), seqs in sorted(sequences.items()):
        rid = gold[query]["RHEA_ID"]
        key = ""
        if len(seqs) == 1 and "" not in seqs:
            seq = next(iter(seqs))
            key = inputs.setdefault((seq, query), str(len(inputs) + 1))
        pairs.append(dict(query=rid, uid=uid, prediction_key=key))
    write_csv(work/"pairs.csv", pairs[0], pairs)
    write_csv(work/"input.csv", ("prediction_key","sequence","reaction_smiles"),
              (dict(prediction_key=k,sequence=s,reaction_smiles=q) for (s,q),k in inputs.items()))
    write_json(work/"source.json",dict(gold=sha256(GOLD),candidates=sha256(CANDIDATES),
               input=sha256(work/"input.csv"),pairs=sha256(work/"pairs.csv")))


def evaluate(work, pair_file=None):
    gold = {r["RHEA_ID"]:r["UniprotID"] for r in read_csv(GOLD)}
    scores = {r["prediction_key"]:float(r["y_pred_score"]) for r in read_csv(work/"scores.csv")
              if r["prediction_status"]=="OK" and math.isfinite(float(r["y_pred_score"]))}
    queries = defaultdict(dict)
    for pair in read_csv(pair_file or work/"pairs.csv"):
        if pair["prediction_key"] in scores:
            queries[pair["query"]][pair["uid"]] = scores[pair["prediction_key"]]
    details = []
    for q, uid in gold.items():
        pool = queries[q]
        lo = 1 + sum(v>pool[uid] for v in pool.values()) if uid in pool else 0
        hi = sum(v>=pool[uid] for v in pool.values()) if uid in pool else 0
        record = dict(query=q,n_scored=len(pool),gold_scored=int(uid in pool))
        for k in (1,5,10):
            record[f"hit{k}"] = max(0,min(k,hi)-lo+1)/(hi-lo+1) if lo else 0
        record["mrr"] = mean(1/i for i in range(lo,hi+1)) if lo else 0
        details.append(record)
    write_csv(work/"query_metrics.csv",details[0],details)
    summary = {}
    for scope, data in (("all",details),("gold_scored",[r for r in details if r["gold_scored"]])):
        summary[scope] = dict(n=len(data),**{k:mean(r[k] for r in data) if data else None
                                             for k in ("hit1","hit5","hit10","mrr")})
    summary["coverage"] = dict(
        scored_candidate_pairs=sum(r["n_scored"] for r in details),
        queries_with_scores=sum(r["n_scored"]>0 for r in details),
        queries_with_at_least_two_candidates=sum(r["n_scored"]>1 for r in details),
        gold_scored_with_at_least_two_candidates=sum(r["gold_scored"] and r["n_scored"]>1 for r in details))
    eligible=[r for r in details if r["gold_scored"] and r["n_scored"]>1]
    summary["gold_scored_competitive"] = dict(n=len(eligible),**{k:mean(r[k] for r in eligible) if eligible else None
                                              for k in ("hit1","hit5","hit10","mrr")})
    write_json(work/"metrics.json",summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","evaluate"))
    parser.add_argument("work",type=Path)
    args=parser.parse_args()
    (prepare if args.mode=="prepare" else evaluate)(args.work.resolve())
