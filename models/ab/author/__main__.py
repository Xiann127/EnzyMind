"""Prepare, run and evaluate Benchmark 1 with explicit local assets."""

import argparse
from pathlib import Path

from .adapters import MODELS
from .metrics import evaluate
from .pipeline import infer, prepare
from .sources import DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("prepare",help="Normalize author records and write a provenance manifest")
    source.add_argument("--data",type=Path,default=Path.cwd())
    source.add_argument("--dataset",nargs="+",choices=DATASETS,default=DATASETS)
    source.add_argument("--references",type=Path,help="Optional CSV with enzyme and sequence columns")
    source.add_argument("--out",type=Path,required=True)

    prediction = commands.add_parser("infer",help="Run one model in its own model environment")
    prediction.add_argument("--observations",type=Path,required=True)
    prediction.add_argument("--model",choices=MODELS,required=True)
    prediction.add_argument("--models",type=Path,required=True,help="Root of local reproduced model assets")
    prediction.add_argument("--config",type=Path,help="JSON with local backbone or feature paths")
    prediction.add_argument("--features",type=Path,help="Matched input-to-feature map for a structure model")
    prediction.add_argument("--out",type=Path,required=True)
    prediction.add_argument("--prepare-only",action="store_true")

    scoring = commands.add_parser("evaluate",help="Score individual and shared model cohorts")
    scoring.add_argument("--observations",type=Path,required=True)
    scoring.add_argument("--runs",type=Path,nargs="+",required=True)
    scoring.add_argument("--out",type=Path,required=True)

    args = parser.parse_args()
    if args.command=="prepare":
        prepare(args.data.resolve(),dict.fromkeys(args.dataset),args.references,args.out.resolve())
    elif args.command=="infer":
        infer(args.observations.resolve(),args.model,args.models.resolve(),args.config,args.features,
              args.out.resolve(),args.prepare_only)
    else:
        evaluate(args.observations,args.runs,args.out)


if __name__=="__main__":
    main()
