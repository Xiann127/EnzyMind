"""Count supported rows and deduplicated inputs without loading model weights."""

import argparse
import json
import os

from common import BASE, ENVS, KINETIC_MODELS, SEQUENCE_MODELS, TABLES, reference_rows, write_csv, write_json
from extra_models import prepare, project_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=TABLES, action="append")
    args = parser.parse_args()
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    rdkit_python = ENVS / "dlkcat/bin/python"
    results = BASE / "results/input_audit"
    summary = []
    for dataset in dict.fromkeys(args.dataset or TABLES):
        rows = list(reference_rows(dataset))
        projection = project_pairs(dataset, rows, rdkit_python, env)
        audits = [prepare(model, dataset, None, rdkit_python, env, rows, projection)
                  for model in KINETIC_MODELS + SEQUENCE_MODELS]
        write_json(results / f"{dataset}.json", audits)
        print(dataset, [audit["n_unique_model_inputs"] for audit in audits], flush=True)
    # Preserve previously validated data sets when auditing a subset.
    for dataset in TABLES:
        path = results / f"{dataset}.json"
        if path.is_file():
            for audit in json.loads(path.read_text()):
                summary.append(dict(dataset=audit["dataset"], model=audit["model"],
                                    raw_rows=audit["n_raw"], ready_rows=audit["row_counts"].get("READY", 0),
                                    unique_model_inputs=audit["n_unique_model_inputs"],
                                    conflicting_pairs=audit["n_conflicting_pairs"]))
    write_csv(results / "coverage.csv", tuple(summary[0]), summary)


if __name__ == "__main__":
    main()
