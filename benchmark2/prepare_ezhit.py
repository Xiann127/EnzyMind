"""Screen upload rows with the reproduced EzHit standardizer."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

from common import EZHIT, EZHIT_FLAGS, TABLES, reference_rows, sha256, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TABLES)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    source = EZHIT / "source/EzHit-HEAD/predict.py"
    sys.path.insert(0, str(source.parent))
    from predict import standardize_reaction_smiles

    @lru_cache(maxsize=None)
    def rejected_reason(reaction):
        sides = reaction.split(">>")
        if len(sides) != 2 or not all(side.strip() and ">" not in side for side in sides):
            return "INVALID_REACTION_SMILES_FORMAT"
        if standardize_reaction_smiles(
            reaction,
            preserve_direction=False, uncharge=True, filter_charged_single_atom=True,
        ) is None:
            return "EMPTY_REACTION_AFTER_EZHIT_STANDARDIZATION"
        return ""

    accepted, rejected = [], []
    rejected_reactions = set()
    for row in reference_rows(args.dataset):
        key, sequence, reaction = row["prediction_key"], row["sequence"], row["CANO_RXN_SMILES"]
        reason = "MISSING_SEQUENCE" if not sequence.strip() else rejected_reason(reaction)
        if reason:
            rejected.append(dict(prediction_key=key, reason=reason))
            if reason != "MISSING_SEQUENCE":
                rejected_reactions.add(reaction)
        else:
            accepted.append(dict(prediction_key=key, sequence=sequence, reaction_smiles=reaction))

    inputs = args.work / "input.csv"
    exclusions = args.work / "rejected_inputs.csv"
    write_csv(inputs, ("prediction_key", "sequence", "reaction_smiles"), accepted)
    write_csv(exclusions, ("prediction_key", "reason"), rejected)
    write_json(args.work / "input_audit.json", {
        "dataset": args.dataset, "table_sha256": sha256(TABLES[args.dataset]),
        "input_sha256": sha256(inputs), "rejected_inputs_sha256": sha256(exclusions),
        "predict_source_sha256": sha256(source), "screen_sha256": sha256(Path(__file__)),
        "flags": EZHIT_FLAGS, "n_raw": len(accepted) + len(rejected), "n_accepted": len(accepted),
        "n_rejected": len(rejected), "n_rejected_original_reactions": len(rejected_reactions),
    })
    print(f"EzHit input screen: accepted={len(accepted)}, rejected={len(rejected)}")


if __name__ == "__main__":
    main()
