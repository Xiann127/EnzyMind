"""Align frozen predictions to the uploads and compute comparable binary metrics."""

import argparse
from collections import defaultdict, deque
from itertools import groupby
import json
import math
from statistics import mean

from common import (BASE, CAGE, EZHIT, EZSPEC, KINETIC_MODELS, MODEL_DATASETS,
                    NATIVE_FIELDS, REACTION_FIELDS, SEQUENCE_MODELS, TABLES,
                    read_csv, reference_rows, sha256, write_csv, write_json)


def score_metrics(pairs):
    """Tie-grouped average precision and rank AUROC."""
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return {"ap": None, "auroc": None}
    tp = fp = ap = concordance = 0
    for _, tied in groupby(sorted(pairs, reverse=True), key=lambda pair: pair[0]):
        labels = [label for _, label in tied]
        pos, neg = sum(labels), len(labels) - sum(labels)
        tp += pos
        fp += neg
        ap += pos * tp / (tp + fp)
        concordance += pos * (negatives - fp + 0.5 * neg)
    return {"ap": ap / positives, "auroc": concordance / (positives * negatives)}


def ranking_metrics(reference, scores, group_field):
    groups = defaultdict(lambda: defaultdict(list))
    eligible_groups = defaultdict(set)
    for key, row in reference.items():
        group = row[group_field]
        label = int(row["Label"])
        eligible_groups[group].add(label)
        if key in scores:
            groups[group][row["sequence"]].append((scores[key], label))

    results = []
    for candidates in groups.values():
        ranked = []
        for sequence, repeated in candidates.items():
            labels = {label for _, label in repeated}
            if len(labels) == 1:
                ranked.append((mean(score for score, _ in repeated), sequence, labels.pop()))
        labels = [label for _, _, label in sorted(ranked, key=lambda x: (-x[0], x[1]))]
        if len(set(labels)) != 2:
            continue
        dcg = sum(label / math.log2(rank + 2) for rank, label in enumerate(labels[:10]))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(sum(labels), 10)))
        results.append((int(any(labels[:1])), int(any(labels[:3])),
                        int(any(labels[:5])), int(any(labels[:10])), dcg / ideal))
    result = {name: mean(row[i] for row in results) if results else None for i, name in
              enumerate(("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10", "ndcg_at_10"))}
    result.update(mixed_query_groups_scored=len(results), mixed_query_groups_raw=
                  sum(len(labels) == 2 for labels in eligible_groups.values()))
    return result


def summary(reference, scores, dataset, *, by_substrate=False):
    pairs = [(score, int(reference[key]["Label"])) for key, score in scores.items()]
    positive = sum(label for _, label in pairs)
    group_field = "substrate" if by_substrate or dataset == "d04_random0" else "CANO_RXN_SMILES"
    return dict(n_raw=len(reference), n_scored=len(pairs),
                coverage=len(pairs) / len(reference) if reference else None, n_positive=positive,
                n_negative=len(pairs) - positive,
                prevalence=positive / len(pairs) if pairs else None,
                **score_metrics(pairs), **ranking_metrics(reference, scores, group_field))


def read_projection(work, reference, expected_table_hash):
    audit = json.loads((work / "input_audit.json").read_text())
    paths = {key: work / filename for key, filename in
             (("input_sha256", "input.csv"), ("row_map_sha256", "row_map.csv"))}
    if (audit["table_sha256"] != expected_table_hash or
            any(sha256(path) != audit[key] for key, path in paths.items())):
        raise ValueError(f"Input or row-map hash mismatch: {work}")
    rows = read_csv(work / "row_map.csv")
    mapping = {row["prediction_key"]: row for row in rows}
    if len(mapping) != len(rows) or set(mapping) != set(reference):
        raise ValueError(f"Row map does not match the test table: {work}")
    return mapping


def summarize_proxy(reference, scores, projection, dataset):
    pair_reference, grouped = {}, defaultdict(list)
    for key, row in projection.items():
        pair_key = row["model_input_key"]
        if not pair_key or row["reason"] == "CONFLICTING_SUBSTRATE_LABELS":
            continue
        identity = dict(Label=reference[key]["Label"], sequence=reference[key]["sequence"],
                        substrate=row["substrate"])
        if pair_reference.setdefault(pair_key, identity) != identity:
            raise ValueError(f"Conflicting label or identity at canonical pair {pair_key}")
        if key in scores:
            grouped[pair_key].append(scores[key])
    by_pair = {key: mean(values) for key, values in grouped.items()}
    return dict(unit="unique_sequence_substrate", n_raw_rows=len(reference),
                n_scored_rows=len(scores), row_coverage=len(scores) / len(reference),
                **summary(pair_reference, by_pair, dataset, by_substrate=True))


def evaluate_extra(dataset, model, work, reference):
    table_hash = sha256(TABLES[dataset])
    mapping = read_projection(work, reference, table_hash)
    inputs = read_csv(work / "input.csv")
    input_keys = {row["prediction_key"] for row in inputs}
    path = work / "scores.csv"
    expected_endpoint = {"tmprot": "tm", "netsolp": "solubility"}.get(model, "kcat")
    expected_unit = {"tmprot": "degC", "netsolp": "unitless"}.get(model, "s^-1")
    native_scores, seen, failures = {}, set(), {}
    for row in read_csv(path):
        key = row["prediction_key"]
        if (key not in input_keys or key in seen or row["model_name"].lower() != model or
                row["endpoint"] != expected_endpoint or row["prediction_unit"] != expected_unit):
            raise ValueError(f"Invalid native output identity: {path} ({key})")
        seen.add(key)
        if row["prediction_status"] != "OK":
            failures[key] = row["error_code"] or "NATIVE_INFERENCE_FAILED"
            continue
        value = float(row["y_pred_value"])
        if not math.isfinite(value):
            raise ValueError(f"Invalid native value: {key}")
        if model in KINETIC_MODELS:
            if value <= 0:
                raise ValueError(f"Nonpositive kcat: {key}")
            value = math.log10(value)
        elif model == "netsolp" and not 0 <= value <= 1:
            raise ValueError(f"Invalid probability: {key}")
        native_scores[key] = value
    if seen != input_keys:
        raise ValueError(f"Native output does not account for every model input: {path}")

    scores = {}
    for key, item in mapping.items():
        native_key = item["model_input_key"]
        if item["reason"]:
            continue
        if native_key not in input_keys:
            raise ValueError(f"Ready row is missing a model input: {key}")
        if native_key in native_scores:
            scores[key] = native_scores[native_key]

    is_proxy = model in KINETIC_MODELS
    write_csv(work / "aligned_scores.csv",
              ("prediction_key", "label", "score", "status", "reason"), (
        dict(prediction_key=key, label=row["Label"] if is_proxy else "",
             score=scores.get(key, ""), status="scored" if key in scores else "no_prediction",
             reason=mapping[key]["reason"] or failures.get(mapping[key]["model_input_key"], ""))
        for key, row in reference.items()
    ))
    if is_proxy:
        overall = dict(assessment="kcat_proxy", **summarize_proxy(reference, scores, mapping, dataset))
    else:
        total_sequences = {row["sequence"] for row in reference.values() if row["sequence"]}
        overall = dict(assessment="coverage_only", label_status="NO_NATIVE_EXPERIMENTAL_LABELS",
                       n_raw_rows=len(reference), n_predicted_rows=len(scores),
                       n_unique_sequences=len(total_sequences), n_unique_eligible=len(input_keys),
                       n_unique_predicted=len(native_scores), row_coverage=len(scores) / len(reference),
                       sequence_coverage=len(native_scores) / len(total_sequences) if total_sequences else None,
                       ap=None, auroc=None, r2=None, mae=None, rmse=None)
    write_json(work / "metrics.json", {
        "dataset": dataset, "model": model, "origin": "new_inference",
        "table_sha256": table_hash, "prediction_sha256": {"predictions": sha256(path)},
        "prediction_endpoint": expected_endpoint, "prediction_unit": expected_unit,
        "evaluation_score": "log10(kcat in s^-1)" if is_proxy else None,
        "native_performance_available": False, "metrics": {"overall": overall},
    })
    print(work / "metrics.json")


def read_scores(path, reference, fields, score_field, by_key):
    rows = read_csv(path)
    index = defaultdict(deque)
    if not by_key:
        for key, row in reference.items():
            index[tuple(row[field] for field in fields)].append(key)
    scores = {}
    for row in rows:
        identity = tuple(row[field] for field in fields)
        if by_key:
            key = row["prediction_key"]
            if key not in reference or any(row[field] != reference[key][field] for field in fields):
                raise ValueError(f"Prediction identity mismatch in {path}: {key}")
        else:
            matches = index.get(identity)
            if not matches:
                raise ValueError(f"Unmatched or excess duplicate prediction in {path}")
            key = matches.popleft()
        if key in scores:
            raise ValueError(f"Duplicate prediction key in {path}: {key}")
        score = float(row[score_field])
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite score in {path}: {key}")
        scores[key] = score
    if not scores:
        raise ValueError(f"No readable predictions in {path}")
    return scores


def evaluate(dataset, model, run_id, historical):
    reference = {row["prediction_key"]: row for row in reference_rows(dataset)}
    work = BASE / "results" / run_id / dataset / model
    if model in KINETIC_MODELS + SEQUENCE_MODELS:
        return evaluate_extra(dataset, model, work, reference)
    paths, metrics, rejected = {}, {}, {}
    input_audit = None
    if model == "ezhit":
        path = (EZHIT / "results/benchmark/Enzyme-405_predictions.csv" if historical
                else work / "scores.csv")
        keys = REACTION_FIELDS if historical else ()
        scores = read_scores(path, reference, keys,
                             "EZHit_probability" if historical else "y_pred_score",
                             by_key=not historical)
        paths["predictions"] = sha256(path)
        audit_path = work / "input_audit.json"
        if not historical and audit_path.is_file():
            input_audit = json.loads(audit_path.read_text())
            exclusions = work / "rejected_inputs.csv"
            exclusions_hash = sha256(exclusions)
            rows = read_csv(exclusions)
            rejected = {row["prediction_key"]: row["reason"] for row in rows}
            if (input_audit["dataset"] != dataset or
                    input_audit["table_sha256"] != sha256(TABLES[dataset]) or
                    input_audit["input_sha256"] != sha256(work / "input.csv") or
                    input_audit["rejected_inputs_sha256"] != exclusions_hash or
                    len(rejected) != len(rows) or len(rejected) != input_audit["n_rejected"] or
                    len(scores) != input_audit["n_accepted"] or
                    input_audit["n_raw"] != len(reference) or not all(rejected.values()) or
                    set(scores).intersection(rejected) or (set(scores) | set(rejected)) != set(reference)):
                raise ValueError(f"EzHit scores and excluded rows do not match input audit: {work}")
    elif model == "ezspecificity":
        path = (EZSPEC / "results/benchmark/random_0_zenodo_all_official/predictions.csv"
                if historical else work / "predictions.csv")
        scores = read_scores(path, reference, NATIVE_FIELDS, "score", by_key=False)
        paths["predictions"] = sha256(path)
    else:
        per_seed = {}
        for seed in range(40, 45):
            path = (CAGE / f"checkpoints/pretrain/seed_{seed}/Enzyme-405_epoch_19.csv"
                    if historical else work / f"seed_{seed}/pairs_epoch_19.csv")
            seed_scores = read_scores(path, reference, REACTION_FIELDS if historical else
                                      REACTION_FIELDS[:-1], "pred", by_key=not historical)
            per_seed[seed] = seed_scores
            metrics[f"seed_{seed}"] = summary(reference, seed_scores, dataset)
            paths[f"seed_{seed}"] = sha256(path)
            if historical:
                original = CAGE / f"repro/enzyme405/results/seed{seed}_official_metrics.json"
                metrics[f"seed_{seed}"]["archived_official_metrics"] = json.loads(original.read_text())
        common = set.intersection(*(set(scores) for scores in per_seed.values()))
        if not common:
            raise ValueError("EnzymeCAGE seeds have no shared scored rows")
        scores = {key: mean(seed_scores[key] for seed_scores in per_seed.values())
                  for key in reference if key in common}
        write_csv(work / "aligned_per_seed.csv", ["prediction_key", "label", *[
            f"seed_{seed}" for seed in per_seed]], (
                dict(prediction_key=key, label=reference[key]["Label"], **{
                    f"seed_{seed}": values.get(key, "") for seed, values in per_seed.items()})
                for key in reference
            ))

    metrics["overall"] = summary(reference, scores, dataset)
    fields = ("prediction_key", "label", "score", "status")
    if input_audit is not None:
        fields += ("reason",)
    write_csv(work / "aligned_scores.csv", fields, (
        dict(prediction_key=key, label=row["Label"], score=scores.get(key, ""),
             status="scored" if key in scores else "no_prediction",
             **({"reason": rejected.get(key, "")} if input_audit is not None else {}))
        for key, row in reference.items()
    ))
    write_json(work / "metrics.json", {
        "dataset": dataset, "model": model, "origin": "historical_predictions" if historical else "new_inference",
        "target": "author specificity label" if dataset == "d04_random0" else "author reaction compatibility label",
        "table_sha256": sha256(TABLES[dataset]), "prediction_sha256": paths,
        "ranking_candidate": "unique sequence per substrate" if dataset == "d04_random0" else "unique sequence per reaction",
        "metrics": metrics, **({"input_audit": input_audit} if input_audit is not None else {}),
    })
    print(work / "metrics.json")
    return reference, scores


HISTORICAL = (("enzyme405", "ezhit"), ("enzyme405", "enzymecage"),
              ("d04_random0", "ezspecificity"))


def compare(dataset, run_id, models):
    if len(set(models)) < 2 or len(models) != len(set(models)):
        raise ValueError("Comparison needs at least two distinct models")
    if any(model in SEQUENCE_MODELS for model in models):
        raise ValueError("Sequence-only models have no compatibility performance labels")
    reference = {row["prediction_key"]: row for row in reference_rows(dataset)}
    table_hash = sha256(TABLES[dataset])
    dataset_dir = BASE / "results" / run_id / dataset
    available = {}
    projection = None
    for model in models:
        work = dataset_dir / model
        metrics = json.loads((work / "metrics.json").read_text())
        if metrics["table_sha256"] != table_hash or metrics["model"] != model:
            raise ValueError(f"Metrics refer to a different test table or model: {work}")
        available[model] = read_scores_subset(work / "aligned_scores.csv", reference)
        if model in KINETIC_MODELS:
            current = read_projection(work, reference, table_hash)
            if projection is None:
                projection = current
            else:
                for key, row in current.items():
                    prior = projection[key]
                    if (row["model_input_key"], row["substrate"]) != (
                            prior["model_input_key"], prior["substrate"]):
                        raise ValueError(f"Models do not share the same substrate mapping: {key}")
    keys = set.intersection(*(set(scores) for scores in available.values()))
    if not keys and projection is None:
        raise ValueError("No common scored rows")
    rows = []
    for model, scores in available.items():
        common = {key: score for key, score in scores.items() if key in keys}
        if projection is None:
            row = summary(reference, common, dataset)
        else:
            row = dict(assessment="kcat_proxy" if model in KINETIC_MODELS else "compatibility_score",
                       **summarize_proxy(reference, common, projection, dataset))
        rows.append(dict(model=model, **row))
    if projection is None:
        path = dataset_dir / "common_cohort_metrics.csv"
    else:
        comparison = "_".join(sorted(models))
        path = dataset_dir / f"common_substrate_metrics_{comparison}.csv"
    write_csv(path, tuple(rows[0]), rows)
    print(path)


def read_scores_subset(path, reference):
    scores = {}
    seen = set()
    for row in read_csv(path):
        key = row["prediction_key"]
        if key in seen or key not in reference or row["label"] != reference[key]["Label"]:
            raise ValueError(f"Invalid aligned row in {path}: {key}")
        seen.add(key)
        if row["status"] == "scored":
            value = float(row["score"])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite score in {path}: {key}")
            scores[key] = value
        elif row["status"] != "no_prediction" or row["score"]:
            raise ValueError(f"Invalid score status in {path}: {key}")
    if seen != set(reference):
        raise ValueError(f"Aligned output does not cover the reference table: {path}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=TABLES)
    parser.add_argument("--model", choices=MODEL_DATASETS)
    parser.add_argument("--run-id", default="rerun")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--history", action="store_true")
    action.add_argument("--compare", nargs="+", choices=MODEL_DATASETS)
    args = parser.parse_args()
    if not args.run_id or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.run_id):
        parser.error("Invalid --run-id")
    if args.history:
        for dataset, model in HISTORICAL:
            evaluate(dataset, model, "historical", historical=True)
        compare("enzyme405", "historical", ["ezhit", "enzymecage"])
    elif args.run_id == "historical":
        parser.error("Use --history to regenerate the historical results")
    elif args.compare and args.dataset:
        compare(args.dataset, args.run_id, args.compare)
    elif args.model and args.dataset in MODEL_DATASETS[args.model]:
        evaluate(args.dataset, args.model, args.run_id, historical=False)
    else:
        parser.error("Specify --history, --dataset with --compare, or a supported --dataset/--model")


if __name__ == "__main__":
    main()
