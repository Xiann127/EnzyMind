"""Metrics on experimental observations and shared model coverage."""

import json
import math
from collections import defaultdict
from itertools import groupby
from statistics import mean

from .io import file_hash, number, records, write_csv


def ranks(values):
    ranked = [0.0] * len(values)
    start = 0
    for _, tied in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        indices = list(tied)
        rank = start + (len(indices) + 1) / 2
        for index in indices:
            ranked[index] = rank
        start += len(indices)
    return ranked


def spearman(y, scores):
    if len(set(y)) < 2 or len(set(scores)) < 2:
        return None
    a, b = ranks(y), ranks(scores)
    center = (len(y) + 1) / 2
    dx, dy = [x - center for x in a], [x - center for x in b]
    return sum(x * z for x, z in zip(dx, dy)) / math.sqrt(
        sum(x * x for x in dx) * sum(z * z for z in dy))


def concordance(y, scores):
    """For unequal labels, count concordant pairs plus half the score ties."""
    score_index = {score: i for i, score in enumerate(sorted(set(scores)), 1)}
    tree = [0] * (len(score_index) + 1)

    def prefix(i):
        count = 0
        while i > 0:
            count += tree[i]
            i -= i & -i
        return count

    comparable = seen = 0
    agreement = 0.0
    for _, group in groupby(sorted(zip(y, scores)), key=lambda item: item[0]):
        indices = [score_index[score] for _, score in group]
        for i in indices:
            agreement += (prefix(i - 1) + prefix(i)) / 2
        comparable += len(indices) * seen
        for i in indices:
            while i < len(tree):
                tree[i] += 1
                i += i & -i
        seen += len(indices)
    return agreement / comparable if comparable else None


def average_precision(y, scores):
    positives = sum(y)
    if not 0 < positives < len(y):
        return None
    seen = correct = area = 0
    for _, group in groupby(sorted(zip(scores, y), reverse=True), key=lambda item: item[0]):
        labels = [label for _, label in group]
        count = sum(labels)
        seen += len(labels)
        correct += count
        area += count * correct / seen
    return area / positives


def grouped_scores(observations, mapping, scores):
    groups = defaultdict(list)
    for row in observations:
        oid = row["observation_id"]
        item = mapping[oid]
        key, base = item["prediction_id"], item["reference_prediction_id"]
        prediction = scores.get(key)
        if base:
            reference = scores.get(base)
            prediction = prediction - reference if prediction is not None and reference is not None else None
        groups[row["dataset"], row["task"], row["assay"]].append((row, item, prediction))
    return groups


def measure(group, common=None):
    evaluation = [(row, item, score) for row, item, score in group if row["split"] != "train"]
    labeled = [(row, item, score) for row, item, score in evaluation if number(row["label"]) is not None]
    inputs = [(row, item, score) for row, item, score in labeled if item["prediction_id"]]
    predicted = [(row, item, score) for row, item, score in inputs if score is not None]
    scored = [(row, item, score) for row, item, score in predicted
              if common is None or row["observation_id"] in common]
    n = len(scored)
    result = dict(raw_rows=len(group), evaluation_rows=len(evaluation),
                  input_rows=sum(bool(item["prediction_id"]) for _, item, _ in group),
                  prediction_rows=sum(score is not None for _, _, score in group),
                  missing_label_rows=len(evaluation) - len(labeled),
                  missing_input_rows=len(labeled) - len(inputs),
                  missing_prediction_rows=len(inputs) - len(predicted),
                  scored_fraction_of_labeled=n / len(labeled) if labeled else None,
                  scored_rows=n, scored_fraction=n/len(group) if group else None,
                  unit="", assessment="", prevalence=None, ap=None, auroc=None,
                  spearman=None, concordance=None, mae=None, rmse=None, r2=None)
    if not n:
        return result
    kinds = {row["label_type"] for row, _, _ in scored}
    if len(kinds) != 1:
        raise ValueError("A scored assay mixes label types")
    kind, = kinds
    directions = {row["direction"] for row, _, _ in scored}
    if len(directions) != 1:
        raise ValueError("A scored assay mixes label directions")
    direction = -1 if directions == {"-"} else 1
    y = [float(row["label"]) for row, _, _ in scored]
    p = [score for _, _, score in scored]
    native = {item["assessment"] for _, item, _ in scored} == {"native"}
    result["assessment"] = "native" if native else "proxy"
    if kind == "binary":
        result.update(prevalence=mean(y), ap=average_precision(y, p), auroc=concordance(y,p))
        result["concordance"] = result["auroc"]
    elif native:
        unit, = {row["unit"] for row, _, _ in scored}
        if unit in {"s^-1", "mM", "s^-1 mM^-1"}:
            if any(value <= 0 for value in y):
                raise ValueError("Native kinetics labels must be positive")
            y = [math.log10(value) for value in y]
            unit = f"log10({unit})"
        diff = [a - b for a, b in zip(y, p)]
        squares = sum(d*d for d in diff)
        center = mean(y)
        variance = sum((value - center)**2 for value in y)
        result.update(unit=unit, mae=mean(map(abs,diff)), rmse=math.sqrt(squares/n),
                      r2=1-squares/variance if variance else None,
                      spearman=spearman(y,p), concordance=concordance(y,p))
    else:
        oriented = [direction * label for label in y]
        result.update(spearman=spearman(oriented,p), concordance=concordance(oriented,p))
    return result


def evaluate(observations_path, runs, output):
    observations = list(records(observations_path))
    ids = {row["observation_id"] for row in observations}
    if len(ids) != len(observations):
        raise ValueError("Observation IDs must be unique")
    groups_by_model = {}
    for run in runs:
        manifest = json.loads((run / "run.json").read_text())
        if manifest["observations_sha256"] != file_hash(observations_path):
            raise ValueError(f"Observation file differs from inference input: {run}")
        for name in ("mapping", "predictions"):
            if manifest[f"{name}_sha256"] != file_hash(run / f"{name}.csv"):
                raise ValueError(f"{name} file differs from inference manifest: {run}")
        mapped = list(records(run / "mapping.csv"))
        mapping = {row["observation_id"]:row for row in mapped}
        if len(mapping) != len(mapped) or set(mapping) != ids:
            raise ValueError(f"Missing or duplicate observations in {run}")
        expected = {key for item in mapping.values()
                    for key in (item["prediction_id"],item["reference_prediction_id"]) if key}
        rows = list(records(run / "predictions.csv"))
        seen = {row["prediction_id"] for row in rows}
        if seen != expected or len(seen) != len(rows):
            raise ValueError(f"Predictions do not account for every input: {run}")
        scores = {row["prediction_id"]:number(row["value"]) for row in rows if row["status"]=="ok"}
        if None in scores.values():
            raise ValueError(f"Nonfinite prediction in {run}")
        model = manifest["model"]
        if model in groups_by_model:
            raise ValueError(f"Duplicate model in comparison: {model}")
        groups_by_model[model] = grouped_scores(observations, mapping, scores)
    summary = []
    for model, groups in groups_by_model.items():
        for (dataset, task, assay), group in groups.items():
            summary.append(dict(model=model,dataset=dataset,task=task,assay=assay,
                                cohort="available",comparison_models="",**measure(group)))
    if len(groups_by_model) > 1:
        for key in next(iter(groups_by_model.values())):
            eligible = {
                model: {row["observation_id"] for row, _, score in groups[key]
                        if score is not None and row["split"]!="train" and number(row["label"]) is not None}
                for model, groups in groups_by_model.items()
            }
            eligible = {model: ids for model, ids in eligible.items() if ids}
            if len(eligible) < 2:
                continue
            shared = set.intersection(*eligible.values())
            for model in eligible:
                dataset,task,assay = key
                summary.append(dict(model=model,dataset=dataset,task=task,assay=assay,
                                    cohort="shared",comparison_models="|".join(sorted(eligible)),
                                    **measure(groups_by_model[model][key],shared)))
    if not summary:
        raise ValueError("No observations and models to evaluate")
    write_csv(output, tuple(summary[0]), summary)
