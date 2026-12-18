"""File formats shared by preparation, inference and evaluation."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

OBSERVATION_FIELDS = (
    "observation_id", "dataset", "task", "assay", "query", "source", "locator",
    "enzyme", "sequence", "substrate", "reaction", "reference_substrate",
    "label_type", "label", "raw_label", "unit", "raw_unit", "direction", "split",
)
SCORE_FIELDS = ("prediction_id", "status", "value", "reason")


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def records(path, delimiter=",", comments=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        lines = (line for line in stream if not line.startswith("#") and line.strip()) if comments else stream
        yield from csv.DictReader(lines, delimiter=delimiter)


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    count = 0
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    temp.replace(path)
    return count


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    encoder = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            encoder.update(block)
    return encoder.hexdigest()


def first_worksheet(path):
    """Read raw cached cell values from sheet1 in the uploaded simple XLSX files."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        strings = []
        if "xl/sharedStrings.xml" in names:
            tree = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in node.findall(".//{*}t")) for node in tree]
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ElementTree.iterparse(stream, events=("end",)):
                if row.tag.endswith("}row"):
                    cells = {}
                    for cell in row.findall("{*}c"):
                        column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                        value = cell.findtext("{*}v") or ""
                        if cell.get("t") == "s":
                            value = strings[int(value)]
                        elif cell.get("t") == "inlineStr":
                            value = "".join(t.text or "" for t in cell.findall(".//{*}t"))
                        cells[column] = value
                    yield row.get("r"), cells
                    row.clear()


def worksheet_records(path):
    rows = first_worksheet(path)
    _, headers = next(rows)
    for row_number, row in rows:
        yield row_number, {name: row.get(column, "") for column, name in headers.items() if name}
