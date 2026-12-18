"""Read the training and held-out legacy workbooks from the release."""

import re
from .sources import observation, place


def cypstrate(root, dataset, references):
    try:
        import xlrd
    except ImportError:
        raise RuntimeError("Install xlrd to read the two original A14 .xls workbooks") from None

    directory = place(root, dataset) / "author_supplement"
    for book_number, split in ((1, "test"), (2, "train")):
        path = directory / f"Supplementary Material-{book_number}.xls"
        book = xlrd.open_workbook(path, on_demand=True)
        for sheet in book.sheets():
            enzyme = "CYP" + re.sub(r"\s+(train|test)$", "", sheet.name, flags=re.I).strip()
            header = [str(cell).strip() for cell in sheet.row_values(0)]
            substrate = next(i for i, cell in enumerate(header) if cell.upper() == "SMILES")
            label = next(i for i, cell in enumerate(header) if cell.lower().startswith("substrate of"))
            for i in range(1, sheet.nrows):
                cells = sheet.row_values(i)
                if not any(str(value).strip() for value in cells):
                    continue
                raw = cells[label]
                try:
                    value = float(raw)
                except (ValueError, TypeError):
                    value = {"yes":1, "no":0, "true":1, "false":0}.get(str(raw).strip().lower())
                yield observation(dataset, path.relative_to(root).as_posix(), f"{sheet.name}!{i+1}",
                                  "substrate_status", assay=enzyme, enzyme=enzyme,
                                  sequence=references.get(enzyme, ""), substrate=cells[substrate],
                                  kind="binary", raw=raw, value=value, split=split)
        book.release_resources()
