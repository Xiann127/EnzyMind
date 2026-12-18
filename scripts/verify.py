"""Verify snapshot integrity and check the published summary against an independent rerun."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import openpyxl
import pandas as pd

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from evaluation import MODELS,run,report

for line in (root/'SHA256SUMS').read_text().splitlines():
    checksum,path=line.split('  ',1)
    if hashlib.sha256((root/path).read_bytes()).hexdigest()!=checksum:
        raise ValueError(path)
with (root/'docs/source_map.csv').open(encoding='utf-8') as stream:
    for row in csv.DictReader(stream):
        if hashlib.sha256((root/row['module']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(row['module'])

for directory in ('models','evaluation','scripts'):
    for path in (root/directory).rglob('*.py'):
        compile(path.read_text(),str(path),'exec')
for model in MODELS:
    for mode in ['ab','d','prepared','author']:
        subprocess.run([sys.executable,root/'models'/f'{model.lower()}.py','--dry-run',mode],
                       stdout=subprocess.DEVNULL,check=True)
with tempfile.TemporaryDirectory() as temp:
    source=run.OUT
    run.OUT=report.OUT=Path(temp)
    run.main()
    report.report()
    for output in run.OUT.glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(output),pd.read_csv(source/output.name),
                                      check_exact=False,rtol=1e-10,atol=1e-10)
    matrices = []
    for path in [source,run.OUT]:
        book=openpyxl.load_workbook(path/'EnzyMind_snapshot.xlsx',read_only=True)
        matrix=list(book.active.values)
        assert len(matrix)==10 and all(len(row)==26 and all(row) for row in matrix)
        matrices.append(matrix)
        book.close()
    if matrices[0] != matrices[1]:
        raise ValueError('Recomputed matrix differs from the saved report')

book = openpyxl.load_workbook(root/'docs/测评结果矩阵（最终）.xlsx',read_only=True)
sheet = book.active
header = list(next(sheet.values))
assert header == list(matrix[0])
cells = {(row[0],ds): value for row in list(sheet.values)[1:10]
         for ds,value in zip(header[2:],row[2:])}
assert len(cells)==216 and all(cells.values())
for row in pd.read_csv(source/'ab.csv').itertuples():
    if row.status=='已评' and f'{row.value:.3f}' not in cells[row.model,row.dataset]:
        raise ValueError(f'Stale A/B value: {row.model} {row.dataset} {row.metric}')
for row in pd.read_csv(source/'binary.csv').itertuples():
    ds='D04' if row.panel=='D04' else 'D02'
    if row.scope=='all' and pd.notna(row.auroc):
        for value in (row.auroc,row.ap):
            if f'{value:.3f}' not in cells[row.model,ds]:
                raise ValueError(f'Stale binary value: {row.model} {row.panel}')
for row in pd.read_csv(source/'paired.csv').itertuples():
    if row.paired and f'{row.win_rate:.1%}' not in cells[row.model,'D01']:
        raise ValueError(f'Stale D01 value: {row.model} {row.split}')
for row in pd.read_csv(source/'retrieval.csv').itertuples():
    if row.ranking=='model' and row.scope in ('all','gold_scored'):
        if any(f'{v:.3f}' not in cells[row.model,'D03'] for v in (row.hit10,row.mrr)):
            raise ValueError(f'Stale D03 value: {row.model} {row.scope}')
book.close()
print('Verified snapshot files, adapters, metrics and 216 matrix cells.')
