"""Verify snapshot integrity and check the published summary against an independent rerun."""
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
    for path in [source,run.OUT]:
        book=openpyxl.load_workbook(path/'EnzyMind_snapshot.xlsx',read_only=True)
        matrix=list(book.active.values)
        assert len(matrix)==10 and all(len(row)==26 and all(row) for row in matrix)
        book.close()
print('Verified snapshot files, adapters, metrics and 216 matrix cells.')
