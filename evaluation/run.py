"""Run from the repository root with python -m evaluation.run."""
from pathlib import Path
import pandas as pd
from . import ab, d

ROOT = Path(__file__).resolve().parents[1]/'results'
OUT = ROOT/'summary'


def main():
    OUT.mkdir(exist_ok=True)
    first, second = ROOT/'benchmark1', ROOT/'benchmark2'
    frame = pd.concat([d.read(p) for p in sorted(first.glob('*.csv.gz'))],ignore_index=True)
    if frame.duplicated(['dataset_id','sample_id','subtask']).any():
        raise ValueError('Duplicate sample identity')
    for name, data in [('ab',ab.evaluate(frame)),('ab_common',ab.evaluate(frame,True)),
                       ('paired',d.paired(second)),('binary',d.binary(second)),('retrieval',d.retrieval(second))]:
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)


if __name__=='__main__':
    main()
