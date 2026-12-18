"""Recompute the four D protocols from frozen sample-level results."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from . import MODELS


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def paired(folder):
    for model in MODELS:
        frame = read(folder/f'D01_{model}.csv.gz')
        for (protocol, split), g in frame.groupby(['protocol','split']):
            valid = g.dropna(subset=['positive_score','control_score'])
            a, b = valid.positive_score, valid.control_score
            win = (a>b).astype(float) + (a==b)*0.5
            yield dict(model=model, split=split, protocol=protocol, comparisons=len(g),
                       positive_scored=g.positive_score.count(), control_scored=g.control_score.count(),
                       paired=len(win), wins=(a>b).sum(), ties=(a==b).sum(), losses=(a<b).sum(),
                       queries=valid['query'].nunique(), win_rate=win.mean(),
                       macro_win_rate=win.groupby(valid['query']).mean().mean())


def binary(folder):
    for file in sorted(folder.glob('D02_*.csv.gz')) + [folder/'D04.csv.gz']:
        panel = file.name.split('.')[0].removeprefix('D02_')
        frame = read(file).set_index('prediction_key',verify_integrity=True)
        if not frame.label.isin([0,1]).all():
            raise ValueError(file)
        for model in MODELS:
            by_pair = model in ('DLKcat','CatPred','UniKP','DEKP') or (
                panel!='D04' and model=='EZSpecificity')
            scopes = ['all']
            if model=='EZSpecificity' and panel!='D04':
                scopes.append('outside_indexed_train_val')
            for scope in scopes:
                rows = frame[['label',model,'pair']].copy()
                if scope!='all':
                    rows.loc[frame.train_or_val.ne(0),model] = np.nan
                data = rows
                if by_pair:
                    grouped = rows.groupby('pair')
                    if grouped.label.nunique().gt(1).any() or grouped[model].nunique().gt(1).any():
                        raise ValueError((panel,model,'inconsistent projected pair'))
                    data = grouped.first()
                valid = data.dropna(subset=[model])
                y, score = valid.label, valid[model]
                ok = y.nunique()==2
                yield dict(model=model, panel=panel, scope=scope, unit='pair' if by_pair else 'row',
                           n_rows=len(rows), scored_rows=rows[model].count(), total=len(data),
                           n=len(y), positive=y.sum(), auroc=roc_auc_score(y,score) if ok else None,
                           ap=average_precision_score(y,score) if ok else None)


def ranks(group, field):
    """Expected reciprocal rank and top-k credit under uniform random tie breaking."""
    values = group[field]
    gold = values[group.gold].item()
    first, last = 1+int((values>gold).sum()), int((values>=gold).sum())
    positions = np.arange(first,last+1)
    return dict(n_candidates=len(values), mrr=np.mean(1/positions),
                **{f'hit{k}':np.mean(positions<=k) for k in [1,5,10]})


def retrieval(folder):
    frame = read(folder/'D03.csv.gz')
    sequence = read(folder/'D03_sequence.csv.gz')
    total = frame['query'].nunique()
    if total!=335 or frame.duplicated(['query','uid']).any():
        raise ValueError('Invalid D03 candidate set')
    for model in MODELS:
        for ranking in ['model','author']:
            if model in ('TmProt','NetSolP'):
                tag = model.lower() if ranking=='model' else 'author_score'
                data = sequence[sequence.model==tag]
            else:
                groups = frame.dropna(subset=[model]).groupby('query')
                field = model if ranking=='model' else 'author'
                data = pd.DataFrame([ranks(g,field) for _,g in groups if g.gold.any()],
                                    columns=['n_candidates','hit1','hit5','hit10','mrr'])
            competitive = data[data.n_candidates>1]
            for scope, n, rows in [('all',total,data),('gold_scored',len(data),data),
                                    ('gold_scored_with_competitors',len(competitive),competitive)]:
                yield dict(model=model, ranking=ranking, scope=scope, n=n,
                           **{k:rows[k].sum()/n if n else None for k in ['hit1','hit5','hit10','mrr']})
