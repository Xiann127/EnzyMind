"""Evaluate aligned A/B observations. Experimental groups are local to each panel."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from . import MODELS
def evaluate(frame, common=False):
    rows = []
    for ds, part in frame.groupby('dataset_id'):
        for column in ['label_binary','label_continuous']:
            binary = column == 'label_binary'
            valid = part.dropna(subset=[column]).copy()
            if valid.empty:
                continue
            valid['task'] = valid.subtask if ds in ('A13','A15') else ('二分类' if binary else '连续或等级')
            for task, group in valid.groupby('task'):
                models = MODELS
                if common:
                    models = [m for m in MODELS if group[m].nunique() > 1 and (ds,m)!=('B04','EnzymeCAGE')]
                    group = group.dropna(subset=models)
                    if len(models)<2:
                        continue
                for model in models:
                    data = group.dropna(subset=[model])
                    y, score = data[column], data[model]
                    row = dict(dataset=ds,model=model,task=task,metric='AUROC' if binary else 'SCC',
                               total=len(group),n=len(data),proteins=data.sequence_hash.nunique(),
                               positives=int(y.sum()) if binary else None)
                    if ds=='B04':
                        row['metric'] = '宏SCC'
                    if data.empty:
                        row['status'] = '无匹配预测'
                    elif y.nunique()<2:
                        row['status'] = '标签单一'
                    elif score.nunique()<2:
                        row['status'] = '分数恒定'
                    elif binary:
                        assert set(y.unique()) <= {0,1}
                        row.update(status='已评',value=roc_auc_score(y,score),AP=average_precision_score(y,score))
                    elif ds=='B04':
                        if common:
                            data = data.groupby('group').filter(lambda g: g[models].nunique().min()>1)
                        groups = data.groupby('group')
                        values = [g[column].corr(g[model],method='spearman') for _,g in groups
                                  if len(g)>=5 and g[column].nunique()>1 and g[model].nunique()>1]
                        eligible = groups.filter(lambda g: len(g)>=5 and g[column].nunique()>1 and g[model].nunique()>1)
                        row.update(metric='宏SCC',groups=len(values),n=len(eligible),proteins=eligible.sequence_hash.nunique(),
                                   status='已评' if values else '无有效实验组',value=np.mean(values) if values else None)
                    else:
                        row.update(status='已评',value=y.corr(score,method='spearman'))
                    rows.append(row)
    return pd.DataFrame(rows)


