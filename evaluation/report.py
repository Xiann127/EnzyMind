"""Combine recomputed scores and separately labelled archived endpoints."""
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from . import MODELS

ROOT = Path(__file__).resolve().parents[1]/'results'
OUT = ROOT/'summary'
SETS = [f'A{i:02}' for i in range(16)] + [f'B{i:02}' for i in range(1,5)] + ['D01','D02','D03','D04']


def archive():
    for file in sorted((ROOT/'native').glob('*.csv')):
        for r in pd.read_csv(file).to_dict('records'):
            if not r['eval_category'].startswith('NATIVE'):
                continue
            for field in ['R2','PCC','MAE','RMSE','SCC','AUROC','AP','R2_mean','MAE_mean','top1_sr_mean','top10_dcg_mean']:
                if pd.notna(r.get(field)):
                    yield [r.get('model','EnzymeCAGE'),r['dataset_id'],r['task'],r['eval_category'],
                           field,r[field],r.get('n_samples',r.get('scored_records')),r.get('raw_records'),file.name]


def report():
    records = list(archive())
    lines = defaultdict(list)
    def add(m,ds,task,kind,field,value,n,total,file):
        records.append([m,ds,task,kind,field,value,n,total,file])
    def fmt(x):
        return f'{x:.3f}' if pd.notna(x) else '不可计算'
    for r in pd.read_csv(OUT/'ab.csv').itertuples():
        if r.status!='已评':
            continue
        kind = 'Auxiliary'
        note = ''
        if (r.model=='DEKP' and r.dataset in ['A01','A05','A06','A08','A09','A10','B04']):
            note = '参考结构 · '
        if r.dataset=='B04' and r.model=='EnzymeCAGE':
            note = '亲本单组，4 条缺共反应物 · '
        if r.dataset in ('A08','A13') and r.model in ('EnzymeCAGE','DEKP') and not note:
            note = '含预测结构 · '
        if r.dataset=='A13' and r.model=='EZSpecificity' and r.n<r.total:
            note = '部分结果，仍在补测 · '
        if note:
            kind = 'Exploratory'
        prefix = r.task.split('_')[1]+' ' if r.dataset in ('A13','A15') else ''
        value = f'{r.metric} {fmt(r.value)}'
        add(r.model,r.dataset,r.task,kind,r.metric,r.value,r.n,r.total,'ab.csv')
        if pd.notna(r.AP):
            value += f' / AP {fmt(r.AP)}'
            add(r.model,r.dataset,r.task,kind,'AP',r.AP,r.n,r.total,'ab.csv')
        lines[r.model,r.dataset].append(f'{note}{prefix}{value} ({r.n}/{r.total})')
    for r in pd.read_csv(OUT/'paired.csv').itertuples():
        scope = '共同' if r.protocol=='fixed' else '结构子集'
        task = r.split+'/'+r.protocol
        name = {'enzyme_similarity':'酶','reaction_similarity':'反应','time':'时间'}[r.split]
        lines[r.model,'D01'].append(f'{scope}·{name} 胜率 {fmt(r.win_rate)} ({r.paired}/{r.comparisons})')
        for k in ['win_rate','macro_win_rate']:
            macro = k.startswith('macro')
            add(r.model,'D01',task,'Auxiliary',k,getattr(r,k),r.queries if macro else r.paired,
                None if macro else r.comparisons,'paired.csv')
    for r in pd.read_csv(OUT/'binary.csv').itertuples():
        ds = 'D04' if r.panel=='D04' else 'D02'
        direct = (ds=='D02' and r.model in ('EzHit','EnzymeCAGE')) or (
            ds=='D04' and r.model=='EZSpecificity')
        kind = 'Exploratory' if r.model in ['NetSolP','TmProt'] else 'Auxiliary'
        if direct:
            kind = 'NATIVE_BINARY'
        tag = '行' if r.unit=='row' else '对'
        value = f'AUROC {fmt(r.auroc)} / AP {fmt(r.ap)}' if pd.notna(r.auroc) else ('单一类别' if r.n else '无匹配')
        if r.scope=='all':
            prefix = '原生 ' if direct else ''
            lines[r.model,ds].append(f'{prefix}{r.panel} {value} ({r.n}/{r.total} {tag})')
        for k in ['auroc','ap']:
            add(r.model,ds,'/'.join([r.panel,r.unit,r.scope]),kind,k,getattr(r,k),r.n,r.total,'binary.csv')
    for r in pd.read_csv(OUT/'retrieval.csv').itertuples():
        for k in ['hit1','hit5','hit10','mrr']:
            add(r.model,'D03',r.ranking+'/'+r.scope,'Baseline' if r.ranking=='author' else 'Auxiliary',
                k,getattr(r,k),r.n,335,'retrieval.csv')
        if r.ranking=='model' and r.scope in ('all','gold_scored'):
            scope = '全查询' if r.scope=='all' else '真值获分'
            lines[r.model,'D03'].append(f'{scope} Hit@10 {fmt(r.hit10)} / MRR {fmt(r.mrr)} (n={r.n})')
    for file in ['nonoverlap','terpene_reactions']:
        info = json.loads((ROOT/'benchmark2'/f'{file}.json').read_text())
        if file=='terpene_reactions':
            info={'terpene':info}
        for panel,v in info.items():
            for k in ['auroc','ap']:
                add('DEKP','D04' if panel=='d04_random0' else 'D02',panel+'/'+file,'Auxiliary',
                    k,v[k],v['n_scored'],v['n_raw'],file+'.json')
    lines['DEKP','D02'].append('另见完整反应口径 · terpene_reactions')
    lines['EZSpecificity','D02'].append('含训练/验证重叠，排除后见 binary')
    gap = pd.read_csv(ROOT/'benchmark1/gaps.csv')
    for r in gap.itertuples():
        if lines[r.model,r.dataset]:
            raise ValueError('Inconsistent gap')
        lines[r.model,r.dataset].append(r.category+' · '+r.reason.split('，详见')[0].split('，结构、')[0])
    metrics = pd.DataFrame(records,columns=['model','dataset','task','type','metric','value','n','total','source'])
    metrics.to_csv(OUT/'all_metrics.csv',index=False)
    book = Workbook()
    sheet = book.active
    sheet.title='测评结果矩阵'
    tasks = dict(zip(MODELS,['反应特异性','反应特异性','底物特异性','催化活性','催化活性','催化活性','催化活性','热稳定性','可溶表达']))
    native = metrics[metrics.type.str.startswith('NATIVE')]
    for r in native.itertuples():
        if r.metric not in ('R2','R2_mean','top1_sr_mean','AUROC'):
            continue
        if r.dataset=='B03' and not r.task.endswith('context_dedup'):
            continue
        if r.dataset=='B02' and r.model=='NetSolP':
            lines[r.model,r.dataset][0] = '原生 · 部分标签 ' + lines[r.model,r.dataset][0]
            continue
        task = r.task.replace('native_','').replace('_context_dedup','').replace('tm_all_rows','Tm').replace('kcat_km','kcat/Km')
        name = 'Top1 SR' if r.metric=='top1_sr_mean' else '平均 R²' if r.metric=='R2_mean' else 'R²'
        count = f' (n={int(r.n)})' if pd.notna(r.n) else ' (5 seeds)'
        lines[r.model,r.dataset].insert(0,f'原生 {task} {name} {r.value:.3f}{count}')
    sheet.append(['模型','任务',*SETS])
    for model in MODELS:
        row = ['\n'.join(lines[model,ds]) for ds in SETS]
        assert all(row)
        sheet.append([model,tasks[model],*row])
    for name,table in [('新增计分行',pd.read_csv(ROOT/'benchmark1/changes.csv')),('缺项',gap),('全部指标',metrics),*[(k,pd.read_csv(OUT/(k+'.csv'))) for k in
                      ['ab','ab_common','paired','binary','retrieval']]]:
        page=book.create_sheet(name)
        page.append(list(table))
        for row in table.astype(object).where(table.notna(),None).itertuples(index=False,name=None):
            page.append(row)
    page=book.create_sheet('说明')
    for row in [('项目','阶段性汇总。队列未结束，数据范围以本次快照为准。'),
                ('原生指标','全部指标中 NATIVE 开头的记录来自原始报告。保留去重及全量口径。CatPred kcat 只含 9 个种子，结果为初步值。'),
                ('A/B','主表中原生指标单列，B03 原生取去重口径。其他分数按辅助或探索口径解读。A13 的单底物代理不适用 overview。B04 按实验内 SCC 等权平均，至少 5 条。'),
                ('结构说明','A08 构建体身份未独立核验，A13 含标签序列。结构预测用于探索性补测。新增计分行按观测视图计数，同一模型输入可能映射多行。'),
                ('D01','未注释对照并非实验阴性。共同对照与结构可用子集独立报告，平局计半分。'),
                ('D02 / D04','按行或唯一配对计分。TmProt 和 NetSolP 为跨任务探索。单一类别不计 AUROC 或 AP。'),
                ('D03','全查询含缺失真值的零分。TmProt 和 NetSolP 沿用历史共同子集的逐查询结果。')]:
        page.append(row)
    for page in book:
        page.freeze_panes='C2' if page==sheet else 'B2'
        if page!=sheet: page.auto_filter.ref=page.dimensions
        for i,col in enumerate(page.columns,1):
            width=max(len(str(c.value or '')) for c in col)
            page.column_dimensions[get_column_letter(i)].width=52 if page==sheet and i>2 else min(85,max(17,width*1.6))
        for i,row in enumerate(page.rows,1):
            page.row_dimensions[i].height=28 if i==1 else (210 if page==sheet else 42)
            for c in row:
                c.alignment=Alignment(vertical='center',wrap_text=True)
                c.font=Font(name='Microsoft YaHei',size=10,bold=i==1,color='FFFFFF' if i==1 else '153753')
                color='163C5D' if i==1 else ('EAF3F8' if i%2==0 else 'F8FBFD')
                if page==sheet and i>1 and c.column>2:
                    color='E2F3E9' if '原生 ' in c.value else 'E6F1FC'
                    if '(' not in c.value or '仍在补测' in c.value:color='FFF0D2'
                c.fill=PatternFill('solid',fgColor=color)
    book.save(OUT/'EnzyMind_snapshot.xlsx')


if __name__=='__main__':
    report()
