from pathlib import Path
import csv,json
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill,Border,Side
from openpyxl.cell.rich_text import CellRichText,TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.pagebreak import Break

from . import MODELS
from .report import SETS
root=Path(__file__).resolve().parents[1]
base=root/'results'
ab=base/'benchmark1'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
metrics=read(base/'summary/ab.csv')
gaps={(r['model'],r['dataset']):r for r in read(ab/'gaps.csv')}
native=[r for r in read(base/'summary/all_metrics.csv') if r['type'].startswith('NATIVE')]
paired,binary,rank=[read(base/'summary'/f'{s}.csv') for s in ['paired','binary','retrieval']]
head=['模型','任务',*SETS]
tasks=dict(zip(MODELS,['反应特异性','反应特异性','底物特异性','催化活性','催化活性','催化活性','催化活性','热稳定性','可溶表达']))
assert len(tasks)==9 and len(head)==26
kin={'DLKcat','DEKP','UniKP','CatPred'}
seq={'TmProt','NetSolP'}
rx={'EnzymeCAGE','EzHit'}
def f(x):return f'{float(x):.3f}'
def n(x):return f'{int(float(x)):,}'
def why(m,d):
    target={'B01':'实测水解活性','B03':'实测 kcat','B04':'同组产率或总转化数','A15':'各 CYP 的反应性','A14':'底物标签','D04':'作者标注的配对结果','D02':'反应活性'}.get(d,'实验活性')
    pred={'TmProt':'预测熔点','NetSolP':'可溶表达概率','EZSpecificity':'底物匹配分','EnzymeCAGE':'反应匹配分','EzHit':'反应匹配分'}.get(m,'预测 kcat')
    if d=='D01':return f'同一反应下，若{pred}有筛选价值，已知酶应更常排在对照之前。'
    if d=='D04' and m in rx:return '反应包含底物信息，可检验反应匹配分能否区分已标注的酶–底物配对。'
    if d=='D03':return f'用{pred}重排候选，检验已知酶能否排得更靠前。'
    if m in seq:
        if d=='B02':return '检验预测熔点较高的蛋白是否更常被标注为可溶表达。'
        if d=='B03':return f'用{pred}检验蛋白性质与实测 kcat 是否相关，不能据此估算 kcat。'
        factor='稳定性可能影响活性保持' if m=='TmProt' else '可溶表达可能影响有效酶量'
        return f'{factor}。检验{pred}与{target}的关联，仅比较酶间差异。'
    if m in kin:
        if d=='B03':return '用全量记录检验预测与实测 kcat 的排序是否一致。'
        return f'kcat 表示催化周转快慢，检验其预测排序与{target}是否一致。'
    if d=='B03':return '检验模型认为更匹配的底物是否对应更高的实测 kcat。'
    return f'用{pred}衡量酶与底物的适配程度，检验高分是否对应较高的{target}。'
def native_lines(m,d):
    data={}
    for r in native:
        if r['model']!=m or r['dataset']!=d:continue
        t=r['task']
        if d=='B03' and not t.endswith('context_dedup'):continue
        data.setdefault(t,{}).update({r['metric']:f(r['value']),'n':r['n']})
    lines=[]
    for t,a in data.items():
        if m=='EnzymeCAGE':lines.append(f"Top1 SR {a['top1_sr_mean']}   DCG@10 {a['top10_dcg_mean']}（5 种子均值）")
        elif m=='NetSolP':lines.append(f"AUROC {a['AUROC']}   AP {a['AP']}\n有明确标签 93/146，含筛选后的阴性样本")
        else:
            name={'native_tm_all_rows':'Tm','native_kcat':'kcat','native_km':'Km','native_kcat_km':'kcat/Km','native_kcat_diagnostic':'kcat 诊断'}[t.replace('_context_dedup','')]
            score=f"R² {a['R2_mean']}   MAE {a['MAE_mean']}" if m=='CatPred' else f"R² {a['R2']}   PCC {a['PCC']}"
            lines.append(f"{name}   {score}   n={n(a['n'])}")
            if m=='TmProt':lines.append(f"MAE {a['MAE']} °C")
    if m=='CatPred' and lines:lines.append('kcat 为 9 个种子初步均值'+('，Km 为 10 个种子均值' if d=='B03' else ''))
    return lines
def ab_lines(m,d):
    scores=[r for r in metrics if r['model']==m and r['dataset']==d and r['status']=='已评']
    if d=='B02' and m=='NetSolP':return [],[]
    groups={}; notes=[]
    for r in scores:
        t=r['task']
        tag={'amine':'胺','carbonyl':'羰基','overview':'总览'}.get(t.split('_')[1],'') if d=='A13' else t.split('_')[-1] if d=='A15' else ''
        key=(tag,r['n'],r['total'])
        val=r['metric']+' '+f(r['value'])
        if r['AP']:val+='   AP '+f(r['AP'])
        if r['groups']:val+='（'+n(r['groups'])+' 组）'
        groups.setdefault(key,[]).append(val)
    lines=[]
    for (tag,count,total),vals in groups.items():
        if d=='A13':
            lines.extend([tag+'   '+vals[0], '   '+vals[1]+'    '+n(count)+'/'+n(total)])
        else:lines.append((tag+'   ' if tag else '')+'   '.join(vals)+'\n'+n(count)+'/'+n(total))
    if d=='A07':notes.append('二分类标签全为阳性，只能比较活性排序。')
    if d=='A13' and m in kin|{'EZSpecificity'}:notes.append('总览含双底物，无法指定单一受测底物。')
    if d=='A13' and m=='CatPred':notes.append('仅使用种子 0。')
    if d=='A13' and m=='EZSpecificity' and any(int(r['n'])<int(r['total']) for r in scores):notes.append('部分结果，新增结构仍在补测。')
    if d=='A15' and m=='DEKP':notes.append('CYP2J2 未匹配到有效预测，仅报 CYP3A4。')
    if m=='DEKP' and d in ('A01','A05','A06','A08','A09','A10','B04'):notes.append('采用参考结构，可能与实测序列有差异。')
    if m=='DEKP' and d in ('A05','A06'):notes.append('仅覆盖一种酶，无法区分卤盐条件。')
    if d=='A08' and m=='EnzymeCAGE':notes.append('采用预测结构，构建体身份未独立核实。')
    if d=='A13' and m in ('EnzymeCAGE','DEKP'):notes.append('含带标签序列的预测结构。')
    if d=='B04' and m=='EnzymeCAGE':notes.append('仅亲本 1 组，5 条中有 4 条缺共反应物。')
    return lines,notes
def d_lines(m,d):
    lines=[];notes=[]
    if d=='D01':
        for protocol,title in [('fixed','共同对照'),('matched','结构子集对照')]:
            rows=[r for r in paired if r['model']==m and r['protocol']==protocol]
            if not rows:continue
            if not any(int(r['paired']) for r in rows):
                lines.append(title+'无法计分，正例与对照没有同时获分。');continue
            lines.append(title+' · 配对胜率')
            for r in rows:
                split={'enzyme_similarity':'酶相似性','reaction_similarity':'反应相似性','time':'时间'}[r['split']]
                lines.append(f"{split}   {float(r['win_rate']):.1%}   {n(r['paired'])}/{n(r['comparisons'])}" if r['paired']!='0' else split+' 无完整配对')
        notes.append('未注释对照未经实验确认，平局计半分。')
    elif d=='D03':
        for r in rank:
            if r['model']==m and r['ranking']=='model' and r['scope']!='gold_scored_with_competitors':
                title='全查询' if r['scope']=='all' else '真值获分'
                lines.append(f"{title}   Hit@10 {f(r['hit10'])}   MRR {f(r['mrr'])}   n={r['n']}")
        notes.append('全查询中，已知酶未获分的查询记零。')
    else:
        for r in binary:
            if r['model']!=m or r['scope']!='all' or (r['panel']=='D04')!=(d=='D04'):continue
            p={'enzyme405':'E405','p450':'P450','phosphatase':'磷酸酶','terpene':'萜烯','D04':'随机划分 0'}[r['panel']]
            score=f"AUROC {f(r['auroc'])}   AP {f(r['ap'])}" if r['auroc'] else '仅阴性，无法计算 AUROC/AP'
            unit='对' if r['unit']=='pair' else '行'
            lines.append(f"{p}   {score}\n   {n(r['n'])}/{n(r['total'])} {unit}")
        if m=='EZSpecificity' and d=='D02':notes.append('含训练或验证重叠。磷酸酶仅有 1 个阴性。')
        if m=='DEKP' and d=='D02':
            x=json.loads((base/'benchmark2/terpene_reactions.json').read_text())
            notes.append(f"萜烯另按完整反应计分，AUROC {f(x['auroc'])}，AP {f(x['ap'])}（{n(x['n_scored'])}/{n(x['n_raw'])}）。")
    return lines,notes
def main():
    w=Workbook();s=w.active;s.title='测评结果矩阵';s.freeze_panes='C2';s.sheet_view.showGridLines=False;s.sheet_view.zoomScale=80
    palette={'原生':'087456','辅助':'165D96','待测':'A35B0A','缺项':'605D6B','提示':'89511A'}
    fills={'原生':'E4F6EE','辅助':'EBF4FD','待测':'FFF1D6','缺项':'F2F2F6'}
    def block(txt,col,bold=False):
        return TextBlock(InlineFont(rFont='Microsoft YaHei',sz=11,b=bold,color='FF'+col),txt)
    def put(i,j,value,bg,fg='15354E',bold=False,center=False):
        c=s.cell(i,j,value)
        c.fill=PatternFill('solid',fgColor=bg)
        c.font=Font(name='Microsoft YaHei',size=11,bold=bold,color=fg)
        c.alignment=Alignment(horizontal='center' if center else 'left',vertical='center',wrap_text=True,indent=0 if center else 1)
        edge=Side(style='thin',color='CFDFEA')
        c.border=Border(bottom=edge,right=edge)
    for j,h in enumerate(head,1):
        s.column_dimensions[get_column_letter(j)].width={1:20,2:16,16:58,23:54,24:54}.get(j,47)
        put(1,j,h,'133B57' if j<19 else '175B69' if j<23 else '334F80','FFFFFF',True,True)
    s.row_dimensions[1].height=31
    counts=Counter()
    for i,(m,task) in enumerate(tasks.items(),2):
        put(i,1,m,'DDEAF3',bold=True,center=True);put(i,2,task,'EAF1F7',center=True)
        maxlines=0
        for j,d in enumerate(head[2:],3):
            rich=CellRichText()
            def add(k,label,txt):
                if rich:rich.append('\n')
                rich.append(block(label+'\n',palette[k],True));rich.append(block(txt,'20384C'))
            if (m,d) in gaps:
                g=gaps[m,d];kind='待测' if g['category']=='补测队列' else '缺项'
                reason=g['reason'].replace('V4 标为反应歧义，','产物存在多种可能，').replace('V4 kcat','现有 kcat')
                if kind=='待测':
                    reason={'A02':'两批酶–底物配对尚未完成对接及评分。','A08':'蛋白结构已生成，酶–底物复合物仍在对接。','A05':'已有预测结构，复合物对接尚未完成。','A06':'需等待前一批对接完成后才能评分。','B01':'目标序列已核验，仍需生成结构和复合物。'}.get(d,'正在排队，需先完成酶–底物复合物对接才能评分。')
                if d=='A12':reason='只有已观察到的反应，缺少阴性对照和定量标签，无法评价分类或排序。'
                add(kind,'待补测' if kind=='待测' else '无法测评',reason)
            else:
                nat=native_lines(m,d)
                vals,notes=d_lines(m,d) if d.startswith('D') else ab_lines(m,d)
                if (d=='D02' and m in rx) or (d=='D04' and m=='EZSpecificity'):
                    nat,vals=vals,[]
                kind='原生' if nat else '辅助'
                if nat:add('原生','原生指标'+(' · 去重' if d=='B03' else ''),'\n'.join(nat))
                if vals:
                    explore=m in seq or any('结构' in t or '亲本' in t for t in notes)
                    add('辅助','辅助指标'+(' · 探索性' if explore else ''),'\n'.join(vals))
                    rich.append(block('\n'+why(m,d),'245C83'))
                if notes:rich.append(block('\n'+'\n'.join(notes),palette['提示']))
            counts[kind]+=1
            text=str(rich)
            assert text and 'nan' not in text
            import math,unicodedata
            width=s.column_dimensions[get_column_letter(j)].width-6
            maxlines=max(maxlines,sum(max(1,math.ceil(sum(2.15 if unicodedata.east_asian_width(c) in 'WFA' else 1.13 for c in line)/width)) for line in text.splitlines()))
            put(i,j,rich,fills[kind])
        s.row_dimensions[i].height=min(400,18*maxlines+16)
    stamp=(ab/'snapshot.txt').read_text().strip()
    for i,(key,txt) in enumerate([('汇总时间',stamp+'（新加坡时间）  ·  仅收录已核验的评分。EZSpecificity 仍有部分批次在运行。'),('读表','绿色含原生指标，蓝色仅有辅助指标，黄色待补测，灰色为现有数据无法测评。颜色不代表表现高低。'),('样本数','样本数按「有效数 / 可评总数」列出。不同模型样本范围可能不同。'),('辅助分类','AUROC 和 AP 衡量已标注阳性是否排在前面。AP 受阳性比例影响，不同面板的数值不宜直接比较。'),('辅助排序','SCC 衡量预测排序与实测排序的一致性。B04 先在各实验内计分，再等权平均，每组至少 5 条且两侧均需有变化。'),('辅助检索','Hit@10 为已知酶排入前十的比例，MRR 为排名倒数的平均值。序列模型无法区分同一酶的不同底物。')],12):
        s.merge_cells(start_row=i,start_column=1,end_row=i,end_column=2)
        s.merge_cells(start_row=i,start_column=3,end_row=i,end_column=5)
        put(i,1,key,'DDEAF3',bold=True,center=True);put(i,3,txt,'F0F6FA');s.row_dimensions[i].height=40
    s.print_title_cols='A:B';s.print_title_rows='1:1';s.print_area='A1:Z17';s.page_setup.orientation='landscape';s.page_setup.paperSize=s.PAPERSIZE_A3;s.page_setup.scale=49
    for j in [6,10,14,18,22]:s.col_breaks.append(Break(id=j))
    dest=root/'work/EnzLoop_测评结果矩阵_教师版.xlsx'
    dest.parent.mkdir(exist_ok=True)
    w.save(dest)
    v=load_workbook(dest,rich_text=True)
    assert len(v.sheetnames)==1 and all(v.active.cell(i,j).value for i in range(2,11) for j in range(1,27))
    print(counts,stamp,dest)

if __name__ == "__main__":
    main()
