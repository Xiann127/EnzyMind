#!/usr/bin/env python3
"""External EnzymeCAGE adapter. Run with the reproduced conda environment.
Input: prediction_key,UniprotID,sequence,CANO_RXN_SMILES. Natural enzymes only.
Structure inputs: exact-sequence AF/PDB files named UID.cif or UID.pdb;
optional AlphaFill transplant CIFs named UID_transplant.cif. No mutation fallback.
"""
import argparse, hashlib, json, os, pickle, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import torch
from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
ROOT=Path(str(MODELS_DIR / '02_EnzymeCAGE/source/EnzymeCAGE-HEAD'))
ENV=Path(str(ENVS_DIR / 'enzymecage'))
CACHE=Path(str(CACHE_DIR / ''))
SEEDS=range(40,45)
COLS=['prediction_key','UniprotID','sequence','CANO_RXN_SMILES']
HASHES=['80ff9be1f2f302f3ee444895687e0ab4187a6fad348df03a5c9814f06eb348ed','4e6bb2224317b5d3536763fa1cdb55d24980c9d773334ddf634a30b6a02ebeba','8ab2bb4bdbde2adff9949bf645daf4292cabe4095273b1022aadc7c292ef24c2','43a3523dfdef6d7ce4114035f93804f58ebff92777d9e190783a18f476187b2a','d118695430094c82655ca1b1991c93487b4cf38e92c1e28da272accb5de0630a']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def csv(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def run(args,cwd,log,env):
 print('RUN',*map(str,args),flush=True)
 with log.open('w') as f:
  p=subprocess.Popen(list(map(str,args)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in p.stdout: print(line,end='',flush=True); f.write(line)
  if p.wait(): raise RuntimeError(f'Native command failed: {log}')
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--input',type=Path,required=True); ap.add_argument('--workdir',type=Path,required=True)
 ap.add_argument('--structure-dir',type=Path); ap.add_argument('--alphafill-dir',type=Path)
 ap.add_argument('--preextracted-pocket-map',type=Path); ap.add_argument('--preextracted-pocket-root',type=Path); ap.add_argument('--preextracted-source-csv',type=Path,action='append'); ap.add_argument('--download-af2',action='store_true'); ap.add_argument('--seed',type=int,choices=SEEDS,action='append')
 ap.add_argument('--preflight',action='store_true'); ap.add_argument('--confirm-wildtype',action='store_true')
 ap.add_argument('--p2rank-home',type=Path,default=CACHE/'pretrained/p2rank_2.5.1')
 ap.add_argument('--config',type=Path,default=ROOT/'config/infer/Enzyme-405-local.yaml')
 a=ap.parse_args(); w=a.workdir.resolve(); seeds=a.seed or list(SEEDS)
 if bool(a.preextracted_pocket_map)!=bool(a.preextracted_pocket_root) or (a.preextracted_source_csv and not a.preextracted_pocket_root): raise ValueError('Preextracted reuse requires map and pocket root; optional source CSV(s)')
 if a.download_af2: raise ValueError('Full V4 protocol uses only verified staged structures; do not download in this run')
 if Path(sys.prefix).resolve()!=ENV.resolve(): raise RuntimeError('Activate reproduced enzymecage environment')
 if not a.confirm_wildtype: raise ValueError('Confirm upstream excluded mutants via --confirm-wildtype')
 d=csv(a.input); assert set(COLS)<=set(d), f'Missing columns {set(COLS)-set(d)}'
 if d.empty or d.prediction_key.duplicated().any() or any((d[c].str.strip()!=d[c]).any() or (d[c]=='').any() for c in COLS): raise ValueError('Invalid/duplicate input identity')
 if d.groupby('UniprotID').sequence.nunique().max()!=1: raise ValueError('One UID maps to multiple sequences')
 cfg=yaml.safe_load(a.config.read_text()); expected=dict(model='EnzymeCAGE',interaction_method='geo-enhanced-interaction',rxn_inner_interaction=True,pocket_inner_interaction=True,use_prods_info=False,use_structure=True,use_drfp=True,use_esm=True,esm_model='ESM-C_600M',batch_size=256,model_list=['epoch_19.pth'])
 for k,v in expected.items():
  if cfg.get(k)!=v: raise ValueError(f'Frozen config mismatch: {k}')
 ckpts={s:ROOT/f'checkpoints/pretrain/seed_{s}/epoch_19.pth' for s in seeds}
 for s,p in ckpts.items():
  if sha(p)!=HASHES[s-40]: raise ValueError(f'Checkpoint hash mismatch {p}')
 weight=CACHE/'pretrained/ESM-C-600M/data/weights/esmc_600m_2024_12_v0.pth'
 if sha(weight)!='8ef856e1a237ee3f995442df997a962e70057faadecf38fc0c8561bd3c2f4324': raise ValueError('ESMC hash mismatch')
 from importlib.metadata import version
 if version('esm')!='3.1.1': raise ValueError('Wrong ESM version')
 print('Input pairs',len(d),'UIDs',d.UniprotID.nunique(),'reactions',d.CANO_RXN_SMILES.nunique())
 if a.preflight: return
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 # Fresh directory only: prevents stale native feature reuse and interrupted aggregate files.
 w.mkdir(parents=True,exist_ok=False); logs=w/'logs'; logs.mkdir()
 env=os.environ.copy(); env.update(PYTHONPATH=str(ROOT),PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',HF_HOME=str(CACHE/'huggingface'),TORCH_HOME=str(CACHE/'torch'),XDG_CACHE_HOME=str(CACHE/'xdg'))
 py=sys.executable; u=d[['UniprotID','sequence']].drop_duplicates(); reasons={}; badrx={}
 from rdkit import Chem
 for uid,seq in u.itertuples(index=False):
  if uid.startswith('UNAVAILABLE_'): reasons[uid]='STRUCTURE_UNAVAILABLE_IN_FROZEN_MANIFEST'
  elif not re.fullmatch(r'[A-Za-z0-9_-]+',uid) or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+',seq) or len(seq)>1000: reasons[uid]='INVALID_UID_OR_SEQUENCE'
 for rx in d.CANO_RXN_SMILES.unique():
  parts=rx.split('>>')
  if len(parts)!=2 or any(not x or '*' in x or Chem.MolFromSmiles(x) is None for side in parts for x in side.split('.')): badrx[rx]='INVALID_OR_UNSUPPORTED_REACTION'
 valid=u[~u.UniprotID.isin(reasons)].copy(); valid.to_csv(w/'enzymes.csv',index=False)
 # Stage full structures, keeping exact original IDs.
 structures=w/'structures'; structures.mkdir()
 if a.download_af2:
  if any(valid.UniprotID.str.startswith('UNAVAILABLE_')): raise ValueError('Cannot download synthetic unavailable IDs')
  run([py,ROOT/'feature/download_af2_structures.py','--data_path',w/'enzymes.csv','--n_process','4'],w,logs/'download.log',env)
  # The previously reproduced downloader writes af2_structures beside its input.
 for uid,seq in valid.itertuples(index=False):
  for folder in [a.structure_dir,w/'af2_structures']:
   if folder is None: continue
   matches=[folder/f'{uid}{ext}' for ext in ('.cif','.pdb') if (folder/f'{uid}{ext}').is_file()]
   if matches: shutil.copy2(matches[0],structures/matches[0].name); break
 sys.path.insert(0,str(ROOT/'scripts')); from mining_utils import get_structure_sequence_and_gvp_residues
 def exact(p,seq):
  try: return get_structure_sequence_and_gvp_residues(str(p))[0]==seq
  except Exception: return False
 # AlphaFill is supplied as actual transplant CIFs, not fabricated from bare structures.
 pocket=w/'pockets'; (pocket/'pocket').mkdir(parents=True); provenance=[]; alpha=w/'alphafill'; alpha.mkdir()
 for uid,seq in valid.itertuples(index=False):
  if a.alphafill_dir:
   p=a.alphafill_dir/f'{uid}_transplant.cif'
   if p.is_file() and exact(p,seq): shutil.copy2(p,alpha/p.name)
 alpha_script="from main import get_pocket_info_batch; import sys; get_pocket_info_batch(sys.argv[1],sys.argv[2],sys.argv[3])"
 if list(alpha.glob('*.cif')):
  run([py,'-c',alpha_script,alpha,w/'alpha_info.csv',pocket/'pocket'],ROOT/'feature',logs/'alphafill.log',dict(env,PYTHONPATH=f'{ROOT}/feature:{ROOT}'))
 info=[]
 if (w/'alpha_info.csv').exists():
  for r in csv(w/'alpha_info.csv').to_dict('records'):
   uid=r['UniprotID']
   if r.get('pocket_residues') and (pocket/'pocket'/f'{uid}.pdb').is_file(): info.append(r); provenance.append({'UniprotID':uid,'method':'AlphaFill'})
 # Reuse source-provided extracted pocket + original index row, never treat PDB as transplant CIF.
 if a.preextracted_pocket_map:
  pr=a.preextracted_pocket_root.resolve(); pm=csv(a.preextracted_pocket_map); pi=csv(pr/'pocket_info.csv')
  if pi.UniprotID.duplicated().any(): raise ValueError('Duplicate source pocket IDs')
  pi=pi.set_index('UniprotID'); sources=a.preextracted_source_csv
  if not sources:
   sources=[]
   for candidate in sorted(pr.parent.rglob('*.csv')):
    if not candidate.is_file(): continue
    try: header=set(pd.read_csv(candidate,nrows=0).columns)
    except (ValueError,UnicodeError,OSError): continue
    if {'UniprotID','sequence'}<=header: sources.append(candidate)
  src=pd.concat([csv(p)[['UniprotID','sequence']] for p in sources]).drop_duplicates() if sources else pd.DataFrame(columns=['UniprotID','sequence'])
  dump(w/'preextracted_source_tables.json',[{'path':str(p.resolve()),'sha256':sha(p)} for p in sources])
  valid_seq=dict(zip(valid.UniprotID,valid.sequence)); native_seq=src.groupby('UniprotID').sequence.agg(set).to_dict(); used={r['UniprotID'] for r in info}; audit=[]
  for r in pm.itertuples(index=False):
   uid=r.verified_uniprot_accession; sid=r.pocket_source_id; reason=''; p=pr/'pocket'/f'{sid}.pdb'
   if uid in used: reason='ALREADY_HAS_POCKET'
   elif uid not in valid_seq or valid_seq[uid]!=r.sequence: reason='TARGET_SEQUENCE_MISMATCH'
   elif native_seq.get(sid)!= {r.sequence}: reason='SOURCE_SEQUENCE_NOT_VERIFIED'
   elif sid not in pi.index or not pi.loc[sid,'pocket_residues'] or not p.is_file() or p.stat().st_size==0: reason='SOURCE_POCKET_OR_INDEX_MISSING'
   elif r.structure_status!='POCKET_ONLY_READY_BATCH2' or uid!=sid: reason='POCKET_ONLY_NOT_AUTHORIZED'
   elif sha(p)!=r.pocket_sha256 or p.stat().st_size!=int(r.pocket_file_size_bytes): reason='POCKET_HASH_MISMATCH'
   elif re.findall(r'\\d+',str(pi.loc[sid,'pocket_residues']))!=re.findall(r'\\d+',r.pocket_residues): reason='POCKET_INDEX_MISMATCH'
   else:
    shutil.copy2(p,pocket/'pocket'/f'{uid}.pdb'); info.append({'UniprotID':uid,'pocket_residues':pi.loc[sid,'pocket_residues']}); provenance.append({'UniprotID':uid,'method':'Official_preextracted','source_id':sid,'source_pocket_sha256':sha(p)}); used.add(uid)
   audit.append(dict(UniprotID=uid,source_id=sid,reason=reason))
  pd.DataFrame(audit).to_csv(w/'preextracted_pocket_audit.csv',index=False)
  if len(audit)!=25 or any(x['reason'] for x in audit): raise ValueError('Batch2 pocket-only audit failed; see preextracted_pocket_audit.csv')
 done={r['UniprotID'] for r in info}; pending=[]
 for uid,seq in valid.itertuples(index=False):
  if uid in done: continue
  matches=list(structures.glob(uid+'.*'))
  if not matches: reasons[uid]='STRUCTURE_MISSING'
  elif not exact(matches[0],seq): reasons[uid]='STRUCTURE_SEQUENCE_MISMATCH'
  else: pending.append({'UniprotID':uid,'sequence':seq})
 if pending:
  pd.DataFrame(pending).to_csv(w/'p2rank_input.csv',index=False)
  pr=w/'p2rank'; run([py,ROOT/'scripts/extract_p2rank_pockets.py','--input_csv',w/'p2rank_input.csv','--structure_dir',structures,'--p2rank_home',a.p2rank_home,'--output_dir',pr,'--threads','4','--pocket_rank','1'],ROOT,logs/'p2rank.log',env)
  if (pr/'pocket_info.csv').exists():
   for r in csv(pr/'pocket_info.csv').to_dict('records'):
    uid=r['UniprotID']; p=pr/'pocket'/f'{uid}.pdb'
    if r.get('pocket_residues') and p.is_file(): shutil.copy2(p,pocket/'pocket'/p.name); info.append(r); provenance.append({'UniprotID':uid,'method':'P2Rank'})
 done={r['UniprotID'] for r in info}
 for uid in valid.UniprotID:
  if uid not in done: reasons.setdefault(uid,'POCKET_NOT_FOUND')
 pd.DataFrame(info,columns=['UniprotID','pocket_residues']).to_csv(pocket/'pocket_info.csv',index=False)
 pd.DataFrame(provenance,columns=['UniprotID','method','source_id','source_pocket_sha256']).to_csv(w/'pocket_provenance.csv',index=False)
 ready=d[~d.UniprotID.isin(reasons)&~d.CANO_RXN_SMILES.isin(badrx)][COLS].copy(); ready['Label']=0
 if ready.empty: raise RuntimeError('No structurally eligible pairs')
 ready.to_csv(w/'features_input.csv',index=False)
 # Native main uses the exact local ESM path adapter from reproduction.
 run([py,ROOT/'repro/run_feature_local.py','--data_path',w/'features_input.csv','--pocket_dir',pocket/'pocket'],ROOT/'feature',logs/'features.log',dict(env,PYTHONPATH=f'{ROOT}/feature:{ROOT}'))
 f=w/'feature'; paths=dict(protein_gvp_feat=f/'protein/gvp_feature/gvp_protein_feature.pt',esm_mean_feature=f/'protein/ESM-C_600M/protein_level/seq2feature.pkl',esm_node_feature=f/'protein/ESM-C_600M/pocket_node_feature/esm_node_feature.pt',rxn_fp=f/'reaction/drfp/rxn2fp.pkl',mol_conformation=f/'reaction/molecule_conformation',reaction_center=f/'reaction/reacting_center/reacting_center.pkl')
 g=torch.load(paths['protein_gvp_feat'],map_location='cpu',weights_only=False); n=torch.load(paths['esm_node_feature'],map_location='cpu',weights_only=False)
 def load(k):
  with paths[k].open('rb') as f: return pickle.load(f)
 mean=load('esm_mean_feature'); fp=load('rxn_fp'); rc=load('reaction_center')
 mol=csv(paths['mol_conformation']/'mol2id.csv'); molmap=dict(zip(mol.SMILES,mol.ID))
 def finite(x,size):
  if x is None: return False
  x=np.asarray(x,dtype=float); return x.size==size and np.isfinite(x).all()
 for uid,seq in valid.itertuples(index=False):
  if uid in reasons: continue
  if uid not in g or uid not in n or len(g[uid][0])!=len(n[uid]) or not len(n[uid]): reasons[uid]='POCKET_FEATURE_MISSING_OR_MISMATCH'
  elif not finite(mean.get(seq),1152): reasons[uid]='GLOBAL_ESM_MISSING_OR_INVALID'
  elif not np.isfinite(np.asarray(n[uid],dtype=float)).all(): reasons[uid]='POCKET_ESM_NONFINITE'
 for rx in ready.CANO_RXN_SMILES.unique():
  if not finite(fp.get(rx),2048): badrx[rx]='DRFP_MISSING_OR_INVALID'
  elif rx not in rc: badrx[rx]='REACTION_CENTER_KEY_MISSING'
  else:
   for sm in rx.replace('>>','.').split('.'):
    if sm=='[*H2]': continue
    p=paths['mol_conformation']/f'{molmap.get(sm)}.sdf'
    if not p.is_file() or not any(m is not None and m.GetNumConformers() for m in Chem.SDMolSupplier(str(p))): badrx[rx]='MOLECULAR_CONFORMATION_MISSING'; break
 ready=ready[~ready.UniprotID.isin(reasons)&~ready.CANO_RXN_SMILES.isin(badrx)]
 if ready.empty: raise RuntimeError('No feature-complete pairs')
 ready.to_csv(w/'native_input.csv',index=False)
 pd.DataFrame([{'prediction_key':r.prediction_key,'reason':reasons.get(r.UniprotID) or badrx.get(r.CANO_RXN_SMILES) or ''} for r in d.itertuples()]).to_csv(w/'feature_audit.csv',index=False)
 # No hidden extra feature maps or checkpoint-specific input changes.
 for k in list(cfg):
  if k.endswith('_extra'): cfg.pop(k)
 for s in seeds:
  out=w/f'seed_{s}'; out.mkdir(); c=dict(cfg,**{k:str(v) for k,v in paths.items()}); c.update(data_path=str(w/'native_input.csv'),ckpt_dir=str(ckpts[s].parent),seed=s,result_dir=str(out))
  y=out/'infer.yaml'; y.write_text(yaml.safe_dump(c,sort_keys=False))
  run([py,ROOT/'infer.py','--config',y],ROOT,logs/f'infer_{s}.log',env)
  raw=csv(out/'native_input_epoch_19.csv'); assert set(COLS+['pred'])<=set(raw) and not raw.prediction_key.duplicated().any()
  exp=ready.set_index('prediction_key'); obs=raw.set_index('prediction_key')
  if set(obs.index)!=set(exp.index): raise ValueError('Unexpected native filtering; inspect log')
  for k in COLS[1:]:
   if not obs[k].eq(exp.loc[obs.index,k]).all(): raise ValueError(f'Native identity mismatch {k}')
  rows=[]
  for r in d.itertuples():
   reason=reasons.get(r.UniprotID) or badrx.get(r.CANO_RXN_SMILES) or ''; score=None
   if not reason:
    score=float(obs.loc[r.prediction_key,'pred'])
    if not np.isfinite(score) or not 0<=score<=1: reason='INVALID_NATIVE_SCORE'; score=None
   rows.append(dict(prediction_key=r.prediction_key,model_name='EnzymeCAGE',endpoint='reaction_compatibility',y_pred_raw=score,raw_scale='native_score',y_pred_value=score,prediction_unit='dimensionless',y_pred_score=score,prediction_status='FAILED' if reason else 'OK',error_code=reason,checkpoint_id=f'EnzymeCAGE/pretrain/seed_{s}/epoch_19.pth',UniprotID=r.UniprotID,sequence=r.sequence,CANO_RXN_SMILES=r.CANO_RXN_SMILES))
  pd.DataFrame(rows).to_csv(w/f'predictions_seed{s}.csv',index=False)
 dump(w/'run_config.json',dict(input=str(a.input.resolve()),input_sha256=sha(a.input),seeds=seeds,checkpoints={str(s):sha(p) for s,p in ckpts.items()},esm_sha256=sha(weight),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'infer.py',ROOT/'evaluate.py',ROOT/'feature/main.py',ROOT/'repro/run_feature_local.py',*sorted((ROOT/'enzymecage').rglob('*.py'))]},config_sha256=sha(a.config),n_input=len(d),n_ready=len(ready),torch=torch.__version__,esm=version('esm')))
if __name__=='__main__': main()
