"""UniKP V4: reuse server's successful official_demo.py, frozen released regressors.
No training, no encoder reimplementation. Python 3.8 compatible.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
from pathlib import Path

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
ROOT = Path(str(MODELS_DIR / '06_UniKP'))
SOURCE = ROOT / 'source/UniKP-HEAD'
DEMO = ROOT / 'scripts/official_demo.py'
T5 = Path(str(CACHE_DIR / 'pretrained/prot_t5_xl_half_uniref50-enc'))
ENV = Path(str(ENVS_DIR / 'unikp'))
V4_ROOT = WORK_DIR
TARGETS = {'kcat': ('UniKP for kcat.pkl', 's^-1'),
           'km': ('UniKP for Km.pkl', 'mM'),
           'kcat_km': ('UniKP for kcat_Km.pkl', 's^-1*mM^-1')}
FIELDS = ['prediction_key','model_name','endpoint','y_pred_raw','raw_scale',
          'y_pred_value','prediction_unit','y_pred_score','prediction_status',
          'error_code','checkpoint_id']

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def checkpoint_id(ep):
    return 'UniKP/official_release/' + TARGETS[ep][0]

def read_input(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        fields = r.fieldnames or []
        if len(set(fields)) != len(fields) or not {'prediction_key','sequence','substrate_smiles'}.issubset(fields):
            raise ValueError('Expected unique columns prediction_key,sequence,substrate_smiles')
        rows = list(r)
    seen = set()
    for r in rows:
        if None in r or any(v is None for v in r.values()): raise ValueError('Malformed CSV row')
        k = r['prediction_key']
        if not k or k != k.strip() or k in seen: raise ValueError('Invalid or duplicate prediction_key: '+repr(k))
        seen.add(k)
    if not rows: raise ValueError('Empty input')
    return rows

def load_demo():
    # Same cwd as successful standalone demo: relative vocabulary and SMILES weights.
    os.chdir(str(SOURCE))
    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location('unikp_verified_demo', str(DEMO))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ('Seq_to_vec','smiles_to_vec','WordVocab'):
        if not hasattr(mod,name): raise RuntimeError('Server demo missing '+name)
    # Original vocab.pkl refers to __main__.WordVocab, not build_vocab.WordVocab.
    sys.modules['__main__'].WordVocab = mod.WordVocab
    return mod

def validate(row, chem):
    seq, sm = row['sequence'], row['substrate_smiles']
    if not seq or set(seq)-set('ACDEFGHIKLMNPQRSTVWYXUZOB'): return 'INVALID_SEQUENCE'
    if not sm or sm != sm.strip() or any(c.isspace() for c in sm): return 'INVALID_SMILES'
    if '.' in sm: return 'MULTICOMPONENT_UNSUPPORTED'
    if '>' in sm: return 'REACTION_UNSUPPORTED'
    if chem.MolFromSmiles(sm) is None: return 'INVALID_SMILES'
    return ''

def encode_unique(values, fn, chunk, np):
    """Only partition calls to original encoder; no token/feature modifications.
    A systemic error must stop the run rather than silently publish partial predictions.
    """
    result = {}
    for i in range(0,len(values),chunk):
        part = values[i:i+chunk]
        x = np.asarray(fn(list(part)))  # official Seq_to_vec mutates its input list
        if x.shape != (len(part),1024) or not np.isfinite(x).all():
            raise RuntimeError('Invalid native embedding shape or nonfinite feature')
        result.update(zip(part,x))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint',choices=TARGETS,required=True)
    p.add_argument('--input','--input-csv',dest='input_csv',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--protein-chunk-size',type=int,default=128,help='Number of unique sequences per native encoder call; not a model batch size')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    if Path(sys.prefix).resolve()!=ENV.resolve(): raise RuntimeError('Use '+str(ENV/'bin/python'))
    if a.protein_chunk_size<1: p.error('positive chunk size required')
    inp=(a.input_csv or V4_ROOT/'model_inputs_v4'/('UniKP_v4_'+a.endpoint+'.csv')).resolve()
    out=(a.output or V4_ROOT/('pilot_predictions' if a.pilot else 'server_predictions')/'UniKP'/(a.endpoint+'.csv')).resolve()
    if inp==out: raise ValueError('Input/output collision')
    rows=read_input(inp)
    for k,v in {'HF_HOME':'huggingface','TORCH_HOME':'torch','XDG_CACHE_HOME':'xdg','PIP_CACHE_DIR':'pip'}.items(): os.environ[k]=str(CACHE_DIR / '') + '/'+v
    os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
    if a.device=='cpu': os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import numpy as np
    import sklearn
    import transformers
    from rdkit import Chem
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if torch.cuda.is_available() and torch.cuda.device_count()!=1: raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one GPU (native demo uses cuda:0)')
    weight=ROOT/'weights'/TARGETS[a.endpoint][0]
    assets=[DEMO,SOURCE/'build_vocab.py',SOURCE/'utils.py',SOURCE/'pretrain_trfm.py',SOURCE/'vocab.pkl',SOURCE/'trfm_12_23000.pkl',weight]
    assets += [T5/n for n in ('config.json','pytorch_model.bin','spiece.model','special_tokens_map.json','tokenizer_config.json')]
    for path in assets:
        if not path.is_file(): raise FileNotFoundError(str(path))
    if str(T5) not in DEMO.read_text(encoding='utf-8'): raise RuntimeError('Demo does not reference verified cached ProtT5 path; inspect server script')
    mod=load_demo()
    # Only trusted official release pickle, never a user-provided weight.
    with weight.open('rb') as f: model=pickle.load(f)
    from sklearn.ensemble import ExtraTreesRegressor
    if not isinstance(model,ExtraTreesRegressor) or model.n_features_in_!=2048 or model.n_estimators!=100: raise RuntimeError('Unexpected official regressor')
    errors={r['prediction_key']:validate(r,Chem) for r in rows}
    valid=[r for r in rows if not errors[r['prediction_key']]]
    print('Preflight: total=%d eligible=%d rejected=%d'%(len(rows),len(valid),len(rows)-len(valid)),flush=True)
    if a.preflight: return
    if not valid: raise RuntimeError('No valid input; no final CSV published')
    seqs=list(dict.fromkeys(r['sequence'] for r in valid)); sms=list(dict.fromkeys(r['substrate_smiles'] for r in valid))
    # No precision overrides, no canonicalization, no additional normalization.
    pf=encode_unique(seqs,mod.Seq_to_vec,a.protein_chunk_size,np)
    sf=encode_unique(sms,mod.smiles_to_vec,100,np)
    x=np.concatenate((np.stack([sf[r['substrate_smiles']] for r in valid]),np.stack([pf[r['sequence']] for r in valid])),axis=1)
    if x.shape!=(len(valid),2048): raise RuntimeError('Bad fused shape')
    z=np.asarray(model.predict(x))
    if z.shape!=(len(valid),): raise RuntimeError('Bad native prediction shape')
    pred=dict(zip((r['prediction_key'] for r in valid),z))
    out.parent.mkdir(parents=True,exist_ok=True)
    import fcntl
    with out.with_suffix(out.suffix+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tmp=out.with_suffix(out.suffix+'.partial'); ok=0
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader()
            for r in rows:
                key=r['prediction_key']; error=errors[key]; raw=value=score=''
                if not error:
                    try:
                        raw=float(pred[key]); value=10.0**raw
                        if not math.isfinite(raw) or not math.isfinite(value) or value<=0: raise ValueError()
                        score=-raw if a.endpoint=='km' else raw; ok+=1
                    except (ValueError,OverflowError):
                        raw=value=score=''; error='INVALID_NATIVE_PREDICTION'
                w.writerow(dict(prediction_key=key,model_name='UniKP',endpoint=a.endpoint,y_pred_raw=raw,raw_scale='log10',y_pred_value=value,prediction_unit=TARGETS[a.endpoint][1],y_pred_score=score,prediction_status='FAILED' if error else 'OK',error_code=error,checkpoint_id=checkpoint_id(a.endpoint)))
        if not ok: tmp.unlink(); raise RuntimeError('No valid predictions; no final CSV published')
        manifest=dict(model='UniKP',endpoint=a.endpoint,checkpoint_id=checkpoint_id(a.endpoint),weight_role='official released inference regressor; not newly fitted paper split',input=str(inp),input_sha256=sha256(inp),device='cuda' if torch.cuda.is_available() else 'cpu',cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),python=sys.version,torch=torch.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__,protein_chunk_size=a.protein_chunk_size,n_total=len(rows),n_success=ok,n_failed=len(rows)-ok,n_unique_sequences=len(seqs),n_unique_smiles=len(sms),feature_order=['substrate_smiles','protein'],assets_sha256={str(x):sha256(x) for x in assets},output_sha256=sha256(tmp))
        config=out.with_suffix(out.suffix+'.run_config.json'); ctmp=config.with_suffix('.partial')
        ctmp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.replace(tmp,out); os.replace(ctmp,config)
    print(str(out)+': OK=%d FAILED=%d'%(ok,len(rows)-ok))

if __name__=='__main__': main()
