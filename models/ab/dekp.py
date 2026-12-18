"""DEKP V4 external inference: frozen custom reproduction, best.pt + ET_latent.joblib.
Only trusted local reproduction artifacts may be loaded. No model fitting.
"""
import argparse, ast, csv, hashlib, json, math, os, pickle, re, subprocess, sys, fcntl
from pathlib import Path
from contextlib import ExitStack

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
ROOT = Path(str(MODELS_DIR / '07_DEKP'))
HERE = WORK_DIR
TASKS = {'kcat':'kcat','km':'Km'}
UNITS = {'kcat':'s^-1','km':'mM'}
FIELDS = ['prediction_key','model_name','endpoint','y_pred_raw','raw_scale','y_pred_value','prediction_unit','y_pred_score','prediction_status','error_code','checkpoint_id']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f); fields=r.fieldnames or []; rows=list(r)
    if len(fields)!=len(set(fields)) or any(None in x or None in x.values() for x in rows): raise ValueError('Malformed CSV')
    return fields,rows

def atomic_csv(path, rows):
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)

def loadp(path):
    with Path(path).open('rb') as f: return pickle.load(f)

def definition(path,name,kind):
    tree=ast.parse(path.read_text())
    found=[n for n in tree.body if isinstance(n,kind) and n.name==name]
    if len(found)!=1: raise RuntimeError(f'Expected one {name} in {path}')
    return found[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint',choices=TASKS,required=True)
    p.add_argument('--input','--input-csv',dest='input_csv',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--confirm-native-units',action='store_true',help='Confirm training Label is log10(s^-1) or log10(mM) from original data documentation')
    p.add_argument('--confirm-structure-mapping',action='store_true',help='Confirm upstream audited each PDB-to-sequence mapping (including chain/variant)')
    p.add_argument('--replay-only',action='store_true',help='Replay entire historical test set three times; no external inference')
    p.add_argument('--skip-replay', action='store_true', help='Reuse previously passed replay audit')
    p.add_argument('--feature-batch',type=int,default=8,help='Outer extraction checkpoint batch, not model batch')
    a=p.parse_args(); ep=a.endpoint; task=TASKS[ep]
    if a.skip_replay and a.replay_only:
        p.error('--skip-replay and --replay-only are mutually exclusive')

    if a.input_csv is not None: a.input_csv=a.input_csv.resolve()
    if a.output is not None: a.output=a.output.resolve()
    if Path(sys.prefix).resolve()!=Path(str(ENVS_DIR / 'dekp')).resolve(): raise RuntimeError('Use conda activate dekp')
    if a.feature_batch<1: raise ValueError('Invalid feature batch')
    code=ROOT/'experiments/code'; training=ROOT/'scripts/train_dekp.py'; extractor=ROOT/'scripts/extract_embeddings.py'
    run=ROOT/'experiments'/task/'runs/seed3407_bs256'
    cfgpath=run/'config.json'; best=run/'best.pt'; etpath=run/'ET_latent.joblib'; latest=run/'latest.pt'; split=ROOT/'experiments'/task/'split_seed3407.tsv'
    history=run/'test_predictions.csv'; metrics=run/'metrics.csv'
    for f in [training,extractor,cfgpath,best,etpath,latest,split,history,metrics,code/'pretrain_reproduce.py',code/'Encode/extract_pdb_feature.py']:
        if not f.is_file(): raise FileNotFoundError(f)
    cfg=json.loads(cfgpath.read_text()); keys=['seq_vocab_size','smi_vocab_size','feature_dim_list','hidden','num_layers','protein_len','smi_len','dropout','kernel_size']
    config={k:cfg[k] for k in keys}
    if any(cfg.get(k)!=v for k,v in dict(task=task,seed=3407,batch=256,epochs=200,split_hash=sha(split)).items()): raise RuntimeError('Frozen reproduction config mismatch')
    if config['feature_dim_list']!=[1024,1024]: raise RuntimeError('Unexpected feature configuration')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(CACHE_DIR / 'huggingface'),TORCH_HOME=str(CACHE_DIR / 'torch'),XDG_CACHE_HOME=str(CACHE_DIR / 'xdg'))
    if a.device=='cpu': os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import pandas as pd
    import torch
    import joblib
    from sklearn.ensemble import ExtraTreesRegressor
    from torch.utils.data import DataLoader
    sys.path.insert(0,str(code)); os.chdir(code)
    import pretrain_reproduce as native
    from pretrain_reproduce import MetaDecoder,KcatDataset,graph_collate_fn
    from transformers import T5Tokenizer
    from tokenizer import MolTranBertTokenizer
    from Encode.extract_pdb_feature import get_graph_fea
    if Path(native.__file__).resolve()!= (code/'pretrain_reproduce.py').resolve(): raise RuntimeError('Wrong model source')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda:0' if torch.cuda.is_available() and a.device!='cpu' else 'cpu')
    state=torch.load(best,map_location='cpu'); ck=torch.load(latest,map_location='cpu')
    if ck['epoch']!=200 or ck['config']!=config or ck['split_hash']!=sha(split): raise RuntimeError('Checkpoint provenance mismatch')
    if set(state)!=set(ck['best_state']) or any(not torch.equal(state[k],ck['best_state'][k]) for k in state): raise RuntimeError('best.pt does not match training best_state')
    del ck
    model=MetaDecoder(**config).to(device); model.load_state_dict(state,strict=True); model.eval()
    et=joblib.load(etpath)
    if not isinstance(et,ExtraTreesRegressor) or et.n_features_in_!=160 or et.n_estimators!=100 or et.random_state!=3407: raise RuntimeError('Not frozen ET_latent model')
    seq_tokenizer=T5Tokenizer.from_pretrained(str(code/'prot_t5_xl_uniref50'),do_lower_case=False,local_files_only=True)
    smi_tokenizer=MolTranBertTokenizer(str(code/'bert_vocab.txt'))
    if len(seq_tokenizer)!=config['seq_vocab_size'] or len(smi_tokenizer)!=config['smi_vocab_size']: raise RuntimeError('Tokenizer mismatch')
    # Execute the exact Dataset adapter definition from the successful training script,
    # never import that script's top-level training program.
    scope=dict(np=np,torch=torch,KcatDataset=KcatDataset,seq_tokenizer=seq_tokenizer,smi_tokenizer=smi_tokenizer,max_prolen=config['protein_len'],max_smilen=config['smi_len'])
    node=definition(training,'ReproduceDataset',ast.ClassDef)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(training),'exec'),scope)
    Dataset=scope['ReproduceDataset']
    def predict(df,graphs,t5,trfm):
        scope.update(graphs=graphs,t5=t5,trfm=trfm)
        ds=Dataset(df); ys=[]
        with torch.no_grad():
            for batch in DataLoader(ds,batch_size=256,shuffle=False,num_workers=0,collate_fn=graph_collate_fn,drop_last=False):
                graph,protein,smi,feature,label=batch[:5]
                model(graph.to(device),protein.to(device),smi.to(device),feature.to(device))
                x=model.encode().detach().cpu().numpy()
                if x.ndim!=2 or x.shape[1]!=et.n_features_in_ or not np.isfinite(x).all(): raise RuntimeError('Invalid latent features')
                ys.extend(et.predict(x).tolist())
        return np.asarray(ys)
    # Regression gate against the original successful custom run; no labels are used to fit.
    hist=pd.read_csv(history); original=pd.read_csv(split,sep='\t'); test=original[original['Set']=='test'].reset_index(drop=True)
    if len(hist)!=len(test) or not hist['row_id'].equals(test['row_id']): raise RuntimeError('Historical prediction identity mismatch')
    for col in ['Sequence','Smiles','UniprotID']:
        if not hist[col].equals(test[col]): raise RuntimeError('Historical input identity mismatch: '+col)
    origfeat=ROOT/'experiments'/task/'feature'
    graphs=loadp(origfeat/'pyg_graph.pkl'); t5=loadp(origfeat/'t5_by_sequence.pkl'); trfm=loadp(origfeat/'trfm_by_smiles.pkl')
    # Predeclared engineering acceptance limits (log10 scale), not paper criteria.
    # Keep the predictor unchanged; do not average predictions for external use.
    import random
    from scipy.stats import pearsonr
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    metric_node=definition(training,'metrics',ast.FunctionDef)
    metric_scope=dict(np=np,pearsonr=pearsonr,r2_score=r2_score,
                      mean_squared_error=mean_squared_error,mean_absolute_error=mean_absolute_error)
    exec(compile(ast.Module(body=[metric_node],type_ignores=[]),str(training),'exec'),metric_scope)
    compute=metric_scope['metrics']
    n=len(test); expected=hist['ET_latent'].to_numpy(dtype=float)
    y=test['Label'].to_numpy(dtype=float)
    if not hist['Label'].equals(test['Label']) or not np.isfinite(y).all() or not np.isfinite(expected).all():
        raise RuntimeError('Historical label/prediction mismatch or nonfinite values')
    reference={k:float(v) for k,v in compute(y,expected).items()}
    recorded=pd.read_csv(metrics,index_col=0).loc['ET_latent']
    if any(not np.isclose(reference[k],float(recorded[k]),rtol=1e-5,atol=1e-6) for k in reference):
        raise RuntimeError('Historical metrics.csv does not match saved predictions')
    limits=dict(mean_abs=0.025,p95_abs=0.10,max_abs=0.50,pcc_min=0.998,
                R2=0.015,PCC=0.010,RMSE=0.015,MAE=0.015)
    def compare(x,z):
        d=np.abs(x-z)
        return dict(mean_abs=float(d.mean()),median_abs=float(np.median(d)),
                    p95_abs=float(np.quantile(d,.95)),max_abs=float(d.max()),
                    pcc=float(pearsonr(x,z)[0]),exact_matches=int(np.isclose(x,z,rtol=1e-6,atol=1e-6).sum()))
    def check_pair(v):
        return (all(math.isfinite(x) for x in v.values()) and
                all(v[k]<=limits[k] for k in ('mean_abs','p95_abs','max_abs')) and v['pcc']>=limits['pcc_min'])
    if a.skip_replay:
        reportpath = (
            HERE/'raw_predictions'/'DEKP_v4'/ep/
            'replay_audit'/'report.json'
        )

        if not reportpath.is_file():
            raise RuntimeError(
                'No previous replay audit. Run --replay-only first.'
            )

        replay_report = json.loads(reportpath.read_text())

        checks = {
            'status': 'PASS',
            'endpoint': ep,
            'n': n,
            'checkpoint_sha256': sha(best),
            'et_sha256': sha(etpath),
            'history_sha256': sha(history),
            'split_sha256': sha(split),
            'device': str(device),
            'torch': torch.__version__,
            'limits': limits,
        }

        for key, value in checks.items():
            if replay_report.get(key) != value:
                raise RuntimeError(
                    f'Cached replay audit mismatch: {key}'
                )

        if replay_report.get('failures') != []:
            raise RuntimeError('Previous replay audit failed')

        if len(replay_report.get('runs', [])) != 3:
            raise RuntimeError('Incomplete replay audit')

        delta = max(
            r['historical_comparison']['max_abs']
            for r in replay_report['runs']
        )

        replay_report['reused_cached_audit'] = True

        print(
            f'[PASS] Reusing historical replay audit: '
            f'{ep}, n={n}, max_abs={delta:.6g}',
            flush=True
        )
        print('[SKIP] No repeated historical inference', flush=True)

    else:
        runs=[]; comparisons=[]; predictions=[]; failures=[]
        for i,seed in enumerate((3407,3407,3408),1):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            replay=predict(test,graphs,t5,trfm)
            if replay.shape!=expected.shape or not np.isfinite(replay).all(): raise RuntimeError('Invalid full replay prediction')
            m={k:float(v) for k,v in compute(y,replay).items()}
            diff={k:abs(m[k]-reference[k]) for k in reference}
            pair=compare(expected,replay)
            if not check_pair(pair): failures.append(f'run {i}: historical prediction limits')
            if any(not math.isfinite(v) or v>limits[k] for k,v in diff.items()): failures.append(f'run {i}: historical metric limits')
            runs.append(dict(run=i,seed=seed,metrics=m,metric_abs_delta=diff,historical_comparison=pair))
            predictions.append(replay)
            print(f'[Replay {i}/3] n={n} metrics={m} historical={pair}',flush=True)
        for i in range(3):
            for j in range(i+1,3):
                pair=compare(predictions[i],predictions[j]); comparisons.append(dict(run_a=i+1,run_b=j+1,**pair))
                if not check_pair(pair): failures.append(f'runs {i+1}/{j+1}: repeat prediction limits')
        delta=max(r['historical_comparison']['max_abs'] for r in runs)
        replay_report=dict(endpoint=ep,n=n,reference_metrics=reference,limits=limits,runs=runs,
                           repeat_comparisons=comparisons,failures=failures,status='FAILED' if failures else 'PASS',
                           device=str(device),torch=torch.__version__,checkpoint_sha256=sha(best),
                           et_sha256=sha(etpath),history_sha256=sha(history),split_sha256=sha(split))
        reportdir=HERE/'raw_predictions'/'DEKP_v4'/ep/'replay_audit'; reportdir.mkdir(parents=True,exist_ok=True)
        import tempfile
        with tempfile.TemporaryDirectory(prefix='replay-',dir=reportdir) as td:
            td=Path(td)
            (td/'report.json').write_text(json.dumps(replay_report,indent=2,allow_nan=False),encoding='utf-8')
            pd.DataFrame(dict(row_id=test['row_id'],label=y,historical=expected,replay_1=predictions[0],replay_2=predictions[1],replay_3=predictions[2])).to_csv(td/'predictions.csv',index=False)
            os.replace(td/'predictions.csv',reportdir/'predictions.csv'); os.replace(td/'report.json',reportdir/'report.json')
        print('Replay audit:',reportdir,flush=True)
        if failures: raise RuntimeError(f'Full historical replay failed: {failures}; do not publish external predictions')
        print(f'[PASS] full historical ET_latent replay: {n} rows x 3; max_abs={delta:.6g}',flush=True)
    if a.replay_only: return
    del graphs, state
    model.to('cpu')
    if device.type=='cuda': torch.cuda.empty_cache()
    if not a.confirm_native_units or not a.confirm_structure_mapping: raise RuntimeError('Verify training label units and external PDB mapping, then pass both confirmation flags')
    input_path=a.input_csv or HERE/'model_inputs_v4'/f'DEKP_v4_{ep}.csv'
    output=a.output or HERE/('pilot_predictions' if a.pilot else 'server_predictions_v4')/'DEKP'/f'{ep}.csv'
    fields,rows=read(input_path)

    # Adapt V4 input column aliases without changing values.
    for row in rows:
        seq = row.get('sequence') or row.get('Sequence')
        smi = (
            row.get('SMILES')
            or row.get('Smiles')
            or row.get('substrate_smiles')
        )

        if not seq or not smi:
            raise ValueError(
                f"Missing sequence/SMILES: {row.get('prediction_key')}"
            )

        for col in ('sequence', 'Sequence'):
            if row.get(col) and row[col] != seq:
                raise ValueError(
                    f"Conflicting sequence aliases: "
                    f"{row.get('prediction_key')}"
                )

        for col in ('SMILES', 'Smiles', 'substrate_smiles'):
            if row.get(col) and row[col] != smi:
                raise ValueError(
                    f"Conflicting SMILES aliases: "
                    f"{row.get('prediction_key')}"
                )

        row['sequence'] = seq
        row['SMILES'] = smi

    fields = list(dict.fromkeys(
        list(fields) + ['sequence', 'SMILES']
    ))

    if 'pdbpath' not in fields:
        raise ValueError(
            'DEKP ET_latent requires real protein structures. '
            'Missing pdbpath column; provide verified PDB mapping.'
        )

    if not rows or not {'prediction_key','sequence','SMILES','pdbpath'}.issubset(fields): raise ValueError('Required: prediction_key, sequence, SMILES, pdbpath')
    ids=[r['prediction_key'] for r in rows]
    if any(not k or k!=k.strip() for k in ids) or len(set(ids))!=len(ids): raise ValueError('Invalid/duplicate prediction_key')
    if output==input_path: raise ValueError('Input/output collision')
    if a.preflight: print('[PASS] schema, model and replay; row-level structures checked during inference'); return
    output.parent.mkdir(parents=True,exist_ok=True)
    errors={}; good=[]; pdbhash={}; newgraphs={}; graph_cache={}
    for r in rows:
        k=r['prediction_key']; seq=r['sequence']; smi=r['SMILES']
        try:
            if not seq or not re.fullmatch('[A-Z*]+',seq) or not smi or smi!=smi.strip() or '.' in smi: raise ValueError('INVALID_OR_UNSUPPORTED_INPUT')
            # No silent truncation of out-of-domain lengths.
            if len(seq)+1>config['protein_len'] or len(smi)+2>config['smi_len']: raise ValueError('EXCEEDS_TRAINING_TOKEN_LENGTH')
            path=Path(r['pdbpath']); path=(input_path.parent/path).resolve() if not path.is_absolute() else path.resolve()
            if not path.is_file() or path.suffix.lower()!='.pdb': raise ValueError('MISSING_PDB')
            h=sha(path); pdbhash[k]=h
            if h not in graph_cache: graph_cache[h]=get_graph_fea(str(path))
            g=graph_cache[h]
            if g.x.ndim!=2 or g.x.shape[1]!=42 or g.x.shape[0]==0 or g.edge_attr.ndim!=2 or g.edge_attr.shape[1]!=92 or not torch.isfinite(g.x).all() or not torch.isfinite(g.edge_attr).all(): raise ValueError('INVALID_GRAPH')
            newgraphs[k]=g
            good.append(dict(UniprotID=k,Sequence=seq,Smiles=smi,Label=0.0,ECNumber=r.get('ECNumber',''),Type=r.get('Type',''),CID=len(good)+1))
        except Exception as e:
            errors[k]=f'{type(e).__name__}: {e}'; print(f'[FAILED] {k}: {e}',flush=True)
    if not good: raise RuntimeError('No valid input rows; no output published')
    # Reuse already computed exact sequence/SMILES embeddings. Missing features are
    # generated by the SAME server extraction driver in a private staging workspace.
    frame=pd.DataFrame(good); needed_t5=set(frame.Sequence); needed_trfm=set(frame.Smiles)
    source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [training,extractor,code/'pretrain_reproduce.py',*sorted((code/'Encode').glob('*.py'))]}
    stage_id=hashlib.sha256(json.dumps([sha(input_path),source_hashes,task],sort_keys=True).encode()).hexdigest()
    stage=HERE/'raw_predictions'/'DEKP_v4'/ep/stage_id; stage.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for lock in [stage/'.run.lock',output.with_suffix('.lock')]:
            f=stack.enter_context(lock.open('a')); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (stage/'training').mkdir(exist_ok=True); (stage/'experiments').mkdir(exist_ok=True); (stage/'logs').mkdir(exist_ok=True); (stage/'scripts').mkdir(exist_ok=True)
        linked=stage/'experiments/code'
        if not linked.exists(): linked.symlink_to(code,target_is_directory=True)
        if linked.resolve()!=code.resolve(): raise RuntimeError('Invalid staging code link')
        target=stage/'experiments'/task/'feature'; target.mkdir(parents=True,exist_ok=True)
        text=extractor.read_text()
        if str(ROOT) not in text: raise RuntimeError('Extraction driver root is not a literal; inspect server driver before adapting')
        patched=text.replace(str(ROOT),str(stage)); compile(patched,str(extractor),'exec')
        driver=stage/'scripts/extract_embeddings.py'; driver.write_text(patched)
        for mode,col,required,existing,filename in [('t5','Sequence',needed_t5,t5,'t5_by_sequence.pkl'),('trfm','Smiles',needed_trfm,trfm,'trfm_by_smiles.pkl')]:
            missing=required-set(existing)
            if missing:
                sub=frame[frame[col].isin(missing)].copy()
                sub.to_csv(stage/'training'/f'{task}_dataset.csv',index=False)
                cmd=[sys.executable,str(driver),'--task',task,'--mode',mode,'--batch',str(a.feature_batch)]
                print('Native extraction:',cmd,flush=True)
                subprocess.run(cmd,cwd=stage,check=True)
                generated=loadp(target/filename)
                if not missing.issubset(generated): raise RuntimeError(f'{mode}: missing {len(missing-set(generated))} embeddings; resume extraction before inference')
                existing.update({k:generated[k] for k in missing})
            for k in required:
                arr=np.asarray(existing[k]).reshape(-1)
                if arr.shape!=(1024,) or not np.isfinite(arr).all(): raise RuntimeError(f'Invalid {mode} embedding')
        # No labels from external records enter the model; Label=0 is an unused collate placeholder.
        model.to(device)
        random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(3407)
        pred=predict(frame,newgraphs,t5,trfm)
        if len(pred)!=len(frame): raise RuntimeError('Prediction count mismatch')
        values=dict(zip(frame.UniprotID,pred)); out=[]
        checkpoint=f'DEKP/custom/{task}/seed3407_bs256/best+ET_latent'
        for r in rows:
            k=r['prediction_key']; z=v=score=''; status='FAILED'; err=errors.get(k,'')
            if k in values:
                try:
                    z=float(values[k]); v=10.**z
                    if not math.isfinite(z) or not math.isfinite(v) or v<=0: raise ValueError('NONFINITE_PREDICTION')
                    score=z if ep=='kcat' else -z; status='OK'
                except (OverflowError,ValueError) as e: z=v=score=''; err=str(e)
            out.append(dict(prediction_key=k,model_name='DEKP',endpoint=ep,y_pred_raw=z,raw_scale='log10',y_pred_value=v,prediction_unit=UNITS[ep],y_pred_score=score,prediction_status=status,error_code=err,checkpoint_id=checkpoint))
        ok=sum(r['prediction_status']=='OK' for r in out)
        if not ok: raise RuntimeError('No valid predictions')
        atomic_csv(output,out)
        manifest=dict(checkpoint_id=checkpoint,endpoint=ep,config=cfg,input=str(input_path),input_sha256=sha(input_path),output_sha256=sha(output),source_sha256=source_hashes,artifacts={str(f):sha(f) for f in [best,etpath,cfgpath,latest,split,history,metrics]},pdb_sha256=pdbhash,replay_n=n,replay_max_abs=delta,replay_audit=replay_report,device=str(device),torch=torch.__version__,n_total=len(rows),n_success=ok,n_failed=len(rows)-ok,staging=str(stage),native_units_confirmed=True,structure_mapping_confirmed=True)
        output.with_suffix(output.suffix+'.run_config.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'[DEKP] {output}: OK={ok}, FAILED={len(rows)-ok}')

if __name__=='__main__': main()
