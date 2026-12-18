"""Zenodo v6 external adapter. Run prepare, features, predict in order.
Input: actual EZSpecificity_v4_pairs.csv plus explicit verified docked complex manifest.
Complexes must be prepared upstream using an audited docking protocol; protocol deviations must be recorded.
"""
import argparse, os, sys, json, hashlib, shutil, subprocess, fcntl, re
from pathlib import Path
import pandas as pd
import numpy as np
from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
ROOT=Path(str(MODELS_DIR / '04_EZSpecificity'))
SRC=ROOT/'source/src'
ENV=Path(str(ENVS_DIR / 'ezspecificity'))
HERE=WORK_DIR
CK={'base':('best-checkpoint.ckpt','58fa7296882a6e32d571aad6c0549c2651edc279b36f68a8b3a87e9ac3d57937'),'v2':('best-checkpoint-v2.ckpt','8d06328e9cb9d16465f2ff27f1b930ce0f4c6f438e7a36b7087ed30a3eb7d22b')}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
def keys(p):
    import lmdb
    e=lmdb.open(str(p),subdir=False,readonly=True,lock=False,create=False)
    with e.begin() as t: k={int(x.decode()) for x in t.cursor().iternext(values=False)}
    e.close()
    return k
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=['prepare','features','predict'])
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--complex-manifest',type=Path,required=True,help='CSV: prediction_key,complex_pdb,structure_sequence,structure_smiles; only independently verified docked complexes')
    a.add_argument('--datasets',nargs='+',default=[f'A{i:02d}' for i in range(16)])
    a.add_argument('--output',type=Path,default=HERE/'server_predictions/EZSpecificity/specificity.csv')
    a.add_argument('--checkpoint',choices=CK,required=True)
    a.add_argument('--confirm-complexes',action='store_true',help='Confirm upstream docking provenance and input identity; protocol deviations must be documented')
    a=a.parse_args()
    a.input=a.input.resolve(); a.complex_manifest=a.complex_manifest.resolve(); a.work=a.work.resolve(); a.output=a.output.resolve()
    if Path(sys.prefix).resolve()!=ENV.resolve(): raise RuntimeError('Activate ezspecificity environment')
    os.environ['TORCH_HOME']=str(CACHE_DIR / 'torch')
    os.environ['HF_HOME']=str(CACHE_DIR / 'huggingface')
    os.environ['PYTHONPATH']=str(SRC)+':'+str(SRC/'other_softwares/grover_software')
    sys.path[:0]=os.environ['PYTHONPATH'].split(':')
    os.chdir(SRC)
    w=a.work; w.mkdir(parents=True,exist_ok=True)
    lock=(w/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    nb=SRC/'example.ipynb'
    cells=json.loads(nb.read_text())['cells']
    def cell(i,marker):
        code=''.join(cells[i]['source'])
        if marker not in code: raise RuntimeError(f'Notebook cell {i} changed')
        return code
    pairs=read(a.input)
    req={'prediction_key','source_datasets','Protein sequence','Substrate_SMILES','ezspec_eligible','Dock Index'}
    if not req<=set(pairs): raise ValueError(f'Missing V4 pair columns {req-set(pairs)}')
    if pairs.prediction_key.duplicated().any() or pairs['Dock Index'].duplicated().any(): raise ValueError('Duplicate V4 identity')
    if not set(a.datasets)<= ({'B01','B03'} | {f'A{i:02d}' for i in range(16)}): raise ValueError('Expected A-series or B01/B03')
    requested_datasets=set(a.datasets)
    def source_ids(value):
        return set(re.findall(r'\b(?:B01|B03|A(?:0[0-9]|1[0-5]))\b',str(value)))
    pairs=pairs[
        pairs.source_datasets.map(
            lambda x: bool(source_ids(x) & requested_datasets)
        )
    ].copy()
    cm=read(a.complex_manifest.resolve())
    required_cm={'prediction_key','complex_pdb','structure_sequence','structure_smiles'}
    if not required_cm<=set(cm) or cm.prediction_key.duplicated().any(): raise ValueError('Invalid complex manifest')
    if not set(cm.prediction_key)<=set(pairs.prediction_key): raise ValueError('Complex manifest contains out-of-scope keys')
    df=pairs.rename(columns={'source_datasets':'dataset_id','Protein sequence':'sequence','Substrate_SMILES':'SMILES','Dock Index':'original_dock_index'}).merge(cm[list(required_cm)],on='prediction_key',how='left',validate='one_to_one').fillna('')
    df['complex_pdb']=df['complex_pdb'].map(lambda x: str((a.complex_manifest.resolve().parent/ x).resolve()) if x else '')
    required={'prediction_key','dataset_id','sequence','SMILES','complex_pdb','structure_sequence','structure_smiles'}
    if not required<=set(df): raise ValueError(f'Missing columns {required-set(df)}')
    if df.empty or df.prediction_key.duplicated().any() or any(not x or x.strip()!=x for x in df.prediction_key): raise ValueError('Invalid prediction keys')
    manifest=w/'prepare.json'; structure=w/'Structure'
    if a.stage=='prepare':
        if manifest.exists() or (structure/'complex').exists(): raise RuntimeError('Use a fresh work directory for prepare')
        if not a.confirm_complexes: raise ValueError('Explicit --confirm-complexes required')
        from rdkit import Chem
        from Datasets.create_features import convert_protein_sequence_to_number
        (structure/'complex').mkdir(parents=True)
        seqs={}; smis={}; pairs={}; rows=[]; audit=[]
        for r in df.to_dict('records'):
            key=r['prediction_key']; seq=r['sequence']; smi=r['SMILES']; reason=''
            if r['ezspec_eligible']!='TRUE': reason=r.get('skip_reason') or 'V4_INELIGIBLE'
            elif not r['complex_pdb']: reason='MISSING_DOCKED_COMPLEX'
            elif not (source_ids(r['dataset_id']) & requested_datasets): reason='OUTSIDE_REQUESTED_DATASETS'
            elif not seq or len(seq)>1000 or set(seq)-set('ACDEFGHIKLMNPQRSTVWY'): reason='UNSUPPORTED_SEQUENCE'
            elif not smi or '.' in smi or len(smi)>=275: reason='UNSUPPORTED_SMILES_NOTEBOOK_LIMIT'
            else:
                mol=Chem.MolFromSmiles(smi)
                if mol is None or mol.GetNumAtoms()>280: reason='INVALID_OR_OVERSIZE_MOLECULE'
            p=Path(r['complex_pdb'])
            if not p.is_absolute(): p=a.input.parent/p
            if not reason and (r['structure_sequence']!=seq or r['structure_smiles']!=smi): reason='COMPLEX_IDENTITY_MISMATCH'
            if not reason and (not r['complex_pdb'] or not p.is_file()): reason='MISSING_COMPLEX'
            if not reason:
                lines=p.read_text(errors='replace').splitlines()
                cuts=[i for i,line in enumerate(lines) if 'COMPND' in line]
                if not cuts or not any(line.startswith('ATOM  ') for line in lines[:cuts[-1]]) or not any(line.startswith(('ATOM  ','HETATM')) for line in lines[cuts[-1]+1:]):
                    reason='INVALID_ZENODO_COMPLEX_LAYOUT'
            if not reason:
                try: convert_protein_sequence_to_number(seq)
                except Exception: reason='UNSUPPORTED_SEQUENCE'
            rec={'prediction_key':key,'error_code':reason,'Dock Index':-1,'original_dock_index':r['original_dock_index']}
            if not reason:
                e=seqs.setdefault(seq,len(seqs)); s=smis.setdefault(smi,len(smis))
                # Exact pair + exact complex bytes, no sharing across different sequences.
                ph=sha(p); pair=(e,s,ph)
                if pair not in pairs:
                    d=len(pairs); pairs[pair]=d
                    shutil.copyfile(p,structure/'complex'/f'{d}.pdb')
                    rows.append({'Substrate Index':s,'Enzyme Index':e,'Dock Index':d})
                rec['Dock Index']=pairs[pair]
            audit.append(rec)
        if not rows: raise ValueError('No valid complexes')
        pd.DataFrame({'Protein sequence':list(seqs)}).to_csv(w/'Enzymes.csv',index=False)
        pd.DataFrame({'Substrate_SMILES':list(smis)}).to_csv(w/'Substrates.csv',index=False)
        meta=pd.DataFrame(rows)
        # Inference-only dummy labels, independent of experimental labels.
        # Native trainer computes incidental metrics; these are NOT evaluation metrics.
        meta['Label']=np.arange(len(meta))%2
        meta['positive_reactions']=meta['Substrate Index']
        meta.to_csv(w/'data.csv',index=False)
        pd.DataFrame(audit).to_csv(w/'mapping.csv',index=False)
        manifest.write_text(json.dumps({'input_sha256':sha(a.input),'complex_manifest_sha256':sha(a.complex_manifest),'datasets':a.datasets,'notebook_sha256':sha(nb),'n_pairs':len(rows),'n_enzymes':len(seqs),'n_substrates':len(smis),'complex_hashes':{str(d):p[2] for p,d in pairs.items()}},indent=2))
        print('Prepared',len(rows),'complexes; upstream docking provenance is user-confirmed, not independently verified.')
        return
    m=json.loads(manifest.read_text())
    if m['input_sha256']!=sha(a.input) or m['complex_manifest_sha256']!=sha(a.complex_manifest) or m['datasets']!=a.datasets or m['notebook_sha256']!=sha(nb): raise RuntimeError('Input or notebook changed')
    for d,h in m['complex_hashes'].items():
        if sha(structure/'complex'/f'{d}.pdb')!=h: raise RuntimeError('Complex changed')
    ctx=dict(features_output_dir=str(w),prepared_data_dir=str(w),enzyme_csv_path=str(w/'Enzymes.csv'),substrate_csv_path=str(w/'Substrates.csv'),metadata_csv_path=str(w/'data.csv'),structure_dir=str(structure),src_root_dir=str(ROOT/'source'),data_root_dir=str(ROOT/'source'))
    if a.stage=='features':
        if (w/'features.done.json').exists(): raise RuntimeError('Features already completed; use predict')
        # Fail closed on partial feature generation. Start fresh work after a failed run.
        if any(w.glob('*.lmdb')): raise RuntimeError('Partial feature files present; do not mix runs')
        # Official ESM cell is safe because prepare prefilters all sequences and uses dense IDs.
        for i,marker in [(5,'generate_esm_embedding(env'),(8,'get_reaction_feature_single'),(10,'GetMorganFingerprintAsBitVect'),(12,'grover_substrates.csv')]:
            code=cell(i,marker)
            if i==5:
                # Cell 5 repeats the author's absolute toy paths. Preserve all actual feature code.
                anchor='from Datasets.create_features import generate_esm_embedding'
                if code.count(anchor)!=1: raise RuntimeError('Unexpected ESM cell layout')
                code=code[code.index(anchor):]
            exec(compile(code,f'example.ipynb:cell{i}','exec'),ctx)
        # Official reaction cell may skip substrates; refuse any shifted indices.
        subs=read(w/'Substrates.csv').Substrate_SMILES.tolist()
        if list(ctx['substrates'])!=subs or keys(w/'reaction_features.lmdb')!=set(range(len(subs))): raise RuntimeError('Official reaction preprocessing skipped/reordered substrates; isolate failed molecules upstream and prepare fresh')
        g=SRC/'other_softwares/grover_software'
        def run(args): subprocess.run([sys.executable,*map(str,args)],cwd=g,check=True)
        run(['scripts/save_features.py','--data_path',w/'grover_substrates.csv','--save_path',w/'grover_substrates.npz','--features_generator','fgtasklabel','--restart'])
        (w/'grover_vocab').mkdir(exist_ok=True)
        run(['scripts/build_vocab.py','--data_path',w/'grover_substrates.csv','--vocab_save_folder',w/'grover_vocab','--dataset_name','test'])
        run(['main.py','fingerprint','--data_path',w/'grover_substrates.csv','--features_path',w/'grover_substrates.npz','--checkpoint_path',ROOT/'source/data/pretrain_model/grover_large.pt','--fingerprint_source','both','--output',w/'grover_fingerprint.npz','--save_lmdb_path',w/'grover_fingerprint.lmdb'])
        for i,marker in [(14,'single_extract_pocket'),(15,'alignment_number_system'),(17,'str_process(config'),(19,'high_quality_id.txt')]:
            exec(compile(cell(i,marker),f'example.ipynb:cell{i}','exec'),ctx)
        for n,count in [('enzyme_features.lmdb',m['n_enzymes']),('reaction_features.lmdb',m['n_substrates']),('grover_fingerprint.lmdb',m['n_substrates'])]:
            if not set(range(count))<=keys(w/n): raise RuntimeError('Feature coverage failed: '+n)
        if np.load(w/'morgan_fingerprint.npy',mmap_mode='r').shape!=(m['n_substrates'],1024): raise RuntimeError('Morgan shape')
        quality={int(x) for x in (w/'high_quality_id.txt').read_text().splitlines()}
        valid=quality & keys(w/'structure_features.lmdb')
        meta=pd.read_csv(w/'data.csv'); meta=meta[meta['Dock Index'].isin(valid) & meta['Substrate Index'].isin(keys(w/'str_features.lmdb'))].copy()
        if len(meta)<2: raise RuntimeError('Need at least two valid complexes for official test entry')
        meta['Label']=np.arange(len(meta))%2
        meta.to_csv(w/'testing_datas.csv',index=False)
        (w/'features.done.json').write_text(json.dumps({'n_valid_complexes':len(meta),'quality_mode':'official_notebook_ligand_pocket_intersection'},indent=2))
        print('Features complete:',len(meta),'complexes')
        return
    if not (w/'features.done.json').exists(): raise RuntimeError('Complete features first')
    import torch
    from easydict import EasyDict
    from utils import load_config
    import main_testing, Models.ss, Datasets.data_representer
    for module in (main_testing,Models.ss,Datasets.data_representer):
        if not Path(module.__file__).resolve().is_relative_to(SRC.resolve()): raise RuntimeError('Mixed source')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    run=ROOT/'source/saved_model/model/run_0'
    ck,expected=CK[a.checkpoint]; cp=run/'models'/ck
    if sha(cp)!=expected: raise RuntimeError('Unexpected checkpoint hash')
    logdir=w/f'checkpoint_{a.checkpoint}'
    dest=logdir/'run_0/models/best-checkpoint.ckpt'; dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists(): dest.symlink_to(cp)
    if sha(dest)!=expected: raise RuntimeError('Checkpoint alias mismatch')
    cfg=load_config(str(run/'complete-full-random-all-0-complex.yml'))
    test=str(w/'testing_datas.csv')
    cfg.data=EasyDict(dict(tag='external_v4',representer='structure_sequence',log_dir=[str(logdir)],train_data_path=[test],val_data_path=[test],test_data_path=[test],enzyme_lmdb_path=str(w/'enzyme_features.lmdb'),reaction_lmdb_path=str(w/'reaction_features.lmdb'),grover_path=str(w/'grover_fingerprint.lmdb'),morgan_path=str(w/'morgan_fingerprint.npy'),structure_processed_path=str(w/'structure_features.lmdb'),sequence_processed_path=str(w/'str_features.lmdb'),pdb_dir=str(structure/'str_tmp_data/pocket'),ligand_dir=str(structure/'str_tmp_data/ligand'),high_quality_id_path=str(w/'high_quality_id.txt'),full_data=False,fake_sequence_ratio=0,sample_weight=[1.,1.],batch_size=16,max_substrate_length=280,max_enzyme_length=1450,features=['morgan',1024,'grover_mean',4885],atom_features=['grover',2400]))
    cfg.device=torch.device('cuda:0'); cfg.root_dir=str(ROOT/'source')
    np.random.seed(int(cfg.seed)); torch.manual_seed(int(cfg.seed))
    score=main_testing.generate_prediction(cfg)
    native=pd.read_csv(test).set_index('Dock Index')
    if score['Dock Index'].duplicated().any(): raise RuntimeError('Duplicate native Dock Index')
    observed={}
    for _,r in score.iterrows():
        d=int(r['Dock Index'])
        if d not in native.index: raise RuntimeError('Unexpected dock ID')
        for c in ['Substrate Index','Enzyme Index','Label']:
            if r[c]!=native.loc[d,c]: raise RuntimeError('Native identity mismatch')
        z=float(r['score'])
        if np.isfinite(z): observed[d]=z
    if not observed: raise RuntimeError('No valid scores')
    score.to_csv(w/f'native_predictions_{a.checkpoint}.csv',index=False)
    result=[]
    for r in read(w/'mapping.csv').to_dict('records'):
        d=int(r['Dock Index']); z=observed.get(d)
        result.append(dict(prediction_key=r['prediction_key'],model_name='EZSpecificity',endpoint='specificity',y_pred_raw=z,raw_scale='logit',y_pred_value=None,prediction_unit='dimensionless',y_pred_score=z,prediction_status='OK' if z is not None else 'FAILED',error_code='' if z is not None else (r['error_code'] or 'STRUCTURE_OR_MODEL_FILTERED'),checkpoint_id=f'Zenodo17981381/{ck}',dock_index=int(r['original_dock_index']),native_dock_index=d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix('.partial'); pd.DataFrame(result).to_csv(tmp,index=False); os.replace(tmp,a.output)
    a.output.with_suffix('.csv.run_config.json').write_text(json.dumps(dict(m,checkpoint_sha256=expected,checkpoint=ck,source_hashes={str(p.relative_to(SRC)):sha(p) for p in sorted(SRC.rglob('*.py'))},output_sha256=sha(a.output),dummy_labels=True),indent=2))
    print('Predictions:',len(observed),'unique complexes. Ignore native dummy-label metrics.')
if __name__=='__main__': main()
