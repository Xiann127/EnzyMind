"""CatPred-only V4 inference: native 1.0.1 predict.py, frozen paper ensemble, batch 16."""
import argparse
import csv
import gzip
import json
import math
import os
import sys
import subprocess
import hashlib
import fcntl
import time
from contextlib import ExitStack
from pathlib import Path

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
V4_ROOT = WORK_DIR
TARGETS = {'kcat': 'log10kcat_max', 'km': 'log10km_mean'}
FIELDS = ['prediction_key', 'model_name', 'endpoint', 'y_pred_raw', 'raw_scale',
          'y_pred_value', 'prediction_unit', 'y_pred_score', 'prediction_status',
          'error_code', 'checkpoint_id']


def expected_members(endpoint, seed):
    # Official capsule and reference CSV both contain 8 members for kcat seed80.
    return 8 if (endpoint, seed) == ("kcat", 80) else 10


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        if not r.fieldnames or len(set(r.fieldnames)) != len(r.fieldnames):
            raise ValueError(f'Invalid or duplicate header: {path}')
        rows = list(r)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f'Malformed CSV row: {path}')
        return r.fieldnames, rows


def index(rows, col, label):
    result = {}
    for row in rows:
        key = row.get(col, '')
        if not key or key != key.strip() or key in result:
            raise ValueError(f'{label}: missing, whitespace-padded or duplicate {col}: {key!r}')
        result[key] = row
    return result


def preflight(a, fields, rows):
    import torch
    required = {'prediction_key', 'sequence', 'SMILES', 'pdbpath'}
    if not required.issubset(fields):
        raise ValueError(f'Missing native input columns: {required - set(fields)}')
    if not a.protein_records or not a.checkpoint_dir:
        raise ValueError('Preflight requires protein records and checkpoint dir')
    with gzip.open(a.protein_records, 'rt', encoding='utf-8') as f:
        records = json.load(f)
    if not isinstance(records, dict):
        raise ValueError('Expected native protein records dictionary')
    # Match the actual record lookup. Do not normalize or replace sequences/SMILES.
    for row in rows:
        name = Path(row['pdbpath']).name
        rec = records.get(name)
        if not isinstance(rec, dict) or rec.get('name') != name or rec.get('seq') != row['sequence']:
            raise ValueError(f"Protein record mismatch for {row['prediction_key']}: {name}")
        if not row['sequence'] or set(row['sequence']) - set('ACDEFGHIKLMNPQRSTVWY'):
            raise ValueError(f"Unsupported sequence for {row['prediction_key']}; isolate upstream")
        if not row['SMILES'].strip():
            raise ValueError(f"Empty SMILES for {row['prediction_key']}; isolate upstream")
    ckpt_dir = Path(a.checkpoint_dir).resolve()
    root = Path(a.reproduction_root).resolve()
    if ckpt_dir.parent != (root / a.endpoint).resolve() or ckpt_dir.name not in {f'seed{i}' for i in range(0, 100, 10)}:
        raise ValueError(f'Not a frozen paper reproduction ensemble: {ckpt_dir}')
    ckpts = sorted(ckpt_dir.rglob('*.pt'))
    if any(not p.resolve().is_relative_to(ckpt_dir) for p in ckpts):
        raise ValueError('Checkpoint symlink escapes ensemble directory')
    n = expected_members(a.endpoint, a.seed)
    if len(ckpts) != n or any(p.name != 'model.pt' for p in ckpts):
        raise ValueError(f'Expected exactly {n} native model.pt files, found {len(ckpts)} .pt files')
    if (a.endpoint, a.seed) == ('kcat', 80) and {p.parent.name for p in ckpts} != {f'model_{i}' for i in range(8)}:
        raise ValueError('Unexpected kcat seed80 member identities')
    for p in ckpts:
        # Only trusted official reproduction checkpoints may be supplied.
        obj = torch.load(p, map_location='cpu')
        cfg = obj['args']
        if not isinstance(cfg, dict):
            cfg = vars(cfg)
        if (cfg.get('add_esm_feats') is not True or cfg.get('add_pretrained_egnn_feats', False)
                or cfg.get('use_egnn', False) or cfg.get('loss_function') != 'mve'
                or cfg.get('ensemble_size') not in ({10, 8} if n == 8 else {10})):
            raise ValueError(f'Unexpected reproduction configuration: {p}')
        names = cfg.get('task_names') or cfg.get('target_columns')
        if isinstance(names, str):
            names = [names]
        if names is not None and list(names) != [TARGETS[a.endpoint]]:
            raise ValueError(f'Checkpoint target mismatch: {p}: {names}')
    print(f'[CatPred:{a.endpoint}] preflight OK: {len(rows)} rows, {n} checkpoints', flush=True)


def ingest(a, expected):
    target = TARGETS[a.endpoint]
    n = expected_members(a.endpoint, a.seed)
    members = [f'{target}_model_{i}' for i in range(n)]
    out_fields, out_rows = read_csv(a.official_output)
    required = {'prediction_key', target, *members}
    if not required.issubset(out_fields):
        raise ValueError(f'Native output schema mismatch; missing {required - set(out_fields)}')
    if {c for c in out_fields if c.startswith(f'{target}_model_')} != set(members):
        raise ValueError('Unexpected native ensemble member columns')
    observed = index(out_rows, 'prediction_key', 'native output')
    extra = observed.keys() - expected.keys()
    if extra:
        raise ValueError(f'Unexpected output keys: {list(extra)[:5]}')
    # Verify echoed model-input identity wherever available, never align by row number.
    for key, row in observed.items():
        for col in ('sequence', 'SMILES', 'pdbpath'):
            if col in row and col in expected[key] and row[col] != expected[key][col]:
                raise ValueError(f'Native output identity mismatch: {key}, {col}')
    dest = Path(a.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.partial')
    ok = 0
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for key in expected:
            row = observed.get(key)
            z = val = score = ''
            status, error = 'FAILED', 'MODEL_FILTERED'
            if row is not None:
                try:
                    z = float(row[target])
                    vals = [float(row[c]) for c in members]
                    if not all(math.isfinite(x) for x in [z, *vals]):
                        raise ValueError('NONFINITE_PREDICTION')
                    if not math.isclose(z, math.fsum(vals)/n, rel_tol=1e-6, abs_tol=1e-6):
                        raise RuntimeError(f'Ensemble mean mismatch for {key}')
                    val = 10.0 ** z
                    if not math.isfinite(val) or val <= 0:
                        raise ValueError('INVALID_PHYSICAL_VALUE')
                    score = z if a.endpoint == 'kcat' else -z
                    status, error = 'OK', ''
                    ok += 1
                except (ValueError, OverflowError) as e:
                    z = val = score = ''
                    error = str(e) if str(e) in ('NONFINITE_PREDICTION', 'INVALID_PHYSICAL_VALUE') else 'INVALID_NATIVE_PREDICTION'
            w.writerow(dict(prediction_key=key, model_name='CatPred', endpoint=a.endpoint,
                            y_pred_raw=z, raw_scale='log10', y_pred_value=val,
                            prediction_unit='s^-1' if a.endpoint == 'kcat' else 'mM',
                            y_pred_score=score, prediction_status=status, error_code=error,
                            checkpoint_id=a.checkpoint_id))
    if ok == 0:
        tmp.unlink()
        raise ValueError('No valid native predictions; refusing to publish final CSV (check log and any older output)')
    os.replace(tmp, dest)
    return ok, len(expected)-ok


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

ROOT = Path(str(MODELS_DIR / '08_CatPred'))
SOURCE = ROOT/'source/CatPred-1.0.1'
REPRO = ROOT/'training/data/pretrained/reproduce_checkpoints'
PY = Path(str(ENVS_DIR / 'catpred/bin/python'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint', choices=TARGETS, required=True)
    p.add_argument('--input', '--input-csv', dest='input_csv', type=Path)
    p.add_argument('--protein-records', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, choices=range(0,100,10), default=None)
    p.add_argument('--force', action='store_true', help='Recompute even if manifest matches')
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--preflight', action='store_true')
    a=p.parse_args()
    if a.seed is None and a.output:
        p.error('--output requires explicit --seed to prevent overwrites')
    for seed in (range(0,100,10) if a.seed is None else [a.seed]):
        import copy
        run = copy.copy(a)
        run.seed = seed
        run_seed(run)

def run_seed(a):
    if Path(sys.prefix).resolve()!=PY.parent.parent.resolve():
        raise RuntimeError(f'Use reproduced environment: {PY}')
    a.input_csv=(a.input_csv or V4_ROOT/'model_inputs_v4'/f'CatPred_v4_{a.endpoint}.csv').resolve()
    a.protein_records=(a.protein_records or V4_ROOT/'model_inputs_v4/CatPred_v4_protein_records.json.gz').resolve()
    a.output=(a.output or V4_ROOT/('pilot_predictions' if a.pilot else 'server_predictions_v4')/'CatPred'/a.endpoint/f'seed{a.seed}.csv').resolve()
    a.reproduction_root=REPRO
    a.checkpoint_dir=REPRO/a.endpoint/f'seed{a.seed}'
    a.checkpoint_id=f'CatPred-1.0.1/reproduce_checkpoints/{a.endpoint}/seed{a.seed}'
    if a.output in (a.input_csv,a.protein_records): raise ValueError('Input/output collision')
    fields, rows=read_csv(a.input_csv)
    if not rows: raise ValueError('Empty input')
    expected=index(rows,'prediction_key','input')
    preflight(a,fields,rows)
    if a.preflight: return
    import torch
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    env=os.environ.copy()
    for key, val in {'HF_HOME':'huggingface','TORCH_HOME':'torch','XDG_CACHE_HOME':'xdg','PIP_CACHE_DIR':'pip'}.items():
        env[key]=str(CACHE_DIR / val)
    env['HF_HUB_OFFLINE']=env['TRANSFORMERS_OFFLINE']='1'
    env.pop('CLEAR_CACHE',None); env.pop('PROTEIN_EMBED_USE_CPU',None)
    cpu=a.device=='cpu' or not torch.cuda.is_available()
    if cpu: env['CUDA_VISIBLE_DEVICES']=''; env['PROTEIN_EMBED_USE_CPU']='1'
    env['PYTHONPATH']=str(SOURCE)
    records_hash=sha256(a.protein_records)
    cache=Path(str(CACHE_DIR / 'catpred/external_v4'))/records_hash
    env['CATPRED_CACHE_PATH']=str(cache); cache.mkdir(parents=True,exist_ok=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rawdir=V4_ROOT/'raw_predictions'/f'CatPred_v4_{a.endpoint}'/f'seed{a.seed}'
    if a.pilot: rawdir=rawdir/'pilot'
    rawdir.mkdir(parents=True,exist_ok=True)
    raw=rawdir/'preds.csv'; partial=rawdir/'preds.partial.csv'
    a.official_output=partial
    if a.output in (raw,partial): raise ValueError('Native/normalized output collision')
    cmd=[str(PY),str(SOURCE/'predict.py'),'--test_path',str(a.input_csv),'--protein_records_path',str(a.protein_records),'--smiles_columns','SMILES','--preds_path',str(partial),'--checkpoint_dir',str(a.checkpoint_dir),'--individual_ensemble_predictions','--batch_size','16']
    if cpu: cmd.append('--no_cuda')
    manifest=dict(checkpoint_id=a.checkpoint_id,endpoint=a.endpoint,seed=a.seed,batch_size=16,command=cmd,input=str(a.input_csv),input_sha256=sha256(a.input_csv),protein_records=str(a.protein_records),protein_records_sha256=records_hash,cache=str(cache),device='cpu' if cpu else 'cuda',python=sys.version,torch=torch.__version__,checkpoints={str(p.relative_to(a.checkpoint_dir)):sha256(p) for p in sorted(a.checkpoint_dir.rglob('model.pt'))},source_sha256={str(p.relative_to(SOURCE)):sha256(p) for p in sorted([SOURCE/'predict.py',* (SOURCE/'catpred').rglob('*.py')])})
    manifest_path=a.output.with_suffix(a.output.suffix+'.run_config.json')
    with ExitStack() as stack:
        for lock in [cache/'.run.lock',rawdir/'.run.lock',a.output.with_suffix('.lock')]:
            f=stack.enter_context(lock.open('a')); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not a.force and manifest_path.is_file() and a.output.is_file() and raw.is_file():
            try:
                old=json.loads(manifest_path.read_text())
                if (all(old.get(k)==v for k,v in manifest.items())
                    and old.get('output_sha256')==sha256(a.output)
                    and old.get('native_output_sha256')==sha256(raw)
                    and old.get('n_total')==len(rows)):
                    print(f'[CatPred] verified completed {a.endpoint} seed{a.seed}; skip',flush=True)
                    return
            except (ValueError,OSError):
                pass
        # Invalidate previous completion before new inference.
        manifest_path.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        subprocess.run([str(PY),'-c','import catpred,pathlib; assert pathlib.Path(catpred.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve())'],cwd=SOURCE,env=env,check=True)
        with (rawdir/'run.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=SOURCE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            if proc.wait(): raise RuntimeError('Native predict.py failed; see run.log')
        ok,failed=ingest(a,expected)
        os.replace(partial,raw)
        manifest.update(ensemble_members=expected_members(a.endpoint, a.seed),n_total=len(rows),n_success=ok,n_failed=failed,output_sha256=sha256(a.output),native_output_sha256=sha256(raw))
        mt=manifest_path.with_suffix('.partial')
        mt.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.replace(mt,manifest_path)
    print(f'[CatPred] {a.output}: OK={ok}, FAILED={failed}')

if __name__=='__main__': main()
