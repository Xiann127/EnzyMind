"""EzHit V4: frozen corrected-V3 inference protocol, new input/output adapter only.
Run in the existing ezhit conda environment. No model or feature code is replaced.
"""
import argparse
import csv
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from settings import MODELS_DIR, CACHE_DIR, ENVS_DIR, WORK_DIR
V4_ROOT = WORK_DIR
MODEL_ROOT = Path(str(MODELS_DIR / '01_EzHit'))
T5_ROOT = Path(str(CACHE_DIR / 'pretrained/prot_t5_xl_half_uniref50-enc'))
CHECKPOINTS = [f'binarycls_best_val_seed{i}.pt' for i in range(40, 45)]
FLAGS = ['--standardize_smiles', '--uncharge', '--filter_charged_single_atom', '--drfp_failure_mode', 'strict']
FIELDS = ['prediction_key','model_name','endpoint','y_pred_raw','raw_scale','y_pred_value','prediction_unit','y_pred_score','prediction_status','error_code','checkpoint_id']
INPUT_FIELDS = ['prediction_key', 'sequence', 'reaction_smiles']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'Invalid or duplicate header: {path}')
        missing = set(required) - set(reader.fieldnames)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        rows = list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError(f'Malformed CSV row: {path}')
    return rows


def unique_keys(rows, name):
    keys = [r['prediction_key'] for r in rows]
    if any(not k or k != k.strip() for k in keys) or len(keys) != len(set(keys)):
        raise ValueError(f'{name}: empty, whitespace-padded or duplicate prediction_key')
    return keys


def resource_hashes(source, checkpoints, prott5):
    # Hash actual bytes, not merely file names. No historical hash is invented.
    t5files = sorted(p for p in prott5.rglob('*') if p.is_file() and not any(x in {'.cache', '.git'} for x in p.relative_to(prott5).parts))
    if not t5files:
        raise ValueError(f'Empty ProtT5 directory: {prott5}')
    print('[EzHit] Hashing model resources (read-only)', flush=True)
    source_files = [source] + [source.parent / n for n in ('train_bn_kan.py', 'kan.py') if (source.parent/n).is_file() and source.parent/n != source]
    return {
        'source': {p.name: sha256(p) for p in source_files},
        'checkpoints': {p.name: sha256(p) for p in checkpoints},
        'prott5': {str(p.relative_to(prott5)): sha256(p) for p in t5files},
    }


def dependency_versions():
    out = {}
    for name in ("torch", "transformers", "sentencepiece", "rdkit", "rdkit-pypi", "drfp", "numpy", "pandas", "scikit-learn", "huggingface-hub"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=MODEL_ROOT/'source/EzHit-HEAD/predict.py')
    p.add_argument('--checkpoint', nargs='+', type=Path, default=[MODEL_ROOT/'weights'/n for n in CHECKPOINTS])
    p.add_argument('--prott5', type=Path, default=T5_ROOT)
    p.add_argument('--subset', choices=['pilot5','all','all25','all1715'], default='all', help='all25/all1715 are legacy aliases of all; --input overrides the default file')
    p.add_argument('--input', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--raw-output', type=Path)
    a = p.parse_args()
    source = a.source.resolve()
    prott5 = a.prott5.resolve()
    if source.name != 'predict.py' or not source.is_file():
        raise FileNotFoundError(f'Expected actual EzHit predict.py: {source}')
    if len(a.checkpoint) != 5 or {x.name for x in a.checkpoint} != set(CHECKPOINTS):
        raise ValueError(f'Expected five General checkpoints: {CHECKPOINTS}')
    # Preserve the seed order of the historical configuration.
    by_name = {x.name: x.resolve() for x in a.checkpoint}
    checkpoints = [by_name[n] for n in CHECKPOINTS]
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not prott5.is_dir():
        raise FileNotFoundError(prott5)
    if a.subset in ('all25','all1715'):
        print('[EzHit] Legacy subset alias: using full V4 CSV unless --input is supplied.', flush=True)
    pilot = a.subset == 'pilot5'
    inp = (a.input or V4_ROOT/'model_inputs_v4'/('EzHit_A00_pilot5.csv' if pilot else 'EzHit_v4_reactions.csv')).resolve()
    out = (a.output or V4_ROOT/('pilot_predictions' if pilot else 'server_predictions')/'EzHit'/('reaction_compatibility_v4_pilot5.csv' if pilot else 'reaction_compatibility_v4.csv')).resolve()
    raw = (a.raw_output or out.with_name(out.stem+'_official.csv')).resolve()
    manifest = out.with_suffix('.manifest.json')
    if len({inp, out, raw, manifest}) != 4:
        raise ValueError('Input, output, raw output and manifest must be distinct')
    for path in (out, raw, manifest):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}; use a new --output/--raw-output')
    rec = read_csv(inp, INPUT_FIELDS)
    if not rec:
        raise ValueError(f'Empty input: {inp}')
    keys = unique_keys(rec, 'Model inputs')
    for r in rec:
        if not r['sequence'].strip() or not r['reaction_smiles'].strip():
            raise ValueError(f"Missing sequence/reaction: {r['prediction_key']}")
        parts = r['reaction_smiles'].split('>>')
        if len(parts) != 2 or not all(s.strip() and '>' not in s for s in parts):
            raise ValueError(f"Invalid reaction format: {r['prediction_key']}")
    # No rewriting, canonicalization, truncation, tokenization or fingerprinting here.
    # These remain entirely inside the existing server predict.py.
    input_hash = sha256(inp)
    resources = resource_hashes(source, checkpoints, prott5)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(source), '--input_csv', str(inp), '--seq_col','sequence', '--rxn_col','reaction_smiles', '--output_csv',str(raw), '--ckpt_paths', *map(str, checkpoints), '--prott5_model', str(prott5), *FLAGS]
    print('[EzHit] Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(source.parent))
    rows = read_csv(raw, INPUT_FIELDS + ['EZHit_probability'])
    if unique_keys(rows, 'Official output') != keys:
        raise ValueError('Official output changed prediction_key order/count')
    for x,y in zip(rec, rows):
        if any(x[k] != y[k] for k in ('sequence','reaction_smiles')):
            raise ValueError(f"Official output changed input identity: {x['prediction_key']}")
    ckpt_id = '|'.join(CHECKPOINTS)
    result = []
    for r in rows:
        v = float(r['EZHit_probability'])
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"Invalid probability: {r['prediction_key']}")
        result.append(dict(prediction_key=r['prediction_key'], model_name='EzHit', endpoint='reaction_compatibility', y_pred_raw=v, raw_scale='sigmoid_ensemble_probability', y_pred_value=v, prediction_unit='unitless', y_pred_score=v, prediction_status='OK', error_code='', checkpoint_id=ckpt_id))
    if sha256(inp) != input_hash:
        raise RuntimeError('Input file changed during inference')
    with out.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(result)
    config = dict(protocol='corrected_v3_ezhit_general', source=str(source), checkpoint_paths=list(map(str,checkpoints)), checkpoint_id=ckpt_id, prott5=str(prott5), resource_sha256=resources, flags=FLAGS, preserve_direction_flag_passed=False, source_defaults_preserved=True, command=cmd, wrapper_sha256=sha256(Path(__file__)), python=sys.version, dependency_versions=dependency_versions(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), input_path=str(inp), input_sha256=input_hash, prediction_path=str(out), prediction_sha256=sha256(out), raw_prediction_path=str(raw), raw_prediction_sha256=sha256(raw), n_rows=len(result), historical_identity_verified=False)
    with manifest.open('x',encoding='utf-8') as f:
        json.dump(config,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(f'[EzHit] Saved {out} (n={len(result)})')
    print(f'[EzHit] Raw: {raw}\n[EzHit] Manifest: {manifest}')

if __name__=='__main__': main()
