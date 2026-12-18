"""Resolve a single model's adapter, leaving native options intact."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'ab'))
from settings import CACHE_DIR, MODELS_DIR, ENVS_DIR


def main(model):
    parser = argparse.ArgumentParser(description=f'{model} model entry point')
    parser.add_argument('--dry-run', action='store_true', help='Print the command without executing it')
    parser.add_argument('protocol', choices=['ab','d','prepared','author'])
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    options = args.options
    python = ENVS_DIR/model/'bin/python'
    if args.protocol == 'ab':
        command = [python, ROOT/'ab'/f'{model}.py']
    elif args.protocol == 'author':
        if any(arg.split('=')[0] in {'--model','--models'} for arg in options):
            parser.error('The entry point supplies the model and model root.')
        command = [python, '-m', 'models.ab.author', 'infer', '--model', model, '--models', MODELS_DIR]
    elif args.protocol == 'd':
        command = [sys.executable, ROOT/'d/infer.py', model]
    elif model == 'ezspecificity':
        command = [python, ROOT/'d/infer_ezspecificity.py']
    elif model == 'enzymecage':
        command = [python, ROOT/'d/cage_followup.py']
    else:
        command = [python, ROOT/'d/native.py', model]
    command = [str(x) for x in command] + options
    if args.dry_run:
        import shlex
        print(shlex.join(command))
        return
    env = dict(os.environ, BENCHMARK2_MODELS=str(MODELS_DIR),
               BENCHMARK2_PRETRAINED=str(CACHE_DIR/'pretrained'), BENCHMARK2_ENVS=str(ENVS_DIR),
               PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(command, check=True, env=env)
