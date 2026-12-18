"""Relocate external resources without changing model identities."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv('ENZYMIND_MODELS', ROOT/'public_models')).resolve()
ENVS_DIR = Path(os.getenv('ENZYMIND_ENVS', ROOT/'envs')).resolve()
CACHE_DIR = Path(os.getenv('ENZYMIND_CACHE', ROOT/'cache')).resolve()
WORK_DIR = Path(os.getenv('ENZYMIND_WORK', ROOT/'work')).resolve()
