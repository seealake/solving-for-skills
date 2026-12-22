"""Declarative experiment settings; workers can select a different JSON file."""
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get('ORS_SCENE_FORMAL_CONFIG', Path(__file__).with_suffix('.json'))).resolve()
CFG = json.loads(CONFIG_PATH.read_text())

def path(key):
    p = Path(CFG['paths'][key])
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()

def fold_is_validation(episodes):
    return episodes % CFG['data']['fold_count'] == CFG['data']['validation_fold']

def replicas():
    counts = {len(v) for v in CFG['seeds']['models'].values()}
    assert len(counts) == 1
    return next(iter(counts))

def operation_tolerances(names):
    return [CFG['execution']['operation_tolerances'][name] for name in names]
