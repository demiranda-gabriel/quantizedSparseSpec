"""Select timings completed outside the HQ worker-loss interval."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/'results/P4_astra'


def load():
    return json.loads((ROOT/'worker_recovery.json').read_text())


def utc_time(text):
    return datetime.fromisoformat(text.replace('Z','+00:00')).timestamp()


def eligible(root, paths, epoch):
    marker = root/'plan.json'
    if not marker.exists() or marker.stat().st_mtime < int(epoch['start']):
        return False
    return all(p.is_file() and int(epoch['start']) <= p.stat().st_mtime
               and (epoch['end'] is None or p.stat().st_mtime < int(epoch['end'])) for p in paths)


def real_source(state, cohort, unit):
    key=f'{cohort}/{unit}'
    if key in state['legacy']:
        p=ROOT/key/'result.json'
        if (p.stat().st_mtime >= utc_time(state['first_loss_utc'])
                or hashlib.sha256(p.read_bytes()).hexdigest()!=state['legacy'][key]):
            raise ValueError(f'Pre-loss timing changed in {key}')
        return ROOT/cohort
    for epoch in state['epochs']:
        root=ROOT/epoch['directory']/cohort
        if eligible(root,[root/unit/'result.json'],epoch):
            return root
    return None


def grid_source(state, cohort):
    for epoch in state['epochs']:
        root=ROOT/epoch['directory']/cohort
        if not eligible(root,[root/'DONE'],epoch):
            continue
        units=json.loads((root/'plan.json').read_text())['units']
        if eligible(root,[root/unit['name']/'result.json' for unit in units],epoch):
            return root
    return None


def grid_context_source(state, cohort, batch, context, arms):
    """One plan supplies every arm in a cell, including explicit retry omissions."""
    name=cohort
    if cohort=='grid_1p7b_b64':
        name+='_retry'
    if cohort=='grid_8b_b4' and context>=8192:
        name+='_long'
    for epoch in state['epochs']:
        root=ROOT/epoch['directory']/name
        paths=[root/f'b{batch}_L{context}_{arm}'/'result.json' for arm in arms]
        if eligible(root,paths,epoch):
            return root, None
        if cohort=='grid_1p7b_b64' and eligible(root,[root/'retry_ended.json'],epoch):
            reason=json.loads((root/'retry_ended.json').read_text())['reason']
            if all(eligible(root,[p],epoch) for p in paths if p.exists()):return root,reason
        if cohort=='grid_1p7b_b64' and eligible(root,[root/'FAILED.json'],epoch):
            failure=json.loads((root/'FAILED.json').read_text())
            log=Path(failure['log']).read_text(errors='replace')
            trace=log.strip().splitlines()[-1].split(' Including non-PyTorch')[0]
            if all(eligible(root,[p],epoch) for p in paths if p.exists()):
                return root, f"Single retry stopped at {failure['unit']}. {trace}"
    return None, None
