"""Fail-closed ver3.2 evaluation preflight."""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path
import numpy as np
from ours.ours_ver3_2.checks.equivalence import run_equivalence

PROJECT_ROOT=Path(__file__).resolve().parents[3];PACKAGE=Path(__file__).resolve().parents[1]
PATTERNS=(re.compile(r'\[\s*(?:0\s*)?::\s*(?:10|stride)\s*\]'),re.compile(r'\[\s*(?:0\s*)?::\s*(?:10|stride)\s*,'),re.compile(r'%\s*(?:10|stride)\s*==\s*0'))

def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check_artifacts(manifest):
    for relative,expected in manifest['frozen_files'].items():
        path=PACKAGE/relative
        if not path.exists() or _sha(path)!=expected:raise RuntimeError(f'frozen hash mismatch: {relative}')
def check_time_grids():
    for split in ('calibration','test'):
        for path in (PROJECT_ROOT/'dataset/normal'/split).glob('*.npz'):
            with np.load(path,allow_pickle=False) as z:t=np.asarray(z['time'],float)
            expected=.01*np.arange(1,len(t)+1)
            if not np.allclose(t,expected,rtol=0,atol=1e-9):raise RuntimeError(f'bad 100-Hz grid: {path}')
def find_zero_phase_replays():
    hits=[]
    for base in (PROJECT_ROOT/'ours',PROJECT_ROOT/'tools',PROJECT_ROOT/'baselines'):
        for path in base.rglob('*.py'):
            if 'archive' in path.parts or 'history' in path.parts or '__pycache__' in path.parts:continue
            for number,line in enumerate(path.read_text(errors='ignore').splitlines(),1):
                if '# preflight: post-100Hz' in line:continue
                if '%' in line and ('print' in line or re.search(r'if\s+(?:number|index|i)\s*%',line)):continue
                if any(p.search(line) for p in PATTERNS):hits.append(f'{path.relative_to(PROJECT_ROOT)}:{number}')
    return hits
def run_preflight(verbose=True):
    manifest=json.loads((PACKAGE/'checks/frozen_hashes.json').read_text());check_artifacts(manifest);check_time_grids()
    hits=find_zero_phase_replays()
    if hits:raise RuntimeError('zero-phase replay candidates: '+', '.join(hits))
    result=run_equivalence(verbose=verbose)
    if verbose:print('[ours_ver3.2 preflight] PASS: hashes; time grid; replay equivalence',flush=True)
    return result

if __name__=='__main__':run_preflight()
