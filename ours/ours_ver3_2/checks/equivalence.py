"""Numerical equivalence gates for the ver3.1 cleanup."""
from __future__ import annotations
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from ours.ours_ver3_2.pipeline.build_residuals import residual_bank

PROJECT_ROOT=Path(__file__).resolve().parents[3]
PACKAGE=Path(__file__).resolve().parents[1]

def _digest(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def run_equivalence(verbose=True):
    manifest=json.loads((PACKAGE/'checks/frozen_hashes.json').read_text());results=[]
    for seed in manifest['equivalence_seeds']:
        raw=PROJECT_ROOT/f'dataset/normal/train/normal_v3__train__seed{seed}.npz'
        corrected=PROJECT_ROOT/f'report_thesis/test_ver3_1/fit_all_check/banks/train/normal_v3__train__seed{seed}.npz'
        if not raw.exists() or not corrected.exists():raise RuntimeError(f'missing equivalence source for seed {seed}')
        with tempfile.TemporaryDirectory() as directory:
            built=Path(directory)/raw.name;residual_bank(raw,built)
            with np.load(built,allow_pickle=False) as a,np.load(corrected,allow_pickle=False) as b:
                if not np.allclose(a['time'],b['time'],rtol=0,atol=1e-12):raise RuntimeError(f'time mismatch seed {seed}')
                if not np.allclose(a['mode_probability'],b['mode_probability'],rtol=0,atol=1e-12):raise RuntimeError(f'mode mismatch seed {seed}')
                # The canonical ver3.1 Normal-Train bank is the registered
                # reference. P1--P5 occupy the same numeric columns despite the
                # public-name cleanup.
                if not np.allclose(a['scores'][:,:22],b['scores'][:,:22],rtol=0,atol=1e-12,equal_nan=True):raise RuntimeError(f'P1--P5 mismatch seed {seed}')
                expected=manifest['p6_reference_hashes'][str(seed)]
                if _digest(a['scores'][:,22:])!=expected['values'] or _digest(a['valid'][:,22:])!=expected['valid']:
                    raise RuntimeError(f'P6 mismatch seed {seed}')
        results.append(seed)
        if verbose:print(f'[equivalence] seed {seed}: PASS',flush=True)
    return {'seeds':results,'atol':1e-12,'status':'PASS'}

if __name__=='__main__':run_equivalence()
