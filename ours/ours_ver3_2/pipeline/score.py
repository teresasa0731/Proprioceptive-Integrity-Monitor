"""Load frozen ver3.2 artifacts and score a native residual bank."""
from __future__ import annotations
import pickle
from datetime import datetime
from pathlib import Path
import numpy as np
from ours.ours_ver3_2.scoring.fusion import score_episode

ARTIFACTS=Path(__file__).resolve().parents[1]/'artifacts'
REPO_ROOT=Path(__file__).resolve().parents[3]
PROGRESS_LOG=REPO_ROOT/'report_thesis/test_ver3_2/progress.log'

def _assert_100hz_bank(episode, path):
    """Guard the frozen scorer against accidentally supplied 1 kHz banks."""
    t=np.asarray(episode.get('time', []), dtype=float)
    dt=float(np.median(np.diff(t))) if t.size >= 2 else float('nan')
    if not np.isfinite(dt) or abs(dt-0.01) > 1e-6:
        msg=(f'ver3.2 bank time-grid assertion failed: path={path} '
             f'points={t.size} median_dt={dt!r} expected=0.01±1e-6')
        PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with PROGRESS_LOG.open('a') as f:
            f.write(f'{datetime.now().astimezone().isoformat(timespec="seconds")} '
                    f'REPLAY_ASSERT_FAIL {msg}\n')
        raise RuntimeError(msg)

def load_bank(path):
    with np.load(path,allow_pickle=False) as z:
        episode={k:np.asarray(z[k]) for k in z.files}
    _assert_100hz_bank(episode, path)
    return episode
def load_models(root=ARTIFACTS):
    root=Path(root)
    return tuple(pickle.load((root/name).open('rb')) for name in ('physical_model.pkl','soft_model.pkl','tail_model.pkl'))
def score(path,models=None):
    episode=load_bank(path);models=load_models() if models is None else models
    relation,maximum,conditional,statistic=score_episode(episode,*models)
    return episode,relation,maximum,conditional,statistic
