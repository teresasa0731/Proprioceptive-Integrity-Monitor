"""Chain the six layers for one episode.

    episode.npz --io--> S0 at 100 Hz
                --residuals + contact (online HSMM)--> residual bank (28 columns)
                --statistics--> relation scores P1..P6 and max-T
                --alarm--> alarm events
                --output--> score cache, events, summary

Everything is causal: each sample uses only past and present measurements.
The implementation replays a recorded episode; it is not a real-time loop.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from monitor.alarm import alarm_events, load_threshold
from monitor.io.episode import (check_episode, source_stride, trim_terminal_partial,
                                validate_bank_grid)
from monitor.residuals.bank import residual_bank
from monitor.statistics.fusion import REL, score_episode

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def load_models(root: Path = ARTIFACTS) -> tuple[dict, dict, dict]:
    """Frozen physical, soft (mode-conditional) and tail models.

    These are numpy-only pickles written with numpy >= 2; load only files you trust.
    """
    root = Path(root)
    return tuple(pickle.load((root / name).open("rb"))
                 for name in ("physical_model.pkl", "soft_model.pkl", "tail_model.pkl"))


def load_bank(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


@dataclass
class Result:
    episode: str
    time: np.ndarray
    relation_t: np.ndarray          # (n, 6) tail score per relation
    max_t: np.ndarray               # (n,)   max over relations
    statistic_t: np.ndarray         # (n, 6) EWMA statistic before the tail transform
    conditional_t: np.ndarray       # (n, 6, 4) evidence per relation and contact mode
    mode_probability: np.ndarray    # (n, 4) contact-mode posterior
    threshold: float
    events: np.ndarray              # sample indices of alarm onsets
    trim: dict | None = None
    extra: dict = field(default_factory=dict)

    @property
    def event_times(self) -> np.ndarray:
        return self.time[self.events]

    def event_relations(self) -> list[str]:
        """Relation with the largest score at each alarm onset."""
        return [REL[int(np.nanargmax(self.relation_t[i]))] for i in self.events]


class Monitor:
    def __init__(self, artifacts: Path = ARTIFACTS, threshold: float | None = None):
        self.artifacts = Path(artifacts)
        self.models = load_models(self.artifacts)
        self.threshold = (load_threshold(self.artifacts / "thresholds.json") if threshold is None
                          else float(threshold))
        contact = self.artifacts / "contact_model.npz"
        self.contact_model = contact if contact.exists() else ARTIFACTS / "contact_model.npz"

    def build_bank(self, source: Path, bank: Path) -> dict | None:
        """Residual + contact layers: write the 100 Hz residual bank of ``source``."""
        check_episode(source)
        bank.parent.mkdir(parents=True, exist_ok=True)
        partial = bank.with_name(f"{bank.stem}.partial.npz")
        partial.unlink(missing_ok=True)
        try:
            residual_bank(source, partial, stride=source_stride(source),
                          contact_model=self.contact_model)
            trim = trim_terminal_partial(partial, source)
            validate_bank_grid(partial)
            partial.replace(bank)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return trim

    def score_bank(self, bank: Path, name: str = "", trim: dict | None = None) -> Result:
        """Statistics + alarm layers on an existing residual bank."""
        episode = load_bank(bank)
        relation_t, max_t, conditional_t, statistic_t = score_episode(episode, *self.models)
        time = np.asarray(episode["time"], float)
        events = alarm_events(max_t, time, self.threshold)
        return Result(name or bank.name, time, relation_t, max_t, statistic_t, conditional_t,
                      np.asarray(episode["mode_probability"], float), self.threshold, events, trim)

    def run(self, source: Path, workdir: Path, keep_bank: bool = True) -> Result:
        source = Path(source)
        bank = Path(workdir) / "banks" / source.name
        trim = None if (keep_bank and bank.exists()) else self.build_bank(source, bank)
        result = self.score_bank(bank, source.name, trim)
        if not keep_bank:
            bank.unlink(missing_ok=True)
        return result
