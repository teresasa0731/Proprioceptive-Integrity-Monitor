"""Offline contact-phase fitting (Normal-Train only, no simulator contact truth).

1. ``build_feature_cache``: run the causal feature extractor over each episode
   and record, per sample, the 7 features of each foot and the binary support
   decision of the torque-based ground-reaction estimator (``hard_loaded``,
   hysteresis 100 N on / 40 N off, 10 ms dwell).  ``hard_loaded`` is the only
   label source.
2. ``fit_contact_model``: turn ``hard_loaded`` into per-foot phases (swing,
   loading, stable, unloading; 5-sample edges) and coupled modes; fit robust
   (median/MAD) Student-t emissions per phase, phase priors, and mode exit
   probabilities from run lengths (minimum dwell 5/2/5/2 samples).  The two
   torque-derived features (vertical wrench and its slope) are pooled across
   phases so the HSMM cannot simply copy the label source.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from monitor.contact.features import FEATURE_NAMES, ContactFeatureExtractor
from monitor.contact.online_hsmm import MODE_NAMES
from monitor.io.episode import load_observations
from monitor.statistics.fit_functions import coupled_mode_labels, fit_hsmm, macro_labels

__all__ = ["build_feature_cache", "episode_features", "fit_contact_model",
           "save_contact_model", "macro_labels", "coupled_mode_labels"]


def episode_features(source: Path, extractor: ContactFeatureExtractor | None = None) -> dict:
    """Features (n, 2, 7) and pseudo-label hard_loaded (n, 2) of one episode at 100 Hz."""
    extractor = extractor or ContactFeatureExtractor()
    stream = load_observations(source)
    extractor.reset(stream.metadata)
    features = np.empty((len(stream), 2, len(FEATURE_NAMES)), float)
    hard = np.zeros((len(stream), 2), bool)
    for k in range(len(stream)):
        features[k], gate = extractor.step(
            stream.sample(k), {"time": float(stream.time[k]), "imu_timestamp": float(stream.imu_timestamp[k])})
        hard[k] = gate["support"]
    return {"time": stream.time, "features": features, "hard_loaded": hard}


def build_feature_cache(sources: list[Path], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    extractor = ContactFeatureExtractor()
    written = []
    for source in sources:
        target = out_dir / Path(source).name
        if not target.exists():
            item = episode_features(Path(source), extractor)
            np.savez_compressed(target, features=item["features"], hard_loaded=item["hard_loaded"])
        written.append(target)
    return written


def fit_contact_model(cache_paths: list[Path]) -> dict:
    episodes = []
    for path in cache_paths:
        with np.load(path, allow_pickle=False) as data:
            if "gt_contact" in data.files:
                raise RuntimeError(f"simulator contact truth found in fit input: {path}")
            episodes.append({"features": np.asarray(data["features"]),
                             "hard_loaded": np.asarray(data["hard_loaded"])})
    return fit_hsmm(episodes)


def save_contact_model(model: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, location=model["location"], scale=model["scale"],
                        phase_prior=model["phase_prior"],
                        exit_probability=model["coupled_hsmm_exit_probability"],
                        coupled_hsmm_exit_probability=model["coupled_hsmm_exit_probability"],
                        feature_names=np.asarray(FEATURE_NAMES), mode_names=np.asarray(MODE_NAMES),
                        torque_features_discriminative=np.asarray(False))
    return path
