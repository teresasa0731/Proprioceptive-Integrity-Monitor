"""Normal-Train-only fitting of the statistical layer, and threshold calibration.

Order (each step uses only Normal-Train residual banks):
  1. P1 motion-uncertainty scale and P6 mode-mixture location/scale  -> physical model
  2. mode-conditional robust location/scale and per-relation precision -> soft model
     (P5 precision is inherited from the registered ver3 value, as in ver3.1)
  3. EWMA statistics on Normal-Train -> empirical tail reference      -> tail model
Calibration (Normal-Calibration only): bisection on the max-T threshold so that
5/5-persistence + 1 s refractory events stay within 3 per hour.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from monitor.alarm.alarm import calibrate_threshold
from monitor.statistics.fit_functions import (fit_p1_motion_uncertainty, fit_p6_uncertainty,
                                              fit_soft_model, fit_tail_reference)
from monitor.statistics.fusion import REL, conditional_values, mode_evidence, score_episode, soft_statistics

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
P5_PRECISION = ARTIFACTS / "registered_p5_precision.json"
HALF_LIFE_S = 0.25


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def relation_groups(names: list[str]) -> dict[str, np.ndarray]:
    return {rel: np.asarray([i for i, n in enumerate(names) if n.split(".", 1)[0].upper() == rel])
            for rel in REL}


def registered_p5_precision(path: Path = P5_PRECISION) -> dict[int, np.ndarray]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != "ours-ver3.1-registered-p5-precision-v1":
        raise RuntimeError("unexpected registered P5 precision schema")
    return {mode: np.asarray(payload["precision"][str(mode)], float) for mode in range(4)}


def fit_models(train_banks: list[Path], inherit_p5_precision: bool = True) -> dict:
    episodes = [load(Path(p)) for p in train_banks]
    if not episodes:
        raise ValueError("empty Normal-Train set")
    names = episodes[0]["names"].astype(str).tolist()
    groups = relation_groups(names)
    physical = {"method": "ours_ver3.1", "names": names, "groups": groups,
                "p4_min_double_probability": 0.1, "exposure_width": 5,
                "p1_motion_uncertainty": fit_p1_motion_uncertainty(episodes, names),
                "p6_uncertainty": fit_p6_uncertainty(episodes, names)}
    items = [(e, *conditional_values(e, physical)) for e in episodes]
    fitted = fit_soft_model(items, names, groups)
    if inherit_p5_precision:
        for mode, matrix in registered_p5_precision().items():
            fitted["precision"][("P5", mode)] = matrix.copy()
    soft = {"method": "ours_ver3.1", "fit_cohort": "Normal-Train only", "names": names,
            "groups": groups, "half_life_s": HALF_LIFE_S, **fitted}
    statistics = [soft_statistics(mode_evidence(e, physical, soft), e["mode_probability"],
                                  e["time"], HALF_LIFE_S) for e in episodes]
    tail = fit_tail_reference(statistics, stride=5)
    return {"physical_model": physical, "soft_model": soft, "tail_model": tail}


def calibrate(models: dict, calibration_banks: list[Path], budget_per_hour: float = 3.0) -> dict:
    series, hours = [], 0.0
    for path in calibration_banks:
        episode = load(Path(path))
        _, max_t, _, _ = score_episode(episode, models["physical_model"], models["soft_model"],
                                       models["tail_model"])
        time = np.asarray(episode["time"], float)
        series.append((max_t, time))
        hours += (time[-1] - time[0]) / 3600.0
    return calibrate_threshold(series, budget_per_hour, hours)


def save(models: dict, threshold: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("physical_model", "soft_model", "tail_model"):
        with (out_dir / f"{name}.pkl").open("wb") as handle:
            pickle.dump(models[name], handle)
    (out_dir / "thresholds.json").write_text(json.dumps({
        "method": "ours_ver3.1", "fit": "Normal-Train only", "calibration": "Normal-Calibration only",
        "operating_points": {"primary": threshold},
        "event_rule": "max-T -> 5/5 persistence -> 1 s refractory"}, indent=2) + "\n")
