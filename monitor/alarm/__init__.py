"""Alarm layer: max-T > threshold for 5 of 5 samples, then 1 s refractory.

The threshold is calibrated on Normal-Calibration only, to <= 3 alarm events
per hour (``calibrate_threshold``).
"""
import json
from pathlib import Path

from monitor.alarm.alarm import alarm_events, calibrate_threshold, five_of_five, refractory_events

THRESHOLDS = Path(__file__).resolve().parents[1] / "artifacts" / "thresholds.json"


def load_threshold(path: Path = THRESHOLDS, operating_point: str = "primary") -> float:
    return float(json.loads(Path(path).read_text())["operating_points"][operating_point]["threshold"])


__all__ = ["alarm_events", "calibrate_threshold", "five_of_five", "refractory_events", "load_threshold"]
