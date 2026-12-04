"""Output layer: score caches, alarm events and run summaries.

score cache  <episode>__scores.npz   time, relation_names, relation_t, max_t,
                                      statistic_t, conditional_t, mode_probability,
                                      threshold, event_index
events       events.csv / events.json one row per alarm event: episode, time,
                                      dominant relation, max-T, relation scores
summary      summary.csv              one row per episode: alarms, hours, first
                                      alarm, attack onset, latency, fall time
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from monitor.statistics.fusion import REL


def write_scores(result, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, time=result.time, relation_names=np.asarray(REL), relation_t=result.relation_t,
        max_t=result.max_t, statistic_t=result.statistic_t, conditional_t=result.conditional_t,
        mode_probability=result.mode_probability, threshold=np.asarray(result.threshold),
        event_index=np.asarray(result.events, np.int64), source_episode=np.asarray(result.episode),
        terminal_trimmed=np.asarray(result.trim is not None),
        terminal_trim_metadata=np.asarray("" if result.trim is None else json.dumps(result.trim)))
    return path


def event_rows(result) -> list[dict]:
    rows = []
    for index, relation in zip(result.events, result.event_relations()):
        row = {"episode": result.episode, "time_s": round(float(result.time[index]), 4),
               "relation": relation, "max_t": float(result.max_t[index])}
        row.update({f"{name}_t": float(value) for name, value in zip(REL, result.relation_t[index])})
        rows.append(row)
    return rows


def summary_row(result, labels: dict | None = None) -> dict:
    labels = labels or {}
    hours = float(result.time[-1] - result.time[0]) / 3600.0 if len(result.time) > 1 else 0.0
    first = float(result.event_times[0]) if len(result.events) else None
    onset = labels.get("attack_onset_s")
    after = [float(t) for t in result.event_times if onset is not None and t >= onset]
    attack = labels.get("attack") or {}
    return {
        "episode": result.episode,
        "alarms": int(len(result.events)),
        "hours": hours,
        "alarms_per_hour": len(result.events) / hours if hours else None,
        "first_alarm_s": first,
        "first_alarm_relation": result.event_relations()[0] if len(result.events) else "",
        "attack_code": attack.get("code", ""),
        "attack_onset_s": onset,
        "alarms_before_onset": (sum(t < onset for t in result.event_times) if onset is not None else None),
        "first_alarm_after_onset_s": after[0] if after else None,
        "latency_s": (after[0] - onset) if after else None,
        "fall_time_s": labels.get("fall_time_s"),
        "terminal_trimmed": result.trim is not None,
    }


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(payload, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    return path
