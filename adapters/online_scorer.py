"""Causal one-tick version of the frozen ver3.2 scoring layer.

Same equations as ``ours_ver3_2.scoring.normalization`` and ``.fusion``:
physical normalization (P1, P6) -> mode-conditional robust z -> per-relation
quadratic form -> posterior-weighted EWMA (P3-P5) -> empirical tail score ->
max-T.  Fitted values come only from the frozen artifacts; nothing is refit.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

RELATIONS = ("P1", "P2", "P3", "P4", "P5", "P6")
TEMPORAL = np.array([2, 3, 4])            # P3, P4, P5
LOADED = np.asarray(((1, 0), (1, 1), (0, 1), (1, 1)), float)
PROBABILITY_FLOOR = 1e-4


class _Unpickler(pickle.Unpickler):
    """Artifacts were written with NumPy 2; allow reading them on NumPy 1."""

    def find_class(self, module, name):
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_artifacts(root: Path) -> dict[str, Any]:
    """Load the frozen models and threshold after checking their SHA-256."""
    package = Path(root) / "ours/ours_ver3_2"
    frozen = json.loads((package / "checks/frozen_hashes.json").read_text())["frozen_files"]
    out = {}
    for key, name in (("physical", "physical_model.pkl"), ("soft", "soft_model.pkl"),
                      ("tail", "tail_model.pkl"), ("thresholds", "thresholds.json")):
        path = package / "artifacts" / name
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != frozen[f"artifacts/{name}"]:
            raise RuntimeError(f"frozen artifact hash mismatch: {path}")
        with path.open("rb") as handle:
            out[key] = json.load(handle) if name.endswith(".json") else _Unpickler(handle).load()
    return out


class OnlineScorer:
    def __init__(self, artifacts: dict[str, Any]):
        physical, soft, tail = artifacts["physical"], artifacts["soft"], artifacts["tail"]
        names = list(soft["names"])
        width = len(names)
        self.location = np.asarray(soft["location"], float)
        self.scale = np.asarray(soft["scale"], float)
        self.half_life_s = float(soft["half_life_s"])

        # Which (mode, component) pairs are physically applicable.
        domain = np.ones((4, width))
        for j, name in enumerate(names):
            if name.startswith(("p3.left", "p6.foot0")):
                domain[:, j] = LOADED[:, 0]
            elif name.startswith(("p3.right", "p6.foot1")):
                domain[:, j] = LOADED[:, 1]
            elif name.startswith("p4."):
                domain[:, j] = (0, 1, 0, 1)
            elif name.startswith("p5.left"):
                domain[:, j] = 1 - LOADED[:, 0]
            elif name.startswith("p5.right"):
                domain[:, j] = 1 - LOADED[:, 1]
        self.domain = domain > 0
        self.group = np.zeros((width, 6))
        self.precision = np.zeros((4, width, width))
        for r, relation in enumerate(RELATIONS):
            index = np.asarray(soft["groups"][relation], int)
            self.group[index, r] = 1
            for m in range(4):
                self.precision[m][np.ix_(index, index)] = soft["precision"][(relation, m)]
        prefixes = ("p3.left", "p3.right", "p4.", "p5.left", "p5.right")
        self.gated = [np.array([j for j, n in enumerate(names) if n.startswith(p)], int)
                      for p in prefixes]

        p1 = physical["p1_motion_uncertainty"]
        self.p1_index = np.asarray(p1["index"], int)
        self.p1_base = np.asarray(p1["base"], float)
        self.p1_delay = float(p1["alignment_uncertainty_bound_s"])
        self.p1_cap = float(p1["max_scale_multiplier"]) * self.p1_base
        self.p1_horizon = float(p1["horizon_s"])
        p6 = physical["p6_uncertainty"]
        self.p6_index = np.asarray(p6["index"], int).reshape(2, 3)
        self.p6_location = np.asarray(p6["location"], float)
        self.p6_variance = np.asarray(p6["scale"], float) ** 2
        self.reference = [np.asarray(tail["reference"][r], float) for r in RELATIONS]
        self.reset(0.01)

    def reset(self, dt: float) -> None:
        self.decay = float(np.exp(-np.log(2.0) * max(dt, 0.0) / max(self.half_life_s, 1e-6)))
        self.numerator = np.zeros((3, 4))
        self.denominator = np.zeros((3, 4))
        self.previous_dq = None
        self.previous_tx = None
        self.acc_sum = np.zeros(12)
        self.acc_count = np.zeros(12)
        self.acc_history = deque()     # (timestamp, sum before, count before)

    def _acceleration_rms(self, dq: np.ndarray, tx: float) -> np.ndarray:
        self.acc_history.append((tx, self.acc_sum.copy(), self.acc_count.copy()))
        if self.previous_dq is not None:
            acc = np.abs(dq - self.previous_dq) / max(tx - self.previous_tx, 1e-12)
            self.acc_sum += np.nan_to_num(acc) ** 2
            self.acc_count += np.isfinite(acc)
        self.previous_dq, self.previous_tx = dq.copy(), tx
        while self.acc_history[0][0] < tx - self.p1_horizon:
            self.acc_history.popleft()
        _, start_sum, start_count = self.acc_history[0]
        count = self.acc_count - start_count
        return np.sqrt(np.divide(self.acc_sum - start_sum, count,
                                 out=np.full(12, np.nan), where=count > 0))

    def _normalize(self, residual, valid, mode, rms):
        x = np.array(residual, float)
        ok = np.array(valid, bool)
        i = self.p1_index
        scale = np.minimum(np.sqrt(self.p1_base ** 2 + (self.p1_delay * rms) ** 2), self.p1_cap)
        x[i] /= np.maximum(scale, 1e-12)
        ok[i] &= np.isfinite(x[i])
        for foot in range(2):
            raw = mode * LOADED[:, foot]
            total = float(raw.sum())
            weight = raw / max(total, 1e-12)
            location = self.p6_location[foot]
            mean = location @ weight
            variance = (self.p6_variance[foot] + (location - mean[:, None]) ** 2) @ weight
            j = self.p6_index[foot]
            x[j] = np.sqrt(min(max(total, 0.0), 1.0)) * np.maximum(
                0, (x[j] - mean) / np.sqrt(np.maximum(variance, 1e-12)))
            ok[j] &= total > PROBABILITY_FLOOR
        left = mode[0] + mode[1] + mode[3]
        right = mode[2] + mode[1] + mode[3]
        for j, probability in zip(self.gated, (left, right, mode[1] + mode[3], 1 - left, 1 - right)):
            if not probability > PROBABILITY_FLOOR:
                ok[j] = False
        return x, ok

    def step(self, obs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        mode = np.asarray(result["mode_probability"], float)
        rms = self._acceleration_rms(np.asarray(obs["txpdo.dq"], float),
                                     float(obs.get("txpdo.timestamp", obs["time"])))
        x, ok = self._normalize(result["residual"], result["valid"], mode, rms)
        weight = np.clip(np.nan_to_num(mode), 0.0, 1.0)

        # Q[relation, mode]: covariance-aware squared z per relation and mode.
        use = self.domain & (weight[:, None] > 0) & (ok & np.isfinite(x))[None, :]
        z = np.where(use, np.maximum((np.where(use, x, 0.0) - self.location) / self.scale, 0.0), 0.0)
        count = use @ self.group
        quadratic = (z * np.matmul(self.precision, z[:, :, None])[:, :, 0]) @ self.group
        q = np.where(count > 0, quadratic / np.maximum(count, 1), np.nan).T

        # Never-reset EWMA per mode for P3-P5; P1, P2, P6 are instantaneous.
        finite = np.isfinite(q[TEMPORAL])
        w = np.where(finite, weight, 0.0)
        self.numerator = self.decay * self.numerator + w * np.nan_to_num(q[TEMPORAL])
        self.denominator = self.decay * self.denominator + w
        state = q.copy()
        state[TEMPORAL] = np.divide(self.numerator, self.denominator,
                                    out=np.full((3, 4), np.nan), where=self.denominator > 1e-8)
        active = np.isfinite(state) & (weight > 0)
        total = np.where(active, weight, 0.0).sum(axis=1)
        statistic = np.divide(np.where(active, state * weight, 0.0).sum(axis=1), total,
                              out=np.full(6, np.nan), where=total > 0)

        score = np.full(6, np.nan)
        for r, reference in enumerate(self.reference):
            if np.isfinite(statistic[r]):
                n = len(reference)
                rank = int(reference.searchsorted(statistic[r], side="left"))
                score[r] = -np.log((n - rank + 1.0) / (n + 1.0))
        has_score = bool(np.isfinite(score).any())
        top = int(np.nanargmax(score)) if has_score else -1
        return {"statistic": statistic, "relation_score": score,
                "max_t": float(score[top]) if has_score else float("nan"),
                "top_relation": RELATIONS[top] if has_score else ""}
