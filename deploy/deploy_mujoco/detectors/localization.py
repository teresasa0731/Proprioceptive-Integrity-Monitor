"""Readable rule-based localization for fused invariant alarms."""
from collections import deque

import numpy as np


class SignatureLocalizer:
    """Aggregate detector-only exceedances over a causal post-alarm window."""
    RESIDUALS = ("e1_left", "e1_right", "r3_left", "r3_right",
                 "e2p_dist", "e2p_vec", "e2_z", "inv1_common")

    def __init__(self, config, dt):
        self.window_steps = max(1, int(round(float(config["window_ms"])*1e-3/dt)))
        self.common_threshold = float(config["common_score_threshold"])
        self.groups = {key: np.asarray(value, int)
                       for key, value in config["joint_groups"].items()}
        self.history = deque(maxlen=self.window_steps)

    def reset(self): self.history.clear()

    def update(self, exceedances, common_score=np.nan):
        row = {key: bool(exceedances.get(key, False)) for key in self.RESIDUALS}
        # Candidate common evidence is aggregated across the window.  Left and
        # right support need not occur in the same 1 kHz sample.
        row["inv1_common"] = row["inv1_common"] or (
            np.isfinite(common_score) and common_score >= self.common_threshold
            and (row["e1_left"] or row["e1_right"]))
        self.history.append(row)
        return row

    def signature(self):
        result={key: any(row[key] for row in self.history) for key in self.RESIDUALS}
        result["inv1_common"]=(result["inv1_common"] and result["e1_left"]
                              and result["e1_right"])
        return result

    def channel(self):
        s = self.signature()
        if s["inv1_common"] or ((s["e2p_vec"] or s["e2_z"]) and not s["e2p_dist"]):
            return "imu"
        left = int(s["e1_left"]) + int(s["r3_left"])
        right = int(s["e1_right"]) + int(s["r3_right"])
        if left and not right: return "left_leg"
        if right and not left: return "right_leg"
        if s["e2p_dist"] and left != right:
            return "left_leg" if left > right else "right_leg"
        return "unknown"

    def joint(self, six_d_scores=None, inv1_scores=None):
        """Return local 0..5 joint or, without 6-D evidence, a joint group."""
        if six_d_scores is not None:
            score = np.asarray(six_d_scores, float)
            if score.shape == (6,) and np.any(np.isfinite(score)):
                return {"level": "joint", "value": int(np.nanargmax(score))}
        if inv1_scores is None:
            return {"level": "none", "value": None}
        score = np.asarray(inv1_scores, float)
        totals = {name: float(np.nansum(score[index]))
                  for name, index in self.groups.items()}
        return {"level": "group", "value": max(totals, key=totals.get)}
