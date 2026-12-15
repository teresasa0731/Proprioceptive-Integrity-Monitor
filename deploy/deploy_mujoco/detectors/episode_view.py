import json

import numpy as np


OBSERVED_SIGNAL_WHITELIST = frozenset(
    {"observed_q", "observed_dq", "observed_tau", "observed_gyro",
     "observed_quaternion"}
)
TIMING_WHITELIST = frozenset({"time", "imu_timestamp"})
GT_GATING_WHITELIST = frozenset(
    {"gt_contact", "gt_foot_fn", "gt_foot_ncon"}
)
GT_EVALUATION_WHITELIST = frozenset(
    {
        "true_q",
        "true_dq",
        "base_position",
        "base_linear_velocity",
        "base_quaternion",
        "base_angular_velocity",
        "gt_foot_fn",
        "gt_foot_ncon",
        "gt_contact",
        "gt_support",
        "gt_foot_point_contact",
        "gt_foot_point_fn",
        "gt_foot_angvel_w",
        "gt_foot_linvel_w",
        "gait_phase",
        "scenario",
        "initialization",
    }
)


class EpisodeView:
    """Explicitly separates detector-visible signals from GT-only data."""

    def __init__(self, episode_path):
        self.data = np.load(episode_path, allow_pickle=False)
        self.metadata = json.loads(str(self.data["metadata_json"]))
        allowed = OBSERVED_SIGNAL_WHITELIST | TIMING_WHITELIST \
            | GT_GATING_WHITELIST | GT_EVALUATION_WHITELIST
        # Fields added in later schemas (e.g. gt_support in v4) may be absent
        # from older episodes; they are simply unavailable rather than fatal.
        optional = frozenset({"gt_support"})
        missing = (allowed - optional) - set(self.data.files)
        if missing:
            raise KeyError(f"episode is missing required fields: {sorted(missing)}")
        self.arrays = {name: self.data[name] for name in allowed
                       if name in self.data.files}

    def close(self):
        self.data.close()

    def __len__(self):
        return len(self.arrays["time"])

    def observed_step(self, index):
        return {name: self.arrays[name][index] for name in OBSERVED_SIGNAL_WHITELIST}

    def timing_step(self, index):
        return {name: self.arrays[name][index] for name in TIMING_WHITELIST}

    def ground_truth_gating(self, index):
        # Temporary exception: the detector may use this interface only for gating.
        return {name: self.arrays[name][index] for name in GT_GATING_WHITELIST}

    def ground_truth_evaluation(self, name):
        if name not in GT_EVALUATION_WHITELIST:
            raise KeyError(f"GT evaluation field is not allowed: {name}")
        if name not in self.arrays:
            raise KeyError(f"GT evaluation field is not in this episode: {name}")
        return self.arrays[name]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
