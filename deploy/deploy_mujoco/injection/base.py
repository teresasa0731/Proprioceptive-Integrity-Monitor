from abc import ABC

import numpy as np


class Injector(ABC):
    """Interface shared by communication and physical-layer injectors."""

    def process(self, channel, signal, timestamp, value):
        return np.asarray(value).copy()

    def apply_plant(self, model, data, timestamp):
        """Apply physical faults immediately before mj_step."""

    def label(self, timestamp, joint_count):
        return {
            "active": False,
            "channel": 0,
            "type": 0,
            "target_mask": np.zeros(joint_count, dtype=np.bool_),
            "strength": 0.0,
            "start_time": np.nan,
            "end_time": np.nan,
        }

    def metadata(self):
        return {"type": "none", "events": []}
