from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChannelValue:
    pre: np.ndarray
    post: np.ndarray
    timestamp: float
    updated: bool = True


def identity_value(value, timestamp, updated=True):
    pre = np.asarray(value).copy()
    return ChannelValue(pre=pre, post=pre.copy(), timestamp=float(timestamp), updated=updated)
