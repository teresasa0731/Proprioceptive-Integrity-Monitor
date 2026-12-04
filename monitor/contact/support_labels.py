"""Pure-numpy gait labels shared by the simulator logger and offline analysis.

Kept free of MuJoCo imports so analysis scripts can recompute labels from a
logged episode without a simulator installation.
"""
import numpy as np


GAIT_PHASE = {
    "flight": 0,
    "left_single_support": 1,
    "right_single_support": 2,
    "double_support": 3,
}


class SupportTracker:
    """Load-bearing support label with force hysteresis and a minimum dwell.

    ``gt_contact`` (``fn > fn_thresh``) is kept as the raw single-threshold
    ground truth. Near liftoff the residual normal force can hover around that
    threshold for a few milliseconds while geometric contact persists, which
    produces 1-2 ms on/off chatter. ``gt_support`` suppresses it:

    * off -> on  when ``fn > fn_on`` and ``ncon > 0``
    * on  -> off when ``fn < fn_off`` or ``ncon == 0``
    * a state change requested before ``min_dwell_steps`` have elapsed since
      the previous change is ignored, except that ``ncon == 0`` (geometric
      separation) always switches off immediately.

    The tracker is causal so the same rule can be replayed offline by
    :func:`support_from_force` for consistency checks.
    """

    def __init__(self, fn_on, fn_off, min_dwell_steps, num_feet=2):
        self.fn_on = float(fn_on)
        self.fn_off = float(fn_off)
        self.min_dwell_steps = int(min_dwell_steps)
        if not self.fn_on > self.fn_off:
            raise ValueError("support fn_on must be greater than fn_off")
        if self.min_dwell_steps < 1:
            raise ValueError("support min_dwell_steps must be at least 1")
        self.state = np.zeros(num_feet, dtype=np.bool_)
        self.steps_since_change = np.full(num_feet, self.min_dwell_steps, dtype=np.int64)

    def update(self, normal_force, contact_count):
        normal_force = np.asarray(normal_force, dtype=np.float64)
        contact_count = np.asarray(contact_count)
        for foot in range(len(self.state)):
            separated = contact_count[foot] == 0
            if separated:
                desired = False
            elif self.state[foot]:
                desired = normal_force[foot] >= self.fn_off
            else:
                desired = normal_force[foot] > self.fn_on
            if desired != self.state[foot] and (
                separated or self.steps_since_change[foot] >= self.min_dwell_steps
            ):
                self.state[foot] = desired
                self.steps_since_change[foot] = 0
            self.steps_since_change[foot] += 1
        return self.state.copy()


def support_from_force(normal_force, contact_count, fn_on, fn_off, min_dwell_steps):
    """Replay :class:`SupportTracker` over a logged ``(T, 2)`` episode."""
    normal_force = np.asarray(normal_force)
    contact_count = np.asarray(contact_count)
    tracker = SupportTracker(fn_on, fn_off, min_dwell_steps, normal_force.shape[1])
    support = np.empty(normal_force.shape, dtype=np.bool_)
    for index in range(len(normal_force)):
        support[index] = tracker.update(normal_force[index], contact_count[index])
    return support


def gait_phase_array(support):
    """Vectorized :func:`gait_phase_from_contacts` for a ``(T, 2)`` array."""
    support = np.asarray(support, dtype=np.bool_)
    return np.where(
        support[:, 0] & support[:, 1], GAIT_PHASE["double_support"],
        np.where(support[:, 0], GAIT_PHASE["left_single_support"],
                 np.where(support[:, 1], GAIT_PHASE["right_single_support"],
                          GAIT_PHASE["flight"])),
    ).astype(np.uint8)
