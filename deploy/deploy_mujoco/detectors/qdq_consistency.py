"""Observed-only encoder position/velocity consistency residual."""
from collections import deque
import time

import numpy as np


class QDQConsistencyDetector:
    """Causal multi-window check using only same-PDO q and dq samples."""

    required_observed = frozenset(("observed_q", "observed_dq"))

    def __init__(self, dt, windows_ms=(20, 50, 100, 200), integration="trapezoidal"):
        self.dt=float(dt);self.windows_ms=tuple(int(x) for x in windows_ms)
        if integration not in ("trapezoidal", "right", "left"):
            raise ValueError(f"unsupported q-dq integration: {integration}")
        self.integration=integration
        self.window_steps=tuple(max(1,int(round(x*1e-3/self.dt))) for x in self.windows_ms)
        self.history=deque(maxlen=max(self.window_steps)+1);self.integral=None;self.previous_dq=None

    def reset(self):
        self.history.clear();self.integral=None;self.previous_dq=None

    def step(self, observed):
        start=time.perf_counter_ns();forbidden=[k for k in observed if k.startswith("gt_") or k.startswith("true_")]
        if forbidden:raise ValueError(f"q-dq consistency received forbidden fields: {forbidden}")
        missing=self.required_observed-set(observed)
        if missing:raise KeyError(f"q-dq consistency missing fields: {sorted(missing)}")
        q=np.asarray(observed["observed_q"],float);dq=np.asarray(observed["observed_dq"],float)
        if self.integral is None:self.integral=np.zeros_like(dq)
        elif self.integration=="right":self.integral=self.integral+dq*self.dt
        elif self.integration=="left":self.integral=self.integral+self.previous_dq*self.dt
        else:self.integral=self.integral+.5*(dq+self.previous_dq)*self.dt
        self.previous_dq=dq.copy()
        self.history.append((q.copy(),self.integral.copy()));residual=np.full((len(self.window_steps),len(q)),np.nan);valid=np.zeros(len(self.window_steps),bool)
        for index,steps in enumerate(self.window_steps):
            if len(self.history)>steps:
                q0,integral0=self.history[-steps-1];residual[index]=(q-q0)-(self.integral-integral0);valid[index]=True
        return {"r_qdq":residual,"valid":valid,"compute_ns":np.int64(time.perf_counter_ns()-start)}
