"""P1: |q(t)-q(t-W)-integral(dq)|/W.

Window: W=0.1 s, trapezoidal integration with timestamp-boundary
interpolation.  Mode: all contact modes.  Components: 12 joints.  Thesis:
Appendix A, P1 joint position--velocity consistency.
"""
from __future__ import annotations
import numpy as np


def residual(q: np.ndarray, dq: np.ndarray, timestamp: np.ndarray,
             window_s: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    q=np.asarray(q,float); dq=np.asarray(dq,float); t=np.asarray(timestamp,float)
    if q.shape != dq.shape or q.shape[0] != len(t) or np.any(np.diff(t)<=0):
        raise ValueError("P1 requires matching arrays and strictly increasing timestamps")
    area=.5*(dq[1:]+dq[:-1])*np.diff(t)[:,None]
    cumulative=np.vstack((np.zeros((1,dq.shape[1])),np.cumsum(area,axis=0)))
    out=np.full_like(q,np.nan,float);valid=np.zeros_like(q,bool)
    for k in range(1,len(t)):
        target=t[k]-float(window_s)
        if target<t[0]:continue
        right=int(np.searchsorted(t[:k+1],target,side="left"))
        if right==0:left=right=0;weight=0.
        elif right<=k and t[right]==target:left=right;weight=0.
        else:left=right-1;weight=(target-t[left])/(t[right]-t[left])
        q0=q[left] if left==right else (1-weight)*q[left]+weight*q[right]
        c0=cumulative[left] if left==right else (1-weight)*cumulative[left]+weight*cumulative[right]
        out[k]=np.abs((q[k]-q0)-(cumulative[k]-c0))/float(window_s)
        valid[k]=np.isfinite(out[k])
    return out,valid
