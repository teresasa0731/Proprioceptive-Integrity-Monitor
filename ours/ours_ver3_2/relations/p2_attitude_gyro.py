"""P2: |Log(R(t-W)^T R(t))-integral(omega)|/(t-t0).

Window: W=0.5 s using causal midpoint quaternion integration and IMU
timestamps.  Mode: all contact modes.  Components: roll, pitch, yaw.  Thesis:
Appendix A, P2 attitude--angular-rate consistency.
"""
from __future__ import annotations
import numpy as np
from ours.ours_ver3_2.model.math3d import quat_exp,quat_inverse,quat_log,quat_multiply


def _continuous(q):
    q=np.asarray(q,float).copy();q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-15)
    for k in range(1,len(q)):
        if np.dot(q[k-1],q[k])<0:q[k]*=-1
    return q


def _strict(q,gyro,t,window_s):
    product=np.empty_like(q);product[0]=(1.,0.,0.,0.)
    for k in range(1,len(q)):
        product[k]=quat_multiply(product[k-1],quat_exp(.5*(gyro[k-1]+gyro[k])*(t[k]-t[k-1])))
        product[k]/=max(np.linalg.norm(product[k]),1e-15)
    out=np.full((len(q),3),np.nan)
    for k in range(1,len(q)):
        start=int(np.searchsorted(t[:k+1],t[k]-window_s,side="left"))
        if start>=k or t[k]-t[start]<.8*window_s:continue
        measured=quat_multiply(quat_inverse(q[start]),q[k])
        predicted=quat_multiply(quat_inverse(product[start]),product[k])
        out[k]=np.abs(quat_log(quat_multiply(quat_inverse(predicted),measured)))/(t[k]-t[start])
    return out


def residual(quaternion,gyro,timestamp,window_s:float=.5):
    q=_continuous(quaternion);gyro=np.asarray(gyro,float);t=np.asarray(timestamp,float)
    if gyro.shape!=(len(t),3) or q.shape!=(len(t),4):raise ValueError("P2 shape mismatch")
    out=np.full((len(t),3),np.nan);cuts=np.flatnonzero(np.diff(t)<=0)+1
    for start,stop in zip(np.r_[0,cuts],np.r_[cuts,len(t)]):
        if stop-start>=2:out[start:stop]=_strict(q[start:stop],gyro[start:stop],t[start:stop],window_s)
    return out
