"""P6: |integral(R f + g) dt + v_F(t)-v_F(t-W)|.

Window: W=0.1 s.  Mode: corresponding foot posterior exceeds 0.1 throughout
the window.  Components: xyz for each foot (six total).  Thesis: Appendix A,
P6 integrated velocity closure.
"""
from __future__ import annotations
import mujoco
import numpy as np
from ours.ours_ver3_2.model.math3d import quat_to_matrix


def episode(robot,time,q,dq,quaternion,specific_force,mode_probability,window_s=.1,min_contact=.1):
    velocity=np.full((len(time),2,3),np.nan);acc=np.full((len(time),3),np.nan)
    gravity=np.asarray(robot.model.opt.gravity,float)
    for k in range(len(time)):
        robot.set_state({'txpdo.q':q[k],'txpdo.dq':dq[k],'can.gyro':np.zeros(3),'can.quaternion':quaternion[k]})
        for foot,body in enumerate(robot.foot_ids):
            jp=np.zeros((3,robot.model.nv));jr=np.zeros_like(jp);mujoco.mj_jacBody(robot.model,robot.data,jp,jr,int(body))
            velocity[k,foot]=jp@robot.data.qvel
        acc[k]=quat_to_matrix(quaternion[k])@specific_force[k]+gravity
    cumulative=np.zeros_like(acc);cumulative[1:]=np.cumsum(.5*(acc[1:]+acc[:-1])*np.diff(time)[:,None],axis=0)
    contact=np.c_[mode_probability[:,0]+mode_probability[:,1]+mode_probability[:,3],mode_probability[:,2]+mode_probability[:,1]+mode_probability[:,3]]
    out=np.full((len(time),6),np.nan);valid=np.zeros((len(time),6),bool)
    for k in range(len(time)):
        j=int(np.searchsorted(time,time[k]-window_s,side='left'))
        if j>=k or abs(time[k]-time[j]-window_s)>.015:continue
        for foot in range(2):
            if np.nanmin(contact[j:k+1,foot])<=min_contact:continue
            value=np.abs(cumulative[k]-cumulative[j]+velocity[k,foot]-velocity[j,foot]);sl=slice(3*foot,3*foot+3)
            out[k,sl]=value;valid[k,sl]=np.isfinite(value)
    return out,valid
