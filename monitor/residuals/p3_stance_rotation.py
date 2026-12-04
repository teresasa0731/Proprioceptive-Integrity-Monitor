"""P3: absolute support-foot local pitch angular velocity.

Window: instantaneous.  Mode: corresponding foot loaded under the coupled
contact posterior.  Components: left and right.  Thesis: Appendix A, P3
stance-foot rotational constraint.
"""
from __future__ import annotations
import mujoco
import numpy as np


def residual(robot):
    out=np.empty(2)
    for foot,body in enumerate(robot.foot_ids):
        jp=np.zeros((3,robot.model.nv));jr=np.zeros_like(jp)
        mujoco.mj_jacBody(robot.model,robot.data,jp,jr,int(body))
        rotation=robot.data.xmat[int(body)].reshape(3,3)
        out[foot]=abs((rotation.T@(jr@robot.data.qvel))[1])
    return out
