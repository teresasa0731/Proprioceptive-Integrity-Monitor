"""P4: absolute left-minus-right foot-origin velocity.

Window: instantaneous.  Mode: either directional double support.  Components:
world x, y, z.  Thesis: Appendix A, P4 double-support closure.
"""
from __future__ import annotations
import mujoco
import numpy as np


def residual(robot):
    velocity=[]
    for body in robot.foot_ids:
        jp=np.zeros((3,robot.model.nv));jr=np.zeros_like(jp)
        mujoco.mj_jacBody(robot.model,robot.data,jp,jr,int(body));velocity.append(jp@robot.data.qvel)
    return np.abs(velocity[0]-velocity[1])
