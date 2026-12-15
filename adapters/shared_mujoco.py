"""Shared MuJoCo evaluation helpers for the Pi4 online adapter.

The frozen ``ResidualGenerator`` already updates one kinematics model and
calls ``mj_forward`` before producing P3/P4.  P6 only needs the resulting
foot linear velocities, so it must consume that state instead of creating a
second RobotModel and forwarding the same observation again.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


class SharedMujocoEvaluation:
    """Read-only, preallocated views over a generator-owned MuJoCo state."""

    def __init__(self, robot: Any):
        self.robot = robot
        self.jacp = np.empty((3, robot.model.nv), dtype=float)
        self.jacr = np.empty((3, robot.model.nv), dtype=float)
        self.foot_velocity = np.empty((2, 3), dtype=float)
        self.p3 = np.empty(2, dtype=float)
        self.p4 = np.empty(3, dtype=float)

    def reset(self) -> None:
        self.foot_velocity.fill(0.0)

    def update_foot_velocity(self) -> np.ndarray:
        """Evaluate P6 foot velocity with its legacy zero-base-gyro state.

        The historical OnlineP6 call passed a zero gyro to RobotModel.  The
        frozen generator uses the observed gyro for P3/P4, so align the
        shared state before the P6 Jacobian evaluation.  qpos and joint/base
        velocity are already populated; only the three base angular velocity
        entries need replacing.
        """
        self.robot.data.qvel[3:6] = 0.0
        mujoco.mj_forward(self.robot.model, self.robot.data)
        for foot, body in enumerate(self.robot.foot_ids):
            self.jacp.fill(0.0)
            self.jacr.fill(0.0)
            mujoco.mj_jacBody(
                self.robot.model,
                self.robot.data,
                self.jacp,
                self.jacr,
                int(body),
            )
            self.foot_velocity[foot] = self.jacp @ self.robot.data.qvel
        return self.foot_velocity

    def evaluate_p3_p4(self) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate P3 and P4 from one pair of foot Jacobians."""
        for foot, body in enumerate(self.robot.foot_ids):
            self.jacp.fill(0.0)
            self.jacr.fill(0.0)
            mujoco.mj_jacBody(
                self.robot.model,
                self.robot.data,
                self.jacp,
                self.jacr,
                int(body),
            )
            rotation = self.robot.data.xmat[int(body)].reshape(3, 3)
            self.p3[foot] = abs((rotation.T @ (self.jacr @ self.robot.data.qvel))[1])
            self.foot_velocity[foot] = self.jacp @ self.robot.data.qvel
        self.p4[:] = np.abs(self.foot_velocity[0] - self.foot_velocity[1])
        return self.p3, self.p4
