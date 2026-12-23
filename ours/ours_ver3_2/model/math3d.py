"""Small SO(3) helpers; scalar-first quaternions follow MuJoCo."""
from __future__ import annotations

import mujoco
import numpy as np


def quat_to_matrix(quaternion):
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, np.asarray(quaternion, dtype=float))
    return flat.reshape(3, 3)


def quat_multiply(a, b):
    aw, ax, ay, az = np.asarray(a, float)
    bw, bx, by, bz = np.asarray(b, float)
    return np.array([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw])


def quat_conjugate(q):
    q = np.asarray(q, float)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_inverse(q):
    q = np.asarray(q, float)
    return quat_conjugate(q) / max(float(q @ q), 1e-15)


def quat_exp(rotation_vector):
    vector = np.asarray(rotation_vector, float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.r_[1.0, 0.5 * vector]
    return np.r_[np.cos(0.5 * angle), np.sin(0.5 * angle) * vector / angle]


def quat_log(q):
    q = np.asarray(q, float)
    q = q / max(np.linalg.norm(q), 1e-15)
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q[1:])
    if n < 1e-12:
        return 2.0*q[1:]
    return q[1:] * (2.0*np.arctan2(n, np.clip(q[0], -1.0, 1.0))/n)


def rotation_log(rotation):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(rotation, float).reshape(-1))
    return quat_log(q)

