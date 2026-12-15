from dataclasses import dataclass

import mujoco
import numpy as np

from support_labels import (  # noqa: F401  (re-exported)
    GAIT_PHASE, SupportTracker, gait_phase_array, support_from_force,
)


@dataclass
class FootState:
    contact: np.ndarray
    force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    normal_force: np.ndarray
    contact_count: np.ndarray
    angular_velocity: np.ndarray
    point_contact: np.ndarray
    point_normal_force: np.ndarray


class FootStateExtractor:
    def __init__(self, model, floor_geom_name, foot_body_names, fn_thresh,
                 foot_contact_geom_names=None):
        self.model = model
        self.fn_thresh = float(fn_thresh)
        self.floor_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom_name
        )
        self.body_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
             for name in foot_body_names],
            dtype=np.int32,
        )
        if len(self.body_ids) != 2:
            raise ValueError("Exactly two foot body names are required")
        if self.floor_geom_id < 0 or np.any(self.body_ids < 0):
            raise ValueError("Could not resolve configured floor geom or foot bodies")
        self.point_geom_ids = None
        self.point_geom_lookup = {}
        if foot_contact_geom_names is not None:
            names = np.asarray(foot_contact_geom_names, dtype=object)
            if names.shape != (2, 4):
                raise ValueError("foot_contact_geom_names must have shape (2, 4)")
            self.point_geom_ids = np.empty((2, 4), dtype=np.int32)
            for foot_index in range(2):
                for point_index in range(4):
                    geom_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_GEOM,
                        str(names[foot_index, point_index]),
                    )
                    if geom_id < 0:
                        raise ValueError(
                            f"Could not resolve foot contact geom "
                            f"{names[foot_index, point_index]}"
                        )
                    if int(model.geom_bodyid[geom_id]) != self.body_ids[foot_index]:
                        raise ValueError(
                            f"Foot contact geom {names[foot_index, point_index]} "
                            "is attached to the wrong body"
                        )
                    self.point_geom_ids[foot_index, point_index] = geom_id
                    self.point_geom_lookup[geom_id] = (foot_index, point_index)

    def extract(self, data):
        forces = np.zeros((2, 3), dtype=np.float64)
        normal_forces = np.zeros(2, dtype=np.float64)
        contact_counts = np.zeros(2, dtype=np.int32)
        point_contacts = np.zeros((2, 4), dtype=np.bool_)
        point_normal_forces = np.zeros((2, 4), dtype=np.float64)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            if self.floor_geom_id not in (geom1, geom2):
                continue
            other_geom = geom2 if geom1 == self.floor_geom_id else geom1
            other_body = int(self.model.geom_bodyid[other_geom])
            matching = np.flatnonzero(self.body_ids == other_body)
            if matching.size == 0:
                continue

            contact_wrench = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, data, contact_id, contact_wrench)
            frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
            world_force = frame.T @ contact_wrench[:3]
            if geom2 == self.floor_geom_id:
                world_force *= -1.0
            foot_index = int(matching[0])
            forces[foot_index] += world_force
            normal_forces[foot_index] += float(contact_wrench[0])
            contact_counts[foot_index] += 1
            point_key = self.point_geom_lookup.get(other_geom)
            if point_key is not None:
                point_contacts[point_key] = True
                point_normal_forces[point_key] += float(contact_wrench[0])

        flags = normal_forces > self.fn_thresh
        positions = np.asarray(data.xpos[self.body_ids], dtype=np.float64).copy()
        velocities = np.zeros((2, 3), dtype=np.float64)
        angular_velocities = np.zeros((2, 3), dtype=np.float64)
        for index, body_id in enumerate(self.body_ids):
            spatial_velocity = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(
                self.model,
                data,
                mujoco.mjtObj.mjOBJ_BODY,
                int(body_id),
                spatial_velocity,
                0,
            )
            angular_velocities[index] = spatial_velocity[:3]
            velocities[index] = spatial_velocity[3:]

        return FootState(
            flags,
            forces,
            positions,
            velocities,
            normal_forces,
            contact_counts,
            angular_velocities,
            point_contacts,
            point_normal_forces,
        )


def gait_phase_from_contacts(contact):
    left, right = bool(contact[0]), bool(contact[1])
    if left and right:
        return GAIT_PHASE["double_support"]
    if left:
        return GAIT_PHASE["left_single_support"]
    if right:
        return GAIT_PHASE["right_single_support"]
    return GAIT_PHASE["flight"]
