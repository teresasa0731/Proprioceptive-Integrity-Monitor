import time

import mujoco
import numpy as np

from .alarm import COfWAlarm


def build_gt_support_mask(contact, normal_force, contact_count, dt,
                          min_ncon, fn_min, td_exclude_ms, lo_exclude_ms):
    """Build the formal GT flat-support mask used by Invariant 1."""
    contact = np.asarray(contact, dtype=np.bool_)
    qualifying = (
        contact
        & (np.asarray(contact_count) >= int(min_ncon))
        & (np.asarray(normal_force) > float(fn_min))
    )
    valid = qualifying.copy()
    td_steps = int(np.ceil(float(td_exclude_ms) * 1e-3 / dt))
    lo_steps = int(np.ceil(float(lo_exclude_ms) * 1e-3 / dt))
    for foot in range(contact.shape[1]):
        touchdown = np.flatnonzero(
            qualifying[1:, foot] & ~qualifying[:-1, foot]
        ) + 1
        liftoff = np.flatnonzero(
            ~qualifying[1:, foot] & qualifying[:-1, foot]
        ) + 1
        for index in touchdown:
            valid[index:min(index + td_steps, len(valid)), foot] = False
        for index in liftoff:
            valid[max(0, index - lo_steps):index, foot] = False
    return valid


class Invariant1Detector:
    """Causal angular support-foot detector operating on observed signals.

    ``support_valid`` is supplied by an observation-only support estimator in
    deployment.  A caller may substitute an evaluation gate explicitly; the
    detector never opens an episode or accesses logger field names itself.
    """

    def __init__(self, nominal_xml_path, config, source_metadata,
                 time_alignment="current"):
        self.model = mujoco.MjModel.from_xml_path(str(nominal_xml_path))
        self.data = mujoco.MjData(self.model)
        self.foot_body_ids = np.asarray(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
             for name in config["foot_body_names"]],
            dtype=np.int32,
        )
        self.imu_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, config["imu_site_name"]
        )
        if np.any(self.foot_body_ids < 0) or self.imu_site_id < 0:
            raise ValueError("Detector could not resolve configured feet or IMU site")
        imu_body_id = int(self.model.site_bodyid[self.imu_site_id])
        imu_body_name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, imu_body_id
        )
        if imu_body_name != "pelvis":
            raise ValueError(f"IMU site is attached to {imu_body_name}, expected pelvis")

        self.site_to_pelvis = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(
            self.site_to_pelvis, self.model.site_quat[self.imu_site_id]
        )
        self.site_to_pelvis = self.site_to_pelvis.reshape(3, 3)
        self.imu_max_age = float(config["imu_max_age_ms"]) * 1e-3
        if time_alignment not in ("current", "imu_nearest", "imu_linear"):
            raise ValueError(f"unknown time-alignment mode: {time_alignment}")
        self.time_alignment = time_alignment
        self.encoder_buffer = []
        self.last_imu_timestamp = None
        self.required_observed = frozenset(
            ("observed_q", "observed_dq", "observed_gyro",
             "observed_quaternion", "observed_tau")
        )

        source_mapping = source_metadata["joint_mapping"]
        log_names = [entry["joint_name"] for entry in source_mapping]
        self.log_to_qpos = np.empty(len(log_names), dtype=np.int32)
        self.log_to_dof = np.empty(len(log_names), dtype=np.int32)
        mapping = []
        for log_index, joint_name in enumerate(log_names):
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id < 0:
                raise ValueError(f"Detector model lacks logged joint {joint_name}")
            self.log_to_qpos[log_index] = self.model.jnt_qposadr[joint_id]
            self.log_to_dof[log_index] = self.model.jnt_dofadr[joint_id]
            mapping.append(
                {
                    "log_index": log_index,
                    "source_actuator_name": source_mapping[log_index]["actuator_name"],
                    "joint_name": joint_name,
                    "qpos_adr": int(self.log_to_qpos[log_index]),
                    "dof_adr": int(self.log_to_dof[log_index]),
                }
            )
        self.mapping = mapping
        alarm = config.get("alarm", {})
        thresholds = dict(config.get("thresholds", {}))
        if not config.get("e1_bilateral_enabled", False):
            thresholds.pop("e1_bi", None)
        self.alarm = COfWAlarm(thresholds,
                               alarm.get("count", 3), alarm.get("window", 10))

        name_to_log = {name: index for index, name in enumerate(log_names)}
        self.leg_log_indices = []
        self.leg_dof_indices = []
        for names in config["leg_joint_names"]:
            if len(names) != 6:
                raise ValueError("Each leg must have exactly six configured joints")
            self.leg_log_indices.append(
                np.asarray([name_to_log[name] for name in names], dtype=np.int32)
            )
            self.leg_dof_indices.append(
                np.asarray(
                    [self.log_to_dof[name_to_log[name]] for name in names],
                    dtype=np.int32,
                )
            )

    def _joint_kinematics(self, observed_q, observed_dq):
        self.data.qpos[:] = 0.0
        self.data.qpos[3] = 1.0
        self.data.qpos[self.log_to_qpos] = observed_q
        mujoco.mj_kinematics(self.model, self.data)
        # mj_jacBody uses cdof, which is populated by mj_comPos after kinematics.
        mujoco.mj_comPos(self.model, self.data)

        joint_omega = np.empty((2, 3), dtype=np.float64)
        leg_jacobians = np.empty((2, 3, 6), dtype=np.float64)
        for foot, body_id in enumerate(self.foot_body_ids):
            jacp = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, int(body_id))
            leg_jacobians[foot] = jacr[:, self.leg_dof_indices[foot]]
            joint_omega[foot] = (leg_jacobians[foot]
                                 @ observed_dq[self.leg_log_indices[foot]])
        return joint_omega, leg_jacobians

    def _joint_angular_velocities(self, observed_q, observed_dq):
        """Backward-compatible helper used by the kinematics validation."""
        return self._joint_kinematics(observed_q, observed_dq)[0]

    @staticmethod
    def _attribution(e1, jacobian):
        column_norm = np.linalg.norm(jacobian, axis=0)
        unit_columns = np.divide(
            jacobian, column_norm[None, :],
            out=np.zeros_like(jacobian), where=column_norm[None, :] > 1e-12,
        )
        projection = np.abs(unit_columns.T @ e1)
        total = float(np.sum(projection))
        if total <= 1e-12:
            return np.zeros(6, dtype=np.float64)
        return projection / total

    def _aligned_encoder(self, observed_q, observed_dq, timing):
        now = float(timing["time"])
        stamp = float(timing["imu_timestamp"])
        self.encoder_buffer.append((now, observed_q.copy(), observed_dq.copy()))
        cutoff = now - max(0.1, 2.0 * self.imu_max_age)
        while len(self.encoder_buffer) > 2 and self.encoder_buffer[1][0] < cutoff:
            self.encoder_buffer.pop(0)
        updated = (self.last_imu_timestamp is None
                   or stamp > self.last_imu_timestamp + 1e-12)
        if not updated:
            return None, None, False
        self.last_imu_timestamp = stamp
        times = np.asarray([sample[0] for sample in self.encoder_buffer])
        if self.time_alignment == "imu_nearest":
            index = int(np.argmin(np.abs(times - stamp)))
            return self.encoder_buffer[index][1], self.encoder_buffer[index][2], True
        upper = int(np.searchsorted(times, stamp, side="left"))
        if upper == 0:
            return self.encoder_buffer[0][1], self.encoder_buffer[0][2], True
        if upper >= len(times):
            return self.encoder_buffer[-1][1], self.encoder_buffer[-1][2], True
        lower = upper - 1
        span = times[upper] - times[lower]
        weight = 0.0 if span <= 0 else (stamp - times[lower]) / span
        q = ((1.0 - weight) * self.encoder_buffer[lower][1]
             + weight * self.encoder_buffer[upper][1])
        dq = ((1.0 - weight) * self.encoder_buffer[lower][2]
              + weight * self.encoder_buffer[upper][2])
        return q, dq, True

    def step(self, observed, timing, support_valid):
        start_ns = time.perf_counter_ns()
        forbidden = [name for name in observed
                     if name.startswith("gt_") or name.startswith("true_")]
        if forbidden:
            raise ValueError(f"Invariant 1 received forbidden fields: {forbidden}")
        missing = self.required_observed - set(observed)
        if missing:
            raise KeyError(f"Invariant 1 missing observed fields: {sorted(missing)}")
        observed_q = np.asarray(observed["observed_q"], dtype=np.float64)
        observed_dq = np.asarray(observed["observed_dq"], dtype=np.float64)
        gyro_site = np.asarray(observed["observed_gyro"], dtype=np.float64)
        aligned_update = True
        if self.time_alignment != "current":
            observed_q, observed_dq, aligned_update = self._aligned_encoder(
                observed_q, observed_dq, timing)
            if not aligned_update:
                support_valid = np.asarray(support_valid, dtype=np.bool_)
                return {
                    "gate": support_valid.copy(),
                    "e1": np.full((2, 3), np.nan),
                    "e1_norm": np.full(2, np.nan),
                    "joint_attribution": np.full((2, 6), np.nan),
                    "common_score": np.float64(np.nan),
                    "valid": np.zeros(2, dtype=np.bool_),
                    "e1_bi": np.full(3, np.nan),
                    "valid_bi": np.bool_(False),
                    "imu_age": np.float64(max(0.0, float(
                        timing["time"] - timing["imu_timestamp"]))),
                    "compute_ns": np.int64(time.perf_counter_ns() - start_ns),
                    "aligned_update": np.bool_(False),
                    **self.alarm.update({}),
                }
        joint_omega, leg_jacobians = self._joint_kinematics(observed_q, observed_dq)
        gyro_pelvis = self.site_to_pelvis @ gyro_site
        imu_age = max(0.0, float(timing["time"] - timing["imu_timestamp"]))

        support_valid = np.asarray(support_valid, dtype=np.bool_)
        valid = support_valid & (imu_age <= self.imu_max_age + 1e-12)
        raw_e1 = gyro_pelvis + joint_omega
        e1 = np.full((2, 3), np.nan, dtype=np.float64)
        e1[valid] = raw_e1[valid]
        attribution = np.full((2, 6), np.nan, dtype=np.float64)
        for foot in np.flatnonzero(valid):
            attribution[foot] = self._attribution(e1[foot], leg_jacobians[foot])

        # V0 diagnostic: a common gyro error enters both raw residuals with
        # identical sign. Gate-aware decisions must still ignore a foot whose
        # gate is closed; the score is exposed so an online window can combine
        # alternating left/right support observations.
        common = np.linalg.norm(0.5 * (raw_e1[0] + raw_e1[1]))
        differential = np.linalg.norm(0.5 * (raw_e1[0] - raw_e1[1]))
        common_score = np.float64(common / (common + differential + 1e-12))

        valid_bi = bool(np.all(support_valid))
        e1_bi = np.full(3, np.nan, dtype=np.float64)
        if valid_bi:
            e1_bi[:] = joint_omega[0] - joint_omega[1]

        alarm = self.alarm.update({
            "e1_left": (np.linalg.norm(e1[0]), valid[0]),
            "e1_right": (np.linalg.norm(e1[1]), valid[1]),
            "e1_bi": (np.linalg.norm(e1_bi), valid_bi),
        })
        return {
            "gate": support_valid.copy(),
            "e1": e1,
            "e1_norm": np.linalg.norm(e1, axis=1),
            "joint_attribution": attribution,
            "common_score": common_score,
            "valid": valid,
            "e1_bi": e1_bi,
            "valid_bi": np.bool_(valid_bi),
            "imu_age": np.float64(imu_age),
            "compute_ns": np.int64(time.perf_counter_ns() - start_ns),
            "aligned_update": np.bool_(aligned_update),
            **alarm,
        }
