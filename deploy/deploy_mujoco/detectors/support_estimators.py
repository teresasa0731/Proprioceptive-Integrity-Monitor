import time

import mujoco
import numpy as np

try:
    from ..support_labels import SupportTracker
except ImportError:  # direct-script compatibility
    from support_labels import SupportTracker


def _reject_gt(observed):
    invalid = [name for name in observed if name.startswith("gt_") or name.startswith("true_")]
    if invalid:
        raise ValueError(f"support estimator received GT fields: {sorted(invalid)}")


class NominalSupportEstimator:
    name = "base"

    def __init__(self, nominal_xml_path, invariant_config, config, source_metadata):
        self.model = mujoco.MjModel.from_xml_path(str(nominal_xml_path))
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.data = mujoco.MjData(self.model)
        self.config = config
        self.dt = float(source_metadata["simulation_dt"])
        self.foot_body_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in invariant_config["foot_body_names"]
        ], dtype=np.int32)
        self.point_geom_ids = np.array([[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in names
        ] for names in invariant_config["foot_contact_geom_names"]], dtype=np.int32)
        site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, invariant_config["imu_site_name"]
        )
        if np.any(self.foot_body_ids < 0) or np.any(self.point_geom_ids < 0) or site_id < 0:
            raise ValueError("support estimator could not resolve nominal model objects")
        self.site_to_pelvis = np.empty(9)
        mujoco.mju_quat2Mat(self.site_to_pelvis, self.model.site_quat[site_id])
        self.site_to_pelvis = self.site_to_pelvis.reshape(3, 3)

        names = [entry["joint_name"] for entry in source_metadata["joint_mapping"]]
        self.log_to_qpos = np.empty(len(names), dtype=np.int32)
        self.log_to_dof = np.empty(len(names), dtype=np.int32)
        name_to_log = {name: index for index, name in enumerate(names)}
        for index, name in enumerate(names):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"nominal model lacks joint {name}")
            self.log_to_qpos[index] = self.model.jnt_qposadr[joint_id]
            self.log_to_dof[index] = self.model.jnt_dofadr[joint_id]
        self.leg_log_indices = [np.array([name_to_log[n] for n in leg], dtype=np.int32)
                                for leg in invariant_config["leg_joint_names"]]
        self.leg_dof_indices = [self.log_to_dof[index] for index in self.leg_log_indices]
        self.knee_ankle_indices = [(leg[3], leg[4]) for leg in self.leg_log_indices]

    def reset(self):
        pass

    def _set_state(self, observed, with_joint_velocity=False,
                   with_base_gyro=False):
        _reject_gt(observed)
        required = {"observed_q", "observed_dq", "observed_gyro",
                    "observed_quaternion", "observed_tau"}
        missing = required - set(observed)
        if missing:
            raise KeyError(f"missing observed fields: {sorted(missing)}")
        self.data.qpos[:] = 0.0
        quat_site = np.asarray(observed["observed_quaternion"], dtype=np.float64)
        rot_ws = np.empty(9)
        mujoco.mju_quat2Mat(rot_ws, quat_site)
        rot_wp = rot_ws.reshape(3, 3) @ self.site_to_pelvis.T
        quat_pelvis = np.empty(4)
        mujoco.mju_mat2Quat(quat_pelvis, rot_wp.reshape(-1))
        self.data.qpos[3:7] = quat_pelvis
        self.data.qpos[self.log_to_qpos] = observed["observed_q"]
        self.data.qvel[:] = 0.0
        if with_base_gyro:
            gyro_site = np.asarray(observed["observed_gyro"], dtype=np.float64)
            self.data.qvel[3:6] = self.site_to_pelvis @ gyro_site
        if with_joint_velocity:
            self.data.qvel[self.log_to_dof] = observed["observed_dq"]
        self.data.qacc[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _geometry(self):
        heights = self.data.geom_xpos[self.point_geom_ids, 2]
        relative = np.min(heights, axis=1) - np.min(heights)
        spread = np.ptp(heights, axis=1)
        tilt = np.empty(2)
        for foot, body_id in enumerate(self.foot_body_ids):
            z_axis = self.data.xmat[body_id].reshape(3, 3)[:, 2]
            tilt[foot] = np.arccos(np.clip(z_axis[2], -1.0, 1.0))
        return relative, spread, tilt

    def _flat_geometry(self, spread, tilt):
        return ((tilt < np.deg2rad(float(self.config["tilt_thr_deg"])))
                & (spread < float(self.config["flat_thr_m"])))

    def _reset_flat_tracker(self, steps):
        self.flat_tracker = SupportTracker(0.75, 0.25, steps)

    def _flat(self, support, spread, tilt):
        raw = support & self._flat_geometry(spread, tilt)
        tracked = self.flat_tracker.update(raw.astype(float), np.ones(2, dtype=int))
        return support & tracked


class KinTauEstimator(NominalSupportEstimator):
    name = "kin_tau"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self):
        steps = max(1, int(np.ceil(float(self.config["min_dwell_ms"]) * 1e-3 / self.dt)))
        self.tracker = SupportTracker(self.config["tau_on_nm"], self.config["tau_off_nm"], steps)
        self._reset_flat_tracker(steps)

    def step(self, observed, timing):
        start = time.perf_counter_ns()
        self._set_state(observed)
        relative, spread, tilt = self._geometry()
        tau = np.asarray(observed["observed_tau"])
        score = np.array([abs(tau[k]) + abs(tau[a]) for k, a in self.knee_ankle_indices])
        pseudo = np.where(relative < float(self.config["h_thr_m"]), score, 0.0)
        support = self.tracker.update(pseudo, np.ones(2, dtype=np.int32))
        flat = self._flat(support, spread, tilt)
        return {"support": support, "flat": flat, "score": score,
                "h_rel": relative, "tilt": tilt, "spread": spread,
                "compute_ns": np.int64(time.perf_counter_ns() - start)}


class GrfTauEstimator(NominalSupportEstimator):
    name = "grf_tau"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self):
        steps = max(1, int(np.ceil(float(self.config["min_dwell_ms"]) * 1e-3 / self.dt)))
        self.tracker = SupportTracker(self.config["fn_on_n"], self.config["fn_off_n"], steps)
        self._reset_flat_tracker(steps)
        cutoff = float(self.config["lowpass_cutoff_hz"])
        self.alpha = 1.0 if cutoff <= 0 else 1.0 - np.exp(-2.0 * np.pi * cutoff * self.dt)
        self.filtered = np.zeros(2)

    def step(self, observed, timing):
        start = time.perf_counter_ns()
        self._set_state(observed, with_joint_velocity=True)
        relative, spread, tilt = self._geometry()
        tau = np.asarray(observed["observed_tau"], dtype=np.float64)
        wrench = np.empty((2, 6))
        for foot, body_id in enumerate(self.foot_body_ids):
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, int(body_id))
            dofs = self.leg_dof_indices[foot]
            transform = np.concatenate((jacp[:, dofs].T, jacr[:, dofs].T), axis=1)
            # MuJoCo uses M*qacc + bias = tau_actuator + J^T*f_contact.
            # Therefore the upward environment wrench is recovered from
            # J^T*W = bias - tau_actuator in the quasi-static approximation.
            rhs = self.data.qfrc_bias[dofs] - tau[self.leg_log_indices[foot]]
            wrench[foot] = np.linalg.lstsq(transform, rhs, rcond=1e-6)[0]
        raw_score = wrench[:, 2]
        self.filtered += self.alpha * (raw_score - self.filtered)
        support = self.tracker.update(self.filtered, np.ones(2, dtype=np.int32))
        flat = self._flat(support, spread, tilt)
        return {"support": support, "flat": flat, "score": self.filtered.copy(),
                "wrench": wrench, "h_rel": relative, "tilt": tilt, "spread": spread,
                "compute_ns": np.int64(time.perf_counter_ns() - start)}


class FootVelocityEstimator(NominalSupportEstimator):
    name = "footvel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self):
        scale = float(self.config["velocity_scale"])
        on = scale - float(self.config["speed_on_mps"])
        off = scale - float(self.config["speed_off_mps"])
        steps = max(1, int(np.ceil(float(self.config["min_dwell_ms"]) * 1e-3 / self.dt)))
        self.tracker = SupportTracker(on, off, steps)
        self._reset_flat_tracker(steps)

    def step(self, observed, timing):
        start = time.perf_counter_ns()
        self._set_state(observed, with_joint_velocity=True, with_base_gyro=True)
        relative, spread, tilt = self._geometry()
        speeds = np.empty(2)
        for foot, body_id in enumerate(self.foot_body_ids):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                     int(body_id), velocity, 0)
            speeds[foot] = np.linalg.norm(velocity)
        pseudo = np.maximum(0.0, float(self.config["velocity_scale"]) - speeds)
        support = self.tracker.update(pseudo, np.ones(2, dtype=np.int32))
        flat = self._flat(support, spread, tilt)
        return {"support": support, "flat": flat, "score": speeds,
                "h_rel": relative, "tilt": tilt, "spread": spread,
                "compute_ns": np.int64(time.perf_counter_ns() - start)}


ESTIMATORS = {"kin_tau": KinTauEstimator, "grf_tau": GrfTauEstimator,
              "footvel": FootVelocityEstimator}


def make_estimator(name, nominal_xml, invariant_config, config, source_metadata):
    if name not in ESTIMATORS:
        raise KeyError(f"unknown observed estimator {name}")
    return ESTIMATORS[name](nominal_xml, invariant_config, config[name], source_metadata)
