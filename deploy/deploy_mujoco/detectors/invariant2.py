"""Observed-only Invariant 2 double-support contact-point consistency."""
import time

import mujoco
import numpy as np

try:
    from ..support_labels import SupportTracker
except ImportError:  # direct-script compatibility
    from support_labels import SupportTracker
from .alarm import COfWAlarm


class Invariant2Detector:
    """Causal per-step detector; support_valid must come from an observed estimator."""

    required_observed = frozenset(("observed_q", "observed_dq", "observed_gyro",
                                   "observed_quaternion", "observed_tau"))

    def __init__(self, nominal_xml_path, config, source_metadata, time_alignment=None,
                 mode=None):
        self.model = mujoco.MjModel.from_xml_path(str(nominal_xml_path))
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.data = mujoco.MjData(self.model)
        self.imu_max_age = float(config["imu_max_age_ms"]) * 1e-3
        self.max_invalid_hold_samples = int(config.get("max_invalid_hold_samples", 2))
        self.time_alignment = time_alignment or config.get("time_alignment", "current")
        self.mode = mode or config.get("mode", "velocity")
        if self.mode not in ("velocity", "position"):
            raise ValueError(f"unknown Invariant 2 mode: {self.mode}")
        if self.time_alignment not in ("current", "imu_nearest", "imu_linear"):
            raise ValueError(f"unknown time alignment: {self.time_alignment}")
        self.encoder_buffer = []
        self.last_imu_timestamp = None
        self.foot_body_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in config["foot_body_names"]], dtype=np.int32)
        geom_ids = np.array([[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in row] for row in config["foot_contact_geom_names"]], dtype=np.int32)
        self.point_local = self.model.geom_pos[geom_ids].copy()
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                config["imu_site_name"])
        self.site_to_pelvis = np.empty(9)
        mujoco.mju_quat2Mat(self.site_to_pelvis, self.model.site_quat[site])
        self.site_to_pelvis = self.site_to_pelvis.reshape(3, 3)
        names = [x["joint_name"] for x in source_metadata["joint_mapping"]]
        name_to_log = {name: i for i, name in enumerate(names)}
        self.log_to_qpos = np.empty(len(names), dtype=np.int32)
        self.log_to_dof = np.empty(len(names), dtype=np.int32)
        for i, name in enumerate(names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.log_to_qpos[i] = self.model.jnt_qposadr[jid]
            self.log_to_dof[i] = self.model.jnt_dofadr[jid]
        self.leg_log = [np.array([name_to_log[n] for n in leg], dtype=np.int32)
                        for leg in config["leg_joint_names"]]
        self.leg_dof = [self.log_to_dof[x] for x in self.leg_log]
        self.segment_id = -1
        self.segment_start_time = np.nan
        self.segment_combo = None
        self.segment_distance0 = np.nan
        self.segment_vector0 = np.full(3, np.nan)
        self.invalid_run = 0
        alarm = config.get("alarm", {})
        self.alarm = COfWAlarm(config.get("thresholds", {}),
                               alarm.get("count", 3), alarm.get("window", 10))

    def reset(self):
        self.encoder_buffer.clear(); self.last_imu_timestamp = None
        self.segment_id = -1; self.segment_start_time = np.nan
        self.segment_combo = None; self.segment_distance0 = np.nan
        self.segment_vector0[:] = np.nan
        self.invalid_run = 0
        self.alarm.reset()

    def _aligned(self, q, dq, timing):
        now, stamp = float(timing["time"]), float(timing["imu_timestamp"])
        self.encoder_buffer.append((now, q.copy(), dq.copy()))
        while len(self.encoder_buffer) > 2 and self.encoder_buffer[1][0] < now - 0.1:
            self.encoder_buffer.pop(0)
        updated = self.last_imu_timestamp is None or stamp > self.last_imu_timestamp + 1e-12
        if not updated:
            return None, None, False
        self.last_imu_timestamp = stamp
        ts = np.array([x[0] for x in self.encoder_buffer])
        upper = int(np.searchsorted(ts, stamp, side="left"))
        if self.time_alignment == "imu_nearest" or upper in (0, len(ts)):
            k = int(np.argmin(np.abs(ts - stamp)))
            return self.encoder_buffer[k][1], self.encoder_buffer[k][2], True
        lo = upper - 1
        w = (stamp - ts[lo]) / max(ts[upper] - ts[lo], 1e-12)
        return ((1-w)*self.encoder_buffer[lo][1] + w*self.encoder_buffer[upper][1],
                (1-w)*self.encoder_buffer[lo][2] + w*self.encoder_buffer[upper][2], True)

    def _compute(self, q, dq, gyro_site, quat_site, local_points=None):
        self.data.qpos[:] = 0.0; self.data.qpos[3] = 1.0
        self.data.qpos[self.log_to_qpos] = q
        mujoco.mj_kinematics(self.model, self.data); mujoco.mj_comPos(self.model, self.data)
        rot_ws = np.empty(9); mujoco.mju_quat2Mat(rot_ws, quat_site)
        rot_wp = rot_ws.reshape(3, 3) @ self.site_to_pelvis.T
        positions, velocities, selected = [], [], []
        for foot, bid in enumerate(self.foot_body_ids):
            r_bf = self.data.xmat[bid].reshape(3, 3)
            if local_points is None:
                edge_points = np.stack((self.point_local[foot, :2].mean(0),
                                        self.point_local[foot, 2:].mean(0)))
                edge_p = self.data.xpos[bid] + (r_bf @ edge_points.T).T
                edge = int(np.argmin((rot_wp @ edge_p.T)[2]))
                p = edge_p[edge]
            else:
                edge = -1
                p = self.data.xpos[bid] + r_bf @ local_points[foot]
            jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
            mujoco.mj_jac(self.model, self.data, jp, jr, p, int(bid))
            positions.append(p)
            velocities.append(jp[:, self.leg_dof[foot]] @ dq[self.leg_log[foot]])
            selected.append(edge)
        delta_p = positions[0] - positions[1]
        delta_v = velocities[0] - velocities[1]
        gyro = self.site_to_pelvis @ gyro_site
        return (np.asarray(selected, dtype=np.int8), delta_p, delta_v,
                np.dot(delta_p, delta_v) / max(np.linalg.norm(delta_p), 1e-12),
                delta_v + np.cross(gyro, delta_p), (rot_wp @ delta_p)[2])

    def step(self, observed, timing, support_valid):
        start = time.perf_counter_ns()
        forbidden = [x for x in observed if x.startswith("gt_") or x.startswith("true_")]
        if forbidden:
            raise ValueError(f"Invariant 2 received forbidden fields: {forbidden}")
        missing = self.required_observed - set(observed)
        if missing:
            raise KeyError(f"Invariant 2 missing observed fields: {sorted(missing)}")
        q = np.asarray(observed["observed_q"], float)
        dq = np.asarray(observed["observed_dq"], float)
        aligned_update = True
        if self.time_alignment != "current":
            q, dq, aligned_update = self._aligned(q, dq, timing)
        age = max(0.0, float(timing["time"] - timing["imu_timestamp"]))
        gate = bool(np.all(np.asarray(support_valid, bool)))
        valid_dist = gate and aligned_update
        valid_imu = valid_dist and age <= self.imu_max_age + 1e-12
        if aligned_update:
            selected, dp, dv, distance, velocity, height = self._compute(
                q, dq, np.asarray(observed["observed_gyro"], float),
                np.asarray(observed["observed_quaternion"], float))
        else:
            selected=np.full(2,-1,np.int8); dp=dv=velocity=np.full(3,np.nan)
            distance=height=np.nan
        world_delta = np.full(3, np.nan)
        e2p_dist = np.float64(np.nan); e2p_vec = np.full(3, np.nan)
        segment_age_ms = np.float64(np.nan)
        if self.mode == "position":
            combo = tuple(int(x) for x in selected)
            if not valid_dist:
                self.invalid_run += 1
                if self.invalid_run > self.max_invalid_hold_samples:
                    self.segment_combo = None
                    self.segment_start_time = np.nan
                    self.segment_distance0 = np.nan
                    self.segment_vector0[:] = np.nan
            else:
                self.invalid_run = 0
                rot_ws = np.empty(9); mujoco.mju_quat2Mat(
                    rot_ws, np.asarray(observed["observed_quaternion"], float))
                rot_wp = rot_ws.reshape(3, 3) @ self.site_to_pelvis.T
                world_delta = rot_wp @ dp
                if self.segment_combo != combo:
                    self.segment_id += 1; self.segment_combo = combo
                    self.segment_start_time = float(timing["time"])
                    self.segment_distance0 = np.linalg.norm(dp)
                    self.segment_vector0 = world_delta.copy()
                segment_age_ms = 1e3 * (float(timing["time"])-self.segment_start_time)
                e2p_dist = np.float64(np.linalg.norm(dp)-self.segment_distance0)
                e2p_vec = world_delta-self.segment_vector0
        alarm = self.alarm.update({
            "e2p_dist": (abs(e2p_dist), valid_dist),
            "e2p_vec": (np.linalg.norm(e2p_vec), valid_imu),
            "e2_z": (abs(height), valid_imu),
        })
        return {"gate": np.bool_(gate), "valid": np.bool_(valid_imu),
                "valid_dist": np.bool_(valid_dist), "valid_imu": np.bool_(valid_imu),
                "reference_edge": selected, "delta_p": dp, "delta_pdot": dv,
                "e2_dist": np.float64(distance if valid_dist else np.nan),
                "e2_vel": velocity if valid_imu else np.full(3,np.nan),
                "e2_vel_norm": np.float64(np.linalg.norm(velocity) if valid_imu else np.nan),
                "e2_z": np.float64(height if valid_imu else np.nan),
                "e2p_dist": e2p_dist, "e2p_vec": e2p_vec,
                "e2p_vec_norm": np.float64(np.linalg.norm(e2p_vec)),
                "segment_id": np.int64(self.segment_id if valid_dist else -1),
                "segment_age_ms": segment_age_ms,
                "imu_age": np.float64(age), "aligned_update": np.bool_(aligned_update),
                "compute_ns": np.int64(time.perf_counter_ns()-start), **alarm}


class ObservedDoubleSupportGate:
    """Observed-only load/height gate specialized for short double support."""
    def __init__(self, detector, config, dt):
        self.detector = detector
        self.config = config
        steps=max(1,int(np.ceil(float(config["min_dwell_ms"])*1e-3/dt)))
        self.load_tracker=SupportTracker(config["tau_on_nm"],config["tau_off_nm"],steps)
        self.active=False

    def step(self, observed, timing):
        forbidden=[x for x in observed if x.startswith("gt_") or x.startswith("true_")]
        if forbidden: raise ValueError(f"double-support gate received GT fields: {forbidden}")
        q=np.asarray(observed["observed_q"],float);tau=np.asarray(observed["observed_tau"],float)
        self.detector.data.qpos[:]=0;self.detector.data.qpos[3]=1
        self.detector.data.qpos[self.detector.log_to_qpos]=q;mujoco.mj_kinematics(self.detector.model,self.detector.data)
        rot=np.empty(9);mujoco.mju_quat2Mat(rot,np.asarray(observed["observed_quaternion"],float));rot=rot.reshape(3,3)@self.detector.site_to_pelvis.T
        heights=np.empty((2,2))
        for f,bid in enumerate(self.detector.foot_body_ids):
            r=self.detector.data.xmat[bid].reshape(3,3);edges=np.stack((self.detector.point_local[f,:2].mean(0),self.detector.point_local[f,2:].mean(0)))
            p=self.detector.data.xpos[bid]+(r@edges.T).T;heights[f]=(rot@p.T)[2]
        lowest=np.min(heights,axis=1);scores=np.array([abs(tau[x[3]])+abs(tau[x[4]]) for x in self.detector.leg_log])
        load=self.load_tracker.update(scores,np.ones(2,int));gap=abs(lowest[0]-lowest[1]);hlim=float(self.config["height_off_m"] if self.active else self.config["height_on_m"])
        self.active=bool(np.all(load) and gap<hlim)
        return {"gate":np.bool_(self.active),"load":load.copy(),"load_score":scores,
                "height_gap":np.float64(gap),"lowest_edge_height":lowest}
