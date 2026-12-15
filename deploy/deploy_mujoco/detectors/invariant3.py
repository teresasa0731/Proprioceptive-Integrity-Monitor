"""Observed-only swing-leg inverse-dynamics torque residual."""
import time

import mujoco
import numpy as np

from .alarm import COfWAlarm


class Invariant3Detector:
    required_observed = frozenset(("observed_q", "observed_dq", "observed_tau",
                                   "observed_gyro", "observed_quaternion",
                                   "observed_specific_force"))

    def __init__(self, nominal_xml, config, source_metadata, qacc_cutoff_hz=None):
        self.model = mujoco.MjModel.from_xml_path(str(nominal_xml))
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.data = mujoco.MjData(self.model)
        self.dt = float(source_metadata["simulation_dt"])
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                 config["imu_site_name"])
        self.site_to_pelvis = np.empty(9)
        mujoco.mju_quat2Mat(self.site_to_pelvis, self.model.site_quat[site])
        self.site_to_pelvis = self.site_to_pelvis.reshape(3, 3)
        names = [entry["joint_name"] for entry in source_metadata["joint_mapping"]]
        name_to_log = {name: i for i, name in enumerate(names)}
        self.log_to_qpos = np.empty(len(names), dtype=int)
        self.log_to_dof = np.empty(len(names), dtype=int)
        for i, name in enumerate(names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.log_to_qpos[i] = self.model.jnt_qposadr[jid]
            self.log_to_dof[i] = self.model.jnt_dofadr[jid]
        self.leg_log = [np.array([name_to_log[n] for n in leg], int)
                        for leg in config["leg_joint_names"]]
        self.leg_dof = [self.log_to_dof[x] for x in self.leg_log]
        qcut = float(qacc_cutoff_hz or config["qacc_cutoff_hz"])
        self.qalpha = 1.0 - np.exp(-2*np.pi*qcut*self.dt)
        gcut = float(config["gyro_acc_cutoff_hz"])
        self.galpha = 1.0 - np.exp(-2*np.pi*gcut*self.dt)
        self.exclude_steps = int(np.ceil(float(config["exclude_after_stance_ms"])*1e-3/self.dt))
        alarm = config.get("alarm", {})
        self.alarm = COfWAlarm(config.get("thresholds", {}), alarm.get("count", 3),
                               alarm.get("window", 10))
        self.reset()

    def reset(self):
        self.last_dq = None; self.last_gyro = None
        self.qacc = np.zeros(12); self.gyro_acc = np.zeros(3)
        self.swing_age = np.zeros(2, int); self.alarm.reset()

    def step(self, observed, timing, swing_valid):
        start = time.perf_counter_ns()
        forbidden = [k for k in observed if k.startswith("gt_") or k.startswith("true_")]
        if forbidden:
            raise ValueError(f"Invariant 3 received forbidden fields: {forbidden}")
        missing = self.required_observed - set(observed)
        if missing:
            raise KeyError(f"Invariant 3 missing fields: {sorted(missing)}")
        q=np.asarray(observed["observed_q"],float);dq=np.asarray(observed["observed_dq"],float)
        gyro_s=np.asarray(observed["observed_gyro"],float);gyro=self.site_to_pelvis@gyro_s
        had_previous = self.last_dq is not None
        if had_previous:
            self.qacc += self.qalpha*((dq-self.last_dq)/self.dt-self.qacc)
            self.gyro_acc += self.galpha*((gyro-self.last_gyro)/self.dt-self.gyro_acc)
        self.last_dq=dq.copy();self.last_gyro=gyro.copy()
        quat_s=np.asarray(observed["observed_quaternion"],float);rws=np.empty(9);mujoco.mju_quat2Mat(rws,quat_s);rws=rws.reshape(3,3)
        rwp=rws@self.site_to_pelvis.T;quat_p=np.empty(4);mujoco.mju_mat2Quat(quat_p,rwp.reshape(-1))
        self.data.qpos[:]=0;self.data.qpos[3:7]=quat_p;self.data.qpos[self.log_to_qpos]=q
        self.data.qvel[:]=0;self.data.qvel[3:6]=gyro;self.data.qvel[self.log_to_dof]=dq
        self.data.qacc[:]=0
        specific=np.asarray(observed["observed_specific_force"],float)
        # specific force f = R_SW (a_world - gravity_world)
        self.data.qacc[:3]=rws@specific+self.model.opt.gravity
        self.data.qacc[3:6]=self.gyro_acc;self.data.qacc[self.log_to_dof]=self.qacc
        mujoco.mj_inverse(self.model,self.data)
        tau_id=np.empty((2,6));residual=np.full((2,6),np.nan);valid=np.zeros(2,bool)
        swing=np.asarray(swing_valid,bool)
        for foot in range(2):
            dof=self.leg_dof[foot];tau_id[foot]=self.data.qfrc_inverse[dof]-self.data.qfrc_passive[dof]
            self.swing_age[foot]=self.swing_age[foot]+1 if swing[foot] else 0
            valid[foot]=swing[foot] and self.swing_age[foot]>self.exclude_steps and had_previous
            if valid[foot]:residual[foot]=np.asarray(observed["observed_tau"])[self.leg_log[foot]]-tau_id[foot]
        norm=np.linalg.norm(residual,axis=1)
        alarm=self.alarm.update({"r3_left":(norm[0],valid[0]),"r3_right":(norm[1],valid[1])})
        return {"gate":swing.copy(),"valid":valid,"tau_id":tau_id,"r3":residual,
                "r3_norm":norm,"qacc_est":self.qacc.copy(),
                "base_angular_acc_est":self.gyro_acc.copy(),
                "compute_ns":np.int64(time.perf_counter_ns()-start),**alarm}
