"""Observed-only single-support stance-leg torque consistency."""
import time

import mujoco
import numpy as np


class StanceDynamicsCore:
    """Nominal-model floating-base inverse dynamics and contact-wrench solve."""

    def __init__(self, model, config, source_metadata):
        self.model=model;self.data=mujoco.MjData(model);self.site_local=np.asarray(config["foot_site_pos"],float)
        names=[entry["joint_name"] for entry in source_metadata["joint_mapping"]];name_to_log={name:i for i,name in enumerate(names)}
        self.log_to_qpos=np.empty(len(names),int);self.log_to_dof=np.empty(len(names),int)
        for index,name in enumerate(names):
            jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name);self.log_to_qpos[index]=model.jnt_qposadr[jid];self.log_to_dof[index]=model.jnt_dofadr[jid]
        self.leg_log=[np.array([name_to_log[name] for name in leg],int) for leg in config["leg_joint_names"]];self.leg_dof=[self.log_to_dof[x] for x in self.leg_log]
        self.foot_body_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for name in config["foot_body_names"]],int)

    def solve(self,qpos,qvel,qacc,tau,stance_foot,frozen_swing=False):
        d=self.data;d.qpos[:]=qpos;d.qvel[:]=qvel;d.qacc[:]=qacc
        if frozen_swing:
            swing=1-int(stance_foot);d.qvel[self.leg_dof[swing]]=0;d.qacc[self.leg_dof[swing]]=0
        mujoco.mj_fwdPosition(self.model,d);mujoco.mj_fwdVelocity(self.model,d);d.qacc[:]=qacc
        if frozen_swing:
            swing=1-int(stance_foot);d.qvel[self.leg_dof[swing]]=0;d.qacc[self.leg_dof[swing]]=0
        rne=np.empty(self.model.nv);mujoco.mj_rne(self.model,d,1,rne)
        # MuJoCo's Euler integrator evaluates joint damping implicitly.  The
        # acceleration retained by forward dynamics therefore satisfies the
        # balance with damping at qvel + dt*qacc, not only qfrc_passive at the
        # current qvel.  Restore that term before solving the contact wrench.
        armature = self.model.dof_armature * d.qacc
        implicit_damping = self.model.opt.timestep * self.model.dof_damping * d.qacc
        effective=rne+armature-d.qfrc_passive+implicit_damping
        body=int(self.foot_body_ids[stance_foot]);point=d.xpos[body]+d.xmat[body].reshape(3,3)@self.site_local
        jacp=np.zeros((3,self.model.nv));jacr=np.zeros_like(jacp);mujoco.mj_jac(self.model,d,jacp,jacr,point,body);jac=np.vstack((jacp,jacr))
        base_matrix=jac[:,:6].T;wrench=np.linalg.lstsq(base_matrix,effective[:6],rcond=None)[0]
        dofs=self.leg_dof[stance_foot];predicted=effective[dofs]-jac[:,dofs].T@wrench;observed=np.asarray(tau)[self.leg_log[stance_foot]]
        return {"wrench":wrench,"tau_pred":predicted,"residual":observed-predicted,
                "base_reconstruction_error":np.linalg.norm(base_matrix@wrench-effective[:6]),
                "base_condition":np.linalg.cond(base_matrix)}


class Invariant3StanceDetector:
    """Estimate stance torque using the full floating-base nominal model."""

    required_observed = frozenset((
        "observed_q", "observed_dq", "observed_tau", "observed_gyro",
        "observed_quaternion", "observed_specific_force",
    ))

    def __init__(self, nominal_xml, config, source_metadata):
        self.model = mujoco.MjModel.from_xml_path(str(nominal_xml))
        self.core = StanceDynamicsCore(self.model, config, source_metadata)
        self.dt = float(source_metadata["simulation_dt"])
        site = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE,
            config.get("imu_site_name", "imu_in_pelvis"),
        )
        self.site_to_pelvis = np.empty(9)
        mujoco.mju_quat2Mat(self.site_to_pelvis, self.model.site_quat[site])
        self.site_to_pelvis = self.site_to_pelvis.reshape(3, 3)
        self.imu_offset_p = self.model.site_pos[site].copy()
        qcut = float(config["qacc_cutoff_hz"])
        gcut = float(config["gyro_acc_cutoff_hz"])
        self.qalpha = 1.0 - np.exp(-2.0*np.pi*qcut*self.dt)
        self.galpha = 1.0 - np.exp(-2.0*np.pi*gcut*self.dt)
        self.reset()

    def reset(self):
        self.last_dq = None
        self.last_gyro = None
        self.qacc = np.zeros(12)
        self.gyro_acc = np.zeros(3)

    def _state_estimate(self, observed, stance):
        q = np.asarray(observed["observed_q"], float)
        dq = np.asarray(observed["observed_dq"], float)
        gyro = self.site_to_pelvis @ np.asarray(observed["observed_gyro"], float)
        had_previous = self.last_dq is not None
        if had_previous:
            self.qacc += self.qalpha*((dq-self.last_dq)/self.dt-self.qacc)
            self.gyro_acc += self.galpha*((gyro-self.last_gyro)/self.dt-self.gyro_acc)
        self.last_dq = dq.copy()
        self.last_gyro = gyro.copy()

        quat_s = np.asarray(observed["observed_quaternion"], float)
        rws = np.empty(9); mujoco.mju_quat2Mat(rws, quat_s); rws = rws.reshape(3, 3)
        rwp = rws @ self.site_to_pelvis.T
        quat_p = np.empty(4); mujoco.mju_mat2Quat(quat_p, rwp.reshape(-1))
        qpos = np.zeros(self.model.nq); qpos[3:7] = quat_p
        qpos[self.core.log_to_qpos] = q
        qvel = np.zeros(self.model.nv); qvel[3:6] = gyro
        qvel[self.core.log_to_dof] = dq

        d = self.core.data; d.qpos[:] = qpos; d.qvel[:] = qvel
        mujoco.mj_fwdPosition(self.model, d); mujoco.mj_fwdVelocity(self.model, d)
        body = int(self.core.foot_body_ids[stance])
        point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ self.core.site_local
        jacp = np.zeros((3, self.model.nv)); jacr = np.zeros_like(jacp)
        mujoco.mj_jac(self.model, d, jacp, jacr, point, body)
        qvel[:3] = np.linalg.lstsq(jacp[:, :3], -jacp[:, 3:]@qvel[3:], rcond=None)[0]

        specific_s = np.asarray(observed["observed_specific_force"], float)
        a_site_w = rws @ specific_s + self.model.opt.gravity
        offset_acc_p = (np.cross(self.gyro_acc, self.imu_offset_p)
                        + np.cross(gyro, np.cross(gyro, self.imu_offset_p)))
        qacc = np.zeros(self.model.nv)
        qacc[:3] = a_site_w - rwp @ offset_acc_p
        qacc[3:6] = self.gyro_acc
        qacc[self.core.log_to_dof] = self.qacc
        return qpos, qvel, qacc, had_previous

    def step(self, observed, timing, phase):
        start = time.perf_counter_ns()
        forbidden = [k for k in observed if k.startswith("gt_") or k.startswith("true_")]
        if forbidden:
            raise ValueError(f"Invariant 3 stance received forbidden fields: {forbidden}")
        missing = self.required_observed - set(observed)
        if missing:
            raise KeyError(f"Invariant 3 stance missing fields: {sorted(missing)}")
        global_phase = phase["global_phase"]
        stance = 0 if global_phase == "left_single_support" else (
            1 if global_phase == "right_single_support" else -1)
        loaded = np.asarray(phase["stance_loaded"], bool)
        valid = stance >= 0 and bool(loaded[stance])
        # Filters advance during invalid phases so their state remains causal.
        filter_stance = stance if stance >= 0 else int(np.argmax(loaded))
        qpos, qvel, qacc, had_previous = self._state_estimate(observed, filter_stance)
        residual = np.full((2, 6), np.nan)
        frozen = np.full((2, 6), np.nan)
        predicted = np.full((2, 6), np.nan)
        if valid and had_previous:
            result = self.core.solve(qpos, qvel, qacc, observed["observed_tau"], stance)
            frozen_result = self.core.solve(
                qpos, qvel, qacc, observed["observed_tau"], stance,
                frozen_swing=True,
            )
            residual[stance] = result["residual"]
            frozen[stance] = frozen_result["residual"]
            predicted[stance] = result["tau_pred"]
        return {
            "gate": np.bool_(valid), "valid": np.bool_(valid and had_previous),
            "stance_foot": np.int8(stance), "r3s": residual,
            "r3s_frozen": frozen, "tau_pred": predicted,
            "r3s_norm": np.linalg.norm(residual, axis=1),
            "qacc_est": self.qacc.copy(),
            "base_angular_acc_est": self.gyro_acc.copy(),
            "base_linear_velocity_est": qvel[:3].copy(),
            "base_linear_acc_est": qacc[:3].copy(),
            "estimated_qpos": qpos.copy(), "estimated_qvel": qvel.copy(),
            "estimated_qacc": qacc.copy(),
            "compute_ns": np.int64(time.perf_counter_ns()-start),
        }
