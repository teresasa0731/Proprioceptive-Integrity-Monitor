"""Ours ver3.2 robot model with corrected P5 windows."""
from __future__ import annotations
from pathlib import Path
import os
import mujoco
import numpy as np
from ours.ours_ver3_2.model.math3d import quat_to_matrix
from ours.ours_ver3_2.model.perturb import apply_params

PROJECT_ROOT=Path(__file__).resolve().parents[3]

class RobotModel:
    def __init__(self, p5_semantics: str | None = None,
                 model_path: str | Path | None = None,
                 model_params: str | Path | None = None):
        self.p5_semantics = p5_semantics or os.environ.get('OURS_P5_SEMANTICS', 'window')
        if self.p5_semantics not in ('window', 'legacy'):
            raise ValueError(f'unknown P5 semantics: {self.p5_semantics}')
        default_model = PROJECT_ROOT/'resources/robots/g1_description/scene.xml'
        selected = model_path or os.environ.get('OURS_MODEL_PATH') or default_model
        self.model_path = Path(selected).expanduser().resolve()
        self.model=mujoco.MjModel.from_xml_path(str(self.model_path))
        self.model_params = model_params or os.environ.get('OURS_MODEL_PARAMS')
        apply_params(self.model,self.model_params)
        self.data=mujoco.MjData(self.model)

    def reset(self,metadata):
        self.dt=float(metadata['simulation_dt'])
        mapping=metadata['joint_mapping']; names=[x['joint_name'] for x in mapping]
        self.log_to_qpos=np.asarray([self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names])
        self.log_to_dof=np.asarray([self.model.jnt_dofadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names])
        self.leg_log=[np.arange(0,6),np.arange(6,12)]; self.leg_dof=[self.log_to_dof[x] for x in self.leg_log]
        self.foot_ids=np.asarray([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ('left_ankle_roll_link','right_ankle_roll_link')])
        self.base_velocity=np.zeros(3); self.last_mass=None; self.last_imu=None
        self.last_momentum=[None,None]; self.momentum_integral=[np.zeros(6),np.zeros(6)]
        self.previous_hold=None; self.swing_start=np.full(2,np.nan)

    def set_state(self,obs):
        self.data.qpos[:]=0.; self.data.qpos[3:7]=np.asarray(obs['can.quaternion'],float)
        self.data.qpos[self.log_to_qpos]=np.asarray(obs['txpdo.q'],float)
        self.data.qvel[:]=0.; self.data.qvel[:3]=self.base_velocity
        self.data.qvel[3:6]=np.asarray(obs['can.gyro'],float); self.data.qvel[self.log_to_dof]=np.asarray(obs['txpdo.dq'],float)
        mujoco.mj_forward(self.model,self.data)

    def _reset_window(self):
        self.base_velocity[:]=0.; self.last_mass=None; self.last_imu=None
        self.last_momentum=[None,None]; self.momentum_integral=[np.zeros(6),np.zeros(6)]

    def _update_base_velocity(self,obs):
        stamp=float(obs['can.timestamp']); dt=float(obs.get('dt_imu',0.0)) if self.last_imu is not None else 0.0
        self.last_imu=stamp
        if bool(obs['can.updated']):
            acceleration=quat_to_matrix(obs['can.quaternion'])@np.asarray(obs['can.specific_force'],float)
            acceleration+=np.asarray((0.,0.,-9.81)); self.base_velocity+=acceleration*max(dt,0.0)
        self.data.qvel[:3]=self.base_velocity; mujoco.mj_forward(self.model,self.data)

    def _update_base_velocity_legacy(self,obs):
        if bool(obs['can.updated']):
            acceleration=quat_to_matrix(obs['can.quaternion'])@np.asarray(obs['can.specific_force'],float)
            acceleration+=np.asarray((0.,0.,-9.81))
            self.base_velocity+=acceleration*max(self.dt,1/400)
            self.data.qvel[:3]=self.base_velocity
        mujoco.mj_forward(self.model,self.data)

    def _mass(self):
        mass=np.empty((self.model.nv,self.model.nv),dtype=np.float64,order='C')
        try: mujoco.mj_fullM(self.model,self.data,mass)
        except TypeError: mujoco.mj_fullM(self.model,mass,self.data.qM)
        return mass

    def momentum(self,obs,touchdown,hold,hypothesis_loaded):
        hold=np.asarray(hold,bool); hypothesis_loaded=np.asarray(hypothesis_loaded,bool)
        if self.p5_semantics == 'legacy':
            return self._momentum_legacy(obs,touchdown,hold,hypothesis_loaded)
        if self.previous_hold is None: self.previous_hold=hold.copy()
        for leg in range(2):
            if self.previous_hold[leg] and not hold[leg]: self.swing_start[leg]=float(obs['time']); self._reset_window()
            elif (not self.previous_hold[leg]) and hold[leg]: self.swing_start[leg]=np.nan; self._reset_window()
        self.previous_hold=hold.copy()
        active=np.flatnonzero(~hypothesis_loaded)
        if len(active) and hold[active[0]]: self._reset_window()
        self.set_state(obs); self._update_base_velocity(obs)
        mass=self._mass(); dt=max(float(obs.get('dt_imu',0.0)),np.finfo(float).eps)
        mdot=np.zeros_like(mass) if self.last_mass is None else (mass-self.last_mass)/dt
        self.last_mass=mass.copy(); tau=np.asarray(obs['txpdo.tau'],float); out=np.full(2,np.nan)
        for leg in range(2):
            dof=self.leg_dof[leg]; log=self.leg_log[leg]; p=mass[dof]@self.data.qvel
            if hypothesis_loaded[leg] or hold[leg] or not np.isfinite(self.swing_start[leg]):
                self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6); continue
            if float(obs['time'])-float(self.swing_start[leg])<=.1+1e-12:
                self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6); continue
            if self.last_momentum[leg] is None: self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6); continue
            integrand=tau[log]+mdot[dof]@self.data.qvel-self.data.qfrc_bias[dof]
            self.momentum_integral[leg]+=float(obs.get('dt_imu',0.0))*integrand
            out[leg]=np.linalg.norm(p-self.last_momentum[leg]-self.momentum_integral[leg])
        return out

    def _momentum_legacy(self,obs,touchdown,hold,hypothesis_loaded):
        """Ver3.1 replay semantics, retained only for the reproduction gate."""
        self._update_base_velocity_legacy(obs)
        mass=self._mass()
        mdot=np.zeros_like(mass) if self.last_mass is None else (mass-self.last_mass)/self.dt
        self.last_mass=mass.copy(); tau=np.asarray(obs['txpdo.tau'],float); out=np.full(2,np.nan)
        for leg in range(2):
            dof=self.leg_dof[leg]; log=self.leg_log[leg]; p=mass[dof]@self.data.qvel
            if touchdown[leg]:
                self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6); continue
            if hold[leg]:
                if self.last_momentum[leg] is None:
                    self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6)
                continue
            if hypothesis_loaded[leg] or self.last_momentum[leg] is None:
                self.last_momentum[leg]=p.copy(); self.momentum_integral[leg]=np.zeros(6); continue
            integrand=tau[log]+mdot[dof]@self.data.qvel-self.data.qfrc_bias[dof]
            self.momentum_integral[leg]+=self.dt*integrand
            out[leg]=np.linalg.norm(p-self.last_momentum[leg]-self.momentum_integral[leg])
        return out
