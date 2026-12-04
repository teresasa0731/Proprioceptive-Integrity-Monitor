"""Nominal G1 monitor-side dynamics and kinematics model."""
from __future__ import annotations
from pathlib import Path
import mujoco
import numpy as np
from monitor.model.math3d import quat_to_matrix

ASSETS=Path(__file__).resolve().parents[1]/'assets'/'g1'


class RobotModel:
    def __init__(self):
        self.model=mujoco.MjModel.from_xml_path(str(ASSETS/'scene.xml'))
        self.data=mujoco.MjData(self.model)

    def reset(self,metadata):
        self.dt=float(metadata['simulation_dt']);mapping=metadata['joint_mapping']
        names=[x['joint_name'] for x in mapping]
        self.log_to_qpos=np.asarray([self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names])
        self.log_to_dof=np.asarray([self.model.jnt_dofadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names])
        self.leg_log=[np.arange(0,6),np.arange(6,12)];self.leg_dof=[self.log_to_dof[x] for x in self.leg_log]
        self.foot_ids=np.asarray([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ('left_ankle_roll_link','right_ankle_roll_link')])
        self.base_velocity=np.zeros(3);self.last_mass=None
        self.last_momentum=[None,None];self.momentum_integral=[None,None]

    def set_state(self,obs):
        self.data.qpos[:]=0.;self.data.qpos[3:7]=np.asarray(obs['can.quaternion'],float)
        self.data.qpos[self.log_to_qpos]=np.asarray(obs['txpdo.q'],float)
        self.data.qvel[:]=0.;self.data.qvel[:3]=self.base_velocity
        self.data.qvel[3:6]=np.asarray(obs['can.gyro'],float)
        self.data.qvel[self.log_to_dof]=np.asarray(obs['txpdo.dq'],float)
        mujoco.mj_forward(self.model,self.data)

    def update_base_velocity(self,obs):
        if bool(obs['can.updated']):
            acceleration=quat_to_matrix(obs['can.quaternion'])@np.asarray(obs['can.specific_force'],float)
            acceleration+=np.asarray((0.,0.,-9.81));self.base_velocity+=acceleration*max(self.dt,1/400)
            self.data.qvel[:3]=self.base_velocity

    def momentum(self,obs,touchdown,hold,hypothesis_loaded):
        self.update_base_velocity(obs);mujoco.mj_forward(self.model,self.data)
        mass=np.empty((self.model.nv,self.model.nv));mujoco.mj_fullM(self.model,mass,self.data.qM)
        mdot=np.zeros_like(mass) if self.last_mass is None else (mass-self.last_mass)/self.dt
        self.last_mass=mass.copy();tau=np.asarray(obs['txpdo.tau'],float);out=np.full(2,np.nan)
        for leg in range(2):
            dof=self.leg_dof[leg];log=self.leg_log[leg];p=mass[dof]@self.data.qvel
            if touchdown[leg]:self.last_momentum[leg]=p.copy();self.momentum_integral[leg]=np.zeros(6);continue
            if hold[leg]:
                if self.last_momentum[leg] is None:self.last_momentum[leg]=p.copy();self.momentum_integral[leg]=np.zeros(6)
                continue
            if hypothesis_loaded[leg]:self.last_momentum[leg]=p.copy();self.momentum_integral[leg]=np.zeros(6);continue
            if self.last_momentum[leg] is None:self.last_momentum[leg]=p.copy();self.momentum_integral[leg]=np.zeros(6);continue
            integrand=tau[log]+mdot[dof]@self.data.qvel-self.data.qfrc_bias[dof]
            self.momentum_integral[leg]+=self.dt*integrand
            out[leg]=np.linalg.norm(p-self.last_momentum[leg]-self.momentum_integral[leg])
        return out
