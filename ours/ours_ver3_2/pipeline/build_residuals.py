"""Build native ver3.2 conditional residual banks from aligned S0 data."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from ours.ours_ver3_2.contact.features import ContactFeatureExtractor
from ours.ours_ver3_2.contact.hsmm import CoupledContactHSMM,RobustEmissionModel
from ours.ours_ver3_2.model.robot import RobotModel
from ours.ours_ver3_2.relations.p1_joint_kinematics import residual as p1_residual
from ours.ours_ver3_2.relations.p2_attitude_gyro import residual as p2_residual
from ours.ours_ver3_2.relations.p3_stance_rotation import residual as p3_residual
from ours.ours_ver3_2.relations.p4_double_support import residual as p4_residual
from ours.ours_ver3_2.relations.p5_swing_momentum import residual as p5_residual
from ours.ours_ver3_2.relations.p6_velocity_closure import episode as p6_episode

ROOT=Path(__file__).resolve().parents[3]
CONTACT_MODEL=ROOT/'ours/ours_ver3_2/artifacts/contact_model.npz'
NAMES=(*(f'p1.{i}' for i in range(12)),'p2.roll','p2.pitch','p2.yaw','p3.left.pitch','p3.right.pitch','p4.x','p4.y','p4.z','p5.left','p5.right',*(f'p6.foot{foot}_{axis}' for foot in range(2) for axis in 'xyz'))
MODE_LOADED=np.asarray(((1,0),(1,1),(0,1),(1,1)),bool)
UNIQUE_LOADED=np.asarray(((1,0),(1,1),(0,1)),bool)

def load_contact_model(path=CONTACT_MODEL):
    with np.load(path,allow_pickle=False) as z:
        emission=RobustEmissionModel(np.asarray(z['location'],float),np.asarray(z['scale'],float),np.asarray(z['phase_prior'],float))
        exits=tuple(np.asarray(z['coupled_hsmm_exit_probability'],float))
    return emission,exits

class ResidualGenerator:
    def __init__(self,root=ROOT,contact_model=CONTACT_MODEL,transition_exclusion_s=.1,
                 p5_semantics='window', model_path=None, model_params=None):
        emission,exits=load_contact_model(contact_model);self.features=ContactFeatureExtractor(root, model_path=model_path, model_params=model_params)
        self.filter=CoupledContactHSMM(emission,exit_probability=exits);self.kinematics=RobotModel(p5_semantics, model_path=model_path, model_params=model_params);self.momentum=[RobotModel(p5_semantics, model_path=model_path, model_params=model_params),RobotModel(p5_semantics, model_path=model_path, model_params=model_params)]
        self.transition_exclusion_s=float(transition_exclusion_s)
    def reset(self,metadata):
        self.features.reset(metadata);self.filter.reset();self.kinematics.reset(metadata)
        for robot in self.momentum:robot.reset(metadata)
        self.previous_loaded=None;self.exclude_until=np.full(2,-np.inf);self.previous_imu=None
    def step(self,obs):
        # The P5 window implementation consumes the actual IMU timestamp delta.
        # Keep this calculation here as the single entry point so callers that
        # replay one sample at a time cannot silently fall back to a fixed dt.
        obs=dict(obs)
        stamp=float(obs['can.timestamp'])
        obs['dt_imu']=0.0 if self.previous_imu is None else max(stamp-self.previous_imu,0.0)
        self.previous_imu=stamp
        observed={'observed_q':np.asarray(obs['txpdo.q'],float),'observed_dq':np.asarray(obs['txpdo.dq'],float),'observed_tau':np.asarray(obs['txpdo.tau'],float),'observed_gyro':np.asarray(obs['can.gyro'],float),'observed_specific_force':np.asarray(obs['can.specific_force'],float),'observed_quaternion':np.asarray(obs['can.quaternion'],float)}
        feature,_=self.features.step(observed,{'time':float(obs['time']),'imu_timestamp':float(obs['can.timestamp'])})
        mode,contact,surprise=self.filter.step(feature);loaded=MODE_LOADED[int(np.argmax(mode))]
        touchdown=np.zeros(2,bool) if self.previous_loaded is None else loaded&~self.previous_loaded
        transition=np.zeros(2,bool) if self.previous_loaded is None else loaded!=self.previous_loaded
        self.exclude_until[transition]=float(obs['time'])+self.transition_exclusion_s;self.previous_loaded=loaded.copy()
        self.kinematics.set_state(obs);p3=p3_residual(self.kinematics);p4=p4_residual(self.kinematics)
        collapsed=np.asarray((mode[0],mode[1]+mode[3],mode[2]));candidate=np.full((3,2),np.nan)
        for i,m in enumerate((0,2)):
            robot=self.momentum[i];robot.set_state(obs);candidate[m]=p5_residual(robot,obs,touchdown,loaded,UNIQUE_LOADED[m])
        eligibility=(~UNIQUE_LOADED).astype(float);weights=collapsed[:,None]*eligibility;finite=np.isfinite(candidate)
        denominator=np.where(finite,weights,0).sum(axis=0)
        numerator=np.sum(np.where(finite,candidate,0)*weights,axis=0);p5=np.divide(numerator,denominator,out=np.full(2,np.nan),where=denominator>1e-8)
        p5[loaded|(float(obs['time'])<=self.exclude_until+1e-12)]=np.nan
        return {'mode_probability':mode,'mode_surprise':surprise,'p3':p3,'p4':p4,'p5':p5}

def residual_bank(raw_path:Path,bank_path:Path,stride:int=1,p5_semantics='window',model_path=None,model_params=None):
    stride=int(stride)
    if stride<1:raise ValueError('stride must be positive')
    selected=slice(stride-1,None,stride)
    with np.load(raw_path,allow_pickle=False) as z:
        time=np.asarray(z['time'][selected],float);q=np.asarray(z['observed_q'][selected],float);dq=np.asarray(z['observed_dq'][selected],float)
        tau=np.asarray(z['observed_tau'][selected],float);gyro=np.asarray(z['observed_gyro'][selected],float);force=np.asarray(z['observed_specific_force'][selected],float)
        quat=np.asarray(z['observed_quaternion'][selected],float);imu=np.asarray(z['imu_timestamp'][selected],float)
        tx=np.asarray((z['tx_timestamp'] if 'tx_timestamp' in z.files else z['time'])[selected],float);metadata=json.loads(str(z['metadata_json'].item()))
    metadata['simulation_dt']=float(np.median(np.diff(time)));gen=ResidualGenerator(p5_semantics=p5_semantics, model_path=model_path, model_params=model_params);gen.reset(metadata)
    scores=np.full((len(time),len(NAMES)),np.nan);mode=np.full((len(time),4),np.nan);surprise=np.full(len(time),np.nan);previous=None
    for k in range(len(time)):
        stamp=float(imu[k]);dt_imu=0.0 if previous is None else max(stamp-previous,0.0);obs={'time':float(time[k]),'txpdo.q':q[k],'txpdo.dq':dq[k],'txpdo.tau':tau[k],'can.gyro':gyro[k],'can.specific_force':force[k],'can.quaternion':quat[k],'can.timestamp':stamp,'can.updated':previous is None or stamp!=previous,'dt_imu':dt_imu};previous=stamp
        result=gen.step(obs);mode[k]=result['mode_probability'];surprise[k]=result['mode_surprise'];scores[k,15:17]=result['p3'];scores[k,17:20]=result['p4'];scores[k,20:22]=result['p5']
    scores[:,:12],p1valid=p1_residual(q,dq,tx);scores[:,12:15]=p2_residual(quat,gyro,imu)
    p6,p6valid=p6_episode(gen.kinematics,time,q,dq,quat,force,mode);scores[:,22:]=p6
    valid=np.isfinite(scores);valid[:,:12]=p1valid;valid[:,22:]=p6valid
    ddq=np.full_like(dq,np.nan);ddq[1:]=np.abs(np.diff(dq,axis=0))/np.maximum(np.diff(tx)[:,None],1e-12)
    np.savez_compressed(bank_path,time=time,names=np.asarray(NAMES),scores=scores,valid=valid,mode_probability=mode,mode_surprise=surprise,mode_map=np.argmax(mode,axis=1),p1_abs_dq=np.abs(dq),p1_abs_ddq=ddq,tx_timestamp=tx,imu_timestamp=imu,residual_semantics=np.asarray('conditional'))
