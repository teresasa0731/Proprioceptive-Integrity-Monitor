"""Seven causal contact features consumed by the frozen coupled HSMM."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import yaml
import os
from deploy.deploy_mujoco.detectors.support_estimators import make_estimator
from ours.ours_ver3_2.model.perturb import apply_params

FEATURE_NAMES=("log_positive_fz_bw","fz_slope_bw_s","relative_foot_height_m","foot_tilt_rad","contact_height_spread_m","leg_joint_speed_rms","impact_energy_ratio")

class ContactFeatureExtractor:
    def __init__(self,root:Path, model_path: str | Path | None = None,
                 model_params: str | Path | None = None):
        self.root=Path(root)
        default_model=self.root/'resources/robots/g1_description/scene.xml'
        self.xml=Path(model_path or os.environ.get('OURS_MODEL_PATH') or default_model).expanduser().resolve()
        self.model_params=model_params or os.environ.get('OURS_MODEL_PARAMS')
        self.spec=yaml.safe_load((self.root/'deploy/deploy_mujoco/configs/core/invariant1.yaml').read_text())
        self.support=yaml.safe_load((self.root/'deploy/deploy_mujoco/configs/core/support_estimation.yaml').read_text())
    def reset(self,metadata):
        self.dt=float(metadata['simulation_dt']);self.estimator=make_estimator('grf_tau',self.xml,self.spec,self.support,metadata)
        apply_params(self.estimator.model,self.model_params)
        self.body_weight=float(np.sum(self.estimator.model.body_mass)*np.linalg.norm(self.estimator.model.opt.gravity))
        self.previous_fz=np.zeros(2);self.short_energy=0.;self.long_energy=0.
    def step(self,observed,timing):
        if any(k.startswith(('gt_','true_','oracle_')) for k in observed):raise ValueError('contact runtime received forbidden truth field')
        raw=self.estimator.step(observed,timing);fz=np.asarray(raw['wrench'],float)[:,2];fz_bw=fz/max(self.body_weight,1e-12)
        slope=(fz-self.previous_fz)/max(self.body_weight*self.dt,1e-12);self.previous_fz=fz.copy()
        force=np.asarray(observed['observed_specific_force'],float);energy=float((np.linalg.norm(force)-9.81)**2)
        sa=1-np.exp(-self.dt/.03);la=1-np.exp(-self.dt/.50)
        self.short_energy+=sa*(energy-self.short_energy);self.long_energy+=la*(energy-self.long_energy)
        dq=np.asarray(observed['observed_dq'],float).reshape(2,6)
        features=np.column_stack((np.log1p(np.maximum(fz_bw,0)),np.clip(slope,-20,20),raw['h_rel'],raw['tilt'],raw['spread'],np.sqrt(np.mean(dq*dq,axis=1)),np.full(2,np.log1p(self.short_energy/(self.long_energy+1e-6)))))
        return features,raw
