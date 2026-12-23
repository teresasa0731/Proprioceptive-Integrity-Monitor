"""Registered monitor-model perturbations for the ver3.2 sensitivity replay."""
from __future__ import annotations
import json
from pathlib import Path
import mujoco
import numpy as np

def _body(model, name):
    i=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name)
    if i<0: raise RuntimeError(name)
    return i

def apply_one(model, kind, value):
    bodies=np.flatnonzero(np.asarray(model.body_mass)>0)
    if kind=='mass': model.body_mass[bodies]*=value
    elif kind=='inertia': model.body_inertia[bodies]*=value
    elif kind.startswith('com_axis'):
        axis=int(kind[-1])-1
        for b in bodies:
            rot=np.empty(9); mujoco.mju_quat2Mat(rot,model.body_iquat[b])
            model.body_ipos[b]+=value*rot.reshape(3,3)[:,axis]
    elif kind=='thigh':
        for n in ('left_knee_link','right_knee_link'): model.body_pos[_body(model,n)]*=value
    elif kind=='shank':
        for n in ('left_ankle_pitch_link','right_ankle_pitch_link'): model.body_pos[_body(model,n)]*=value
    elif kind=='armature': model.dof_armature[6:]*=value
    elif kind=='damping': model.dof_damping[6:]*=value
    else: raise KeyError(kind)

def apply_params(model, path=None):
    if not path: return
    data=json.loads(Path(path).read_text()) if isinstance(path,(str,Path)) else path
    for kind,value in data.get('operations',data): apply_one(model,kind,value)
