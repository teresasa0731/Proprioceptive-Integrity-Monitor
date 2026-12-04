"""Causal coupled contact-topology HSMM used by ver3.1."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

MODE_NAMES=("left_support","double_left_to_right","right_support","double_right_to_left")

def _logsumexp(values,axis=-1):
    maximum=np.max(values,axis=axis,keepdims=True)
    return np.squeeze(maximum,axis=axis)+np.log(np.sum(np.exp(values-maximum),axis=axis))

@dataclass
class RobustEmissionModel:
    location:np.ndarray;scale:np.ndarray;phase_prior:np.ndarray
    def log_likelihood(self,features,df=5.):
        x=np.asarray(features,float);z=(x[...,None,:]-self.location)/self.scale
        return np.sum(-np.log(self.scale)-.5*(df+1)*np.log1p(z*z/df),axis=-1)

class CoupledContactHSMM:
    def __init__(self,emission,minimum=(5,2,5,2),exit_probability=(.03,.20,.03,.20)):
        self.emission=emission;self.minimum=tuple(map(int,minimum));self.exit_probability=tuple(map(float,exit_probability))
        self.offset=np.cumsum((0,)+self.minimum);self.micro_mode=np.concatenate([np.full(n,m,int) for m,n in enumerate(self.minimum)])
        self.transition=np.zeros((len(self.micro_mode),len(self.micro_mode)))
        for mode,length in enumerate(self.minimum):
            start=self.offset[mode];end=self.offset[mode+1]-1
            for state in range(start,end):self.transition[state,state+1]=1.
            nxt=self.offset[(mode+1)%4];p=self.exit_probability[mode]
            self.transition[end,end]=1-p;self.transition[end,nxt]=p
        self.reset()
    def reset(self):
        self.posterior=np.zeros(len(self.micro_mode))
        for mode in range(4):self.posterior[self.offset[mode]]=.25
    def step(self,foot_features):
        ll=self.emission.log_likelihood(np.asarray(foot_features,float))
        swing=ll[:,0]+np.log(max(self.emission.phase_prior[0],1e-12))
        contact=_logsumexp(ll[:,1:]+np.log(np.maximum(self.emission.phase_prior[1:],1e-12)),axis=1)
        mode_ll=np.asarray((contact[0]+swing[1],contact[0]+contact[1],swing[0]+contact[1],contact[0]+contact[1]))
        unnormalized=np.log(np.maximum(self.posterior@self.transition,1e-300))+mode_ll[self.micro_mode]
        maximum=np.max(unnormalized);normalizer=maximum+np.log(np.exp(unnormalized-maximum).sum())
        self.posterior=np.exp(unnormalized-normalizer)
        mode=np.asarray([self.posterior[self.micro_mode==m].sum() for m in range(4)])
        contact_probability=np.asarray((mode[0]+mode[1]+mode[3],mode[2]+mode[1]+mode[3]))
        return mode,contact_probability,float(-normalizer)
