"""Frozen physical-domain uncertainty normalization for P1 and P6."""
from __future__ import annotations
import numpy as np

LOADED=np.asarray(((1,0),(1,1),(0,1),(1,1)),float)

def uncertainty_normalize(values,valid,episode,model):
    out=np.asarray(values,float).copy();ok=np.asarray(valid,bool).copy();mode=np.asarray(episode['mode_probability'],float)
    p1=model['p1_motion_uncertainty'];acc=np.asarray(episode['p1_abs_ddq'],float);timestamp=np.asarray(episode.get('tx_timestamp',episode['time']),float)
    cumulative=np.vstack((np.zeros((1,acc.shape[1])),np.nancumsum(np.nan_to_num(acc)**2,axis=0)))
    count=np.vstack((np.zeros((1,acc.shape[1])),np.cumsum(np.isfinite(acc),axis=0)));rms=np.full_like(acc,np.nan)
    for k in range(len(timestamp)):
        start=int(np.searchsorted(timestamp[:k+1],timestamp[k]-p1['horizon_s'],side='left'));n=count[k+1]-count[start];good=n>0
        rms[k,good]=np.sqrt((cumulative[k+1,good]-cumulative[start,good])/n[good])
    scale=np.sqrt(p1['base'][None,:]**2+(p1['alignment_uncertainty_bound_s']*rms)**2)
    scale=np.minimum(scale,p1['max_scale_multiplier']*p1['base'][None,:]);idx=p1['index']
    out[:,idx]=np.asarray(values,float)[:,idx]/np.maximum(scale,1e-12);ok[:,idx]&=np.isfinite(out[:,idx])
    cfg=model['p6_uncertainty']
    for foot in range(2):
        raw_weight=mode*LOADED[:,foot];denominator=raw_weight.sum(1);weight=raw_weight/np.maximum(denominator[:,None],1e-12)
        for axis in range(3):
            j=cfg['index'][3*foot+axis];mu=np.sum(weight*cfg['location'][foot,axis],axis=1)
            variance=np.sum(weight*(cfg['scale'][foot,axis]**2+(cfg['location'][foot,axis]-mu[:,None])**2),axis=1)
            out[:,j]=np.sqrt(np.clip(denominator,0,1))*np.maximum(0,(out[:,j]-mu)/np.sqrt(np.maximum(variance,1e-12)))
            ok[:,j]&=denominator>1e-4
    return out,ok
