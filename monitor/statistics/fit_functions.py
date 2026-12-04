"""Fitting primitives of ver3.1 (unchanged estimators).

fit_hsmm                    contact HSMM from torque pseudo-labels (no simulator truth)
fit_p1_motion_uncertainty   P1 robust base scale
fit_p6_uncertainty          P6 mode-mixture location/scale per foot and axis
fit_soft_model, fit_tail_reference, calibrate_threshold   re-exported
"""
from __future__ import annotations
import numpy as np
from monitor.statistics.fusion import fit_soft_model,fit_tail_reference,weighted_quantile
from monitor.alarm.alarm import calibrate_threshold

LOADED=np.asarray(((1,0),(1,1),(0,1),(1,1)),float)
FEATURE_NAMES=('log_positive_fz_bw','fz_slope_bw_s','relative_foot_height_m','foot_tilt_rad','contact_height_spread_m','leg_joint_speed_rms','impact_energy_ratio')

def macro_labels(contact,edge_steps=5):
    contact=np.asarray(contact,bool);labels=np.zeros_like(contact,dtype=np.int8);n=len(contact)
    for foot in range(2):
        x=contact[:,foot];starts=np.flatnonzero(x&~np.r_[False,x[:-1]]);stops=np.flatnonzero(x&~np.r_[x[1:],False])+1
        for start,stop in zip(starts,stops):
            loading_stop=min(stop,start+edge_steps);unloading_start=max(loading_stop,stop-edge_steps)
            labels[start:loading_stop,foot]=1;labels[loading_stop:unloading_start,foot]=2;labels[unloading_start:stop,foot]=3
    return labels

def coupled_mode_labels(contact):
    contact=np.asarray(contact,bool);code=contact[:,0].astype(int)+2*contact[:,1].astype(int);labels=np.empty(len(code),np.int8);direction=0
    for k,value in enumerate(code):
        if value==1:labels[k]=0;direction=1
        elif value==2:labels[k]=2;direction=-1
        elif value==3:labels[k]=1 if direction>=0 else 3
        else:labels[k]=0 if direction>=0 else 2
    return labels

def fit_hsmm(episodes):
    """Fit the frozen PL-crossfit HSMM using pseudo-labels only.

    The fitting authority is ``audit_torque_pseudolabel_contact.py`` SHA-256
    4db658d4...; ``contact_mode_hsmm.py`` SHA-256 d6c4b564... and
    ``develop_contact_mode_v1.py`` SHA-256 008d575a... supply its unchanged
    primitives.  ``hard_loaded`` is the sole label source.  Ground-truth
    contact is deliberately neither accepted nor read here.
    """
    phases=[];counts=np.zeros(4);buckets=[[] for _ in range(4)]
    for episode in episodes:
        phase=macro_labels(episode['hard_loaded']);phases.append(phase);x=episode['features'].reshape(-1,len(FEATURE_NAMES));y=phase.reshape(-1)
        for p in range(4):
            values=x[y==p]
            if len(values):buckets[p].append(values);counts[p]+=len(values)
    location=np.empty((4,len(FEATURE_NAMES)));scale=np.empty_like(location)
    for p,parts in enumerate(buckets):
        values=np.concatenate(parts);location[p]=np.nanmedian(values,axis=0);mad=np.nanmedian(np.abs(values-location[p]),axis=0);scale[p]=np.maximum(1.4826*mad,1e-3)
    prior=(counts+1.)/(counts.sum()+len(counts))
    all_values=np.concatenate([e['features'].reshape(-1,len(FEATURE_NAMES)) for e in episodes]);torque=np.asarray((0,1))
    pooled=np.nanmedian(all_values[:,torque],axis=0);mad=np.nanmedian(np.abs(all_values[:,torque]-pooled),axis=0)
    location[:,torque]=pooled;scale[:,torque]=np.maximum(1.4826*mad,1e-3)
    durations=[[] for _ in range(4)]
    for episode in episodes:
        labels=coupled_mode_labels(episode['hard_loaded']);changes=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
        for start,stop in zip(changes[:-1],changes[1:]):durations[int(labels[start])].append(stop-start)
    minimum=(5,2,5,2);exits=[];trials=[]
    for mode,values in enumerate(durations):
        trials.append(len(values));mean=float(np.mean(values)) if values else minimum[mode]
        exits.append(float(np.clip(1./max(1.,mean-minimum[mode]+1.),.005,.5)))
    return {'location':location,'scale':scale,'phase_prior':prior,'coupled_hsmm_exit_probability':np.asarray(exits),'minimum':np.asarray(minimum),'duration_trials':np.asarray(trials)}

def robust(x):
    """Exact legacy robust location/scale primitive."""
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return 0.,1.
    m=float(np.median(x));mad=float(1.4826*np.median(np.abs(x-m)));q=float(np.quantile(x,.99))
    return m,max(mad,(q-m)/2.326347874,1e-8)

def fit_p1_motion_uncertainty(episodes,names):
    """Public-name form of frozen ``method.fit_global_r1``.

    The only change is accepting the ver3.1 ``p1.`` prefix in place of the
    historical ``r1.`` prefix.  Constants and estimator logic are unchanged.
    """
    idx=np.asarray([i for i,n in enumerate(names) if n.startswith(('p1.','r1.'))])
    sampled=[np.asarray(e['scores'],float)[::5][:,idx] for e in episodes]
    residual=np.concatenate(sampled)
    base=np.asarray([robust(residual[:,j])[1] for j in range(len(idx))])
    return {'index':idx,'base':base,'velocity_q95':np.ones(len(idx)),
            'acceleration_q95':np.ones(len(idx)),'a':0.0,'b':0.0,
            'worst_fold_p99_ratio':1.0,'selection_grid':np.asarray((0.0,)),
            'normalizer':'semi_analytic_delay_acceleration_bound',
            'alignment_uncertainty_bound_s':0.001,'max_scale_multiplier':4.0,
            'horizon_s':0.10}

def fit_p6_uncertainty(episodes,names):
    ridx=[next(i for i,n in enumerate(names) if n in (f'p6.foot{f}_{a}',f'r7.foot{f}_{a}')) for f in range(2) for a in 'xyz']
    loc=np.zeros((2,3,4));scale=np.ones((2,3,4));neff=np.zeros((2,3,4))
    for foot in range(2):
      for axis in range(3):
       j=ridx[3*foot+axis]
       for mode in range(4):
        xs=[];ws=[]
        for e in episodes:
         x=np.asarray(e['scores'][:,j],float);w=np.asarray(e['mode_probability'][:,mode],float)*LOADED[mode,foot];ok=np.asarray(e['valid'][:,j],bool)&np.isfinite(x)
         xs.append(x[ok][::5]);ws.append(w[ok][::5])
        x=np.concatenate(xs);w=np.concatenate(ws);m=weighted_quantile(x,w,.5);mad=weighted_quantile(np.abs(x-m),w,.5)
        q99=weighted_quantile(x,w,.99);loc[foot,axis,mode]=m;scale[foot,axis,mode]=max(1.4826*mad,(q99-m)/2.326347874,1e-6);neff[foot,axis,mode]=w.sum()**2/max(np.sum(w*w),1e-12)
    return {'index':ridx,'location':loc,'scale':scale,'effective_n':neff}

__all__=['fit_hsmm','fit_p1_motion_uncertainty','fit_p6_uncertainty','fit_soft_model','fit_tail_reference','calibrate_threshold']
