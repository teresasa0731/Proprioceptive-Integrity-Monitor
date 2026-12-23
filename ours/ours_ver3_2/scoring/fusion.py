"""Normal-Train-only soft-mode statistics ending at continuous max-T.

This module deliberately contains no threshold, persistence, refractory, or
event code.  The public output is one nominal-tail score per P1--P6 relation
and their sample-wise maximum.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ours.ours_ver3_2.scoring.normalization import uncertainty_normalize

REL = ("P1", "P2", "P3", "P4", "P5", "P6")
LOADED = np.asarray(((1, 0), (1, 1), (0, 1), (1, 1)), float)
TEMPORAL = frozenset(("P3", "P4", "P5"))
PROBABILITY_FLOOR = 1e-4


def relation(name: str) -> str:
    value=name.split(".",1)[0].upper()
    if value not in REL:raise KeyError(name)
    return value


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    values = np.asarray(values, float); weights = np.asarray(weights, float)
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[good]; weights = weights[good]
    if not len(values):
        return 0.0
    order = np.argsort(values); values = values[order]; weights = weights[order]
    index = np.searchsorted(np.cumsum(weights), q * weights.sum(), side="left")
    return float(values[min(int(index), len(values) - 1)])


def responsibilities(names: list[str], mode: np.ndarray) -> np.ndarray:
    """Physical-domain responsibility for every residual and coupled mode."""
    mode = np.clip(np.nan_to_num(np.asarray(mode, float),nan=0.0,posinf=0.0,neginf=0.0),0.0,1.0)
    output = np.ones((len(mode), 4, len(names)), float)
    for j, name in enumerate(names):
        if name.startswith("p3.left") or name.startswith("p6.foot0"):
            output[:, :, j] = LOADED[:, 0]
        elif name.startswith("p3.right") or name.startswith("p6.foot1"):
            output[:, :, j] = LOADED[:, 1]
        elif name.startswith("p4."):
            output[:, :, j] = np.asarray((0, 1, 0, 1), float)
        elif name.startswith("p5.left"):
            output[:, :, j] = 1.0 - LOADED[:, 0]
        elif name.startswith("p5.right"):
            output[:, :, j] = 1.0 - LOADED[:, 1]
    return output * mode[:, :, None]


def conditional_values(episode: dict, physical_model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Normalize native conditional residuals and apply physical domains."""
    values = np.asarray(episode["scores"], float)
    valid = np.asarray(episode["valid"], bool)
    values, valid = uncertainty_normalize(values, valid, episode, physical_model)
    values = values.copy(); valid = valid.copy()
    names = episode["names"].astype(str).tolist()
    mode = np.asarray(episode["mode_probability"], float)
    left = mode[:, 0] + mode[:, 1] + mode[:, 3]
    right = mode[:, 2] + mode[:, 1] + mode[:, 3]
    double = mode[:, 1] + mode[:, 3]
    semantics = str(np.asarray(episode.get("residual_semantics", "conditional")).item())
    if semantics != "conditional":raise ValueError(f"non-native residual semantics: {semantics}")
    factors = {
        "p3.left": left, "p3.right": right, "p4.": double,
        "p5.left": 1.0-left, "p5.right": 1.0-right,
    }
    for j, name in enumerate(names):
        for prefix, probability in factors.items():
            if name.startswith(prefix):
                supported = probability > PROBABILITY_FLOOR
                valid[:, j] &= supported
                break
    return values, valid


def fit_soft_model(items: list[tuple[dict, np.ndarray, np.ndarray]],
                   names: list[str], groups: dict[str, np.ndarray]) -> dict:
    """Fit mode-conditional robust normalization and covariance from Train."""
    width = len(names); location = np.zeros((4, width)); scale = np.ones((4, width))
    effective_n = np.zeros((4, width)); precision = {}
    for m in range(4):
        for j in range(width):
            xs=[]; ws=[]
            for episode, values, valid in items:
                responsibility = responsibilities(names, episode["mode_probability"])[:, m, j]
                good = valid[:, j] & np.isfinite(values[:, j])
                xs.append(values[good, j][::5]); ws.append(responsibility[good][::5])
            x=np.concatenate(xs); w=np.concatenate(ws)
            med=weighted_quantile(x,w,.5); mad=weighted_quantile(np.abs(x-med),w,.5)
            q99=weighted_quantile(x,w,.99)
            location[m,j]=med; scale[m,j]=max(1.4826*mad,(q99-med)/2.326347874,1e-8)
            effective_n[m,j]=w.sum()**2/max(float(np.sum(w*w)),1e-12)
    for relation_name, index in groups.items():
        for m in range(4):
            parts=[]; weights=[]
            for episode, values, valid in items:
                resp=responsibilities(names,episode["mode_probability"])[:,m,index]
                z=np.maximum((values[:,index]-location[m,index])/scale[m,index],0.0)
                good=valid[:,index]&np.isfinite(z)
                z=np.where(good&(resp>0),np.minimum(z,1e4),0.0); row_weight=np.max(resp,axis=1)
                parts.append(z[::5]); weights.append(row_weight[::5])
            x=np.concatenate(parts); w=np.concatenate(weights); good=w>0
            x=x[good]; w=w[good]
            if len(x)<2 or float(np.max(np.var(x,axis=0)))<1e-10:
                precision[(relation_name,m)]=np.eye(len(index))
            else:
                mean=np.average(x,axis=0,weights=w); centered=x-mean
                covariance=(centered*w[:,None]).T@centered/max(float(w.sum()),1.0)
                diagonal=np.diag(np.diag(covariance)); covariance=.9*covariance+.1*diagonal
                floor=max(float(np.trace(covariance))/max(len(index),1)*1e-2,1e-4)
                precision[(relation_name,m)]=np.linalg.inv(covariance+floor*np.eye(len(index)))
    return {"location":location,"scale":scale,"effective_n":effective_n,
            "precision":precision}


def mode_evidence(episode: dict, physical_model: dict, model: dict) -> np.ndarray:
    """Return Q[sample, relation, mode] without MAP phase selection."""
    values, valid = conditional_values(episode, physical_model)
    names=model["names"]; groups=model["groups"]; mode=np.asarray(episode["mode_probability"],float)
    resp=responsibilities(names,mode); out=np.full((len(values),len(REL),4),np.nan)
    for m in range(4):
        z=np.maximum((values-model["location"][m])/model["scale"][m],0.0)
        z[~valid]=np.nan
        for r, relation_name in enumerate(REL):
            index=groups[relation_name]; eligible=resp[:,m,index]
            block=np.where(eligible>0,z[:,index],np.nan)
            good=np.any(np.isfinite(block)&(eligible>0),axis=1)
            x=np.nan_to_num(block[good]); q=np.einsum(
                "ni,ij,nj->n",x,model["precision"][(relation_name,m)],x)
            count=np.sum(np.isfinite(block[good])&(eligible[good]>0),axis=1)
            out[good,r,m]=q/np.maximum(count,1)
    return out


def soft_statistics(q: np.ndarray, mode: np.ndarray, time: np.ndarray,
                    half_life_s: float) -> np.ndarray:
    """Posterior mixture with probability-weighted, never-reset EWMA states."""
    mode=np.clip(np.nan_to_num(np.asarray(mode,float)),0.0,1.0);time=np.asarray(time,float)
    dt=float(np.nanmedian(np.diff(time))) if len(time)>1 else .01
    decay=float(np.exp(-np.log(2.0)*max(dt,0.0)/max(float(half_life_s),1e-6)))
    state=np.asarray(q,float).copy()
    for r,name in enumerate(REL):
        if name not in TEMPORAL: continue
        finite=np.isfinite(q[:,r]);weights=np.where(finite,mode,0.0)
        numerator=lfilter([1.0],[1.0,-decay],weights*np.nan_to_num(q[:,r]),axis=0)
        denominator=lfilter([1.0],[1.0,-decay],weights,axis=0)
        state[:,r]=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>1e-8)
    active=np.isfinite(state)&(mode[:,None,:]>0)
    weighted=np.where(active,state*mode[:,None,:],0.0).sum(axis=2)
    total=np.where(active,mode[:,None,:],0.0).sum(axis=2)
    return np.divide(weighted,total,out=np.full_like(weighted,np.nan),where=total>0)


def fit_tail_reference(statistics: list[np.ndarray], stride: int=5) -> dict:
    reference={}
    for r, name in enumerate(REL):
        parts=[x[::stride,r][np.isfinite(x[::stride,r])] for x in statistics]  # preflight: post-100Hz
        values=np.sort(np.concatenate([x for x in parts if len(x)]))
        if len(values)<100: raise RuntimeError(f"insufficient tail reference for {name}: {len(values)}")
        reference[name]=values
    return {"reference":reference,"rule":"empirical upper tail (n_ge+1)/(n+1)"}


def tail_scores(statistic: np.ndarray, tail_model: dict) -> np.ndarray:
    output=np.full_like(statistic,np.nan,float)
    for r,name in enumerate(REL):
        reference=np.asarray(tail_model["reference"][name],float); good=np.isfinite(statistic[:,r])
        rank=np.searchsorted(reference,statistic[good,r],side="left")
        probability=(len(reference)-rank+1.0)/(len(reference)+1.0)
        output[good,r]=-np.log(np.maximum(probability,np.finfo(float).tiny))
    return output


def score_episode(episode: dict, physical_model: dict, model: dict,
                  tail_model: dict) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    q=mode_evidence(episode,physical_model,model)
    statistic=soft_statistics(q,episode["mode_probability"],episode["time"],model["half_life_s"])
    relation_score=tail_scores(statistic,tail_model)
    max_t=np.full(len(relation_score),np.nan); good=np.any(np.isfinite(relation_score),axis=1)
    max_t[good]=np.max(np.where(np.isfinite(relation_score[good]),relation_score[good],-np.inf),axis=1)
    return relation_score,max_t,q,statistic
