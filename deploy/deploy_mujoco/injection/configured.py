"""Config-driven normal channel impairments and scheduled fault injection."""
from collections import defaultdict, deque
import hashlib

import mujoco
import numpy as np

from .base import Injector


CHANNEL_IDS={"none":0,"rxpdo":1,"txpdo":2,"can":3,"plant":4,"sensor":5}
TYPE_IDS={"none":0,"bias":1,"scale":2,"freeze":3,"delay":4,
          "joint_lock":5,"actuator_gain_loss":6,"quaternion_bias":7,
          "noise":8,"spike":9,"timing":10,"replay":11,"ramp":12,
          "geometric":13,"surge":14,"in_range":15,"coordinated":16,
          "push":17,"low_friction":18,"soft_ground":19}
TYPE_IDS["coherent_replay"]=20
TYPE_IDS.update({"piecewise":21,"graybox_imu_coherent":22,
                 "graybox_encoder_coherent":23})
TYPE_IDS["closed_loop_imu_coherent"] = 24
TYPE_IDS["projectile_impact"] = 25


class ConfiguredInjector(Injector):
    def __init__(self, config=None, seed=0):
        self.config=config or {};self.rng=np.random.default_rng(seed)
        self.events=list(self.config.get("events",[]));self.buffers=defaultdict(deque)
        self.frozen={};self.lock_original={};self.plant_original={}
        # Injection randomness is deliberately isolated from normal-channel
        # randomness so adding a zero-strength event cannot move the benign RNG.
        seed_sequence=np.random.SeedSequence(seed);children=seed_sequence.spawn(len(self.events))
        self.event_rngs=[np.random.default_rng(child) for child in children]
        self.normal=self.config.get("normal_channels",{})
        self.realized_bias={}
        self.normal_state={}
        self.encoder_sensor_previous=None
        self.encoder_sensor_time=None
        self.encoder_sensor_active=False
        self.imu_sensor_quaternion=None
        self.imu_sensor_time=None
        self.graybox_imu_quaternion={}
        self.graybox_imu_time={}
        self.closed_loop_imu_previous={}
        self.closed_loop_imu_time={}
        gyro=self.normal.get("can",{}).get("gyro_bias_max",0.0)
        self.realized_bias["gyro"]=(self.rng.uniform(-gyro,gyro,3) if gyro else np.zeros(3))

    @staticmethod
    def _active(event,t):return bool(event.get("enabled",True)) and float(event.get("start_time",0))<=t<float(event.get("start_time",0))+float(event.get("duration",np.inf))
    @staticmethod
    def _mask(event,n):
        if "target_indices" in event:
            mask=np.zeros(n,bool);mask[np.asarray(event["target_indices"],int)]=True
        else:
            mask=np.asarray(event.get("target_mask",np.ones(n,bool)),bool)
        if mask.size!=n:raise ValueError(f"target_mask has {mask.size} entries, expected {n}")
        return mask
    def _delay(self,key,t,value,delay):
        q=self.buffers[key];q.append((float(t),np.asarray(value).copy()))
        eligible=None
        while q and q[0][0]<=t-delay+1e-12:eligible=q.popleft()[1]
        return eligible if eligible is not None else (q[0][1] if len(q)==1 else np.asarray(value).copy())
    @staticmethod
    def _profile(event,timestamp):
        kind=event["type"];elapsed=max(0.,timestamp-float(event.get("start_time",0)));duration=float(event.get("duration",1.))
        if kind=="ramp":return min(1.,elapsed/max(float(event.get("ramp_s",event.get("ramp",duration))),1e-12))
        if kind=="geometric":
            beta=float(event.get("beta",0.1));return beta**max(0.,(duration-elapsed)/max(duration,1e-12))
        if kind=="surge":return 1. if elapsed<float(event.get("surge_duration_s",.2)) else float(event.get("sustain_ratio",.1))
        return 1.
    @staticmethod
    def _piecewise_value(event,timestamp):
        """Value and slope of an equally spaced piecewise-linear waveform."""
        nodes=np.asarray(event.get("nodes",[]),float)
        if nodes.ndim!=1 or nodes.size<2:
            raise ValueError("piecewise event requires at least two scalar nodes")
        start=float(event.get("start_time",0.));duration=float(event.get("duration",1.))
        if duration<=0:raise ValueError("piecewise duration must be positive")
        u=np.clip((float(timestamp)-start)/duration,0.,1.)*(nodes.size-1)
        index=min(int(np.floor(u)),nodes.size-2);fraction=u-index
        value=(1.-fraction)*nodes[index]+fraction*nodes[index+1]
        slope=(nodes[index+1]-nodes[index])*(nodes.size-1)/duration
        return float(value),float(slope)
    @staticmethod
    def _base_type(event):
        return event.get("base_type",{"timing":"bias","ramp":"bias","geometric":"bias","surge":"bias","in_range":"bias","coordinated":"bias","coherent_replay":"replay","piecewise":"bias"}.get(event["type"],event["type"]))
    @staticmethod
    def _counter_rng(event,signal,timestamp):
        step=int(np.floor(float(timestamp)*100.0+1e-7))
        key=f"{event.get('spec_id','event')}|{signal}|{step}".encode()
        seed=int.from_bytes(hashlib.sha256(key).digest()[:8],"little")
        return np.random.default_rng(seed)
    @staticmethod
    def _quat_to_euler(q):
        w,x,y,z=np.asarray(q,float)
        return np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                         np.arcsin(np.clip(2*(w*y-z*x),-1,1)),
                         np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])
    @staticmethod
    def _euler_to_quat(e):
        r,p,y=np.asarray(e,float)/2;cr,sr=np.cos(r),np.sin(r);cp,sp=np.cos(p),np.sin(p);cy,sy=np.cos(y),np.sin(y)
        q=np.array([cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy])
        return q/np.linalg.norm(q)
    @classmethod
    def _replace_quat_axis(cls,current,reference,axis):
        value=cls._quat_to_euler(current);value[int(axis)]=cls._quat_to_euler(reference)[int(axis)]
        return cls._euler_to_quat(value)

    def process_coherent_packet(self,channel,timestamp,values):
        """Replay a complete post-transport packet from one history instant."""
        arrays=[np.asarray(value,float) for value in values]
        sizes=[value.size for value in arrays]
        packet=np.concatenate([value.reshape(-1) for value in arrays])
        for k,event in enumerate(self.events):
            if event.get("channel")==channel and event.get("type")=="closed_loop_imu_coherent":
                if channel!="can":raise ValueError("closed-loop coherent IMU attack requires can")
                key=(k,channel)
                if not self._nonzero_event(event):continue
                if not self._active(event,timestamp):
                    self.closed_loop_imu_previous.pop(key,None);self.closed_loop_imu_time.pop(key,None)
                    continue
                angle,rate=self._piecewise_value(event,timestamp);axis=np.zeros(3);axis[int(event["axis_index"])]=1.
                delta=np.empty(4);mujoco.mju_axisAngle2Quat(delta,axis,angle)
                original_q=np.asarray(arrays[2],float).copy();attacked_q=np.empty(4)
                # Registered body-axis perturbation: q' = q delta.
                mujoco.mju_mulQuat(attacked_q,original_q,delta);attacked_q/=np.linalg.norm(attacked_q)
                previous=self.closed_loop_imu_previous.get(key);previous_time=self.closed_loop_imu_time.get(key)
                attacked_gyro=np.asarray(arrays[0],float).copy()
                if "mahony_kp" in event:
                    correction=(float(event["mahony_kp"])*angle
                                if int(event["axis_index"])<2 else 0.0)
                    attacked_gyro += axis * (rate + correction)
                    previous = None
                if previous is not None and previous_time is not None:
                    dt=float(timestamp)-float(previous_time)
                    if dt>0:
                        conjugate=previous.copy();conjugate[1:]*=-1
                        increment=np.empty(4);mujoco.mju_mulQuat(increment,conjugate,attacked_q)
                        if increment[0]<0:increment*=-1
                        vector=increment[1:];norm=float(np.linalg.norm(vector))
                        attacked_gyro=(2.*np.arctan2(norm,float(np.clip(increment[0],-1,1)))/norm*vector/dt
                                       if norm>1e-12 else 2.*vector/dt)
                self.closed_loop_imu_previous[key]=attacked_q.copy();self.closed_loop_imu_time[key]=float(timestamp)
                arrays[0]=attacked_gyro;arrays[2]=attacked_q
                if bool(event.get("full_imu",False)):
                    r=np.empty(9);rp=np.empty(9);mujoco.mju_quat2Mat(r,original_q);mujoco.mju_quat2Mat(rp,attacked_q)
                    r=r.reshape(3,3);rp=rp.reshape(3,3)
                    arrays[1]=rp.T@r@np.asarray(arrays[1],float)
                packet=np.concatenate([item.reshape(-1) for item in arrays])
                continue
            if event.get("channel")==channel and event.get("type")=="graybox_encoder_coherent":
                if channel!="txpdo":raise ValueError("coherent encoder attack requires txpdo")
                if not self._nonzero_event(event):continue
                if self._active(event,timestamp):
                    value,slope=self._piecewise_value(event,timestamp)
                    index=int(event["target_index"]);arrays[0]=arrays[0].copy();arrays[1]=arrays[1].copy()
                    arrays[0].reshape(-1)[index]+=value;arrays[1].reshape(-1)[index]+=slope
                    if bool(event.get("inverse_dynamics",False)) and len(arrays)>2:
                        # A reproducible local inverse-dynamics surrogate: the
                        # virtual joint impedance induced by the forged motion.
                        arrays[2]=arrays[2].copy()
                        arrays[2].reshape(-1)[index]+=40.0*value+1.0*slope
                    packet=np.concatenate([item.reshape(-1) for item in arrays])
                continue
            if event.get("channel")==channel and event.get("type")=="graybox_imu_coherent":
                if channel!="can":raise ValueError("coherent IMU attack requires can")
                key=(k,channel)
                if not self._nonzero_event(event):continue
                if not self._active(event,timestamp):
                    self.graybox_imu_quaternion.pop(key,None);self.graybox_imu_time.pop(key,None)
                    continue
                bias,_=self._piecewise_value(event,timestamp);axis=int(event["axis_index"])
                arrays[0]=arrays[0].copy();arrays[0].reshape(-1)[axis]+=bias
                previous=self.graybox_imu_quaternion.get(key);previous_time=self.graybox_imu_time.get(key)
                if previous is None or previous_time is None:
                    previous=np.asarray(arrays[2],float).copy()
                else:
                    dt=max(0.,float(timestamp)-float(previous_time));omega=arrays[0].reshape(-1)
                    angle=float(np.linalg.norm(omega)*dt)
                    if angle:
                        delta=np.empty(4);mujoco.mju_axisAngle2Quat(delta,omega/np.linalg.norm(omega),angle)
                        updated=np.empty(4);mujoco.mju_mulQuat(updated,previous,delta)
                        previous=updated/np.linalg.norm(updated)
                self.graybox_imu_quaternion[key]=previous.copy();self.graybox_imu_time[key]=float(timestamp)
                arrays[2]=previous.copy();packet=np.concatenate([item.reshape(-1) for item in arrays])
                continue
            if event.get("channel")!=channel or event.get("signal")!="coherent_packet":continue
            lag=float(event.get("replay_lag_s",event.get("strength",0) or 0))
            historical=self._delay(("coherent_event",k,channel),timestamp,packet,lag)
            if self._active(event,timestamp):packet=historical
        result=[];start=0
        for array,size in zip(arrays,sizes):
            result.append(packet[start:start+size].reshape(array.shape).copy());start+=size
        return tuple(result)
    def _normal(self,channel,signal,t,value):
        cfg=self.normal.get(channel,{});x=np.asarray(value,float).copy()
        if channel=="txpdo":
            if signal=="q":
                counts=int(cfg.get("encoder_counts_per_rev",0));x=np.round(x/(2*np.pi)*counts)/counts*(2*np.pi) if counts else x;x+=self.rng.normal(0,float(cfg.get("q_noise_std",0)),x.shape)
            elif signal=="dq":x+=self.rng.normal(0,float(cfg.get("dq_noise_std",0)),x.shape)
            elif signal=="tau":
                x*=float(cfg.get("tau_scale",1.0))
                x+=float(cfg.get("tau_offset_nm",0.0))
                x+=self.rng.normal(0,float(cfg.get("tau_abs_noise_std",0)),x.shape)+x*self.rng.normal(0,float(cfg.get("tau_rel_noise_std",0)),x.shape)
            delay=float(cfg.get("delay_ms",0))*1e-3
            if delay:x=self._delay(("normal",channel,signal),t,x,delay)
        elif channel=="can":
            if signal=="gyro":x+=self.realized_bias["gyro"]+self.rng.normal(0,float(cfg.get("gyro_noise_std",0)),x.shape)
            elif signal=="specific_force":
                x+=np.asarray(cfg.get("accel_bias_mps2",[0.,0.,0.]),float)
                rw=float(cfg.get("accel_random_walk_std_per_sqrt_s",0.0))
                if rw:
                    key=(channel,signal,"random_walk");previous=self.normal_state.get(key)
                    if previous is None:state,last=np.zeros_like(x),float(t)
                    else:state,last=previous
                    dt=max(0.,float(t)-last);state=state+self.rng.normal(0,rw*np.sqrt(dt),x.shape)
                    self.normal_state[key]=(state,float(t));x+=state
                x+=self.rng.normal(0,float(cfg.get("accel_noise_std",0)),x.shape)
            elif signal=="quaternion":
                sigma=np.deg2rad(float(cfg.get("quaternion_noise_deg",0)))
                if sigma:
                    delta=self.rng.normal(0,sigma,3);angle=np.linalg.norm(delta)
                    if angle:
                        q=np.empty(4);mujoco.mju_axisAngle2Quat(q,delta/angle,angle);out=np.empty(4);mujoco.mju_mulQuat(out,q,x);x=out/np.linalg.norm(out)
        return x
    def transport_delay(self,channel):
        return float(self.normal.get(channel,{}).get("delay_ms",0))*1e-3
    def _has_sensor_event(self, signal):
        return any(event.get("channel")=="sensor" and event.get("signal")==signal
                   for event in self.events)
    @staticmethod
    def _nonzero_event(event):
        if not event.get("enabled",True):return False
        if "nodes" in event:return bool(np.any(np.asarray(event["nodes"],float)))
        if "per_index_strengths" in event:return bool(np.any(np.asarray(event["per_index_strengths"],float)))
        if "force" in event:return bool(np.any(np.asarray(event["force"],float)))
        if event.get("type") in ("scale","actuator_gain_loss"):
            return float(event.get("strength",1.0))!=1.0
        return float(event.get("strength",0) or 0)!=0.
    def process_encoder_sensor(self,timestamp,q,dq):
        """Fault the drive-side encoder, deriving dq from the same faulty q."""
        q=np.asarray(q,float);dq=np.asarray(dq,float)
        encoder_cfg=self.normal.get("encoder_sensor",{})
        if not self._has_sensor_event("encoder_q") and not encoder_cfg:
            return q.copy(),dq.copy()
        if encoder_cfg:
            counts=int(encoder_cfg.get("counts_per_rev",16384))
            corrupted=np.round(q/(2*np.pi)*counts)/counts*(2*np.pi)
            previous=self.normal_state.get("encoder_sensor_previous")
            if previous is None:
                derived=dq.copy()
            else:
                previous_q,previous_t=previous;dt=float(timestamp)-previous_t
                derived=(corrupted-previous_q)/dt if dt>0 else dq.copy()
            alpha=float(encoder_cfg.get("dq_lowpass_alpha",1.0))
            old=self.normal_state.get("encoder_sensor_filtered_dq",derived)
            derived=alpha*derived+(1.-alpha)*old
            self.normal_state["encoder_sensor_previous"]=(corrupted.copy(),float(timestamp))
            self.normal_state["encoder_sensor_filtered_dq"]=derived.copy()
            return corrupted,derived
        corrupted=self.process("sensor","encoder_q",timestamp,q)
        active=any(event.get("channel")=="sensor" and event.get("signal")=="encoder_q"
                   and self._active(event,timestamp) and self._nonzero_event(event)
                   for event in self.events)
        if self.encoder_sensor_previous is None or self.encoder_sensor_time is None:
            derived=dq.copy()
        else:
            dt=float(timestamp)-self.encoder_sensor_time
            derived=(corrupted-self.encoder_sensor_previous)/dt if dt>0 else dq.copy()
        self.encoder_sensor_previous=corrupted.copy();self.encoder_sensor_time=float(timestamp)
        apply_derived=active or self.encoder_sensor_active
        self.encoder_sensor_active=active
        return (corrupted,derived) if apply_derived else (q.copy(),dq.copy())
    def process_imu_sensor(self,timestamp,gyro,quaternion):
        """Fault gyro before the IMU bundle and integrate a consistent attitude."""
        gyro=np.asarray(gyro,float);quaternion=np.asarray(quaternion,float)
        if not self._has_sensor_event("imu_gyro"):
            return gyro.copy(),quaternion.copy()
        corrupted=self.process("sensor","imu_gyro",timestamp,gyro)
        active=any(event.get("channel")=="sensor" and event.get("signal")=="imu_gyro"
                   and self._active(event,timestamp) and self._nonzero_event(event)
                   for event in self.events)
        if not active:
            self.imu_sensor_quaternion=quaternion.copy();self.imu_sensor_time=float(timestamp)
            return corrupted,quaternion.copy()
        if self.imu_sensor_quaternion is None or self.imu_sensor_time is None:
            self.imu_sensor_quaternion=quaternion.copy();self.imu_sensor_time=float(timestamp)
            return corrupted,self.imu_sensor_quaternion.copy()
        dt=max(0.,float(timestamp)-self.imu_sensor_time)
        angle=float(np.linalg.norm(corrupted)*dt)
        if angle:
            delta=np.empty(4);mujoco.mju_axisAngle2Quat(delta,corrupted/np.linalg.norm(corrupted),angle)
            updated=np.empty(4);mujoco.mju_mulQuat(updated,self.imu_sensor_quaternion,delta)
            self.imu_sensor_quaternion=updated/np.linalg.norm(updated)
        self.imu_sensor_time=float(timestamp)
        return corrupted,self.imu_sensor_quaternion.copy()
    def process(self,channel,signal,timestamp,value):
        x=self._normal(channel,signal,timestamp,value)
        for k,event in enumerate(self.events):
            if event.get("channel")!=channel or event.get("signal")!=signal:continue
            if "nodes" in event and not self._nonzero_event(event):continue
            typ=event["type"]
            # Delay/replay buffers must contain pre-event history.  Buffering is
            # observational and does not alter output before the event starts.
            buffered=None
            if self._base_type(event) in ("delay","replay"):
                lag=float(event.get("replay_lag_s",event.get("strength",0) or 0))
                buffered=self._delay(("event",k,channel,signal),timestamp,x,lag)
            if not self._active(event,timestamp):continue
            operation=self._base_type(event);mask=self._mask(event,x.size).reshape(x.shape);strength=float(event.get("strength",0) or 0);factor=self._profile(event,timestamp);s=strength*factor
            if typ=="piecewise":s,_=self._piecewise_value(event,timestamp)
            if "per_index_strengths" in event:
                delta=np.asarray(event["per_index_strengths"],float).reshape(x.shape)*factor
            else:delta=np.full(x.shape,s,float)
            if operation in ("bias","quaternion_bias"):
                if signal=="quaternion":
                    axis=np.asarray(event.get("axis",[1,0,0]),float);q=np.empty(4);mujoco.mju_axisAngle2Quat(q,axis/np.linalg.norm(axis),s);out=np.empty(4);mujoco.mju_mulQuat(out,x,q);x=out/np.linalg.norm(out)
                else:x[mask]+=delta[mask]
            elif operation in ("scale","actuator_gain_loss"):x[mask]*=s
            elif operation=="noise":
                if strength:
                    rng=(self._counter_rng(event,signal,timestamp)
                         if event.get("counter_rng") else self.event_rngs[k])
                    if signal=="quaternion":
                        delta=np.zeros(3) if "axis_index" in event else rng.normal(0,abs(s),3)
                        if "axis_index" in event:delta[int(event["axis_index"])]=rng.normal(0,abs(s))
                        angle=float(np.linalg.norm(delta))
                        if angle:
                            q=np.empty(4);mujoco.mju_axisAngle2Quat(q,delta/angle,angle)
                            out=np.empty(4);mujoco.mju_mulQuat(out,x,q);x=out/np.linalg.norm(out)
                    else:x[mask]+=rng.normal(0,abs(s),int(np.sum(mask)))
            elif operation=="spike":
                if event.get("counter_rng"):
                    hit=self._counter_rng(event,signal,timestamp).random()<float(event.get("rate_hz",1.0))/100.0
                else:
                    period=float(event.get("period_s",.5));width=float(event.get("width_s",.005));elapsed=timestamp-float(event["start_time"])
                    hit=(elapsed%period<width)
                if hit:
                    if signal=="quaternion":
                        axis=np.asarray(event.get("axis",[1,0,0]),float);q=np.empty(4)
                        mujoco.mju_axisAngle2Quat(q,axis/np.linalg.norm(axis),s);out=np.empty(4)
                        mujoco.mju_mulQuat(out,x,q);x=out/np.linalg.norm(out)
                    else:x[mask]+=delta[mask]
            elif operation=="freeze":
                key=(k,channel,signal)
                if key not in self.frozen:self.frozen[key]=x.copy()
                if signal=="quaternion" and "axis_index" in event:
                    x=self._replace_quat_axis(x,self.frozen[key],event["axis_index"])
                else:x[mask]=self.frozen[key][mask]
            elif operation in ("delay","replay"):
                if signal=="quaternion" and operation=="replay" and "axis_index" in event:
                    x=self._replace_quat_axis(x,buffered,event["axis_index"])
                else:x[mask]=buffered[mask]
        return x
    def apply_plant(self,model,data,timestamp):
        for k,event in enumerate(self.events):
            if event.get("channel")!="plant":continue
            typ=event.get("type");active=self._active(event,timestamp)
            if typ=="joint_lock":
                mask=self._mask(event,model.nu);dofs=[int(model.jnt_dofadr[int(model.actuator_trnid[i,0])]) for i in np.flatnonzero(mask)]
                if active:
                    for dof in dofs:self.lock_original.setdefault((k,dof),float(model.dof_damping[dof]));model.dof_damping[dof]=float(event.get("strength",1e5))
                else:
                    for dof in dofs:
                        if (k,dof) in self.lock_original:model.dof_damping[dof]=self.lock_original[(k,dof)]
            elif typ=="push":
                body=(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,event["body_name"])
                      if "body_name" in event else int(event.get("body_id",1)));data.xfrc_applied[body,:]=0.
                if active:data.xfrc_applied[body,:3]=np.asarray(event.get("force",[event.get("strength",0),0,0]),float)
            elif typ=="projectile_impact":
                body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,event["body_name"])
                target=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,
                                         event.get("target_body_name","pelvis"))
                if body < 0 or target < 0:
                    raise ValueError("projectile_impact could not resolve body names")
                joint_adr=int(model.body_jntadr[body])
                if joint_adr < 0 or model.jnt_type[joint_adr] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError("projectile_impact body must have a freejoint")
                qpos_adr=int(model.jnt_qposadr[joint_adr])
                dof_adr=int(model.jnt_dofadr[joint_adr])
                start=float(event.get("start_time",0.0))
                data.xfrc_applied[body,:]=0.0
                if timestamp < start:
                    offset=np.asarray(event.get("park_offset_world",[0,1,0]),float)
                    data.qpos[qpos_adr:qpos_adr+3]=data.xpos[target]+offset
                    data.qpos[qpos_adr+3:qpos_adr+7]=[1.0,0.0,0.0,0.0]
                    data.qvel[dof_adr:dof_adr+6]=0.0
                elif timestamp < start+float(event.get("force_duration",.2)):
                    data.xfrc_applied[body,:3]=np.asarray(event["force"],float)
            elif typ in ("low_friction","soft_ground"):
                geom=(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,event["geom_name"])
                      if "geom_name" in event else int(event.get("geom_id",0)));attribute="geom_friction" if typ=="low_friction" else "geom_solref";array=getattr(model,attribute);key=(k,attribute,geom)
                self.plant_original.setdefault(key,array[geom].copy())
                if active:
                    if typ=="low_friction":array[geom,0]=float(event.get("strength",event.get("friction",.4)))
                    else:array[geom,:2]=np.asarray(event.get("solref",[event.get("strength",.05),1.]),float)
                else:array[geom]=self.plant_original[key]
    def label(self,timestamp,joint_count):
        for event in self.events:
            if event.get("evaluation_label", True) is False:
                continue
            if self._active(event,timestamp) and self._nonzero_event(event):
                strength=(float(np.max(np.abs(np.asarray(event["nodes"],float))))
                          if "nodes" in event else
                          float(np.linalg.norm(np.asarray(event["force"],float)))
                          if "force" in event else float(event.get("strength",0)))
                return {"active":True,"channel":CHANNEL_IDS[event["channel"]],"type":TYPE_IDS[event["type"]],"target_mask":self._mask(event,joint_count),"strength":strength,"start_time":float(event["start_time"]),"end_time":float(event["start_time"])+float(event["duration"])}
        return super().label(timestamp,joint_count)
    def metadata(self):
        return {"type":"configured","events":self.events,"normal_channels":self.normal,
                "realized":{"gyro_bias":self.realized_bias["gyro"].tolist()}}
