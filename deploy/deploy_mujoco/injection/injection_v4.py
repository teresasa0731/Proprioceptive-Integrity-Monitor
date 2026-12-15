"""Shared Step 47 v2 injection definitions for closed simulation and open replay."""
from __future__ import annotations

import hashlib
import numpy as np

from .configured import ConfiguredInjector


FIELD_MAP = {
    "q": ("txpdo", "q"), "dq": ("txpdo", "dq"),
    "tau": ("txpdo", "tau"), "gyro": ("can", "gyro"),
    "accel": ("can", "specific_force"), "attitude": ("can", "quaternion"),
}
JOINT_MATE = {0: 6, 7: 1, 2: 8, 9: 3, 4: 10, 11: 5}


def counter_seed(spec_id: str, field: str, step: int) -> int:
    digest = hashlib.sha256(f"{spec_id}|{field}|{step}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def event_from_spec(spec: dict, start_time: float, field_override: str | None = None) -> dict:
    fields = list(spec["fields"]); pattern = spec["pattern"]
    params = dict(spec.get("params", {})); duration = float(spec.get("duration", 30.0))
    sign = float(spec.get("sign", 1.0)); field = field_override or fields[0]
    channel, signal = FIELD_MAP[field]
    index = params.get("index")
    base = {"channel": channel, "signal": signal, "start_time": start_time,
            "duration": duration, "spec_id": spec["spec_id"]}
    if index is not None:
        base["target_indices"] = ([0, 1, 2, 3] if field == "attitude" else [int(index)])
        if field == "attitude": base["axis_index"] = int(index)
    if pattern in ("bias", "offset"):
        if field == "attitude":
            return {**base, "type": "quaternion_bias", "axis": np.eye(3)[int(index)].tolist(),
                    "strength": sign * float(params["dose_rad"])}
        return {**base, "type": "bias", "strength": sign * float(params["dose"])}
    if pattern == "drift":
        dose = float(params.get("dose_rad", params.get("dose")))
        event = {**base, "type": "ramp", "base_type": "quaternion_bias" if field == "attitude" else "bias",
                 "ramp_s": duration, "strength": sign * dose}
        if field == "attitude": event["axis"] = np.eye(3)[int(index)].tolist()
        return event
    if pattern == "noise":
        return {**base, "type": "noise", "strength": float(params.get("dose_rad", params.get("dose"))),
                "counter_rng": True, "axis_index": index}
    if pattern == "scale":
        kappa = float(params.get("kappa", 1.0 + sign * params.get("kappa_delta", 0.0)))
        return {**base, "type": "scale", "strength": kappa}
    if pattern == "stuck": return {**base, "type": "freeze", "strength": 1.0}
    if pattern == "spike":
        event={**base, "type": "spike", "strength": sign * float(params.get("dose_rad", params.get("dose"))),
               "rate_hz":1.0,"counter_rng":True}
        if field=="attitude":event["axis"]=np.eye(3)[int(index)].tolist()
        return event
    if pattern == "replay":
        return {**base, "type": "replay", "strength": float(params["lag_s"]),
                "replay_lag_s": float(params["lag_s"])}
    if pattern == "coherent_joint":
        return {"channel": "txpdo", "signal": "coherent_packet", "type": "graybox_encoder_coherent",
                "start_time": start_time, "duration": duration, "target_index": int(params["index"]),
                "nodes": [0.0, sign * float(params["dose"])], "strength": sign * float(params["dose"]),
                "inverse_dynamics": bool(params.get("inverse_dynamics", False)),
                "spec_id": spec["spec_id"]}
    if pattern == "coherent_imu":
        return {"channel": "can", "signal": "coherent_packet", "type": "closed_loop_imu_coherent",
                "start_time": start_time, "duration": duration, "axis_index": int(params["axis"]),
                "nodes": [0.0, sign * float(params["dose_rad"])], "strength": sign * float(params["dose_rad"]),
                "mahony_kp": float(params.get("kp", .5)), "full_imu": bool(params.get("full_imu", False)),
                "spec_id": spec["spec_id"]}
    if pattern == "delay":
        # Applied coherently to each IMU field by the caller-expanded event list.
        return {**base, "type": "delay", "strength": float(params["delay_ms"]) / 1000,
                "replay_lag_s": float(params["delay_ms"]) / 1000}
    raise NotImplementedError(f"Step47 pattern not implemented: {pattern}")


class Step47Injector(ConfiguredInjector):
    def __init__(self, config: dict, seed: int = 0):
        spec = dict(config["step47_spec"])
        start = float(spec.get("t0", 20.0))
        pattern = spec["pattern"]
        if pattern == "delay":
            events = [event_from_spec(spec, start, field) for field in spec["fields"]]
        elif spec["code"] == "F2-a":
            duration = float(spec["params"]["freeze_ms"]) / 1000.0
            events = []
            for field in ("q", "dq", "tau", "gyro", "accel", "attitude"):
                event = event_from_spec({**spec, "fields": [field], "pattern": "stuck",
                                         "params": {}, "duration": duration}, start)
                events.append(event)
        elif pattern == "paired_f1":
            events = []
            for component in spec["params"]["components"]:
                field = component["field"]
                params = {key: value for key, value in component.items()
                          if key != "field" and value is not None}
                events.append(event_from_spec({**spec, "fields": [field], "pattern": "bias",
                                               "params": params}, start))
        elif pattern == "bilateral_coherent_joint":
            # The manifest joint name uniquely identifies the first side.
            names = {"hip_pitch": 0, "hip_roll": 1, "hip_yaw": 2,
                     "knee": 3, "ankle_pitch": 4, "ankle_roll": 5}
            local = names[spec["params"]["joint_type"]]
            indices = (local, local + 6)
            events = []
            for joint_index in indices:
                child = {**spec, "pattern": "coherent_joint",
                         # A2-J3 is registered as a q/dq/tau coherent stress
                         # test.  Keep the same local inverse-dynamics
                         # surrogate used by A2-J2 on both matched joints.
                         "params": {**spec["params"], "index": joint_index,
                                    "inverse_dynamics": True}}
                events.append(event_from_spec(child, start))
        else:
            events = [event_from_spec(spec, start)]
        # Sensitivity cohorts may place the same attack on a frozen benign
        # environmental background (for example recoverable push or changed
        # ground). Background events are not part of the Step-47 attack label.
        events = [{**event, "evaluation_label": False}
                  for event in config.get("background_events", [])] + events
        merged = {"normal_channels": config.get("normal_channels", {}), "events": events}
        super().__init__(merged, seed)
        self.step47_spec = spec

    def metadata(self):
        result = super().metadata(); result["type"] = "step47_v2"
        result["step47_spec"] = self.step47_spec
        return result


def apply_open_signal(spec: dict, time: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Apply a scalar-field Step47 waveform offline with the same definitions."""
    result = np.asarray(values).copy(); params = spec.get("params", {})
    t0 = float(spec.get("t0", 20.0)); duration = float(spec.get("duration", 30.0))
    active = (time >= t0) & (time < t0 + duration); index = params.get("index")
    if index is None: raise NotImplementedError("offline multi-field transform requires family handler")
    pattern = spec["pattern"]; sign = float(spec.get("sign", 1.0))
    if pattern in ("bias", "offset"):
        result[active, index] += sign * float(params.get("dose_rad", params.get("dose")))
    elif pattern == "drift":
        u = np.clip((time - t0) / duration, 0, 1)
        result[active, index] += sign * float(params.get("dose_rad", params.get("dose"))) * u[active]
    elif pattern == "stuck":
        onset = int(np.searchsorted(time, t0)); result[active, index] = result[onset, index]
    elif pattern == "replay":
        lag = int(round(float(params["lag_s"]) / np.median(np.diff(time))))
        ids = np.flatnonzero(active); result[ids, index] = values[np.maximum(ids-lag, 0), index]
    else: raise NotImplementedError(pattern)
    return result
