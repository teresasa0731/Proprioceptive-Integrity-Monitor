import argparse
import csv
import hashlib
import random
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from episode_labels import (
    FootStateExtractor, GAIT_PHASE, SupportTracker, gait_phase_from_contacts,
)
from episode_logger import EpisodeLogger
from injection import ConfiguredInjector, NoInjection, Step47Injector
from injection.configured import CHANNEL_IDS, TYPE_IDS
from virtual_channels import CanBusChannel, RxPDOChannel, TxPDOChannel
from command_schedule import CommandSchedule
from plantar_sensor import PlantarSensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_motion_test_command(sim_time, script="baseline"):
    fixed_commands = {
        "forward": ("forward", [0.5, 0.0, 0.0]),
        "turning_in_place": ("turning_in_place", [0.0, 0.0, 0.5]),
        "backward": ("backward", [-0.3, 0.0, 0.0]),
        "slope_forward": ("slope_forward", [0.3, 0.0, 0.0]),
        "lateral_left": ("lateral_left", [0.0, 0.3, 0.0]),
        "lateral_right": ("lateral_right", [0.0, -0.3, 0.0]),
        "slope_up": ("slope_up", [0.3, 0.0, 0.0]),
    }
    if script in fixed_commands:
        name, command = fixed_commands[script]
        return name, np.asarray(command, dtype=np.float32)
    if script not in {"baseline", "extended"}:
        raise ValueError(f"Unknown scenario script: {script}")
    if sim_time < 10.0:
        return "forward", np.array([0.5, 0.0, 0.0], dtype=np.float32)
    if sim_time < 15.0:
        progress = (sim_time - 10.0) / 5.0
        return "accelerating", np.array([0.2 + progress * 0.6, 0.0, 0.0], dtype=np.float32)
    if sim_time < 20.0:
        progress = (sim_time - 15.0) / 5.0
        return "decelerating", np.array([0.8 - progress * 0.6, 0.0, 0.0], dtype=np.float32)
    if sim_time < 30.0:
        return "turning", np.array([0.4, 0.0, 0.5], dtype=np.float32)
    if sim_time < 40.0:
        return "turning_in_place", np.array([0.0, 0.0, 0.5], dtype=np.float32)
    if sim_time < 50.0 or script == "baseline":
        return "stepping_in_place", np.array([0.0, 0.0, 0.0], dtype=np.float32)
    if sim_time < 60.0:
        return "backward", np.array([-0.3, 0.0, 0.0], dtype=np.float32)
    if sim_time < 70.0:
        return "lateral_left", np.array([0.0, 0.3, 0.0], dtype=np.float32)
    return "lateral_right", np.array([0.0, -0.3, 0.0], dtype=np.float32)


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    return np.array([
        2 * (-qz * qx + qw * qy),
        -2 * (qz * qy + qw * qx),
        1 - 2 * (qw * qw + qz * qz),
    ], dtype=np.float32)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sensor_cutoff(model, name):
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return float(model.sensor_cutoff[sensor_id])


def load_model(xml_path, floor_geom_name, slope_degrees):
    if slope_degrees == 0.0:
        return mujoco.MjModel.from_xml_path(str(xml_path))

    spec = mujoco.MjSpec()
    spec.from_file(str(xml_path))
    floor = spec.worldbody.first_geom()
    while floor is not None and floor.name != floor_geom_name:
        floor = spec.worldbody.next_geom(floor)
    if floor is None:
        raise ValueError(f"Could not resolve floor geom {floor_geom_name}")
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(
        quaternion, np.array([0.0, 1.0, 0.0]), -np.deg2rad(slope_degrees)
    )
    floor.quat = quaternion
    return spec.compile()


def pelvis_height_above_floor(base_position, slope_degrees):
    """Return pelvis height above the inclined floor through the world origin."""
    return float(base_position[2] - np.tan(np.deg2rad(slope_degrees))
                 * base_position[0])


def inverse_torque(model, source_data, inverse_data, actuator_dof_indices):
    inverse_data.qpos[:] = source_data.qpos
    inverse_data.qvel[:] = source_data.qvel
    inverse_data.qacc[:] = source_data.qacc
    inverse_data.qfrc_applied[:] = source_data.qfrc_applied
    inverse_data.xfrc_applied[:] = source_data.xfrc_applied
    if model.nmocap:
        inverse_data.mocap_pos[:] = source_data.mocap_pos
        inverse_data.mocap_quat[:] = source_data.mocap_quat
    mujoco.mj_inverse(model, inverse_data)

    applied_cartesian = np.zeros(model.nv, dtype=np.float64)
    for body_id in range(1, model.nbody):
        wrench = source_data.xfrc_applied[body_id]
        if np.any(wrench):
            mujoco.mj_applyFT(model, source_data, wrench[:3], wrench[3:],
                              source_data.xipos[body_id], body_id, applied_cartesian)
    raw = inverse_data.qfrc_inverse[actuator_dof_indices].copy()
    estimate = (raw - source_data.qfrc_applied[actuator_dof_indices]
                - applied_cartesian[actuator_dof_indices])
    return raw, estimate


def forward_snapshot(model, source_data, snapshot_data):
    """Recompute contacts and kinematics at the post-integration state."""
    snapshot_data.time = source_data.time
    snapshot_data.qpos[:] = source_data.qpos
    snapshot_data.qvel[:] = source_data.qvel
    snapshot_data.ctrl[:] = source_data.ctrl
    snapshot_data.qfrc_applied[:] = source_data.qfrc_applied
    snapshot_data.xfrc_applied[:] = source_data.xfrc_applied
    if model.nmocap:
        snapshot_data.mocap_pos[:] = source_data.mocap_pos
        snapshot_data.mocap_quat[:] = source_data.mocap_quat
    mujoco.mj_forward(model, snapshot_data)
    return snapshot_data


def build_policy_observation(observed_q, observed_dq, canbus, command,
                             previous_action, default_angles, scales, sim_time,
                             fixed_phase=None):
    observation = np.zeros(scales["num_obs"], dtype=np.float32)
    q = (observed_q - default_angles) * scales["dof_pos"]
    dq = observed_dq * scales["dof_vel"]
    omega = canbus.gyro.post * scales["ang_vel"]
    gravity = get_gravity_orientation(canbus.quaternion.post)
    phase = (sim_time % 0.8 / 0.8 if fixed_phase is None
             else float(fixed_phase) % 1.0)
    count = scales["num_actions"]
    observation[:3] = omega
    observation[3:6] = gravity
    observation[6:9] = command * scales["command"]
    observation[9:9 + count] = q
    observation[9 + count:9 + 2 * count] = dq
    observation[9 + 2 * count:9 + 3 * count] = previous_action
    observation[9 + 3 * count:9 + 3 * count + 2] = [
        np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
    ]
    return observation


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", help="file name under deploy/deploy_mujoco/configs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-csv", type=Path)
    parser.add_argument("--duration", type=float)
    parser.add_argument(
        "--continue-after-fall", action="store_true",
        help="record the complete requested duration after the first fall",
    )
    parser.add_argument(
        "--scenario-script",
        choices=("baseline", "extended", "forward", "turning_in_place",
                 "backward", "lateral_left", "lateral_right", "slope_up",
                 "slope_forward"),
        default="baseline",
    )
    parser.add_argument("--slope-deg", type=float, default=0.0)
    parser.add_argument("--injection-config", type=Path)
    parser.add_argument("--xml-path", type=Path,
                        help="optional scene XML override for robustness pilots")
    parser.add_argument("--external-event-geom-name", action="append", default=[],
                        help="geom whose non-floor contacts are logged as an external event")
    parser.add_argument(
        "--camera-lookat", type=float, nargs=3, metavar=("X", "Y", "Z"),
        help="fixed free-camera look-at point in world coordinates",
    )
    parser.add_argument("--camera-distance", type=float)
    parser.add_argument("--camera-azimuth", type=float)
    parser.add_argument("--camera-elevation", type=float)
    parser.add_argument("--render-dir", type=Path,
                        help="write deterministic off-screen PNG frames here")
    parser.add_argument("--render-fps", type=float, default=30.0)
    parser.add_argument("--render-width", type=int, default=1280)
    parser.add_argument("--render-height", type=int, default=720)
    parser.add_argument("--render-title", default="")
    parser.add_argument(
        "--command-schedule", type=Path,
        help="opt-in JSON command schedule; absent preserves historical behavior",
    )
    parser.add_argument(
        "--oracle-diagnostics", action="store_true",
        help="log pre-integration state and matching MuJoCo qacc/contact forces",
    )
    parser.add_argument(
        "--control-mode", choices=("policy", "static-default", "capture-hold",
                                    "policy-fixed-phase"),
        default="policy",
        help=("policy uses the learned walking controller; static-default bypasses "
              "the policy action and holds the configured default joint angles; "
              "capture-hold runs the zero-command policy until double support, "
              "then holds the measured joint pose (diagnostic only)"),
    )
    parser.add_argument(
        "--fixed-gait-phase", type=float, default=0.0,
        help="normalized gait phase used by policy-fixed-phase",
    )
    parser.add_argument(
        "--static-leg-pose", type=float, nargs=6,
        metavar=("HIP_P", "HIP_R", "HIP_Y", "KNEE", "ANKLE_P", "ANKLE_R"),
        help=("symmetric six-joint leg target used by static-default; omitted "
              "uses the configured default angles"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.scenario_script == "slope_up" and args.slope_deg <= 0.0:
        raise ValueError("slope_up requires --slope-deg greater than zero")
    root = PROJECT_ROOT
    config_path = root / "deploy" / "deploy_mujoco" / "configs" / args.config_file
    with config_path.open() as stream:
        config = yaml.load(stream, Loader=yaml.FullLoader)

    seed = int(config.get("seed", 0) if args.seed is None else args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    command_schedule = (CommandSchedule.from_file(args.command_schedule, seed)
                        if args.command_schedule else None)

    policy_path = Path(config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(root)))
    xml_path = (args.xml_path.resolve() if args.xml_path else
                Path(config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(root))))
    if args.external_event_geom_name:
        config["external_event_geom_names"] = args.external_event_geom_name
    invariant1_config_path = Path(
        config["invariant1_config_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(root))
    )
    with invariant1_config_path.open() as stream:
        invariant1_config = yaml.load(stream, Loader=yaml.FullLoader)
    simulation_duration = float(config["simulation_duration"] if args.duration is None else args.duration)
    simulation_dt = float(config["simulation_dt"])
    total_steps = int(round(simulation_duration / simulation_dt))
    if total_steps <= 0:
        raise ValueError("simulation duration must contain at least one physics step")
    if not np.isclose(total_steps * simulation_dt, simulation_duration,
                      atol=1e-12, rtol=0.0):
        raise ValueError("simulation duration must be an integer multiple of simulation_dt")
    control_decimation = int(config["control_decimation"])
    physics_hz = int(round(1.0 / simulation_dt))
    imu_hz = int(config.get("imu_hz", physics_hz))
    fall_height = float(config.get("fall_height", 0.5))
    floor_geom_name = str(invariant1_config["floor_geom_name"])
    foot_body_names = list(invariant1_config["foot_body_names"])
    foot_contact_geom_names = list(invariant1_config["foot_contact_geom_names"])
    imu_site_name = str(invariant1_config["imu_site_name"])
    fn_thresh = float(invariant1_config["fn_thresh"])
    support_fn_on = float(invariant1_config["support_fn_on"])
    support_fn_off = float(invariant1_config["support_fn_off"])
    support_min_dwell_ms = float(invariant1_config["support_min_dwell_ms"])
    initialization_duration = float(config.get("initialization_duration", 2.0))
    kps = np.asarray(config["kps"], dtype=np.float32)
    kds = np.asarray(config["kds"], dtype=np.float32)
    default_angles = np.asarray(config["default_angles"], dtype=np.float32)
    static_angles = default_angles.copy()
    if args.static_leg_pose is not None:
        static_leg = np.asarray(args.static_leg_pose, dtype=np.float32)
        static_angles = np.concatenate((static_leg, static_leg))
    action_scale = float(config["action_scale"])
    num_actions = int(config["num_actions"])
    scales = {
        "ang_vel": float(config["ang_vel_scale"]),
        "dof_pos": float(config["dof_pos_scale"]),
        "dof_vel": float(config["dof_vel_scale"]),
        "command": np.asarray(config["cmd_scale"], dtype=np.float32),
        "num_actions": num_actions,
        "num_obs": int(config["num_obs"]),
    }

    model = load_model(xml_path, floor_geom_name, args.slope_deg)
    randomization_cfg = config.get("randomization", {})
    randomization_realized = {}
    if randomization_cfg.get("enabled", False):
        rng = np.random.default_rng(seed)
        mass_scale = rng.uniform(*randomization_cfg.get("mass_scale", [0.95, 1.05]), model.nbody-1)
        model.body_mass[1:] *= mass_scale
        friction = float(rng.uniform(*randomization_cfg.get("floor_friction", [0.6, 1.2])))
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom_name)
        model.geom_friction[floor_id, 0] = friction
        pd_scale = rng.uniform(*randomization_cfg.get("pd_scale", [0.9, 1.1]), num_actions)
        kps *= pd_scale; kds *= pd_scale
        solref_timeconst = float(rng.uniform(*randomization_cfg.get("solref_timeconst", [0.01, 0.03])))
        model.geom_solref[:, 0] = solref_timeconst
        randomization_realized = {"body_mass_scale": mass_scale.tolist(),
                                  "floor_friction": friction,
                                  "pd_scale": pd_scale.tolist(),
                                  "solref_timeconst": solref_timeconst}
    data = mujoco.MjData(model)
    inverse_data = mujoco.MjData(model)
    gt_snapshot_data = mujoco.MjData(model)
    model.opt.timestep = simulation_dt
    if model.nu != num_actions:
        raise ValueError(f"Expected {num_actions} actuators, model has {model.nu}")

    actuator_joint_ids = model.actuator_trnid[:model.nu, 0].astype(int)
    actuator_qpos_indices = model.jnt_qposadr[actuator_joint_ids].astype(int)
    actuator_dof_indices = model.jnt_dofadr[actuator_joint_ids].astype(int)
    external_event_geom_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in config.get("external_event_geom_names", [])
    }
    if -1 in external_event_geom_ids:
        raise ValueError("Could not resolve an external_event_geom_names entry")
    external_event_excluded_geom_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in config.get("external_event_excluded_geom_names",
                               [floor_geom_name])
    }

    mujoco.mj_forward(model, data)
    imu_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, imu_site_name)
    imu_body_id = int(model.site_bodyid[imu_site_id]) if imu_site_id >= 0 else -1
    if imu_site_id < 0 or imu_body_id < 0:
        raise ValueError(f"Could not resolve configured IMU site {imu_site_name}")
    injection_spec = {"normal_channels": config.get("normal_channels", {}),
                      "events": config.get("injection_events", [])}
    if args.injection_config:
        with args.injection_config.open() as stream:
            external = yaml.load(stream, Loader=yaml.FullLoader) or {}
        injection_spec.update(external)
    injector_class = Step47Injector if "step47_spec" in injection_spec else ConfiguredInjector
    injector = (injector_class(injection_spec, seed) if
                injection_spec["normal_channels"] or injection_spec["events"]
                else NoInjection())
    rxpdo = RxPDOChannel(default_angles, injector)
    pd_q_clean = data.qpos[actuator_qpos_indices].copy()
    pd_dq_clean = data.qvel[actuator_dof_indices].copy()
    drive_q,drive_dq=(injector.process_encoder_sensor(data.time,pd_q_clean,pd_dq_clean)
                      if hasattr(injector,"process_encoder_sensor")
                      else (data.qpos[actuator_qpos_indices].copy(),
                            data.qvel[actuator_dof_indices].copy()))
    txpdo = TxPDOChannel(injector).update(drive_q, drive_dq,
                                          data.qfrc_actuator[actuator_dof_indices],
                                          data.time)
    canbus = CanBusChannel(physics_hz, imu_hz, injector)
    imu_gyro_sensor,imu_quat_sensor=(injector.process_imu_sensor(
        data.time,data.sensor("imu-pelvis-angular-velocity").data,
        data.sensor("imu-pelvis-orientation").data)
        if hasattr(injector,"process_imu_sensor") else
        (data.sensor("imu-pelvis-angular-velocity").data,
         data.sensor("imu-pelvis-orientation").data))
    canbus.update(0, data.time, imu_gyro_sensor,
                  data.sensor("imu-pelvis-linear-acceleration").data,
                  imu_quat_sensor)
    feet = FootStateExtractor(
        model, floor_geom_name, foot_body_names, fn_thresh,
        foot_contact_geom_names,
    )
    plantar_cfg = dict(config.get("plantar_sensor", {}))
    point_xy = np.zeros((2, 4, 2), dtype=np.float64)
    point_geom_ids = np.asarray(feet.point_geom_ids, dtype=np.int32)
    for foot_index in range(2):
        for point_index in range(4):
            point_xy[foot_index, point_index] = model.geom_pos[
                point_geom_ids[foot_index, point_index], :2
            ]
    plantar_sensor = PlantarSensor(
        simulation_dt, plantar_cfg, point_xy,
        np.random.default_rng(seed + 730001),
    )
    support_min_dwell_steps = max(
        1, int(round(support_min_dwell_ms * 1e-3 / simulation_dt))
    )
    support_tracker = SupportTracker(
        support_fn_on, support_fn_off, support_min_dwell_steps
    )
    policy = torch.jit.load(str(policy_path), map_location="cpu")
    policy.eval()

    included_xml = xml_path.with_name("g1_12dof.xml")
    output_path = args.output or (
        root / "test" / "episode_logging" / "results" /
        f"motion_baseline_seed_{seed:06d}.npz"
    )
    metadata = {
        "schema_version": 5,
        "seed": seed,
        "scenario_script": args.scenario_script,
        "control_mode": args.control_mode,
        "fixed_gait_phase": (float(args.fixed_gait_phase)
                             if args.control_mode == "policy-fixed-phase" else None),
        "static_target_angles": static_angles.tolist(),
        "floor_slope_degrees": float(args.slope_deg),
        "config_path": str(config_path),
        "invariant1_config_path": str(invariant1_config_path),
        "invariant1_config_sha256": sha256_file(invariant1_config_path),
        "xml_path": str(xml_path),
        "xml_sha256": sha256_file(xml_path),
        "included_xml_path": str(included_xml),
        "included_xml_sha256": sha256_file(included_xml),
        "policy_path": str(policy_path),
        "policy_sha256": sha256_file(policy_path),
        "simulation_dt": simulation_dt,
        "simulation_duration": simulation_duration,
        "planned_steps": total_steps,
        "physics_hz": physics_hz,
        "control_decimation": control_decimation,
        "policy_hz": physics_hz / control_decimation,
        "imu_hz": imu_hz,
        "fall_height": fall_height,
        "fall_height_reference": "inclined_floor_relative",
        "floor_geom_name": floor_geom_name,
        "foot_body_names": foot_body_names,
        "foot_contact_point_order": [
            "heel_pos_y", "heel_neg_y", "toe_pos_y", "toe_neg_y"
        ],
        "foot_contact_geom_names": foot_contact_geom_names,
        "plantar_point_xy_m": point_xy.tolist(),
        "plantar_sensor": plantar_cfg,
        "evaluation_only_fields": [
            "gt_foot_point_contact", "gt_foot_point_fn", "gt_contact",
            "gt_support", "gt_foot_linvel_w", "gt_foot_angvel_w"
        ],
        "information_sets": {
            "S0": ["observed_q", "observed_dq", "observed_tau",
                   "observed_gyro", "observed_specific_force",
                   "observed_quaternion"],
            "S1": ["S0", "contact_sensor"],
            "S2": ["S1", "plantar_force_sensor", "plantar_total_force_sensor",
                   "plantar_cop_sensor", "plantar_cop_valid"],
        },
        "imu_site_name": imu_site_name,
        "imu_site_body_name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, imu_body_id
        ),
        "imu_site_quat": model.site_quat[imu_site_id].tolist(),
        "fn_thresh": fn_thresh,
        "support_fn_on": support_fn_on,
        "support_fn_off": support_fn_off,
        "support_min_dwell_ms": support_min_dwell_ms,
        "support_min_dwell_steps": support_min_dwell_steps,
        "gait_phase_source": "gt_support",
        "observed_joint_position_unit": "rad",
        "observed_joint_velocity_unit": "rad/s",
        "observed_gyro_unit": "rad/s",
        "base_angular_velocity_frame": "pelvis/body",
        "gt_sampling": "post-mj_step state recomputed by mj_forward in independent MjData",
        "oracle_diagnostics": bool(args.oracle_diagnostics),
        "oracle_sampling": (
            "pre-integration qpos/qvel with qacc, actuator force, constraint force, "
            "and contacts retained by the same mj_step"
            if args.oracle_diagnostics else "disabled"
        ),
        "legacy_contact_alias": "foot_contact == gt_contact",
        "initialization_duration": initialization_duration,
        "kp": kps.tolist(), "kd": kds.tolist(),
        "noise": {"enabled": bool(config.get("normal_channels")),
                  "config": config.get("normal_channels", {}),
                  "realized": injector.metadata().get("realized", {})},
        "delay": {"enabled": bool(config.get("normal_channels")),
                  "config": config.get("normal_channels", {})},
        "quantization": {"enabled": bool(config.get("normal_channels", {}).get("txpdo", {}).get("encoder_counts_per_rev", 0))},
        "randomization": {"enabled": bool(randomization_cfg.get("enabled", False)),
                          "config": randomization_cfg,
                          "realized": randomization_realized},
        "injection": injector.metadata(),
        "anomaly_channel_map": CHANNEL_IDS,
        "anomaly_type_map": TYPE_IDS,
        "gait_phase_map": GAIT_PHASE,
        "gyro_cutoff": sensor_cutoff(model, "imu-pelvis-angular-velocity"),
        "accelerometer_cutoff": sensor_cutoff(model, "imu-pelvis-linear-acceleration"),
        "actuator_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                           for i in range(model.nu)],
        "joint_actuator_force_range": [
            model.jnt_actfrcrange[int(model.actuator_trnid[i, 0])].tolist()
            for i in range(model.nu)
        ],
        "joint_mapping": [
            {
                "log_index": i,
                "actuator_name": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
                ),
                "joint_name": mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    int(model.actuator_trnid[i, 0]),
                ),
                "qpos_adr": int(model.jnt_qposadr[int(model.actuator_trnid[i, 0])]),
                "dof_adr": int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]),
            }
            for i in range(model.nu)
        ],
    }
    if command_schedule is not None:
        metadata["command_schedule"] = command_schedule.payload
        metadata["command_schedule_path"] = str(args.command_schedule)
        metadata["command_schedule_sha256"] = sha256_file(args.command_schedule)
    episode_logger = EpisodeLogger(output_path, metadata)

    csv_path = args.summary_csv or (
        root / "test" / "motion_test" / "results" / "motion_test.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "sim_time", "scenario", "cmd_vx", "cmd_vy", "cmd_yaw",
        "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z",
        "imu_qw", "imu_qx", "imu_qy", "imu_qz", "base_x", "base_y", "base_z",
        "base_qw", "base_qx", "base_qy", "base_qz", "base_vx", "base_vy",
        "base_vz", "base_wx", "base_wy", "base_wz",
    ]

    action_raw = np.zeros(num_actions, dtype=np.float32)
    observation = np.zeros(scales["num_obs"], dtype=np.float32)
    target_pre = default_angles.copy()
    command = np.asarray(config["cmd_init"], dtype=np.float32)
    scenario, last_scenario = "initial", None
    last_support = np.zeros(2, dtype=bool)
    captured_hold_target = None
    step = 0
    termination_reason = "completed"
    renderer = None
    render_camera = None
    next_render_time = 0.0
    render_index = 0
    if args.render_dir is not None:
        if args.render_fps <= 0 or args.render_width <= 0 or args.render_height <= 0:
            raise ValueError("render FPS and dimensions must be positive")
        args.render_dir.mkdir(parents=True, exist_ok=True)
        # Scene XMLs historically used MuJoCo's 640x480 off-screen default.
        # Raise the framebuffer limit at runtime so the same scientific scene
        # files can produce presentation-resolution video without modification.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth,
                                         args.render_width)
        model.vis.global_.offheight = max(model.vis.global_.offheight,
                                          args.render_height)
        renderer = mujoco.Renderer(model, height=args.render_height,
                                   width=args.render_width)
        render_camera = mujoco.MjvCamera()
        render_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        render_camera.lookat[:] = (args.camera_lookat if args.camera_lookat is not None
                                   else data.qpos[:3])
        render_camera.distance = (args.camera_distance if args.camera_distance is not None
                                  else 4.0)
        render_camera.azimuth = (args.camera_azimuth if args.camera_azimuth is not None
                                 else 135.0)
        render_camera.elevation = (args.camera_elevation if args.camera_elevation is not None
                                   else -18.0)
    viewer_context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, data)

    with csv_path.open("w", newline="") as csv_file, viewer_context as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if args.camera_lookat is not None:
                viewer.cam.lookat[:] = args.camera_lookat
            if args.camera_distance is not None:
                viewer.cam.distance = args.camera_distance
            if args.camera_azimuth is not None:
                viewer.cam.azimuth = args.camera_azimuth
            if args.camera_elevation is not None:
                viewer.cam.elevation = args.camera_elevation
            viewer.sync()
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        csv_writer.writeheader()
        print(f"[episode] NPZ output: {output_path}")
        print(f"[episode] seed={seed}, physics={physics_hz}Hz, policy={physics_hz/control_decimation:g}Hz")

        while step < total_steps and (viewer is None or viewer.is_running()):
            loop_start = time.time()
            policy_update = step % control_decimation == 0
            if policy_update:
                if args.control_mode == "static-default":
                    scenario = "static_double_support_hold"
                    command = np.zeros(3, dtype=np.float32)
                    action_raw = np.zeros(num_actions, dtype=np.float32)
                    target_pre = static_angles.copy()
                    rxpdo.update(target_pre, data.time)
                else:
                    use_policy = False
                    if (args.control_mode == "capture-hold"
                            and captured_hold_target is not None):
                        scenario = "captured_double_support_hold"
                        command = np.zeros(3, dtype=np.float32)
                        action_raw = np.zeros(num_actions, dtype=np.float32)
                        target_pre = captured_hold_target.copy()
                        rxpdo.update(target_pre, data.time)
                    elif (args.control_mode == "capture-hold"
                          and data.time >= initialization_duration
                          and np.all(last_support)):
                        captured_hold_target = pd_q_clean.copy()
                        scenario = "captured_double_support_hold"
                        command = np.zeros(3, dtype=np.float32)
                        action_raw = np.zeros(num_actions, dtype=np.float32)
                        target_pre = captured_hold_target.copy()
                        rxpdo.update(target_pre, data.time)
                        print(f"[static hold] captured double-support pose at "
                              f"t={data.time:.3f}s")
                    elif args.control_mode == "policy-fixed-phase":
                        scenario = "policy_fixed_phase_hold"
                        command = np.zeros(3, dtype=np.float32)
                        use_policy = True
                    elif command_schedule is None:
                        scenario, command = get_motion_test_command(
                            data.time, ("baseline" if
                                        args.control_mode == "capture-hold"
                                        else args.scenario_script)
                        )
                        use_policy = True
                    else:
                        scenario, command = command_schedule.command(data.time)
                        use_policy = True
                    if use_policy:
                        observation = build_policy_observation(
                            txpdo.q.post, txpdo.dq.post, canbus, command, action_raw,
                            default_angles, scales, data.time,
                            (args.fixed_gait_phase if
                             args.control_mode == "policy-fixed-phase" else None))
                        with torch.inference_mode():
                            action_raw = policy(torch.from_numpy(observation).unsqueeze(0)).numpy().squeeze()
                        target_pre = action_raw * action_scale + default_angles
                        rxpdo.update(target_pre, data.time)
                if scenario != last_scenario:
                    print(f"[motion test] t={data.time:.1f}s scenario={scenario}, cmd={command}")
                    last_scenario = scenario

            target_post = rxpdo.hold().post
            # Host-side sensor corruption may alter the policy and monitor
            # observations, but the motor-side PD loop is outside that threat
            # boundary and therefore uses the clean drive state.
            tau_pd_pre = pd_control(target_post, pd_q_clean, kps,
                                    np.zeros_like(kds), pd_dq_clean, kds)
            tau_ctrl_post = injector.process("plant", "actuator_ctrl", data.time, tau_pd_pre)
            data.ctrl[:] = tau_ctrl_post
            injector.apply_plant(model, data, data.time)
            if args.oracle_diagnostics:
                oracle_qpos = data.qpos.copy()
                oracle_qvel = data.qvel.copy()
            mujoco.mj_step(model, data)
            step += 1

            if args.oracle_diagnostics:
                # mj_step leaves acceleration, generalized forces, and contacts
                # from the just-solved pre-integration state in data.  Pair them
                # with the qpos/qvel snapshot taken immediately before mj_step.
                oracle_qacc = data.qacc.copy()
                oracle_actuator_force = data.actuator_force.copy()
                oracle_qfrc_actuator = data.qfrc_actuator.copy()
                oracle_qfrc_constraint = data.qfrc_constraint.copy()
                oracle_foot = feet.extract(data)

            true_q = data.qpos[actuator_qpos_indices].copy()
            true_dq = data.qvel[actuator_dof_indices].copy()
            true_actuator_force = data.actuator_force.copy()
            true_applied_torque = data.qfrc_actuator[actuator_dof_indices].copy()
            force_ranges = np.asarray(metadata["joint_actuator_force_range"])
            torque_saturated = (
                (tau_ctrl_post <= force_ranges[:, 0])
                | (tau_ctrl_post >= force_ranges[:, 1])
            )
            tau_inverse_raw, tau_inverse_estimate = inverse_torque(
                model, data, inverse_data, actuator_dof_indices
            )
            pd_q_clean, pd_dq_clean = true_q.copy(), true_dq.copy()
            drive_q,drive_dq=(injector.process_encoder_sensor(data.time,pd_q_clean,pd_dq_clean)
                              if hasattr(injector,"process_encoder_sensor")
                              else (true_q.copy(),true_dq.copy()))
            txpdo.update(drive_q, drive_dq, true_applied_torque, data.time)
            imu_gyro_sensor,imu_quat_sensor=(injector.process_imu_sensor(
                data.time,data.sensor("imu-pelvis-angular-velocity").data,
                data.sensor("imu-pelvis-orientation").data)
                if hasattr(injector,"process_imu_sensor") else
                (data.sensor("imu-pelvis-angular-velocity").data,
                 data.sensor("imu-pelvis-orientation").data))
            imu_updated = canbus.update(
                step, data.time, imu_gyro_sensor,
                data.sensor("imu-pelvis-linear-acceleration").data,
                imu_quat_sensor)
            gt_snapshot = forward_snapshot(model, data, gt_snapshot_data)
            external_contact_count = 0
            external_contact_force = 0.0
            if external_event_geom_ids:
                contact_wrench = np.zeros(6, dtype=np.float64)
                for contact_index in range(gt_snapshot.ncon):
                    contact = gt_snapshot.contact[contact_index]
                    geom1,geom2=int(contact.geom1),int(contact.geom2)
                    external=(geom1 in external_event_geom_ids
                              or geom2 in external_event_geom_ids)
                    other=geom2 if geom1 in external_event_geom_ids else geom1
                    if external and other not in external_event_excluded_geom_ids:
                        mujoco.mj_contactForce(
                            model, gt_snapshot, contact_index, contact_wrench
                        )
                        external_contact_count += 1
                        external_contact_force += float(
                            np.linalg.norm(contact_wrench[:3])
                        )
            foot = feet.extract(gt_snapshot)
            plantar = plantar_sensor.update(foot.point_normal_force)
            support = support_tracker.update(foot.normal_force, foot.contact_count)
            last_support = support.copy()
            gait_phase = gait_phase_from_contacts(support)
            anomaly = injector.label(data.time, num_actions)
            pelvis_floor_height = pelvis_height_above_floor(
                data.qpos[:3], args.slope_deg
            )
            fall = bool(pelvis_floor_height < fall_height)

            episode_logger.append(
                time=np.float64(data.time), step=np.int64(step),
                policy_update=np.bool_(policy_update),
                initialization=np.bool_(data.time < initialization_duration),
                tx_timestamp=np.float64(txpdo.q.timestamp),
                imu_timestamp=np.float64(canbus.gyro.timestamp),
                imu_updated=np.bool_(imu_updated), scenario=scenario,
                command_velocity=command, policy_action_raw=action_raw,
                policy_observation=observation,
                pd_q_clean=pd_q_clean, pd_dq_clean=pd_dq_clean,
                target_position_pre=target_pre, target_position_post=target_post,
                observed_q=txpdo.q.post, observed_dq=txpdo.dq.post,
                observed_tau=txpdo.tau.post, observed_gyro=canbus.gyro.post,
                observed_specific_force=canbus.accel.post,
                observed_quaternion=canbus.quaternion.post,
                imu_gyro_pre=canbus.gyro.pre,
                imu_specific_force_pre=canbus.accel.pre,
                imu_quaternion_pre=canbus.quaternion.pre,
                true_q=true_q, true_dq=true_dq,
                tau_pd_pre_injection=tau_pd_pre,
                tau_ctrl_post_injection=tau_ctrl_post,
                true_actuator_force=true_actuator_force,
                true_applied_torque=true_applied_torque,
                torque_saturated=torque_saturated,
                tau_inverse_raw=tau_inverse_raw,
                tau_inverse_actuator_estimate=tau_inverse_estimate,
                base_position=data.qpos[:3], base_quaternion=data.qpos[3:7],
                base_linear_velocity=data.qvel[:3],
                base_angular_velocity=data.qvel[3:6],
                foot_contact=foot.contact, foot_contact_force=foot.force,
                contact_sensor=plantar.contact,
                plantar_force_sensor=plantar.force,
                plantar_total_force_sensor=plantar.total_force,
                plantar_cop_sensor=plantar.cop,
                plantar_cop_valid=plantar.cop_valid,
                foot_position=foot.position, foot_velocity=foot.velocity,
                gt_foot_fn=foot.normal_force,
                gt_foot_ncon=foot.contact_count,
                gt_contact=foot.contact,
                gt_support=support,
                gt_foot_point_contact=foot.point_contact,
                gt_foot_point_fn=foot.point_normal_force,
                gt_foot_linvel_w=foot.velocity,
                gt_foot_angvel_w=foot.angular_velocity,
                gait_phase=np.uint8(gait_phase),
                anomaly_active=np.bool_(anomaly["active"]),
                anomaly_channel=np.uint8(anomaly["channel"]),
                anomaly_type=np.uint16(anomaly["type"]),
                anomaly_target_mask=anomaly["target_mask"],
                anomaly_strength=np.float32(anomaly["strength"]),
                anomaly_start_time=np.float64(anomaly["start_time"]),
                anomaly_end_time=np.float64(anomaly["end_time"]),
                external_event_contact=np.bool_(external_contact_count > 0),
                external_event_contact_count=np.uint16(external_contact_count),
                external_event_contact_force=np.float32(external_contact_force),
                fall=np.bool_(fall))

            if args.oracle_diagnostics:
                episode_logger.append(
                    oracle_qpos_pre=oracle_qpos,
                    oracle_qvel_pre=oracle_qvel,
                    oracle_qacc=oracle_qacc,
                    oracle_actuator_force=oracle_actuator_force,
                    oracle_qfrc_actuator=oracle_qfrc_actuator,
                    oracle_qfrc_constraint=oracle_qfrc_constraint,
                    oracle_foot_fn=oracle_foot.normal_force,
                    oracle_foot_ncon=oracle_foot.contact_count,
                )

            if policy_update:
                csv_writer.writerow(dict(zip(csv_fields, [
                    data.time, scenario, *command, *canbus.gyro.post,
                    *canbus.accel.post, *canbus.quaternion.post,
                    *data.qpos[:3], *data.qpos[3:7], *data.qvel[:3], *data.qvel[3:6],
                ])))

            if step % physics_hz == 0:
                print(f"[diagnostic] t={data.time:.1f}s "
                      f"max|accel|={np.max(np.abs(canbus.accel.pre)):.3f}/"
                      f"{metadata['accelerometer_cutoff']:.1f}, "
                      f"actuator_force={true_actuator_force}")
            if fall and termination_reason != "fall_observed":
                termination_reason = "fall_observed"
                print(f"[episode] fall at t={data.time:.3f}s, "
                      f"pelvis_floor_height={pelvis_floor_height:.3f}m, "
                      f"world_pelvis_z={data.qpos[2]:.3f}m")
            if fall and not args.continue_after_fall:
                termination_reason = "fall"
                break
            if viewer is not None:
                viewer.sync()
                remaining = simulation_dt - (time.time() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)

            if renderer is not None and data.time + 1e-12 >= next_render_time:
                # Follow the pelvis in the horizontal plane while keeping a
                # stable camera height. This makes command/attack comparisons
                # use the same reproducible camera motion.
                render_camera.lookat[0] = data.qpos[0]
                render_camera.lookat[1] = data.qpos[1]
                renderer.update_scene(data, camera=render_camera)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image, "RGBA")
                font = ImageFont.load_default(size=24)
                small = ImageFont.load_default(size=18)
                active = bool(anomaly["active"])
                lines = [args.render_title or "G1 security and robustness demo",
                         f"t={data.time:05.2f}s   command={scenario}",
                         f"v=({command[0]:+.2f}, {command[1]:+.2f}) m/s   yaw={command[2]:+.2f} rad/s"]
                panel_h = 96 if not active else 128
                draw.rounded_rectangle((20, 18, 760, 18 + panel_h), radius=12,
                                       fill=(8, 12, 20, 190))
                draw.text((38, 30), lines[0], font=font, fill="white")
                draw.text((38, 62), lines[1], font=small, fill=(220, 230, 240))
                draw.text((38, 88), lines[2], font=small, fill=(220, 230, 240))
                if active:
                    title_lower = args.render_title.lower()
                    robustness = title_lower.startswith((
                        "robustness", "physical event", "recoverable event",
                        "recoverable disturbance", "locomotion hazard", "trip hazard",
                        "collision hazard"))
                    status = ("EXTERNAL DISTURBANCE ACTIVE" if robustness else
                              "ATTACK / FAULT INJECTION ACTIVE")
                    color = ((255, 190, 60) if robustness else (255, 75, 75))
                    draw.text((38, 114), status, font=small, fill=color)
                image.save(args.render_dir / f"frame_{render_index:06d}.png")
                render_index += 1
                next_render_time = render_index / args.render_fps

    written = episode_logger.write(termination_reason)
    if renderer is not None:
        renderer.close()
    print(f"[episode] wrote {written} ({step} steps, reason={termination_reason})")
    if args.render_dir is not None:
        print(f"[video] wrote {render_index} PNG frames to {args.render_dir}")


if __name__ == "__main__":
    main()
