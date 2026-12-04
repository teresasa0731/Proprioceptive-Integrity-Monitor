# Humanoid gait monitor, ver3.1

A physics-relation monitor that detects sensor faults and attacks on a walking
humanoid (Unitree G1) from the measurements a real controller has: joint
position, velocity and torque, and the IMU. It checks six physical relations
between these signals, weighs each by the inferred contact phase, scores how
unusual the result is compared with normal walking, and raises alarm events.

Episodes come from the companion simulator,
[Humanoid-Locomotion-Sim](https://github.com/teresasa0731/Humanoid-Locomotion-Sim).

## Layers

```text
episode.npz
  │  1 data entry        monitor/io/            S0 measurements only, 100 Hz (exact t = 0.01·k)
  ▼
  │  2 residuals         monitor/residuals/     P1–P6 physical relations → 28 residuals
  │  3 contact phase     monitor/contact/       online: causal features + coupled HSMM
  │                                             offline: HSMM fit from torque pseudo-labels
  ▼
  │  4 statistics        monitor/statistics/    mode-conditional normalization, EWMA,
  │                                             empirical tail per relation, max-T
  ▼
  │  5 alarm             monitor/alarm/         5-of-5 persistence, 1 s refractory,
  │                                             threshold ≤ 3 events/h on Normal-Calibration
  ▼
  │  6 output            monitor/output/        score caches, alarm events, per-episode summary
```

`monitor/pipeline.py` chains the six layers for one episode.

### Residuals (P1–P6)

| | Relation | Components | When it applies |
|---|---|---|---|
| P1 | joint position vs integrated velocity, 0.1 s | 12 joints | always |
| P2 | attitude change vs integrated gyro, 0.5 s | roll, pitch, yaw | always |
| P3 | stance-foot pitch rotation rate | left, right | foot loaded |
| P4 | left − right foot velocity | x, y, z | double support |
| P5 | swing-leg generalized momentum observer (reset at touchdown) | left, right | foot in swing |
| P6 | integrated IMU acceleration + foot velocity change, 0.1 s | 2 feet × xyz | foot loaded |

### Contact phase

Four coupled modes: left support, double support L→R, right support, double
support R→L.

- **Online.** Every 100 Hz sample goes through 7 causal features per foot:
  vertical wrench estimated from joint torque, its slope, foot height, tilt
  and spread from kinematics, leg joint speed, and IMU impact energy. A
  coupled hidden semi-Markov filter (minimum dwell 5/2/5/2 samples) turns them
  into a mode posterior. The posterior weights every residual; there is no
  hard contact switch.
- **Offline.** Emissions, phase priors and mode durations are fitted on
  Normal-Train from the torque-based support estimator's decisions
  (pseudo-labels). Simulator contact truth is never used for fitting.

### Statistics and alarm

Each residual is normalized by its robust location and scale in each contact
mode. Each relation's normalized residuals are then combined into a quadratic
form, and P3–P5 are smoothed by a posterior-weighted EWMA (half-life 0.25 s).
The result is turned into an empirical upper-tail score against Normal-Train,
`−log p`. The maximum over relations (max-T) is the alarm statistic. An alarm
fires when max-T exceeds **10.0446** for 5 consecutive samples, with at least
1 s between alarms. On Normal-Calibration this threshold gives 10 events in
4.0 h.

## Install

```bash
conda env create -f environment.yml
conda activate gait-monitor
python scripts/verify.py          # frozen artifact checksums
```

numpy ≥ 2 is required: the frozen models in `monitor/artifacts/` are numpy-only
pickles written with numpy 2.

## Use

```bash
# record a few episodes with the simulator
python datasets/injection/record.py --mode closed --spec S0001 --count 2     # in Humanoid-Locomotion-Sim
python datasets/normal/record.py --split test --count 5

# run the monitor
python scripts/run_monitor.py ../Humanoid-Locomotion-Sim/data/g1/injection/closed_standard --out results/closed
python scripts/run_monitor.py ../Humanoid-Locomotion-Sim/data/g1/normal/test --out results/normal_test --workers 4

# watch the online contact-phase filter on one episode
python scripts/online_contact.py <episode.npz> --plot phases.png

# refit everything from your own normal data
python scripts/fit.py --train <normal/train> --calibration <normal/calibration> --out my_models --refit-contact
python scripts/run_monitor.py <episodes> --artifacts my_models
```

`run_monitor.py` writes:

| File | Content |
|---|---|
| `banks/<episode>.npz` | 28 residuals, validity, contact-mode posterior (100 Hz) |
| `scores/<episode>__scores.npz` | P1–P6 tail scores, max-T, EWMA statistics, per-mode evidence, alarm indices |
| `events.csv`, `events.json` | every alarm: episode, time, dominant relation, all relation scores |
| `summary.csv` | per episode: alarms, alarms/hour, first alarm, attack code and onset, latency, fall time |

It then prints the false-alarm rate (episodes without an attack) and, for
attacked episodes, how many raised an alarm after the onset and the median
latency. Attack labels and falls are read only for this summary. They are
never monitor inputs.

### Episode format

Compressed NPZ with `time`, `imu_timestamp`, `tx_timestamp`, `observed_q`,
`observed_dq`, `observed_tau` (12 leg joints), `observed_gyro`,
`observed_specific_force`, `observed_quaternion`, and `metadata_json` with
`joint_mapping`. Episodes can be 1 kHz or 100 Hz.

## Python API

```python
from monitor.pipeline import Monitor
result = Monitor().run("episode.npz", workdir="results")
result.max_t, result.relation_t, result.event_times, result.event_relations()

from monitor.contact.online import OnlineContactPhase
```

## Scope

- Causal by construction (each sample uses only the past), but implemented as
  replay over a recorded episode, not as a real-time process.
- The monitor-side robot model (`monitor/assets/g1/`) is the 12-DoF G1 leg
  model. Another robot needs its own model, contact config and a refit.
- Simulation only.

## Reproducibility

`scripts/verify.py` checks the SHA-256 of every frozen artifact. With
`--normal-train <dir>` it also rebuilds three Normal-Train residual banks and
compares P6 with registered hashes. The frozen identity, threshold procedure
and version history are in `docs/`.

## License

BSD 3-Clause (`LICENSE`). The G1 model in `monitor/assets/g1/` is from Unitree
Robotics' [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym),
BSD 3-Clause (`NOTICE`).
