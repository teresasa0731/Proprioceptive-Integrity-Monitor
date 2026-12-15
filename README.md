# 測試流程
```
read sample
    ↓
update 1 kHz joint state
    ↓
若到了 IMU timestamp，更新 400 Hz IMU state
    ↓
ResidualGenerator.step()
    ↓
score_episode / alarm_events
    ↓
記錄 timing metrics
```
# replay tool
## replay stream
`realtime_replay.py` 會重播預錄好的 NPZ stream (1 kHz) +  IMU stream (400 Hz)
```bash
python3 run_realtime_replay.py   data/normal/normal_v3__test__seed4500.npz   --realtime
```
### 測試結果 
Pi4 可以以接近即時速度 replay 資料：
speed_ratio = 0.999999
wall time   = 119.999084 s
source time = 119.999000 s

# monitor adapter
`monitor_adapter.py` 

```bash
python3 monitor_adapter.py \
  data/normal/normal_v3__test__seed4500.npz \
  --repo-root . \
  --realtime
```

Then repeat with `demo_obstacle_S0001_early.npz`. Compare:

- `compute_ms`: monitor execution cost per 1 kHz tick;
- `deadline_miss_rate`: whether replay plus monitor stays on schedule;
- `mode_surprise`, `p3`, `p4`, and `p5` in the trace;
- clean versus injected recording, especially around the known injection time.

This adapter intentionally uses only the observed fields:
`observed_q`, `observed_dq`, `observed_tau`, `observed_gyro`,
`observed_specific_force`, `observed_quaternion`, and `imu_timestamp`.
It does not use `gt_*`, `foot_contact`, `plantar_*`, `anomaly_*`, or fall labels.

## Scope of this first adapter

The current `ours/ours_ver3/pipeline/build_residuals.py` implementation gives
the online generator outputs for contact mode, P3, P4, and P5. P1/P2 and P6
are still assembled in its batch `residual_bank()` function, with P6 using an
episode-level calculation. Therefore this script is an architecture/timing
adapter, not yet the final five-invariant online alarm executable.

The next integration step is to add the frozen P1/P2 state and an online P6
state, then connect the resulting residual vector to the frozen scoring and
alarm layer. Keep those changes in this directory until the Pi result matches
the host/offline reference.
