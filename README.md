測試流程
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
記錄數據
```
每 cycle execution time：min / mean / p50 / p95 / p99 / max
deadline miss count：execution_time > 1 ms
cycle jitter
IMU queue delay
input timestamp → detector output timestamp latency
alarm detection delay
CPU usage per core
RSS memory
temperature
CPU frequency / throttling
context switches
```