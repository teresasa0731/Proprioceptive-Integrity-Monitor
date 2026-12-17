# Pi4 Online Monitor

提供 Raspberry Pi 4 上的即時資料 replay、P1–P6 online monitoring，以及 fast pipeline 驗證工具。

`ours/ours_ver3` 為 reference implementation；Pi4 上的最佳化程式位於 `adapters/`，不修改 frozen monitor semantics。

## Runtime flow

概念上流程：

```text
read 1 kHz sensor packet
    ↓
update joint state
    ↓
if a new 400 Hz IMU packet is available:
    update IMU state
    ↓
run monitor at 100 Hz
    ↓
P1–P6 residuals
    ↓
score / alarm events
    ↓
record timing metrics
```
本架構使用：
- joint/control stream: 1 kHz
- IMU stream: 400 Hz
- monitor evaluation: 100 Hz
- monitor period: 10 ms

# Directory layout
```
pi4-arch-test/
├── adapters/
│   ├── fast_pipeline.py
│   ├── online_base.py
│   ├── online_invariant_adapter.py
│   ├── online_p1.py
│   ├── online_p2.py
│   ├── online_p6.py
│   ├── optimized_contact.py
│   └── shared_mujoco.py
├── replay_monitor_adapter.py
├── realtime_replay.py
├── verify_fast_pipeline.py
├── run_pi4_benchmark.sh
└── run_monitor_suite.sh
```

1. Replay input stream
realtime_replay.py 會以 1 kHz 重播預錄 NPZ stream，並根據 imu_updated 或 400/1000 Hz rational schedule 更新 IMU packet。
```bash
python3 realtime_replay.py \
  data/normal/normal_v3__test__seed4500.npz \
  --realtime
```
主要測量：
- replay wall time
- speed ratio
- 1 kHz loop lateness
- 400 Hz IMU packet count

2. Monitor adapter
replay_monitor_adapter.py 將 1 kHz recording 以 100 Hz monitor schedule 送入 online monitor。
Reference pipeline：
```bash
python3 replay_monitor_adapter.py \
  data/normal/normal_v3__test__seed4500.npz \
  --repo-root . \
  --realtime \
  --monitor-hz 100 \
  --deadline-ms 10
```
Fast deployment pipeline 共用 MuJoCo evaluation、重用 workspace，並減少每 tick 的暫存配置。

3. Numerical equivalence verification
驗證 reference 與 fast implementation：
```bash
python3 verify_fast_pipeline.py \
  data/injection/clean/step47c__clean__GN000__seed8000.npz \
  --duration 20
```
驗證項目：
- mode_probability
- mode_surprise
- P1–P6 residual vector
- NaN pattern

-> 在 Pi4 上測試的 10 筆 clean/closed recordings 中，fast pipeline
均通過數值等價驗證，median speedup 約為 2.72–2.74×。

4. Realtime benchmark
```bash
bash run_pi4_benchmark.sh \
  data/robustness/demo_obstacle_clean.npz
```
主要觀察：
- compute_ms：單次 monitor execution time
- compute_over_deadline_rate：單 tick 計算時間超過 10 ms 的比例
- deadline_miss_rate：包含排程累積落後，不單獨作為 hard realtime 判定
- stage_compute_ms.base：contact、HSMM、P3–P5 base path 的計算時間

```bash
# 多筆測試
bash run_monitor_suite.sh \
  clean_GN000=data/injection/clean/step47c__clean__GN000__seed8000.npz \
  closed_S0004=data/injection/closed/step47c__closed__S0004__GN000__seed8000.npz \
  closed_S0284=data/injection/closed/step47c__closed__S0284__GN280__seed8280.npz
```

# conclusion
Pi4 測試確認完整 P1–P6 online monitor 能在邊緣裝置上以設定之 100 Hz 內執行，目前 fast pipeline 的結果支持 soft realtime guarantee。