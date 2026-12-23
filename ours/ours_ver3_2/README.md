# Ours ver3.2

This is the frozen primary monitor implementation after the P5 window-start
bug fix. The as-run ver3/ver3.1 packages are not imported here.

P5 resets at liftoff, remains held while the foot is loaded, and starts its
accumulation window at liftoff + 0.1 s. The base velocity is zero-anchored at
each window and integrated with the IMU timestamp difference; it never uses a
1/400 s floor or carries state across windows. P5 precision was refit on the
300 Normal-Train episodes and the operating threshold was calibrated on
Normal-Calibration only. See `artifacts/FIT_AUDIT.json`.

Code-to-thesis map:

- `relations/p1_joint_kinematics.py` -- Appendix A, P1.
- `relations/p2_attitude_gyro.py` -- Appendix A, P2.
- `relations/p3_stance_rotation.py` -- Appendix A, P3.
- `relations/p4_double_support.py` -- Appendix A, P4.
- `relations/p5_swing_momentum.py` -- Appendix A, P5.
- `relations/p6_velocity_closure.py` -- Appendix A, P6.
- `contact/` -- coupled HSMM contact inference in Chapter 6.
- `scoring/` -- phase-conditional normalization, EWMA, empirical tail, max-T.
- `decision/alarm.py` -- frozen persistence and refractory event layer.
- `pipeline/` -- residual generation, fitting, calibration, and scoring entry
  points.

All method hyperparameters are centralized in `config/method.yaml`; frozen
artifact identity and calibration are documented in `docs/`.
