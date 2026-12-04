"""Residual layer: six physical relations between S0 measurements.

P1 joint position-velocity consistency     (12, window 0.1 s)       p1_joint_kinematics
P2 attitude-gyro consistency               (3,  window 0.5 s)       p2_attitude_gyro
P3 stance-foot pitch rotation              (2,  foot loaded)        p3_stance_rotation
P4 double-support foot velocity closure    (3,  double support)     p4_double_support
P5 swing-leg generalized momentum          (2,  foot in swing)      p5_swing_momentum
P6 integrated velocity closure per foot    (6,  foot loaded, 0.1 s) p6_velocity_closure

``bank.residual_bank`` runs all of them (with the contact filter) over an
episode and stores a 28-column residual bank.
"""
