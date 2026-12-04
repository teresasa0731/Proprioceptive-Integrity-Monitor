"""Contact-phase layer.

online   features.ContactFeatureExtractor  7 causal per-foot features from S0 only
         (vertical wrench from joint torque, its slope, foot height/tilt/spread,
         leg joint speed, IMU impact energy)
         online_hsmm.CoupledContactHSMM    causal forward filter over four coupled
         modes: left support, double L->R, right support, double R->L
offline  offline.build_feature_cache / offline.fit_contact_model: fit the HSMM
         emissions and durations on Normal-Train using pseudo-labels from the
         torque-based support estimator (no simulator contact truth)
"""
