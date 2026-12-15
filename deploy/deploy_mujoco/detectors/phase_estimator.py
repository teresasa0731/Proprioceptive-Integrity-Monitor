"""Observed-only gait phase estimator shared by all invariant detectors."""
import time

import numpy as np

from .invariant2 import Invariant2Detector, ObservedDoubleSupportGate
from .support_estimators import make_estimator


class PhaseEstimator:
    """Combine kin_tau flat support and the observed load/height gate."""

    required_observed = Invariant2Detector.required_observed

    def __init__(self, nominal_xml, invariant1_config, invariant2_config,
                 support_config, source_metadata, contact_source="loaded_gate"):
        valid_sources = {"loaded_gate"} | {
            f"{name}_{flag}" for name in ("kin_tau", "grf_tau", "footvel")
            for flag in ("contact_only", "loaded_flat")}
        if contact_source not in valid_sources:
            raise ValueError(f"unknown PhaseEstimator contact_source: {contact_source}")
        self.contact_source = contact_source
        self.kin = make_estimator("kin_tau", nominal_xml, invariant1_config,
                                  support_config, source_metadata)
        source_name = contact_source.rsplit("_", 2)[0] if contact_source != "loaded_gate" else None
        self.contact = (self.kin if source_name == "kin_tau" else
                        make_estimator(source_name, nominal_xml, invariant1_config,
                                       support_config, source_metadata)
                        if source_name is not None else None)
        self.geometry = Invariant2Detector(nominal_xml, invariant2_config,
                                           source_metadata, mode="position")
        self.loaded_gate = ObservedDoubleSupportGate(
            self.geometry, invariant2_config["observed_double_support"],
            source_metadata["simulation_dt"])

    def reset(self):
        self.kin.reset()
        if self.contact is not None and self.contact is not self.kin:
            self.contact.reset()
        self.geometry.reset()
        cfg = self.loaded_gate.config
        self.loaded_gate = ObservedDoubleSupportGate(
            self.geometry, cfg, self.kin.dt)

    def step(self, observed, timing):
        start = time.perf_counter_ns()
        forbidden = [k for k in observed if k.startswith("gt_") or k.startswith("true_")]
        if forbidden:
            raise ValueError(f"phase estimator received forbidden fields: {forbidden}")
        kin = self.kin.step(observed, timing)
        load = self.loaded_gate.step(observed, timing)
        if self.contact_source == "loaded_gate":
            loaded = np.asarray(load["load"], dtype=np.bool_)
        else:
            contact = kin if self.contact is self.kin else self.contact.step(observed, timing)
            key = "support" if self.contact_source.endswith("_contact_only") else "flat"
            loaded = np.asarray(contact[key], dtype=np.bool_)
        flat = np.asarray(kin["flat"], dtype=np.bool_)
        state = np.where(flat, "stance_flat", np.where(loaded, "stance_loaded", "swing"))
        double_support = bool(load["gate"]) if self.contact_source == "loaded_gate" else bool(np.all(loaded))
        if double_support:
            global_phase = "double_support"
        elif loaded[0] and not loaded[1]:
            global_phase = "left_single_support"
        elif loaded[1] and not loaded[0]:
            global_phase = "right_single_support"
        elif np.any(loaded):
            global_phase = "invalid"
        else:
            global_phase = "invalid"
        evaluation_valid = global_phase != "invalid"
        return {"foot_state": state, "swing": ~loaded, "stance_flat": flat,
                "stance_loaded": loaded, "double_support": np.bool_(double_support),
                "global_phase": global_phase, "kin_tau": kin,
                "load_gate": load,
                "evaluation_valid": np.bool_(evaluation_valid),
                "inv1_gate": flat & evaluation_valid,
                "inv2_gate": np.bool_(double_support and evaluation_valid),
                "inv3_gate": (~loaded) & evaluation_valid,
                "compute_ns": np.int64(time.perf_counter_ns() - start)}
