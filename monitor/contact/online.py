"""Online contact phase: one call per 100 Hz sample, past data only.

    phase = OnlineContactPhase()
    phase.reset(metadata)
    for each sample:
        out = phase.step(s0_sample, time, imu_timestamp)
        out["mode_probability"]   # P(left support, double L->R, right support, double R->L)
        out["contact_probability"]# P(left foot loaded), P(right foot loaded)
        out["mode"]               # most probable mode name

This is exactly the contact path used inside the residual bank
(``residuals.bank.ResidualGenerator``).
"""
from __future__ import annotations

import numpy as np

from monitor.contact.features import ContactFeatureExtractor
from monitor.contact.online_hsmm import MODE_NAMES, CoupledContactHSMM
from monitor.residuals.bank import CONTACT_MODEL, load_contact_model


class OnlineContactPhase:
    def __init__(self, contact_model=CONTACT_MODEL):
        emission, exits = load_contact_model(contact_model)
        self.features = ContactFeatureExtractor()
        self.filter = CoupledContactHSMM(emission, exit_probability=exits)

    def reset(self, metadata: dict) -> None:
        self.features.reset(metadata)
        self.filter.reset()

    def step(self, sample: dict, time: float, imu_timestamp: float) -> dict:
        feature, gate = self.features.step(sample, {"time": float(time), "imu_timestamp": float(imu_timestamp)})
        mode, contact, surprise = self.filter.step(feature)
        return {"mode_probability": mode, "contact_probability": contact,
                "mode": MODE_NAMES[int(np.argmax(mode))], "surprise": surprise,
                "features": feature, "pseudo_label": np.asarray(gate["support"], bool)}
