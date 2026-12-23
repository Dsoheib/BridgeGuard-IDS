"""Supervised reference (protocol/VITALDB_PROTOCOL.md §8). Not a BridgeGuard component and not label-free.

It stands for the approach of the reviewed MQTT and IoMT detectors: a random forest trained on hours labeled clean or
attacked, on the same selected features as the label-free scorers. Labels are passed as a separate array; the feature
frame itself still goes through the label firewall.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .detector import matrix


class SupervisedRF:
    def __init__(self, features, impute, seed, n_estimators=500, class_weight="balanced"):
        self.features, self.impute = features, impute
        self.m = RandomForestClassifier(n_estimators=n_estimators, class_weight=class_weight, random_state=seed,
                                        n_jobs=-1)

    def fit(self, hours: pd.DataFrame, y: np.ndarray):
        self.m.fit(matrix(hours, self.features, self.impute), np.asarray(y, int))
        return self

    def score(self, hours: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(matrix(hours, self.features, self.impute))[:, 1]
