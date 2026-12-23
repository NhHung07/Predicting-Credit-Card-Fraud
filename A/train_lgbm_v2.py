#!/usr/bin/env python3
"""lgbm_a_v2: Tuned 5-fold LightGBM on the 24 raw features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_raw

EXP_ID = "lgbm_a_v2"
PARAMS = {
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 50,
    "bagging_fraction": 0.8,
    "feature_fraction": 0.7,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "seed": 42,
}

if __name__ == "__main__":
    train_cv_raw(EXP_ID, PARAMS, num_boost_round=2500, early_stopping=50)
