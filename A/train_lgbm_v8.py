#!/usr/bin/env python3
"""lgbm_a_v8: Standalone fine-bin LightGBM (num_leaves=8, max_bin=1023) on fe_v2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v8"
SEEDS = [100, 777]
PARAMS = {
    "learning_rate": 0.02,
    "num_leaves": 8,
    "min_child_samples": 60,
    "feature_fraction": 0.35,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.5,
    "lambda_l2": 5.0,
    "max_bin": 1023,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="v2",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=5000,
        early_stopping=150,
    )
