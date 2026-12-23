#!/usr/bin/env python3
"""lgbm_a_v7: Multi-seed shallow 4-leaf GLM-v2 residual-boosted LightGBM on fe_v2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v7"
SEEDS = [42, 2026]
PARAMS = {
    "learning_rate": 0.018,
    "num_leaves": 4,
    "min_child_samples": 50,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 3.0,
    "max_bin": 255,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="v2",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=5000,
        early_stopping=150,
        glm_cache_name="glm_v2_logits_cache.npz",
    )
