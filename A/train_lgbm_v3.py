#!/usr/bin/env python3
"""lgbm_a_v3: GLM-v1 residual-boosted shallow LightGBM on fe_digit_te."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v3"
SEEDS = [42]
PARAMS = {
    "learning_rate": 0.02,
    "num_leaves": 4,
    "min_child_samples": 50,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="v1",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=5000,
        early_stopping=120,
        glm_cache_name="glm_logits_cache.npz",
    )
