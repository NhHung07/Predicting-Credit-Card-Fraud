#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v5: LightGBM multi-seed học phần dư trên logit GLM-v2 (fe_v2, max_bin=511)."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v5"
SEEDS = [42, 2026]
PARAMS = {
    "learning_rate": 0.015,
    "num_leaves": 6,
    "min_child_samples": 80,  # Tăng regularization ở lá để hạn chế nhiễu outlier
    "feature_fraction": 0.35,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.5,
    "lambda_l2": 5.0,
    "max_bin": 511,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="v2",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=5000,
        early_stopping=150,
        glm_cache_name="glm_v2_logits_cache.npz",  # Khởi tạo init_score từ GLM-v2 (Spline + TE)
    )
