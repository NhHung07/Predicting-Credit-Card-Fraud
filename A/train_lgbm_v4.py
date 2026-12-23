#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v4: LightGBM cây nông độc lập (không dùng GLM init) trên fe_digit_te."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v4"
SEEDS = [100]  # Seed khác v3 để tăng độ đa dạng khi kết hợp ensemble
PARAMS = {
    "learning_rate": 0.025,
    "num_leaves": 6,
    "min_child_samples": 50,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 2.0,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="v1",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=4000,
        early_stopping=100,
    )
