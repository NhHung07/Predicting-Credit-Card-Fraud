#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v6: LightGBM ExtraTrees độc lập chia bin mịn (max_bin=1023) trên fe_v2."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v6"
SEEDS = [100, 777]
PARAMS = {
    "extra_trees": True,  # Chia ngưỡng ngẫu nhiên để tạo đa dạng cấu trúc cây cho ensemble
    "learning_rate": 0.02,
    "num_leaves": 10,
    "min_child_samples": 80,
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
