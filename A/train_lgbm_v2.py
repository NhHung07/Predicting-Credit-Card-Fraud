#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v2: LightGBM 5-fold tinh chỉnh trên 24 đặc trưng gốc."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_raw

EXP_ID = "lgbm_a_v2"
PARAMS = {
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 50,
    "bagging_fraction": 0.8,  # Giữ bagging_freq mặc định (= 0) như bản gốc
    "feature_fraction": 0.7,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "seed": 42,
}

if __name__ == "__main__":
    train_cv_raw(EXP_ID, PARAMS, num_boost_round=2500, early_stopping=50)
