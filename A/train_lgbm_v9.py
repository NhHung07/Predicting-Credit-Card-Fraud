#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v9: LightGBM độc lập chia bin mịn trên bộ đặc trưng lai (fe_v1 + fe_v2)."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v9"
SEEDS = [123, 2026]
PARAMS = {
    "learning_rate": 0.02,
    "num_leaves": 8,
    "min_child_samples": 60,
    "feature_fraction": 0.25,  # Giảm tỷ lệ cột lấy mẫu do số chiều hybrid lớn
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.5,
    "lambda_l2": 5.0,
    "max_bin": 1023,
}

if __name__ == "__main__":
    train_cv_fe(
        EXP_ID,
        feature_set="hybrid",
        params=PARAMS,
        seeds=SEEDS,
        num_boost_round=5000,
        early_stopping=150,
    )
