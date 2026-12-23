#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v7: LightGBM multi-seed 4 lá học phần dư GLM-v2 trên fe_v2."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from A.utils import train_cv_fe

EXP_ID = "lgbm_a_v7"
SEEDS = [42, 2026]
PARAMS = {
    "learning_rate": 0.018,
    "num_leaves": 4,  # Cây rất nông (cấu hình tinh chỉnh sau kiểm chứng Fold 0)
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
        glm_cache_name="glm_v2_logits_cache.npz",  # Khởi tạo init_score từ GLM-v2
    )
