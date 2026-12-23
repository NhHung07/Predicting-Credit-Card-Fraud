#!/usr/bin/env python3
"""Thí nghiệm lgbm_a_v3: LightGBM cây nông học phần dư trên logit GLM-v1 (fe_digit_te)."""

import sys
from pathlib import Path

# Thêm thư mục gốc repo vào sys.path để import A.utils và shared.*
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
        glm_cache_name="glm_logits_cache.npz",  # Khởi tạo init_score từ GLM-v1
    )
