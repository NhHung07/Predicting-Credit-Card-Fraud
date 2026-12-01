#!/usr/bin/env python3
"""
Thí nghiệm: LightGBM v5 - Multi-Seed GLM-v2 Residual-Boosted Trees (fe_v2)
Thành viên: A (Trần Nhật Hưng)
Mã thí nghiệm: lgbm_a_v5
Cải tiến:
  - Dùng shared/fe_v2.py (10-fold inner TE, sig1/2/3, group-relative stats, 33 cặp + 8 bộ ba rủi ro)
  - Khởi tạo init_score từ glm_v2_logits_cache.npz (Spline + Curated TE GLM v2)
  - Trung bình 2 seed mỗi fold với min_child_samples=80, reg_lambda=5.0, max_bin=511 để triệt tiêu nhiễu outlier lá đơn lẻ
"""

import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from shared.fe_v2 import compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "lgbm_a_v5"
MEMBER = "A"
SEEDS = [42, 2026]
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "A" / "outputs"
GLM_CACHE_PATH = ROOT / "C" / "outputs" / "glm_v2_logits_cache.npz"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Multi-Seed GLM-v2 Residual LightGBM) ===")
    t0 = time.time()

    glm_cache = np.load(GLM_CACHE_PATH)
    oof_glm_logit = glm_cache["oof_logit"]
    test_glm_logits = glm_cache["test_logits_folds"]

    bundle = prepare_bundle_v2(DATA_DIR)
    n_train = bundle["n_train"]
    y_all = bundle["y_all"]
    base_df = bundle["base_df"]
    n_test = len(base_df) - n_train

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe = compute_fold_features_v2(bundle, fold, include_pairs=True, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe["tr_idx"], fe["va_idx"], fe["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        extra_cols = fe["rel_names"] + fe["te_names"] + fe["freq_names"]
        tr_extra = pd.DataFrame(np.hstack([fe["rel_tr"], fe["X_te_tr"], fe["F_tr"]]), columns=extra_cols)
        va_extra = pd.DataFrame(np.hstack([fe["rel_va"], fe["X_te_va"], fe["F_va"]]), columns=extra_cols)
        te_extra = pd.DataFrame(np.hstack([fe["rel_te"], fe["X_te_te"], fe["F_te"]]), columns=extra_cols)

        X_tr = pd.concat([base_df.iloc[tr_idx].reset_index(drop=True), tr_extra], axis=1)
        X_va = pd.concat([base_df.iloc[va_idx].reset_index(drop=True), va_extra], axis=1)
        X_te = pd.concat([base_df.iloc[te_idx].reset_index(drop=True), te_extra], axis=1)
        del fe, tr_extra, va_extra, te_extra
        gc.collect()

        tr_init = glm_cache[f"tr_logit_f{fold}"]
        va_init = oof_glm_logit[va_idx]
        te_init = test_glm_logits[fold]

        dtrain = lgb.Dataset(X_tr, label=y_tr, init_score=tr_init, params={"max_bin": 511}, free_raw_data=True)
        dval = lgb.Dataset(X_va, label=y_va, init_score=va_init, reference=dtrain, params={"max_bin": 511}, free_raw_data=True)

        val_raw_sum = np.zeros(len(va_idx), dtype=np.float64)
        test_raw_sum = np.zeros(n_test, dtype=np.float64)
        best_iters = []

        for seed in SEEDS:
            lgb_params = {
                "objective": "binary",
                "metric": "auc",
                "boosting_type": "gbdt",
                "learning_rate": 0.015,
                "num_leaves": 6,
                "min_child_samples": 80,
                "feature_fraction": 0.35,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l1": 0.5,
                "lambda_l2": 5.0,
                "max_bin": 511,
                "seed": seed,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.train(
                lgb_params,
                dtrain,
                num_boost_round=5000,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)],
            )
            val_raw_sum += model.predict(X_va, raw_score=True) / len(SEEDS)
            test_raw_sum += model.predict(X_te, raw_score=True) / len(SEEDS)
            best_iters.append(model.best_iteration)
            del model

        val_prob = expit(va_init + val_raw_sum)
        oof_preds[va_idx] = val_prob
        test_preds += expit(te_init + test_raw_sum) / N_SPLITS

        fold_auc = roc_auc_score(y_va, val_prob)
        fold_aucs.append(fold_auc)
        print(
            f"--- Fold {fold+1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"Best Iters: {best_iters} | Time: {time.time() - f_start:.1f}s ---"
        )

        del X_tr, X_va, X_te, dtrain, dval
        gc.collect()

    overall_auc = roc_auc_score(y_all, oof_preds)
    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))
    print("=" * 60)
    print(f"HOÀN THÀNH {EXP_ID} | Tổng thời gian: {(time.time() - t0) / 60.0:.2f} phút")
    print(f"AUC từng fold: {[round(x, 5) for x in fold_aucs]}")
    print(f"Mean Fold AUC: {mean_auc:.5f} +/- {std_auc:.5f}")
    print(f">> OVERALL OOF AUC: {overall_auc:.5f} <<")
    print("=" * 60)

    np.save(OUTPUT_DIR / f"{EXP_ID}_oof.npy", oof_preds)
    np.save(OUTPUT_DIR / f"{EXP_ID}_test.npy", test_preds)

    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub_df["is_fraud"] = test_preds
    sub_df.to_csv(SUB_DIR / f"{EXP_ID}.csv", index=False)
    print(f"Đã lưu OOF, Test và Submission: {SUB_DIR / f'{EXP_ID}.csv'}")


if __name__ == "__main__":
    main()
