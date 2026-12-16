#!/usr/bin/env python3
"""
Thí nghiệm: LightGBM v6 - Standalone ExtraTrees Fine-Bin LightGBM (fe_v2, không dùng GLM init)
Thành viên: A (Trần Nhật Hưng)
Mã thí nghiệm: lgbm_a_v6
Mục tiêu: Tạo cấu trúc cây độc lập hoàn toàn (extra_trees=True, max_bin=1023, không phụ thuộc GLM init_score)
để tăng tính đa dạng khi kết hợp Ensemble.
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from shared.fe_v2 import compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "lgbm_a_v6"
MEMBER = "A"
SEEDS = [100, 777]
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "A" / "outputs"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Standalone ExtraTrees LightGBM fe_v2) ===")
    t0 = time.time()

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

        val_prob = np.zeros(len(va_idx), dtype=np.float64)
        test_prob_f = np.zeros(n_test, dtype=np.float64)
        best_iters = []

        for seed in SEEDS:
            model = lgb.LGBMClassifier(
                objective="binary",
                metric="auc",
                boosting_type="gbdt",
                extra_trees=True,
                learning_rate=0.02,
                num_leaves=10,
                min_child_samples=80,
                colsample_bytree=0.35,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=0.5,
                reg_lambda=5.0,
                max_bin=1023,
                n_estimators=5000,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)],
            )
            val_prob += model.predict_proba(X_va)[:, 1] / len(SEEDS)
            test_prob_f += model.predict_proba(X_te)[:, 1] / len(SEEDS)
            best_iters.append(model.best_iteration_)
            del model

        oof_preds[va_idx] = val_prob
        test_preds += test_prob_f / N_SPLITS

        fold_auc = roc_auc_score(y_va, val_prob)
        fold_aucs.append(fold_auc)
        print(
            f"--- Fold {fold+1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"Best Iters: {best_iters} | Time: {time.time() - f_start:.1f}s ---"
        )

        del X_tr, X_va, X_te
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
