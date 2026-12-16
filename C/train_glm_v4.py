#!/usr/bin/env python3
"""
Thí nghiệm: Hybrid Spline + Full Pair/Digit-TE GLM v3 (glm_c_v3)
Thành viên: C (Phạm Hồng Nam)
Mã thí nghiệm: glm_c_v3
Cải tiến:
  - Kết hợp đồng thời hệ thống Digit-TE từ shared/fe_digit_te.py và Group-Relative + Sig1/2/3 + Curated Pair/Triple từ shared/fe_v2.py
  - Bổ sung QuantileTransformer + SplineTransformer (degree=3, 10 knots quantile) + LogisticRegression L2 chuẩn hóa
"""

import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from shared.fe_digit_te import compute_fold_te_features as compute_fe_v1, prepare_base_and_keys as prepare_v1
from shared.fe_v2 import FLOAT_COLS, INT_COLS, compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "glm_c_v3"
SEED = 42
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "C" / "outputs"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Hybrid fe_v1+fe_v2 Spline GLM v3) ===")
    t0 = time.time()

    b1 = prepare_v1(DATA_DIR)
    b2 = prepare_bundle_v2(DATA_DIR)
    n_train = b2["n_train"]
    y_all = b2["y_all"]
    base_df = b2["base_df"]
    raw_num_all = base_df[b2["raw_num_cols"]].values.astype(np.float32)
    n_test = len(base_df) - n_train
    n_spline_base = len(FLOAT_COLS) + len(INT_COLS)

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe1 = compute_fe_v1(b1, fold)
        fe2 = compute_fold_features_v2(b2, fold, include_pairs=True, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe2["tr_idx"], fe2["va_idx"], fe2["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        num_tr_raw = np.hstack([raw_num_all[tr_idx], fe2["rel_tr"]])
        num_va_raw = np.hstack([raw_num_all[va_idx], fe2["rel_va"]])
        num_te_raw = np.hstack([raw_num_all[te_idx], fe2["rel_te"]])

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
        num_tr_qt = qt.fit_transform(num_tr_raw).astype(np.float32)
        num_va_qt = qt.transform(num_va_raw).astype(np.float32)
        num_te_qt = qt.transform(num_te_raw).astype(np.float32)

        sp = SplineTransformer(n_knots=10, degree=3, knots="quantile")
        sp_tr = sp.fit_transform(num_tr_raw[:, :n_spline_base]).astype(np.float32)
        sp_va = sp.transform(num_va_raw[:, :n_spline_base]).astype(np.float32)
        sp_te = sp.transform(num_te_raw[:, :n_spline_base]).astype(np.float32)

        X_tr = np.hstack([fe1["X_te_tr"], fe1["F_tr"], fe2["X_te_tr"], fe2["F_tr"], num_tr_qt, sp_tr])
        X_va = np.hstack([fe1["X_te_va"], fe1["F_va"], fe2["X_te_va"], fe2["F_va"], num_va_qt, sp_va])
        X_te = np.hstack([fe1["X_te_te"], fe1["F_te"], fe2["X_te_te"], fe2["F_te"], num_te_qt, sp_te])
        del num_tr_raw, num_va_raw, num_te_raw, num_tr_qt, num_va_qt, num_te_qt, sp_tr, sp_va, sp_te, fe1, fe2
        gc.collect()

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr).astype(np.float32)
        X_va = scaler.transform(X_va).astype(np.float32)
        X_te = scaler.transform(X_te).astype(np.float32)

        glm_full = LogisticRegression(C=0.006, max_iter=250, solver="lbfgs", tol=5e-4)
        glm_full.fit(X_tr, y_tr)

        va_prob = glm_full.predict_proba(X_va)[:, 1]
        te_prob = glm_full.predict_proba(X_te)[:, 1]

        oof_preds[va_idx] = va_prob
        test_preds += te_prob / N_SPLITS
        fold_auc = roc_auc_score(y_va, va_prob)
        fold_aucs.append(fold_auc)
        print(f"--- Fold {fold+1}/{N_SPLITS} | GLM v3 AUC: {fold_auc:.5f} | Time: {time.time() - f_start:.1f}s ---", flush=True)

        del X_tr, X_va, X_te, glm_full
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
