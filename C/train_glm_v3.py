#!/usr/bin/env python3
"""
Thí nghiệm: Spline + Curated Pair/Triple Digit-TE GLM v2 (glm_c_v2)
Thành viên: C (Phạm Hồng Nam)
Mã thí nghiệm: glm_c_v2
Cải tiến so với glm_c_v1:
  - Dùng shared/fe_v2.py (khắc phục sig1/2/3, 10-fold inner TE xoay 3 seed, group-relative stats, 33 cặp + 8 bộ ba rủi ro)
  - Bổ sung SplineTransformer (degree=3, 10 knots quantile) trên các biến số cốt lõi
  - Lưu glm_v2_logits_cache.npz phục vụ Residual-Boosted GBDT thế hệ mới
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from shared.fe_v2 import FLOAT_COLS, INT_COLS, compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "glm_c_v2"
MEMBER = "C"
SEED = 42
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "C" / "outputs"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Spline + Curated Digit-TE GLM v2) ===")
    t0 = time.time()

    bundle = prepare_bundle_v2(DATA_DIR)
    n_train = bundle["n_train"]
    y_all = bundle["y_all"]
    base_df = bundle["base_df"]
    raw_num_cols = bundle["raw_num_cols"]
    raw_num_all = base_df[raw_num_cols].values.astype(np.float32)
    n_test = len(base_df) - n_train
    n_spline_base = len(FLOAT_COLS) + len(INT_COLS)

    oof_preds = np.zeros(n_train, dtype=np.float64)
    oof_logits = np.zeros(n_train, dtype=np.float32)
    test_preds = np.zeros(n_test, dtype=np.float64)
    test_logits_folds = np.zeros((N_SPLITS, n_test), dtype=np.float32)
    tr_logits_folds = {}
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe = compute_fold_features_v2(bundle, fold, include_pairs=True, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe["tr_idx"], fe["va_idx"], fe["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        num_tr_raw = np.hstack([raw_num_all[tr_idx], fe["rel_tr"]])
        num_va_raw = np.hstack([raw_num_all[va_idx], fe["rel_va"]])
        num_te_raw = np.hstack([raw_num_all[te_idx], fe["rel_te"]])

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
        num_tr_qt = qt.fit_transform(num_tr_raw).astype(np.float32)
        num_va_qt = qt.transform(num_va_raw).astype(np.float32)
        num_te_qt = qt.transform(num_te_raw).astype(np.float32)

        sp = SplineTransformer(n_knots=10, degree=3, knots="quantile")
        sp_tr = sp.fit_transform(num_tr_raw[:, :n_spline_base]).astype(np.float32)
        sp_va = sp.transform(num_va_raw[:, :n_spline_base]).astype(np.float32)
        sp_te = sp.transform(num_te_raw[:, :n_spline_base]).astype(np.float32)

        X_tr = np.hstack([fe["X_te_tr"], fe["F_tr"], num_tr_qt, sp_tr])
        X_va = np.hstack([fe["X_te_va"], fe["F_va"], num_va_qt, sp_va])
        X_te = np.hstack([fe["X_te_te"], fe["F_te"], num_te_qt, sp_te])
        del num_tr_raw, num_va_raw, num_te_raw, num_tr_qt, num_va_qt, num_te_qt, sp_tr, sp_va, sp_te, fe
        gc.collect()

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr).astype(np.float32)
        X_va = scaler.transform(X_va).astype(np.float32)
        X_te = scaler.transform(X_te).astype(np.float32)

        skf_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + fold)
        glm_tr_logit = np.zeros(len(tr_idx), dtype=np.float32)
        for g_tr, g_va in skf_inner.split(X_tr, y_tr):
            gm = LogisticRegression(C=0.008, max_iter=250, solver="lbfgs", tol=5e-4)
            gm.fit(X_tr[g_tr], y_tr[g_tr])
            glm_tr_logit[g_va] = logit(np.clip(gm.predict_proba(X_tr[g_va])[:, 1], 1e-6, 1.0 - 1e-6))

        glm_full = LogisticRegression(C=0.008, max_iter=250, solver="lbfgs", tol=5e-4)
        glm_full.fit(X_tr, y_tr)

        va_logit = logit(np.clip(glm_full.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6))
        te_logit = logit(np.clip(glm_full.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6))

        va_prob = expit(va_logit)
        oof_preds[va_idx] = va_prob
        oof_logits[va_idx] = va_logit
        test_logits_folds[fold] = te_logit
        test_preds += expit(te_logit) / N_SPLITS
        tr_logits_folds[f"tr_logit_f{fold}"] = glm_tr_logit

        fold_auc = roc_auc_score(y_va, va_prob)
        fold_aucs.append(fold_auc)
        print(f"--- Fold {fold+1}/{N_SPLITS} | GLM v2 AUC: {fold_auc:.5f} | Time: {time.time() - f_start:.1f}s ---")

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
    np.savez(
        OUTPUT_DIR / "glm_v2_logits_cache.npz",
        oof_logit=oof_logits,
        test_logits_folds=test_logits_folds,
        **tr_logits_folds,
    )

    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub_df["is_fraud"] = test_preds
    sub_df.to_csv(SUB_DIR / f"{EXP_ID}.csv", index=False)
    print(f"Đã lưu {EXP_ID} OOF, Test, Logit Cache và Submission!")


if __name__ == "__main__":
    main()
