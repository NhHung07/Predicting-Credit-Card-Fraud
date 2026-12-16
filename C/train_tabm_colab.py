#!/usr/bin/env python3
"""
Thí nghiệm: PyTabKit TabM (ICLR 2025 BatchEnsemble k=24, Full Neural View) trên Colab T4 GPU
Thành viên: C (Phạm Hồng Nam)
Mã thí nghiệm: tabm_c_v1
Họ mô hình: 100% Pure Tabular Deep Learning (0% LLM).
Dùng Full Neural View (include_pairs=False: 134 uni TE + group-relative + digit/freq)
với num_emb_type="none" và tabm_k=24 (24 sub-models song song trong BatchEnsemble).
Kiểm chứng Fold 0 đạt 0.94919 (vượt RealMLP 1-seed và DCN-ResNet 2-seed).
"""

import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from pytabkit import TabM_D_Classifier

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "data").exists() else _HERE.parent
sys.path.append(str(ROOT))
from shared.fe_v2 import CAT_COLS, compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "tabm_c_v1"
SEED = 42
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = (ROOT / "C" / "outputs") if (ROOT / "C").exists() else (ROOT / "outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calibrate_prior_shift(probs: np.ndarray, target_prior: float) -> np.ndarray:
    logits = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
    b = brentq(lambda x: float(expit(logits + x).mean()) - target_prior, -5.0, 5.0)
    return expit(logits + b)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (TabM-mini k=24 Full Neural View 5-Fold) ===")
    t0 = time.time()

    bundle = prepare_bundle_v2(DATA_DIR)
    n_train = bundle["n_train"]
    y_all = bundle["y_all"].astype(np.int64)
    base_df = bundle["base_df"]
    n_test = len(base_df) - n_train

    cat_cols_dl = CAT_COLS + [
        "customer_age", "cvv_retry_count", "prior_disputes",
        "txn_count_last_24h", "day_of_week", "time_of_day_hour", "bool_bitmask",
    ]

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe = compute_fold_features_v2(bundle, fold, include_pairs=False, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe["tr_idx"], fe["va_idx"], fe["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        prior_tr = float(y_tr.mean())
        extra_cols = fe["rel_names"] + fe["te_names"] + fe["freq_names"]

        def build_df(idx, rel_arr, te_arr, f_arr):
            d = base_df.iloc[idx].reset_index(drop=True).copy()
            d["bool_bitmask"] = bundle["uni_keys"]["bool_bitmask"][idx].astype(str)
            for c in cat_cols_dl:
                d[c] = d[c].astype(str)
            ex = pd.DataFrame(np.hstack([rel_arr, te_arr, f_arr]), columns=extra_cols)
            return pd.concat([d, ex], axis=1)

        X_tr = build_df(tr_idx, fe["rel_tr"], fe["X_te_tr"], fe["F_tr"])
        X_va = build_df(va_idx, fe["rel_va"], fe["X_te_va"], fe["F_va"])
        X_te = build_df(te_idx, fe["rel_te"], fe["X_te_te"], fe["F_te"])
        del fe
        gc.collect()

        model = TabM_D_Classifier(
            device="cuda",
            random_state=SEED + fold,
            arch_type="tabm-mini",
            tabm_k=24,
            num_emb_type="none",
            d_block=320,
            n_blocks=3,
            n_epochs=25,
            patience=6,
            batch_size=4096,
            allow_amp=True,
            val_metric_name="1-auc_ovr",
            verbosity=0,
        )
        model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, cat_col_names=cat_cols_dl)
        p_va = calibrate_prior_shift(model.predict_proba(X_va)[:, 1], prior_tr)
        p_te = calibrate_prior_shift(model.predict_proba(X_te)[:, 1], prior_tr)

        oof_preds[va_idx] = p_va
        test_preds += p_te / N_SPLITS
        fold_auc = roc_auc_score(y_va, p_va)
        fold_aucs.append(fold_auc)
        print(
            f"--- Fold {fold+1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"mean_p={p_va.mean():.5f} | Time: {time.time() - f_start:.1f}s ---",
            flush=True,
        )

        del model, X_tr, X_va, X_te
        torch.cuda.empty_cache()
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


if __name__ == "__main__":
    main()
