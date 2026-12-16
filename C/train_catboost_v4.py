#!/usr/bin/env python3
"""
Thí nghiệm: CatBoost v4 - Hybrid fe_v1+fe_v2 GLM-v1 Residual Oblivious Trees GPU
Thành viên: C (Phạm Hồng Nam)
Mã thí nghiệm: cat_c_v4
"""

import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "data").exists() else _HERE.parent
sys.path.append(str(ROOT))
from shared.fe_digit_te import compute_fold_te_features as compute_fe_v1, prepare_base_and_keys as prepare_v1
from shared.fe_v2 import CAT_COLS, compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "cat_c_v4"
SEEDS = [42, 2026]
N_SPLITS = 5

DATA_DIR = ROOT / "data"
OUTPUT_DIR = (ROOT / "C" / "outputs") if (ROOT / "C").exists() else (ROOT / "outputs")
GLM_CACHE_PATH = OUTPUT_DIR / "glm_logits_cache.npz"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Hybrid fe_v1+fe_v2 GLM-v1 Residual CatBoost GPU) ===")
    t0 = time.time()

    glm_cache = np.load(GLM_CACHE_PATH)
    oof_glm_logit = glm_cache["oof_logit"]
    test_glm_logits = glm_cache["test_logits_folds"]

    b1 = prepare_v1(DATA_DIR)
    b2 = prepare_bundle_v2(DATA_DIR)
    n_train = b2["n_train"]
    y_all = b2["y_all"]
    base_df = b2["base_df"].copy()
    for c in CAT_COLS:
        base_df[c] = base_df[c].cat.codes.astype(np.int32)
    base_vals = base_df.values.astype(np.float32)
    n_test = len(base_df) - n_train
    del base_df
    gc.collect()

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe1 = compute_fe_v1(b1, fold)
        fe2 = compute_fold_features_v2(b2, fold, include_pairs=True, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe2["tr_idx"], fe2["va_idx"], fe2["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        X_tr = np.hstack([base_vals[tr_idx], fe1["X_te_tr"], fe1["F_tr"], fe2["rel_tr"], fe2["X_te_tr"], fe2["F_tr"]]).astype(np.float32)
        X_va = np.hstack([base_vals[va_idx], fe1["X_te_va"], fe1["F_va"], fe2["rel_va"], fe2["X_te_va"], fe2["F_va"]]).astype(np.float32)
        X_te = np.hstack([base_vals[te_idx], fe1["X_te_te"], fe1["F_te"], fe2["rel_te"], fe2["X_te_te"], fe2["F_te"]]).astype(np.float32)
        del fe1, fe2
        gc.collect()

        tr_init = glm_cache[f"tr_logit_f{fold}"]
        va_init = oof_glm_logit[va_idx]
        te_init = test_glm_logits[fold]

        pool_tr = Pool(X_tr, y_tr, baseline=tr_init)
        pool_va = Pool(X_va, y_va, baseline=va_init)
        pool_te = Pool(X_te, baseline=te_init)
        del X_tr, X_va, X_te
        gc.collect()

        val_prob = np.zeros(len(va_idx), dtype=np.float64)
        test_prob_f = np.zeros(n_test, dtype=np.float64)
        best_iters = []

        for seed in SEEDS:
            cb_params = {
                "loss_function": "Logloss",
                "eval_metric": "AUC",
                "learning_rate": 0.03,
                "depth": 4,
                "l2_leaf_reg": 12.0,
                "border_count": 254,
                "iterations": 4500,
                "task_type": "GPU",
                "random_seed": seed,
                "early_stopping_rounds": 150,
                "verbose": False,
            }
            model = CatBoostClassifier(**cb_params)
            model.fit(pool_tr, eval_set=pool_va, verbose=False)
            val_prob += model.predict_proba(pool_va)[:, 1] / len(SEEDS)
            test_prob_f += model.predict_proba(pool_te)[:, 1] / len(SEEDS)
            best_iters.append(model.get_best_iteration())
            del model

        oof_preds[va_idx] = val_prob
        test_preds += test_prob_f / N_SPLITS
        fold_auc = roc_auc_score(y_va, val_prob)
        fold_aucs.append(fold_auc)
        print(
            f"--- Fold {fold+1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"Best Iters: {best_iters} | Time: {time.time() - f_start:.1f}s ---",
            flush=True,
        )

        del pool_tr, pool_va, pool_te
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
