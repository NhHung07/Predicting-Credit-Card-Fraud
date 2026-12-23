"""Shared 5-fold LightGBM training utilities for member A experiments."""

import gc
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from shared.fe_digit_te import (
    BOOL_COLS,
    CAT_COLS,
    compute_fold_te_features as compute_fe_v1,
    prepare_base_and_keys as prepare_v1,
)
from shared.fe_v2 import compute_fold_features_v2 as compute_fe_v2, prepare_bundle_v2

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "A" / "outputs"
SUB_DIR = ROOT / "submissions"
N_SPLITS = 5

BASE_LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "n_jobs": -1,
    "verbose": -1,
}


def _save_and_report(exp_id: str, y_all, oof_preds, test_preds, fold_aucs, t0: float):
    overall_auc = roc_auc_score(y_all, oof_preds)
    print(
        f"[{exp_id}] Done in {(time.time() - t0) / 60:.2f} min | "
        f"Mean: {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f} | "
        f"OOF AUC: {overall_auc:.5f} | Folds: {[round(x, 5) for x in fold_aucs]}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / f"{exp_id}_oof.npy", oof_preds)
    np.save(OUTPUT_DIR / f"{exp_id}_test.npy", test_preds)

    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub_df["is_fraud"] = test_preds
    sub_path = SUB_DIR / f"{exp_id}.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved OOF, test predictions, and {sub_path}")


def _concat_parts(base_df, idx, blocks):
    parts = [base_df.iloc[idx].reset_index(drop=True)]
    parts.extend(pd.DataFrame(np.hstack(arrays), columns=cols) for arrays, cols in blocks)
    return pd.concat(parts, axis=1)


def _build_fold_data(feature_set: str, fold: int, bundles: dict):
    fe1 = compute_fe_v1(bundles["v1"], fold) if feature_set in ("v1", "hybrid") else None
    fe2 = compute_fe_v2(bundles["v2"], fold) if feature_set in ("v2", "hybrid") else None
    ref = fe2 if fe2 is not None else fe1
    tr_idx, va_idx, te_idx = ref["tr_idx"], ref["va_idx"], ref["te_idx"]

    def make_blocks(split: str):
        blocks = []
        if fe1 is not None:
            prefix = "v1_" if feature_set == "hybrid" else ""
            cols = [f"{prefix}{c}" for c in fe1["te_names"] + fe1["freq_names"]]
            blocks.append(([fe1[f"X_te_{split}"], fe1[f"F_{split}"]], cols))
        if fe2 is not None:
            cols = fe2["rel_names"] + fe2["te_names"] + fe2["freq_names"]
            blocks.append(([fe2[f"rel_{split}"], fe2[f"X_te_{split}"], fe2[f"F_{split}"]], cols))
        return blocks

    base_df = bundles["base_df"]
    X_tr = _concat_parts(base_df, tr_idx, make_blocks("tr"))
    X_va = _concat_parts(base_df, va_idx, make_blocks("va"))
    X_te = _concat_parts(base_df, te_idx, make_blocks("te"))
    del fe1, fe2
    gc.collect()
    return X_tr, X_va, X_te, tr_idx, va_idx


def train_cv_raw(exp_id: str, params: dict, num_boost_round: int = 2500, early_stopping: int = 50):
    """5-fold LightGBM on the 24 raw features."""
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    train_df["fold"] = pd.read_csv(DATA_DIR / "folds.csv")["fold"]

    for df in (train_df, test_df):
        for c in CAT_COLS:
            df[c] = df[c].astype("category")
        for c in BOOL_COLS:
            df[c] = df[c].astype(int)

    features = [c for c in train_df.columns if c not in ("id", "is_fraud", "fold")]
    y_all = train_df["is_fraud"].values
    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    fold_aucs = []
    lgb_params = {**BASE_LGB_PARAMS, **params}

    for fold in range(N_SPLITS):
        f_start = time.time()
        tr_mask = train_df["fold"] != fold
        va_mask = train_df["fold"] == fold

        dtrain = lgb.Dataset(train_df.loc[tr_mask, features], label=y_all[tr_mask])
        dval = lgb.Dataset(train_df.loc[va_mask, features], label=y_all[va_mask], reference=dtrain)

        model = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping, verbose=False)],
        )

        val_prob = model.predict(train_df.loc[va_mask, features])
        oof_preds[va_mask] = val_prob
        test_preds += model.predict(test_df[features]) / N_SPLITS
        fold_auc = roc_auc_score(y_all[va_mask], val_prob)
        fold_aucs.append(fold_auc)
        print(
            f"Fold {fold + 1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"Best Iter: {model.best_iteration} | Time: {time.time() - f_start:.1f}s"
        )

    _save_and_report(exp_id, y_all, oof_preds, test_preds, fold_aucs, t0)


def train_cv_fe(
    exp_id: str,
    feature_set: str,
    params: dict,
    seeds: list[int],
    num_boost_round: int = 5000,
    early_stopping: int = 150,
    glm_cache_name: str | None = None,
):
    """5-fold LightGBM on engineered features ('v1', 'v2', or 'hybrid'), optionally GLM-residual."""
    t0 = time.time()
    glm_cache = np.load(ROOT / "C" / "outputs" / glm_cache_name) if glm_cache_name else None

    bundles = {}
    if feature_set in ("v1", "hybrid"):
        bundles["v1"] = prepare_v1(DATA_DIR)
    if feature_set in ("v2", "hybrid"):
        bundles["v2"] = prepare_bundle_v2(DATA_DIR)
    primary = bundles["v2"] if "v2" in bundles else bundles["v1"]
    bundles["base_df"] = primary["base_df"]

    n_train = primary["n_train"]
    y_all = primary["y_all"]
    n_test = len(bundles["base_df"]) - n_train
    ds_params = {"max_bin": params["max_bin"]} if "max_bin" in params else None

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []
    use_raw = glm_cache is not None

    for fold in range(N_SPLITS):
        f_start = time.time()
        X_tr, X_va, X_te, tr_idx, va_idx = _build_fold_data(feature_set, fold, bundles)
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        if use_raw:
            tr_init = glm_cache[f"tr_logit_f{fold}"]
            va_init = glm_cache["oof_logit"][va_idx]
            te_init = glm_cache["test_logits_folds"][fold]
        else:
            tr_init = va_init = te_init = None

        dtrain = lgb.Dataset(
            X_tr, label=y_tr, init_score=tr_init, params=ds_params, free_raw_data=True
        ).construct()
        dval = lgb.Dataset(
            X_va, label=y_va, init_score=va_init, reference=dtrain, params=ds_params, free_raw_data=True
        ).construct()
        del X_tr
        gc.collect()

        val_sum = np.zeros(len(va_idx), dtype=np.float64)
        test_sum = np.zeros(n_test, dtype=np.float64)
        best_iters = []

        for seed in seeds:
            model = lgb.train(
                {**BASE_LGB_PARAMS, **params, "seed": seed},
                dtrain,
                num_boost_round=num_boost_round,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(stopping_rounds=early_stopping, verbose=False)],
            )
            val_sum += model.predict(X_va, raw_score=use_raw) / len(seeds)
            test_sum += model.predict(X_te, raw_score=use_raw) / len(seeds)
            best_iters.append(model.best_iteration)
            del model

        val_prob = expit(va_init + val_sum) if use_raw else val_sum
        oof_preds[va_idx] = val_prob
        test_preds += (expit(te_init + test_sum) if use_raw else test_sum) / N_SPLITS

        fold_auc = roc_auc_score(y_va, val_prob)
        fold_aucs.append(fold_auc)
        print(
            f"Fold {fold + 1}/{N_SPLITS} | AUC: {fold_auc:.5f} | "
            f"Best Iters: {best_iters} | Time: {time.time() - f_start:.1f}s",
            flush=True,
        )

        del X_va, X_te, dtrain, dval
        gc.collect()

    _save_and_report(exp_id, y_all, oof_preds, test_preds, fold_aucs, t0)
