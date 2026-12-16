#!/usr/bin/env python3
"""
Thí nghiệm: Pure ML + Tabular DL Meta-Ensemble & Context-Aware Stacking Pipeline (v4)
Thành viên: C (Phạm Hồng Nam) & Nhóm
Mã thí nghiệm: ens_c_v4
Họ mô hình: 100% Pure ML & Tabular Deep Learning (0% LLM).

Kết hợp toàn bộ hệ sinh thái mô hình nội bộ (bao gồm họ cũ fe_digit_te và họ nâng cấp fe_v2 + PyTabKit DL):
  1. Caruana Greedy Hill-Climbing (Probit-Rank, 80 steps)
  2. Non-Negative Ridge trên Probit-Rank (Nested-CV)
  3. L2 Logistic Meta-Stacker trên Probit-Rank + Logits (Nested-CV)
  4. Context-Aware Shallow Meta-GBDT trên [Probit-Rank, Độ lệch chuẩn giữa các họ, Spread + 8 biến ngữ cảnh chính]
  5. Meta-Blend tối ưu giữa các chiến lược (Nested-CV)
"""

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
EXP_ID = "ens_c_v4"
SEED = 42

DATA_DIR = ROOT / "data"
OUTPUT_A = ROOT / "A" / "outputs"
OUTPUT_B = ROOT / "B" / "outputs"
OUTPUT_C = ROOT / "C" / "outputs"
SUB_DIR = ROOT / "submissions"
OUTPUT_C.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def calibrate_prior_shift(probs: np.ndarray, target_prior: float) -> np.ndarray:
    logits = to_logit(probs)
    b = brentq(lambda x: float(expit(logits + x).mean()) - target_prior, -12.0, 12.0)
    return expit(logits + b)


def fit_nonneg_bce_weights(Z_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float = 1e-4):
    """Fit non-negative simplex weights minimizing regularized BCE; return (w, a, b)."""
    n_m = Z_tr.shape[1]

    def loss_and_grad(params):
        a, b = params[0], params[1]
        u = np.maximum(params[2:], 0.0)
        s = u.sum() + 1e-12
        w = u / s
        Zw = Z_tr @ w
        z = a * Zw + b
        p = expit(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y_tr * z) + l2_reg * np.sum(w ** 2))
        diff = (p - y_tr) / len(y_tr)
        da = float(diff @ Zw)
        db = float(diff.sum())
        grad_w = a * (Z_tr.T @ diff) + 2.0 * l2_reg * w
        du = (grad_w - float(grad_w @ w)) / s
        return loss, np.concatenate([[da, db], du])

    p0 = np.concatenate([[1.0, -4.0], np.ones(n_m) / n_m])
    bounds = [(0.2, 3.0), (-10.0, 0.0)] + [(0.0, 1.0)] * n_m
    res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 150, "ftol": 1e-9})
    w = np.maximum(res.x[2:], 0.0)
    return w / (w.sum() + 1e-12), float(res.x[0]), float(res.x[1])


def fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_true) - n_pos
    ranks = np.arange(1, len(y_true) + 1, dtype=np.float64)
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def hill_climb_weights(X: np.ndarray, y: np.ndarray, n_steps: int = 35) -> np.ndarray:
    n_models = X.shape[1]
    aucs = [fast_auc(y, X[:, j]) for j in range(n_models)]
    best_idx = int(np.argmax(aucs))
    counts = np.zeros(n_models, dtype=np.float64)
    counts[best_idx] = 1.0
    curr_sum = X[:, best_idx].copy()

    for step in range(2, n_steps + 1):
        best_step_auc = -1.0
        best_j = 0
        for j in range(n_models):
            cand = (curr_sum + X[:, j]) / step
            a = fast_auc(y, cand)
            if a > best_step_auc:
                best_step_auc = a
                best_j = j
        curr_sum += X[:, best_j]
        counts[best_j] += 1.0

    return counts / counts.sum()


def main():
    print(f"=== [START] Pipeline Meta-Ensemble & Stacking v4 ({EXP_ID}) ===")
    t0 = time.time()

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
    folds = pd.read_csv(DATA_DIR / "folds.csv")["fold"].values
    y_true = train_df["is_fraud"].values
    n_splits = len(np.unique(folds))
    nt = len(sub_df)

    candidate_specs = [
        ("glm_c_v1", OUTPUT_C / "glm_c_v1_oof.npy", OUTPUT_C / "glm_c_v1_test.npy", "Digit-TE GLM v1 [ML]"),
        ("lgbm_a_v3", OUTPUT_A / "lgbm_a_v3_oof.npy", OUTPUT_A / "lgbm_a_v3_test.npy", "GLM-Boosted LGBM v3 [ML]"),
        ("lgbm_a_v4", OUTPUT_A / "lgbm_a_v4_oof.npy", OUTPUT_A / "lgbm_a_v4_test.npy", "Standalone Digit-TE LGBM v4 [ML]"),
        ("xgb_b_v2", OUTPUT_B / "xgb_b_v2_oof.npy", OUTPUT_B / "xgb_b_v2_test.npy", "GLM-Boosted XGB v2 [ML]"),
        ("xgb_b_v3", OUTPUT_B / "xgb_b_v3_oof.npy", OUTPUT_B / "xgb_b_v3_test.npy", "Standalone Digit-TE XGB v3 [ML]"),
        ("cat_c_v2", OUTPUT_C / "cat_c_v2_oof.npy", OUTPUT_C / "cat_c_v2_test.npy", "GLM-Boosted CatBoost v2 [ML]"),
        ("mlp_c_v2", OUTPUT_C / "mlp_c_v2_oof.npy", OUTPUT_C / "mlp_c_v2_test.npy", "Periodic TabResNet v2 [DL]"),
        # Upgraded fe_v2 + PyTabKit DL + Multi-Seed models
        ("glm_c_v2", OUTPUT_C / "glm_c_v2_oof.npy", OUTPUT_C / "glm_c_v2_test.npy", "Spline + Curated TE GLM v2 [ML]"),
        ("glm_c_v3", OUTPUT_C / "glm_c_v3_oof.npy", OUTPUT_C / "glm_c_v3_test.npy", "Hybrid v1+v2 Spline GLM v3 [ML]"),
        ("lgbm_a_v5", OUTPUT_A / "lgbm_a_v5_oof.npy", OUTPUT_A / "lgbm_a_v5_test.npy", "Multi-Seed Residual LGBM v5 [ML]"),
        ("lgbm_a_v6", OUTPUT_A / "lgbm_a_v6_oof.npy", OUTPUT_A / "lgbm_a_v6_test.npy", "ExtraTrees Fine-Bin LGBM v6 [ML]"),
        ("lgbm_a_v7", OUTPUT_A / "lgbm_a_v7_oof.npy", OUTPUT_A / "lgbm_a_v7_test.npy", "Shallow 4-Leaf Residual LGBM v7 [ML]"),
        ("lgbm_a_v8", OUTPUT_A / "lgbm_a_v8_oof.npy", OUTPUT_A / "lgbm_a_v8_test.npy", "Standalone Fine-Bin LGBM v8 [ML]"),
        ("lgbm_a_v9", OUTPUT_A / "lgbm_a_v9_oof.npy", OUTPUT_A / "lgbm_a_v9_test.npy", "Hybrid v1+v2 Standalone LGBM v9 [ML]"),
        ("lgbm_a_v10", OUTPUT_A / "lgbm_a_v10_oof.npy", OUTPUT_A / "lgbm_a_v10_test.npy", "Hybrid v1+v2 Residual LGBM v10 [ML]"),
        ("xgb_b_v4", OUTPUT_B / "xgb_b_v4_oof.npy", OUTPUT_B / "xgb_b_v4_test.npy", "Multi-Seed Residual XGB v4 [ML]"),
        ("xgb_b_v5", OUTPUT_B / "xgb_b_v5_oof.npy", OUTPUT_B / "xgb_b_v5_test.npy", "Standalone Multi-Seed XGB v5 [ML]"),
        ("xgb_b_v6", OUTPUT_B / "xgb_b_v6_oof.npy", OUTPUT_B / "xgb_b_v6_test.npy", "Hybrid v1+v2 Residual XGB v6 [ML]"),
        ("cat_c_v3", OUTPUT_C / "cat_c_v3_oof.npy", OUTPUT_C / "cat_c_v3_test.npy", "Multi-Seed Residual CatBoost v3 [ML]"),
        ("cat_c_v4", OUTPUT_C / "cat_c_v4_oof.npy", OUTPUT_C / "cat_c_v4_test.npy", "Hybrid v1+v2 Residual CatBoost v4 [ML]"),
        ("mlp_c_v3", OUTPUT_C / "mlp_c_v3_oof.npy", OUTPUT_C / "mlp_c_v3_test.npy", "Multi-Seed DCNv2 Periodic ResNet [DL]"),
        ("realmlp_c_v1", OUTPUT_C / "realmlp_c_v1_oof.npy", OUTPUT_C / "realmlp_c_v1_test.npy", "PyTabKit RealMLP PLR [DL]"),
        ("realmlp_c_v2", OUTPUT_C / "realmlp_c_v2_oof.npy", OUTPUT_C / "realmlp_c_v2_test.npy", "Wide No-LS Mish RealMLP v2 [DL]"),
        ("tabm_c_v1", OUTPUT_C / "tabm_c_v1_oof.npy", OUTPUT_C / "tabm_c_v1_test.npy", "PyTabKit TabM BatchEnsemble [DL]"),
        ("mlp_plr_c_v1", OUTPUT_C / "mlp_plr_c_v1_oof.npy", OUTPUT_C / "mlp_plr_c_v1_test.npy", "PyTabKit MLP-PLR [DL]"),
    ]

    names, oofs, tests = [], [], []
    print("\n" + "=" * 82)
    print(f"{'Model ID':<14} | {'Architecture':<42} | {'OOF AUC':<8} | {'Mean Fold':<9}")
    print("-" * 82)
    for name, oof_p, test_p, desc in candidate_specs:
        if not (oof_p.exists() and test_p.exists()):
            continue
        oof_arr = np.load(oof_p)
        test_arr = np.load(test_p)
        assert not np.isnan(oof_arr).any() and not np.isnan(test_arr).any(), f"NaN in {name}"
        names.append(name)
        oofs.append(oof_arr)
        tests.append(test_arr)
        oof_auc = roc_auc_score(y_true, oof_arr)
        f_mean = float(np.mean([roc_auc_score(y_true[folds == f], oof_arr[folds == f]) for f in range(n_splits)]))
        print(f"{name:<14} | {desc:<42} | {oof_auc:.5f}  | {f_mean:.5f}")
    print("=" * 82)

    M_oof_logit = np.column_stack([to_logit(o) for o in oofs])
    M_test_logit = np.column_stack([to_logit(t) for t in tests])

    M_oof_probit = np.zeros_like(M_oof_logit)
    for f in range(n_splits):
        m = folds == f
        nf = m.sum()
        for j in range(len(names)):
            r = rankdata(oofs[j][m]) / (nf + 1.0)
            M_oof_probit[m, j] = norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6))

    M_test_probit = np.column_stack(
        [norm.ppf(np.clip(rankdata(t) / (nt + 1.0), 1e-6, 1.0 - 1e-6)) for t in tests]
    )

    # 1. Nested-CV Hill-Climbing trên Probit-Rank
    oof_hc_p = np.zeros(len(y_true), dtype=np.float64)
    test_hc_p = np.zeros(nt, dtype=np.float64)
    ws_hc_p = []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        w = hill_climb_weights(M_oof_probit[tr], y_true[tr], n_steps=35)
        ws_hc_p.append(w)
        oof_hc_p[va] = norm.cdf(M_oof_probit[va] @ w)
        test_hc_p += norm.cdf(M_test_probit @ w) / n_splits

    # 2. Nested-CV Non-Negative Ridge trên Probit-Rank
    oof_ridge = np.zeros(len(y_true), dtype=np.float64)
    test_ridge = np.zeros(nt, dtype=np.float64)
    ws_ridge = []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        rg = Ridge(alpha=200.0, positive=True, random_state=SEED)
        rg.fit(M_oof_probit[tr], y_true[tr])
        w = rg.coef_ / rg.coef_.sum()
        ws_ridge.append(w)
        oof_ridge[va] = norm.cdf(M_oof_probit[va] @ w)
        test_ridge += norm.cdf(M_test_probit @ w) / n_splits

    # 2b. Nested-CV Non-Neg Probit BCE-Opt (analytic gradient)
    oof_bce = np.zeros(len(y_true), dtype=np.float64)
    test_bce = np.zeros(nt, dtype=np.float64)
    ws_bce, bce_ab = [], []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        w, a_b, b_b = fit_nonneg_bce_weights(M_oof_probit[tr], y_true[tr], l2_reg=1e-4)
        ws_bce.append(w)
        bce_ab.append((a_b, b_b))
        oof_bce[va] = norm.cdf(M_oof_probit[va] @ w)
        test_bce += norm.cdf(M_test_probit @ w) / n_splits

    # 2c. Nested-CV Non-Neg Hybrid (70% Probit-Rank + 30% Clipped Z-Logit) BCE-Opt
    oof_hyb = np.zeros(len(y_true), dtype=np.float64)
    test_hyb = np.zeros(nt, dtype=np.float64)
    ws_hyb = []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        prior_tr = float(y_true[tr].mean())
        sc_h = StandardScaler()
        Z_tr_l = np.clip(sc_h.fit_transform(M_oof_logit[tr]), -4.5, 4.5)
        Z_va_l = np.clip(sc_h.transform(M_oof_logit[va]), -4.5, 4.5)
        Z_te_l = np.clip(sc_h.transform(M_test_logit), -4.5, 4.5)
        H_tr = 0.70 * M_oof_probit[tr] + 0.30 * Z_tr_l
        H_va = 0.70 * M_oof_probit[va] + 0.30 * Z_va_l
        H_te = 0.70 * M_test_probit + 0.30 * Z_te_l
        w, a_h, b_h = fit_nonneg_bce_weights(H_tr, y_true[tr], l2_reg=1e-4)
        ws_hyb.append(w)
        oof_hyb[va] = calibrate_prior_shift(expit(a_h * (H_va @ w) + b_h), prior_tr)
        test_hyb += calibrate_prior_shift(expit(a_h * (H_te @ w) + b_h), prior_tr) / n_splits

    # 3. Nested-CV L2 Logistic Meta-Stacker trên Probit-Rank + Standardized Logits (calibrated per fold)
    oof_stack = np.zeros(len(y_true), dtype=np.float64)
    test_stack = np.zeros(nt, dtype=np.float64)
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        prior_tr = float(y_true[tr].mean())
        sc = StandardScaler()
        X_meta_tr = np.hstack([M_oof_probit[tr], sc.fit_transform(M_oof_logit[tr])])
        X_meta_va = np.hstack([M_oof_probit[va], sc.transform(M_oof_logit[va])])
        X_meta_te = np.hstack([M_test_probit, sc.transform(M_test_logit)])
        clf = LogisticRegression(C=0.02, max_iter=1000, random_state=SEED)
        clf.fit(X_meta_tr, y_true[tr])
        oof_stack[va] = calibrate_prior_shift(clf.predict_proba(X_meta_va)[:, 1], prior_tr)
        test_stack += calibrate_prior_shift(clf.predict_proba(X_meta_te)[:, 1], prior_tr) / n_splits

    # 4. Context-Aware Shallow Meta-GBDT (học trọng số phi tuyến theo từng phân khúc rủi ro)
    ctx_cols = ["merchant_risk_score", "velocity_score", "amount_usd", "customer_age", "cvv_retry_count", "is_new_merchant"]
    cat_ctx = ["merchant_category", "auth_method"]
    ctx_tr = train_df[ctx_cols].copy()
    ctx_te = test_df[ctx_cols].copy()
    for c in cat_ctx:
        codes_all = pd.factorize(pd.concat([train_df[c], test_df[c]], ignore_index=True))[0]
        ctx_tr[c] = codes_all[:len(train_df)]
        ctx_te[c] = codes_all[len(train_df):]

    oof_std = M_oof_probit.std(axis=1, keepdims=True)
    test_std = M_test_probit.std(axis=1, keepdims=True)
    oof_rng = (M_oof_probit.max(axis=1, keepdims=True) - M_oof_probit.min(axis=1, keepdims=True))
    test_rng = (M_test_probit.max(axis=1, keepdims=True) - M_test_probit.min(axis=1, keepdims=True))

    oof_gbdt_base = np.zeros(len(y_true), dtype=np.float64)
    for f in range(n_splits):
        va_m = folds == f
        oof_gbdt_base[va_m] = M_oof_probit[va_m] @ ws_bce[f]

    X_gbdt_oof = np.hstack([M_oof_probit, oof_std, oof_rng, ctx_tr.values.astype(np.float32)])
    X_gbdt_test = np.hstack([M_test_probit, test_std, test_rng, ctx_te.values.astype(np.float32)])
    oof_mgb = np.zeros(len(y_true), dtype=np.float64)
    test_mgb = np.zeros(nt, dtype=np.float64)
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        tr_idx = np.where(tr)[0]
        va_idx = np.where(va)[0]
        w_f = ws_bce[f]
        a_b, b_b = bce_ab[f]
        init_tr = a_b * (M_oof_probit[tr] @ w_f) + b_b
        init_va = a_b * (M_oof_probit[va] @ w_f) + b_b
        init_te = a_b * (M_test_probit @ w_f) + b_b

        sub_va_pos = np.arange(0, len(tr_idx), 10)
        sub_tr_pos = np.setdiff1d(np.arange(len(tr_idx)), sub_va_pos)
        dtrain_m = lgb.Dataset(X_gbdt_oof[tr_idx[sub_tr_pos]], label=y_true[tr_idx[sub_tr_pos]], init_score=init_tr[sub_tr_pos], free_raw_data=True)
        dval_m = lgb.Dataset(X_gbdt_oof[tr_idx[sub_va_pos]], label=y_true[tr_idx[sub_va_pos]], init_score=init_tr[sub_va_pos], reference=dtrain_m, free_raw_data=True)
        mgb = lgb.train(
            {
                "objective": "binary", "metric": "auc", "learning_rate": 0.01, "num_leaves": 4,
                "min_child_samples": 800, "bagging_fraction": 0.8, "bagging_freq": 1,
                "feature_fraction": 0.6, "lambda_l2": 80.0, "seed": SEED + f, "n_jobs": -1, "verbose": -1,
            },
            dtrain_m, num_boost_round=600, valid_sets=[dval_m],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_mgb[va_idx] = expit(init_va + mgb.predict(X_gbdt_oof[va_idx], raw_score=True))
        test_mgb += expit(init_te + mgb.predict(X_gbdt_test, raw_score=True)) / n_splits

    # 5. Super-Blend trong không gian Probit (HC + Probit BCE + Hybrid BCE + Meta-Logistic + Context Meta-GBDT)
    def pb_oof(arr):
        out = np.zeros_like(arr, dtype=np.float64)
        for f in range(n_splits):
            m = folds == f
            out[m] = norm.ppf(np.clip(rankdata(arr[m]) / (m.sum() + 1.0), 1e-6, 1.0 - 1e-6))
        return out

    def pb_test(arr):
        return norm.ppf(np.clip(rankdata(arr) / (nt + 1.0), 1e-6, 1.0 - 1e-6))

    oof_hyb_aligned = norm.cdf(pb_oof(oof_hyb))
    oof_stack_aligned = norm.cdf(pb_oof(oof_stack))
    oof_mgb_aligned = norm.cdf(pb_oof(oof_mgb))

    meta_pb_oof = np.column_stack([pb_oof(oof_hc_p), pb_oof(oof_bce), pb_oof(oof_hyb), pb_oof(oof_stack), pb_oof(oof_mgb)])
    meta_pb_test = np.column_stack([pb_test(test_hc_p), pb_test(test_bce), pb_test(test_hyb), pb_test(test_stack), pb_test(test_mgb)])
    oof_super = np.zeros(len(y_true), dtype=np.float64)
    test_super = np.zeros(nt, dtype=np.float64)
    ws_super = []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        w_s, _, _ = fit_nonneg_bce_weights(meta_pb_oof[tr], y_true[tr], l2_reg=1e-3)
        ws_super.append(w_s)
        oof_super[va] = norm.cdf(meta_pb_oof[va] @ w_s)
        test_super += norm.cdf(meta_pb_test @ w_s) / n_splits

    # 6. Diversity-Balanced Hedge (tối thiểu 35% Neural DL + GLM tuyến tính để chống Private LB shift)
    dl_idx = [i for i, n in enumerate(names) if any(k in n for k in ("mlp", "realmlp", "tabm"))]
    lin_idx = [i for i, n in enumerate(names) if "glm" in n]
    gbdt_idx = [i for i in range(len(names)) if i not in dl_idx and i not in lin_idx]
    oof_bal = np.zeros(len(y_true), dtype=np.float64)
    test_bal = np.zeros(nt, dtype=np.float64)
    ws_bal = []
    for f in range(n_splits):
        tr, va = folds != f, folds == f
        w_dl, _, _ = fit_nonneg_bce_weights(M_oof_probit[tr][:, dl_idx], y_true[tr], l2_reg=2e-4)
        w_lin, _, _ = fit_nonneg_bce_weights(M_oof_probit[tr][:, lin_idx], y_true[tr], l2_reg=2e-4)
        w_tr, _, _ = fit_nonneg_bce_weights(M_oof_probit[tr][:, gbdt_idx], y_true[tr], l2_reg=2e-4)
        w_full = np.zeros(len(names), dtype=np.float64)
        w_full[gbdt_idx] = 0.62 * w_tr
        w_full[dl_idx] = 0.32 * w_dl
        w_full[lin_idx] = 0.06 * w_lin
        ws_bal.append(w_full)
        oof_bal[va] = norm.cdf(M_oof_probit[va] @ w_full)
        test_bal += norm.cdf(M_test_probit @ w_full) / n_splits

    candidates = {
        "Hill-Climb Probit-Rank": (oof_hc_p, test_hc_p, ws_hc_p),
        "Non-Neg Probit BCE-Opt": (oof_bce, test_bce, ws_bce),
        "Non-Neg Hybrid BCE-Opt": (oof_hyb_aligned, test_hyb, ws_hyb),
        "Non-Neg Ridge Probit": (oof_ridge, test_ridge, ws_ridge),
        "Meta-Logistic Probit+Logit": (oof_stack_aligned, test_stack, None),
        "Context-Aware Residual Meta-GBDT": (oof_mgb_aligned, test_mgb, None),
        "Super-Blend (Nested-CV L2 Meta)": (oof_super, test_super, None),
        "Balanced-Diverse (62%GBDT/32%DL/6%GLM)": (oof_bal, test_bal, ws_bal),
    }

    print("\n=== Kết quả Nested-CV các chiến lược Meta-Ensemble v4 ===")
    results = {}
    for cname, (oof_c, test_c, ws_c) in candidates.items():
        auc_c = roc_auc_score(y_true, oof_c)
        f_aucs = [roc_auc_score(y_true[folds == f], oof_c[folds == f]) for f in range(n_splits)]
        mf_c = float(np.mean(f_aucs))
        std_c = float(np.std(f_aucs))
        results[cname] = (auc_c, mf_c, std_c, oof_c, test_c)
        print(f"  * {cname:<38}: OOF AUC = {auc_c:.5f} | Mean Fold = {mf_c:.5f} +/- {std_c:.5f}")
        if ws_c is not None:
            avg_w = {k: round(float(v), 4) for k, v in zip(names, np.mean(ws_c, axis=0)) if v > 0.001}
            print(f"      Trọng số TB: {avg_w}")
    print(f"      Super-Blend Meta Weights: {[round(float(x), 3) for x in np.mean(ws_super, axis=0)]}")

    best_name = max(results.keys(), key=lambda k: results[k][0])
    best_oof_auc, best_mf_auc, best_std, final_oof, final_test = results[best_name]

    print("\n" + "=" * 72)
    print(f"PHƯƠNG PHÁP ENSEMBLE TỐI ƯU NHẤT: {best_name}")
    print(f">> OVERALL OOF AUC: {best_oof_auc:.5f} | Mean Fold: {best_mf_auc:.5f} +/- {best_std:.5f} <<")
    print("=" * 72)

    np.save(OUTPUT_C / f"{EXP_ID}_oof.npy", final_oof)
    np.save(OUTPUT_C / f"{EXP_ID}_test.npy", final_test)
    np.save(OUTPUT_C / f"{EXP_ID}_balanced_oof.npy", oof_bal)
    np.save(OUTPUT_C / f"{EXP_ID}_balanced_test.npy", test_bal)

    sub_df["is_fraud"] = final_test
    sub_file = SUB_DIR / f"{EXP_ID}.csv"
    sub_df.to_csv(sub_file, index=False)

    sub_bal = sub_df.copy()
    sub_bal["is_fraud"] = test_bal
    sub_bal_file = SUB_DIR / f"{EXP_ID}_balanced.csv"
    sub_bal.to_csv(sub_bal_file, index=False)
    print(f"Đã lưu OOF, Test và 2 Submission: {sub_file}, {sub_bal_file} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
