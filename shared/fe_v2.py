#!/usr/bin/env python3
"""
Pipeline Feature Engineering v2 (Leak-Free Multi-View Digit + Group-Relative + Curated Pair/Triple TE).

Cải tiến so với shared/fe_digit_te.py:
1. Khắc phục lỗi mất bậc độ lớn ở first1/2/3 -> dùng sig1/sig2/sig3 bảo toàn bậc (log10 magnitude + mantissa).
2. Bổ sung đặc trưng tương đối theo nhóm (fold-train only):
   - amount_usd & merchant_risk_score chuẩn hóa theo merchant_category (diff, z-score, ratio median)
   - velocity_score & hours_since_last_txn chuẩn hóa theo txn_count_last_24h
   - amount_usd theo channel, account_balance_usd theo customer_age
3. Bổ sung đặc trưng tần suất cho tất cả biến float/chính & tỷ lệ rủi ro miền bài toán.
4. Hỗ trợ 2 view tách biệt để giữ độ đa dạng mô hình:
   - View Neural (include_pairs=False): Univariate TE + Group-Relative + Digit/Freq (tránh học vẹt cặp của GBDT).
   - View GLM/GBDT (include_pairs=True): Thêm 32 cặp tương tác chuẩn xác từ phân tích residual + 8 bộ ba rủi ro cao.
5. Dùng inner 10-fold StratifiedKFold (xoay vòng 3 seed) với smoothing thích nghi (m=15 cho đơn biến/cặp, m=25 cho bộ ba).
"""

import gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
FLOAT_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
INT_COLS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]

CURATED_PAIRS = [
    ("merchant_category", "auth_method"),
    ("merchant_category", "channel"),
    ("merchant_category", "device_type"),
    ("merchant_category", "cvv_retry_count"),
    ("merchant_category", "is_foreign_transaction"),
    ("merchant_category", "is_new_merchant"),
    ("merchant_category", "ip_country_mismatch"),
    ("merchant_category", "billing_shipping_mismatch"),
    ("merchant_category", "used_vpn"),
    ("merchant_category", "is_ai_generated_scam_attempt"),
    ("merchant_category", "prior_disputes"),
    ("merchant_category", "customer_age"),
    ("auth_method", "channel"),
    ("auth_method", "device_type"),
    ("auth_method", "cvv_retry_count"),
    ("auth_method", "is_new_merchant"),
    ("auth_method", "ip_country_mismatch"),
    ("auth_method", "is_ai_generated_scam_attempt"),
    ("channel", "device_type"),
    ("channel", "billing_shipping_mismatch"),
    ("card_type", "auth_method"),
    ("card_type", "channel"),
    ("card_type", "cvv_retry_count"),
    ("card_type", "is_foreign_transaction"),
    ("time_of_day_hour", "day_of_week"),
    ("used_vpn", "ip_country_mismatch"),
    ("used_vpn", "txn_count_last_24h"),
    ("ip_country_mismatch", "billing_shipping_mismatch"),
    ("cvv_retry_count", "prior_disputes"),
    ("cvv_retry_count", "txn_count_last_24h"),
    ("cvv_retry_count", "is_new_merchant"),
    ("prior_disputes", "ip_country_mismatch"),
    ("is_ai_generated_scam_attempt", "channel"),
]

CURATED_TRIPLES = [
    ("merchant_category", "auth_method", "cvv_retry_count"),
    ("merchant_category", "auth_method", "is_new_merchant"),
    ("merchant_category", "channel", "is_new_merchant"),
    ("merchant_category", "is_foreign_transaction", "ip_country_mismatch"),
    ("bool_bitmask", "merchant_category", "auth_method"),
    ("bool_bitmask", "cvv_retry_count", "is_new_merchant"),
    ("cvv_retry_count", "txn_count_last_24h", "is_new_merchant"),
    ("auth_method", "ip_country_mismatch", "billing_shipping_mismatch"),
]

GROUP_REL_SPECS = [
    ("amount_usd", "merchant_category"),
    ("amount_usd", "channel"),
    ("merchant_risk_score", "merchant_category"),
    ("velocity_score", "txn_count_last_24h"),
    ("hours_since_last_txn", "txn_count_last_24h"),
    ("account_balance_usd", "customer_age"),
]


def prepare_bundle_v2(data_dir: Path):
    """Đọc dữ liệu và chuẩn bị khung khóa TE + bảng cơ sở float32/int32 dùng chung cho 5 outer folds."""
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    folds_df = pd.read_csv(data_dir / "folds.csv")

    assert (train_df["id"].values == folds_df["id"].values).all(), "Thứ tự id trong folds.csv không khớp!"
    folds = folds_df["fold"].values.astype(np.int32)
    y_all = train_df["is_fraud"].values.astype(np.float32)

    n_train = len(train_df)
    full_df = pd.concat(
        [train_df.drop(columns=["id", "is_fraud"]), test_df.drop(columns=["id"])],
        axis=0,
        ignore_index=True,
    )
    del train_df, test_df, folds_df
    gc.collect()

    for c in BOOL_COLS:
        full_df[c] = full_df[c].astype(np.int8)

    uni_keys = {}
    for c in CAT_COLS:
        uni_keys[c] = pd.factorize(full_df[c])[0].astype(np.int32)
    for c in BOOL_COLS + INT_COLS:
        uni_keys[c] = full_df[c].values.astype(np.int32)

    extra_dict = {}
    for c in FLOAT_COLS:
        x = full_df[c].values.astype(np.float64)
        x100 = np.round(x * 100).astype(np.int64)
        x10 = np.round(x * 10).astype(np.int64)
        x_int = np.floor(x + 1e-9).astype(np.int64)

        uni_keys[f"{c}_exact"] = pd.factorize(x100)[0].astype(np.int32)
        uni_keys[f"{c}_10x"] = pd.factorize(x10)[0].astype(np.int32)
        uni_keys[f"{c}_int"] = pd.factorize(x_int)[0].astype(np.int32)
        uni_keys[f"{c}_div5"] = pd.factorize(x_int // 5)[0].astype(np.int32)
        uni_keys[f"{c}_div10"] = pd.factorize(x_int // 10)[0].astype(np.int32)
        uni_keys[f"{c}_div50"] = pd.factorize(x_int // 50)[0].astype(np.int32)
        uni_keys[f"{c}_div100"] = pd.factorize(x_int // 100)[0].astype(np.int32)
        uni_keys[f"{c}_div1000"] = pd.factorize(x_int // 1000)[0].astype(np.int32)
        uni_keys[f"{c}_cents"] = (x100 % 100).astype(np.int32)
        uni_keys[f"{c}_tenths"] = ((x100 // 10) % 10).astype(np.int32)
        uni_keys[f"{c}_hund"] = (x100 % 10).astype(np.int32)
        uni_keys[f"{c}_lastd"] = (x_int % 10).astype(np.int32)
        uni_keys[f"{c}_last2d"] = (x_int % 100).astype(np.int32)

        mag = np.floor(np.log10(np.maximum(x, 1e-4))).astype(np.int64)
        norm_mant = np.round(x / (10.0 ** mag) * 100.0).astype(np.int64)
        uni_keys[f"{c}_sig1"] = pd.factorize(mag * 10 + (norm_mant // 100))[0].astype(np.int32)
        uni_keys[f"{c}_sig2"] = pd.factorize(mag * 100 + (norm_mant // 10))[0].astype(np.int32)
        uni_keys[f"{c}_sig3"] = pd.factorize(mag * 1000 + norm_mant)[0].astype(np.int32)

        extra_dict[f"{c}_log1p"] = np.log1p(np.maximum(x, 0.0)).astype(np.float32)
        extra_dict[f"{c}_cents"] = (x100 % 100).astype(np.float32)
        extra_dict[f"{c}_tenths"] = ((x100 // 10) % 10).astype(np.float32)
        extra_dict[f"{c}_hund"] = (x100 % 10).astype(np.float32)
        extra_dict[f"{c}_lastd"] = (x_int % 10).astype(np.float32)
        extra_dict[f"{c}_is_1dec"] = ((x100 % 10) == 0).astype(np.float32)

    uni_keys["bool_bitmask"] = sum(uni_keys[c] << i for i, c in enumerate(BOOL_COLS)).astype(np.int32)
    uni_keys["risk_flags_count"] = sum(uni_keys[c] for c in BOOL_COLS).astype(np.int32)

    pair_keys = {}
    for c1, c2 in CURATED_PAIRS:
        n2 = int(uni_keys[c2].max()) + 1
        pair_keys[f"pair_{c1}_{c2}"] = pd.factorize(
            uni_keys[c1].astype(np.int64) * n2 + uni_keys[c2].astype(np.int64)
        )[0].astype(np.int32)

    triple_keys = {}
    for c1, c2, c3 in CURATED_TRIPLES:
        n2 = int(uni_keys[c2].max()) + 1
        n3 = int(uni_keys[c3].max()) + 1
        triple_keys[f"tri_{c1}_{c2}_{c3}"] = pd.factorize(
            (uni_keys[c1].astype(np.int64) * n2 + uni_keys[c2].astype(np.int64)) * n3
            + uni_keys[c3].astype(np.int64)
        )[0].astype(np.int32)

    extra_dict["risk_flags_count"] = uni_keys["risk_flags_count"].astype(np.float32)
    extra_dict["amount_to_balance"] = (
        full_df["amount_usd"].values / (full_df["account_balance_usd"].values + 1.0)
    ).astype(np.float32)
    extra_dict["merchant_x_velocity"] = (
        full_df["merchant_risk_score"].values * full_df["velocity_score"].values
    ).astype(np.float32)
    extra_dict["vel_per_txn"] = (
        full_df["velocity_score"].values / (full_df["txn_count_last_24h"].values + 0.5)
    ).astype(np.float32)
    extra_dict["vel_x_log_hours"] = (
        full_df["velocity_score"].values * np.log1p(np.maximum(full_df["hours_since_last_txn"].values, 0.0))
    ).astype(np.float32)
    extra_dict["cvv_x_mrs"] = (
        full_df["cvv_retry_count"].values * full_df["merchant_risk_score"].values
    ).astype(np.float32)
    extra_dict["cvv_x_vel"] = (
        full_df["cvv_retry_count"].values * full_df["velocity_score"].values
    ).astype(np.float32)
    extra_dict["hour_sin"] = np.sin(2.0 * np.pi * full_df["time_of_day_hour"].values / 24.0).astype(np.float32)
    extra_dict["hour_cos"] = np.cos(2.0 * np.pi * full_df["time_of_day_hour"].values / 24.0).astype(np.float32)

    base_df = full_df.copy()
    for c in CAT_COLS:
        base_df[c] = base_df[c].astype("category")
    for c in FLOAT_COLS:
        base_df[c] = base_df[c].astype(np.float32)
    for c in INT_COLS:
        base_df[c] = base_df[c].astype(np.int32)
    for k, v in extra_dict.items():
        base_df[k] = v

    raw_num_cols = FLOAT_COLS + INT_COLS + BOOL_COLS + list(extra_dict.keys())
    del full_df, extra_dict
    gc.collect()

    return {
        "n_train": n_train,
        "y_all": y_all,
        "folds": folds,
        "uni_keys": uni_keys,
        "pair_keys": pair_keys,
        "triple_keys": triple_keys,
        "base_df": base_df,
        "raw_num_cols": raw_num_cols,
    }


def _compute_group_rel_fold(base_df: pd.DataFrame, tr_idx: np.ndarray) -> pd.DataFrame:
    """Tính các đặc trưng tương đối theo nhóm chỉ dựa trên outer train fold (không rò rỉ)."""
    rel = {}
    for col, grp in GROUP_REL_SPECS:
        g_arr = base_df[grp].to_numpy()
        v_arr = base_df[col].to_numpy().astype(np.float32)
        tr_tmp = pd.DataFrame({"g": g_arr[tr_idx], "v": v_arr[tr_idx]})
        stats = tr_tmp.groupby("g", observed=False)["v"].agg(["mean", "std", "median"])
        g_series = pd.Series(g_arr)
        gm = g_series.map(stats["mean"]).astype(np.float32).fillna(float(stats["mean"].mean())).to_numpy()
        gs = g_series.map(stats["std"]).astype(np.float32).fillna(1.0).to_numpy() + 1e-4
        gmed = g_series.map(stats["median"]).astype(np.float32).fillna(float(stats["median"].median())).to_numpy()
        rel[f"{col}_diff_{grp}"] = v_arr - gm
        rel[f"{col}_z_{grp}"] = (v_arr - gm) / gs
        rel[f"{col}_ratio_{grp}"] = v_arr / (np.abs(gmed) + 1.0)
    return pd.DataFrame(rel, index=base_df.index)


def compute_fold_features_v2(
    bundle,
    fold: int,
    include_pairs: bool = True,
    n_inner_splits: int = 10,
    m_uni: float = 15.0,
    m_tri: float = 25.0,
):
    """
    Tính toàn bộ đặc trưng không rò rỉ cho một outer fold:
    - Group-relative stats (diff, z, ratio) từ outer train
    - Inner 10-fold TE logits (xoay 3 seed) & Frequency log1p counts
    Trả về tách biệt mảng cho tr, va, te.
    """
    n_train = bundle["n_train"]
    folds = bundle["folds"]
    y_all = bundle["y_all"]
    base_df = bundle["base_df"]

    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]
    te_idx = np.arange(n_train, len(base_df))
    y_tr = y_all[tr_idx]
    gm_full = float(y_tr.mean())

    rel_df = _compute_group_rel_fold(base_df, tr_idx)

    # Chuẩn bị 3 bộ inner split 10-fold để tránh đồng nhất nhiễu inner-fold giữa các cột TE
    split_sets = [
        list(StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=123 + s).split(np.zeros(len(y_tr)), y_tr))
        for s in range(3)
    ]

    key_items = list(bundle["uni_keys"].items())
    if include_pairs:
        key_items += list(bundle["pair_keys"].items()) + list(bundle["triple_keys"].items())

    n_te = len(key_items)
    X_te_tr = np.zeros((len(tr_idx), n_te), dtype=np.float32)
    X_te_va = np.zeros((len(va_idx), n_te), dtype=np.float32)
    X_te_te = np.zeros((len(te_idx), n_te), dtype=np.float32)

    freq_tr_list, freq_va_list, freq_te_list, freq_names = [], [], [], []
    te_names = []

    for i, (col, codes) in enumerate(key_items):
        te_names.append(f"te_{col}")
        c_tr = codes[tr_idx]
        c_va = codes[va_idx]
        c_te = codes[te_idx]
        n_cats = int(codes.max()) + 1
        m = m_tri if col.startswith("tri_") else m_uni

        splits = split_sets[i % 3]
        tr_p = np.zeros(len(y_tr), dtype=np.float32)
        for in_tr, in_va in splits:
            y_in = y_tr[in_tr]
            ci = c_tr[in_tr]
            gm = float(y_in.mean())
            cnt = np.bincount(ci, minlength=n_cats)
            pos = np.bincount(ci, weights=y_in, minlength=n_cats)
            tr_p[in_va] = ((pos + m * gm) / (cnt + m))[c_tr[in_va]]

        cnt_f = np.bincount(c_tr, minlength=n_cats)
        pos_f = np.bincount(c_tr, weights=y_tr, minlength=n_cats)
        te_map = (pos_f + m * gm_full) / (cnt_f + m)
        va_p = te_map[c_va]
        te_p = te_map[c_te]

        X_te_tr[:, i] = logit(np.clip(tr_p, 1e-5, 1.0 - 1e-5))
        X_te_va[:, i] = logit(np.clip(va_p, 1e-5, 1.0 - 1e-5))
        X_te_te[:, i] = logit(np.clip(te_p, 1e-5, 1.0 - 1e-5))

        if col.endswith("_exact") or col in ("customer_age", "bool_bitmask", "merchant_category", "auth_method"):
            freq_tr_list.append(np.log1p(cnt_f[c_tr]).astype(np.float32))
            freq_va_list.append(np.log1p(cnt_f[c_va]).astype(np.float32))
            freq_te_list.append(np.log1p(cnt_f[c_te]).astype(np.float32))
            freq_names.append(f"freq_{col}")

    F_tr = np.column_stack(freq_tr_list).astype(np.float32)
    F_va = np.column_stack(freq_va_list).astype(np.float32)
    F_te = np.column_stack(freq_te_list).astype(np.float32)

    return {
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "te_idx": te_idx,
        "te_names": te_names,
        "freq_names": freq_names,
        "rel_names": list(rel_df.columns),
        "rel_tr": rel_df.iloc[tr_idx].values.astype(np.float32),
        "rel_va": rel_df.iloc[va_idx].values.astype(np.float32),
        "rel_te": rel_df.iloc[te_idx].values.astype(np.float32),
        "X_te_tr": X_te_tr,
        "X_te_va": X_te_va,
        "X_te_te": X_te_te,
        "F_tr": F_tr,
        "F_va": F_va,
        "F_te": F_te,
    }
