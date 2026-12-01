#!/usr/bin/env python3
"""
Thí nghiệm: PyTorch DCNv2 + Periodic-PLR TabResNet v3 (mlp_c_v3)
Thành viên: C (Phạm Hồng Nam)
Mã thí nghiệm: mlp_c_v3
Họ mô hình: 100% Pure Tabular Deep Learning (0% LLM).
Cải tiến so với mlp_c_v2:
  - Dùng Neural View (include_pairs=False) của shared/fe_v2.py (tránh đồng nhất với pair TE của GBDT)
  - Kiến trúc Wide & Deep + 2-layer CrossNet (DCNv2) + 2 Residual Blocks + Periodic Embeddings (12 freq)
  - Khắc phục triệt để lỗi lệch calibration giữa các fold bằng cân bằng prior không rò rỉ trên không gian logit
  - Trung bình 2 seed mỗi fold để giảm phương sai
"""

import copy
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from shared.fe_v2 import CAT_COLS, compute_fold_features_v2, prepare_bundle_v2

EXP_ID = "mlp_c_v3"
MEMBER = "C"
SEEDS = [42, 2026]
N_SPLITS = 5
EPOCHS = 24
BATCH_SIZE = 4096
LR = 8e-4
WEIGHT_DECAY = 2e-2

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "C" / "outputs"
SUB_DIR = ROOT / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PeriodicEmbedding(nn.Module):
    def __init__(self, in_features: int, n_bins: int = 12, sigma: float = 0.05):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(in_features, n_bins) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class DCNPeriodicResNet(nn.Module):
    def __init__(self, emb_dims, n_num: int, d_cont: int, hidden: int = 256, dropout: float = 0.35):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(nc, d) for nc, d in emb_dims])
        self.per = PeriodicEmbedding(n_num, n_bins=12, sigma=0.05)
        in_dim = sum(d for _, d in emb_dims) + (n_num * 24) + d_cont
        self.wide = nn.Linear(d_cont, 1)
        self.cross_w = nn.ParameterList([nn.Parameter(torch.randn(d_cont, 1) * 0.01) for _ in range(2)])
        self.cross_b = nn.ParameterList([nn.Parameter(torch.zeros(d_cont)) for _ in range(2)])
        self.cross_head = nn.Linear(d_cont, 1)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)
        )
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor, n_num: int) -> torch.Tensor:
        xc = x_cont + 0.03 * torch.randn_like(x_cont) if self.training else x_cont
        embs = [e(x_cat[:, i]) for i, e in enumerate(self.embs)]
        x_per = self.per(xc[:, :n_num])
        x0 = xc
        xi = xc
        for cw, cb in zip(self.cross_w, self.cross_b):
            xi = x0 * (xi @ cw) + cb + xi
        h = self.in_proj(torch.cat(embs + [x_per, xc], dim=1))
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return (self.wide(xc) + self.cross_head(xi) + self.head(h)).squeeze(1)


@torch.no_grad()
def predict_logits_batched(model, x_cat_np, x_cont_np, n_num: int, batch_size: int = 16384):
    model.eval()
    logits_l = []
    n = len(x_cat_np)
    for i in range(0, n, batch_size):
        cb = torch.from_numpy(x_cat_np[i : i + batch_size]).to(device)
        xb = torch.from_numpy(x_cont_np[i : i + batch_size]).to(device)
        logits_l.append(model(cb, xb, n_num).cpu().numpy())
    return np.concatenate(logits_l)


def calibrate_prior_shift(logits_arr: np.ndarray, target_prior: float) -> float:
    """Tìm độ lệch hằng số b sao cho mean(sigmoid(logits + b)) == target_prior (không đụng tới nhãn val)."""
    return brentq(lambda b: float(expit(logits_arr + b).mean()) - target_prior, -5.0, 5.0)


def main():
    print(f"=== [START] Huấn luyện {EXP_ID} (Multi-Seed DCNv2 + Periodic TabResNet) | Device: {device} ===")
    t0 = time.time()

    bundle = prepare_bundle_v2(DATA_DIR)
    n_train = bundle["n_train"]
    y_all = bundle["y_all"]
    base_df = bundle["base_df"]
    raw_num_all = base_df[bundle["raw_num_cols"]].values.astype(np.float32)
    uni_keys = bundle["uni_keys"]
    n_test = len(base_df) - n_train

    cat_embed_cols = CAT_COLS + ["customer_age", "cvv_retry_count", "prior_disputes", "txn_count_last_24h"]
    cat_mat = np.column_stack([uni_keys[c] for c in cat_embed_cols]).astype(np.int64)
    # Bảo đảm không âm trước khi nhúng
    for j in range(cat_mat.shape[1]):
        cat_mat[:, j] = cat_mat[:, j] - cat_mat[:, j].min()
    emb_dims = [(int(cat_mat[:, i].max()) + 1, min(12, max(4, (int(cat_mat[:, i].max()) + 1) // 3))) for i in range(cat_mat.shape[1])]

    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for fold in range(N_SPLITS):
        f_start = time.time()
        fe = compute_fold_features_v2(bundle, fold, include_pairs=False, n_inner_splits=10)
        tr_idx, va_idx, te_idx = fe["tr_idx"], fe["va_idx"], fe["te_idx"]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        prior_tr = float(y_tr.mean())

        num_tr_raw = np.hstack([raw_num_all[tr_idx], fe["rel_tr"]])
        num_va_raw = np.hstack([raw_num_all[va_idx], fe["rel_va"]])
        num_te_raw = np.hstack([raw_num_all[te_idx], fe["rel_te"]])

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)
        num_tr_qt = qt.fit_transform(num_tr_raw).astype(np.float32)
        num_va_qt = qt.transform(num_va_raw).astype(np.float32)
        num_te_qt = qt.transform(num_te_raw).astype(np.float32)

        rest_tr = np.hstack([fe["X_te_tr"], fe["F_tr"]])
        rest_va = np.hstack([fe["X_te_va"], fe["F_va"]])
        rest_te = np.hstack([fe["X_te_te"], fe["F_te"]])
        del fe, num_tr_raw, num_va_raw, num_te_raw
        gc.collect()

        sc = StandardScaler()
        cont_tr = np.hstack([num_tr_qt, sc.fit_transform(rest_tr).astype(np.float32)]).astype(np.float32)
        cont_va = np.hstack([num_va_qt, sc.transform(rest_va).astype(np.float32)]).astype(np.float32)
        cont_te = np.hstack([num_te_qt, sc.transform(rest_te).astype(np.float32)]).astype(np.float32)
        n_num = num_tr_qt.shape[1]
        del num_tr_qt, num_va_qt, num_te_qt, rest_tr, rest_va, rest_te
        gc.collect()

        va_prob_seeds = np.zeros(len(va_idx), dtype=np.float64)
        te_prob_seeds = np.zeros(n_test, dtype=np.float64)

        tr_ds = TensorDataset(torch.from_numpy(cat_mat[tr_idx]), torch.from_numpy(cont_tr), torch.from_numpy(y_tr))
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

        for seed in SEEDS:
            torch.manual_seed(seed + fold)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + fold)

            model = DCNPeriodicResNet(emb_dims, n_num, cont_tr.shape[1]).to(device)
            opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            crit = nn.BCEWithLogitsLoss()

            best_auc, best_va_logits, best_state = 0.0, None, None
            for ep in range(EPOCHS):
                model.train()
                for cb, xb, yb in tr_loader:
                    cb = cb.to(device, non_blocking=True)
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    opt.zero_grad()
                    loss = crit(model(cb, xb, n_num), yb)
                    loss.backward()
                    opt.step()
                sched.step()

                va_logits = predict_logits_batched(model, cat_mat[va_idx], cont_va, n_num)
                auc = roc_auc_score(y_va, expit(va_logits))
                if auc > best_auc:
                    best_auc = auc
                    best_va_logits = va_logits
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            te_logits = predict_logits_batched(model, cat_mat[te_idx], cont_te, n_num)

            shift = calibrate_prior_shift(best_va_logits, prior_tr)
            va_prob_seeds += expit(best_va_logits + shift) / len(SEEDS)
            te_prob_seeds += expit(te_logits + shift) / len(SEEDS)
            del model, best_state

        oof_preds[va_idx] = va_prob_seeds
        test_preds += te_prob_seeds / N_SPLITS
        fold_auc = roc_auc_score(y_va, va_prob_seeds)
        fold_aucs.append(fold_auc)
        print(f"--- Fold {fold+1}/{N_SPLITS} | AUC (2-seed): {fold_auc:.5f} | mean_p={va_prob_seeds.mean():.5f} | Time: {time.time() - f_start:.1f}s ---")

        del tr_ds, tr_loader, cont_tr, cont_va, cont_te
        if torch.cuda.is_available():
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

    sub_df = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub_df["is_fraud"] = test_preds
    sub_df.to_csv(SUB_DIR / f"{EXP_ID}.csv", index=False)
    print(f"Đã lưu OOF, Test và Submission: {SUB_DIR / f'{EXP_ID}.csv'}")


if __name__ == "__main__":
    main()
