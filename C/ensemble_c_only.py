from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


# =========================================================
# CONFIG
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "C" / "outputs"
SUB_DIR = ROOT / "submissions"

SUB_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "cat_v1": (
        "cat_c_v1_oof.npy",
        "cat_c_v1_test.npy",
    ),
    "cat_v3_blend": (
        "cat_c_v3_blend_oof.npy",
        "cat_c_v3_blend_test.npy",
    ),
    "cat_v3_d5": (
        "cat_c_v3_d5_oof.npy",
        "cat_c_v3_d5_test.npy",
    ),
    "cat_v3_d6": (
        "cat_c_v3_d6_oof.npy",
        "cat_c_v3_d6_test.npy",
    ),
    "glm_v1": (
        "glm_c_v1_oof.npy",
        "glm_c_v1_test.npy",
    ),
    "mlp_v2": (
        "mlp_c_v2_oof.npy",
        "mlp_c_v2_test.npy",
    ),
    "mlp_v3": (
        "mlp_c_v3_oof.npy",
        "mlp_c_v3_test.npy",
    ),
}


# =========================================================
# FUNCTIONS
# =========================================================

def rank_normalize(values):
    """Chuyển prediction thành rank-based normal scores."""
    values = np.asarray(values, dtype=np.float64)

    ranks = rankdata(values, method="average")
    percentiles = (ranks - 0.5) / len(values)

    return norm.ppf(np.clip(percentiles, 1e-6, 1 - 1e-6))


def make_oof_features(predictions, folds):
    """Rank-normalize OOF riêng trong từng fold."""
    n_rows = len(folds)
    n_models = len(predictions)

    features = np.zeros((n_rows, n_models), dtype=np.float64)

    for j, prediction in enumerate(predictions):
        for fold in np.unique(folds):
            idx = np.where(folds == fold)[0]
            features[idx, j] = rank_normalize(prediction[idx])

    return features


def make_test_features(predictions):
    """Rank-normalize prediction trên toàn bộ test."""
    return np.column_stack([
        rank_normalize(prediction)
        for prediction in predictions
    ])


# =========================================================
# MAIN
# =========================================================

def main():
    print("=" * 65)
    print("C-ONLY ENSEMBLE: RANK BLENDING + STACKING")
    print("=" * 65)

    # 1. Load labels, folds, sample submission
    train_df = pd.read_csv(
        DATA_DIR / "train.csv",
        usecols=["id", "is_fraud"],
    )

    folds_df = pd.read_csv(DATA_DIR / "folds.csv")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

    y = train_df["is_fraud"].to_numpy()

    # Đảm bảo thứ tự fold khớp với train.csv
    if "id" in folds_df.columns:
        fold_map = folds_df.set_index("id")["fold"]
        folds = train_df["id"].map(fold_map).to_numpy()

        if pd.isna(folds).any():
            raise ValueError("Không khớp được ID giữa train.csv và folds.csv")
    else:
        folds = folds_df["fold"].to_numpy()

    if len(y) != len(folds):
        raise ValueError("Số dòng train và folds không khớp!")

    n_train = len(y)
    n_test = len(sample)

    print(f"Train: {n_train:,}")
    print(f"Test : {n_test:,}")
    print(f"Folds: {len(np.unique(folds))}")

    # 2. Load predictions
    oof_predictions = []
    test_predictions = []
    model_names = []

    print("\n[1/5] Loading predictions...")

    for name, (oof_file, test_file) in MODELS.items():
        oof_path = OUTPUT_DIR / oof_file
        test_path = OUTPUT_DIR / test_file

        if not oof_path.exists():
            raise FileNotFoundError(f"Thiếu file: {oof_path}")

        if not test_path.exists():
            raise FileNotFoundError(f"Thiếu file: {test_path}")

        oof = np.load(oof_path).reshape(-1).astype(np.float64)
        test = np.load(test_path).reshape(-1).astype(np.float64)

        if len(oof) != n_train:
            raise ValueError(
                f"{name}: OOF có {len(oof)} dòng, cần {n_train}"
            )

        if len(test) != n_test:
            raise ValueError(
                f"{name}: Test có {len(test)} dòng, cần {n_test}"
            )

        if not np.isfinite(oof).all() or not np.isfinite(test).all():
            raise ValueError(f"{name}: Có NaN hoặc infinity!")

        oof_predictions.append(oof)
        test_predictions.append(test)
        model_names.append(name)

        print(
            f"  {name:15s} | "
            f"OOF range: [{oof.min():.5f}, {oof.max():.5f}]"
        )

    # 3. Individual model AUC
    print("\n[2/5] Individual model AUC")

    for name, prediction in zip(model_names, oof_predictions):
        auc = roc_auc_score(y, prediction)
        print(f"  {name:15s}: {auc:.6f}")

    # 4. Rank features
    print("\n[3/5] Creating rank features...")

    X_oof = make_oof_features(oof_predictions, folds)
    X_test = make_test_features(test_predictions)

    # 5. Group rank blending
    # CatBoost có 4 biến thể nên gộp thành một nhóm.
    cat_indices = [0, 1, 2, 3]
    glm_index = 4
    mlp_indices = [5, 6]

    cat_oof = X_oof[:, cat_indices].mean(axis=1)
    glm_oof = X_oof[:, glm_index]
    mlp_oof = X_oof[:, mlp_indices].mean(axis=1)

    cat_test = X_test[:, cat_indices].mean(axis=1)
    glm_test = X_test[:, glm_index]
    mlp_test = X_test[:, mlp_indices].mean(axis=1)

    # Ba nhóm có trọng số ngang nhau
    blend_oof = (
        cat_oof + glm_oof + mlp_oof
    ) / 3.0

    blend_test = (
        cat_test + glm_test + mlp_test
    ) / 3.0

    blend_auc = roc_auc_score(y, blend_oof)

    print("\n[4/5] Group rank blending")
    print(f"  CatBoost + GLM + MLP: {blend_auc:.6f}")

    # 6. Cross-fold stacking
    print("\nTraining cross-fold Logistic Regression stacking...")

    stack_oof = np.zeros(n_train, dtype=np.float64)

    for fold in np.unique(folds):
        train_idx = folds != fold
        valid_idx = folds == fold

        meta_model = LogisticRegression(
            C=0.1,
            max_iter=3000,
            solver="lbfgs",
        )

        meta_model.fit(
            X_oof[train_idx],
            y[train_idx],
        )

        stack_oof[valid_idx] = meta_model.predict_proba(
            X_oof[valid_idx]
        )[:, 1]

        fold_auc = roc_auc_score(
            y[valid_idx],
            stack_oof[valid_idx],
        )

        print(f"  Fold {fold}: AUC = {fold_auc:.6f}")

    stack_auc = roc_auc_score(y, stack_oof)

    print(f"\n  Stacking OOF AUC: {stack_auc:.6f}")

    # 7. Select method using cross-fold OOF AUC
    if stack_auc > blend_auc:
        print("\nSelected: Logistic Regression Stacking")

        final_model = LogisticRegression(
            C=0.1,
            max_iter=3000,
            solver="lbfgs",
        )

        final_model.fit(X_oof, y)

        final_test = final_model.predict_proba(X_test)[:, 1]
        final_oof = stack_oof
        selected_name = "stacking"

    else:
        print("\nSelected: Group Rank Blending")

        final_test = blend_test
        final_oof = blend_oof
        selected_name = "rank_blend"

    # 8. Save outputs
    submission = sample.copy()
    submission["is_fraud"] = final_test

    submission_path = SUB_DIR / "ens_c_only_v1.csv"
    oof_path = OUTPUT_DIR / "ens_c_only_v1_oof.npy"
    test_path = OUTPUT_DIR / "ens_c_only_v1_test.npy"

    submission.to_csv(submission_path, index=False)
    np.save(oof_path, final_oof)
    np.save(test_path, final_test)

    print("\n" + "=" * 65)
    print("ENSEMBLE COMPLETED")
    print("=" * 65)

    print(f"Rank Blend OOF AUC : {blend_auc:.6f}")
    print(f"Stacking OOF AUC   : {stack_auc:.6f}")
    print(f"Selected           : {selected_name}")
    print(f"Final OOF AUC      : {roc_auc_score(y, final_oof):.6f}")

    print(f"\nSaved submission: {submission_path}")
    print(f"Saved OOF       : {oof_path}")
    print(f"Saved Test      : {test_path}")

    print("\nSubmission shape:", submission.shape)
    print("Prediction range:",
          f"{final_test.min():.6f} - {final_test.max():.6f}")


if __name__ == "__main__":
    main()