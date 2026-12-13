# Predicting Credit Card Fraud – Kaggle Playground S6E11

Bài tập lớn môn **Học máy**. Nhóm tham gia cuộc thi Kaggle
[Playground Series S6E11 – Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11).

| | |
|---|---|
| **Bài toán** | Phân loại nhị phân: dự đoán **xác suất** giao dịch thẻ là gian lận (`is_fraud`) |
| **Metric** | ROC AUC (nộp xác suất trong khoảng [0, 1], không nộp nhãn 0/1) |
| **Dữ liệu** | `train.csv` (~700k dòng), `test.csv` (~300k dòng), `sample_submission.csv` |
| **Hạn chót** | **30/11/2026 23:59 UTC** (06:59 sáng 01/12 giờ VN) |

## Thành viên

| Mã | Họ tên | Nhánh Git |
|---|---|---|
| A | _Trần Nhật Hưng_ | `a-hung` |
| B | _Cao Anh Minh_ | `b-minh` | 
| C | _Phạm Hồng Nam_ | `c-nam` |

- **Lộ trình:** [`shared/timeline.md`](shared/timeline.md)
- **Hướng dẫn dùng Kaggle:** [`shared/kaggle_guide.md`](shared/kaggle_guide.md)
- **Phân tích khám phá (EDA):** [`shared/eda.ipynb`](shared/eda.ipynb)
- **Nhật ký thực nghiệm:** [`results/results.csv`](results/results.csv)
- **Báo cáo tổng kết (IEEE PDF / LaTeX):** [`report/report.pdf`](report/report.pdf) | [`report/report.tex`](report/report.tex)

## Cấu trúc thư mục

```
Predicting-Credit-Card-Fraud/
├── README.md
├── results/
│   └── results.csv      # (commit) nhật ký MỌI thí nghiệm của cả nhóm
├── requirements.txt     # thư viện (pip)
├── environment.yml      # môi trường conda
├── report/              # báo cáo cuối kỳ (report.pdf, report.tex, figures/)
├── data/                # (không commit) train.csv, test.csv, sample_submission.csv, folds.csv
├── shared/              # dùng chung cả nhóm
│   ├── eda.ipynb        #   EDA
│   ├── make_folds.py    #   tạo data/folds.csv
│   ├── download_data.sh #   tải dữ liệu từ Kaggle
│   ├── timeline.md
│   └── kaggle_guide.md
├── A/                   # Hưng: notebook + config + outputs/ + ensemble
├── B/                   # Minh: notebook + config + outputs/
├── C/                   # Nam: notebook + config + outputs/
└── submissions/         # (không commit) file nộp Kaggle: <exp_id>.csv
```

Trong thư mục của mỗi thành viên (`A/`, `B/`, `C/`):
- `<tên>.ipynb`, `<tên>.yaml`: notebook và tham số của từng thí nghiệm (mỗi thành viên chỉ sửa trong thư mục của mình).
- `outputs/<exp_id>_oof.npy`: dự đoán out-of-fold, `shape = (699960,)`, đúng thứ tự `train.csv`.
- `outputs/<exp_id>_test.npy`: dự đoán trên test (trung bình các fold), `shape = (299984,)`, đúng thứ tự `test.csv`.
- Dữ liệu `data/` để phẳng 4 file dùng chung (`train.csv`, `test.csv`, `sample_submission.csv`, `folds.csv`), không tách `raw/` và `processed/`; nếu thành viên tạo bộ đặc trưng riêng (`.parquet`), lưu vào `<A|B|C>/outputs/` để tránh ghi đè lẫn nhau.

Notebook nên tìm thư mục gốc repo bằng đoạn sau để chạy được cả từ gốc repo lẫn từ trong `A/`, `B/`, `C/`:

```python
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA_DIR = ROOT / "data"
```

## Cài đặt môi trường (conda)

```bash
# Cách 1: dùng env có sẵn rồi cài thêm thư viện
conda activate ai_env
pip install -r requirements.txt

# Cách 2: tạo env mới cho project
conda env create -f environment.yml -n fraud
conda activate fraud
```

Trên **Kaggle Notebook** đã có sẵn gần hết thư viện (lightgbm, xgboost, catboost, sklearn...), không cần cài.

## Tải dữ liệu (máy local)

```bash
# Cần ~/.kaggle/kaggle.json (xem shared/kaggle_guide.md)
kaggle competitions download -c playground-series-s6e11 -p data
unzip -o data/playground-series-s6e11.zip -d data
python shared/make_folds.py   # tạo data/folds.csv
```

## Quy ước chung của nhóm

1. **Fold dùng chung:** cả nhóm dùng chung một file `folds.csv` (StratifiedKFold, `n_splits=5`, `shuffle=True`, `random_state=42`).
   Một người tạo file này, sau đó upload lên Kaggle Dataset để cả nhóm dùng. **Không tự chia fold riêng**, vì CV phải so sánh được với nhau.
2. **Luôn lưu OOF + test prediction** cho mọi thí nghiệm, nếu không sẽ không ensemble được.
3. **Tên thí nghiệm** `exp_id` = `<model>_<mã thành viên>_v<số>`, ví dụ `lgbm_a_v3`. Dùng cùng một tên cho file OOF, file pred, file submission và dòng trong `results/results.csv`.
4. **Ghi kết quả** của mọi thí nghiệm (kể cả thất bại) vào [`results/results.csv`](results/results.csv).
5. **Tin vào CV hơn Public LB.** Public LB chỉ tính trên một phần nhỏ của tập test.
6. **Không commit:** `data/`, `outputs/`, `submissions/`, `kaggle.json`.
   Notebook **được commit kèm output** để xem đồ thị ngay trên GitHub. Trước khi commit hãy **Restart & Run All** để output sạch, đúng thứ tự, và tránh in bảng/log quá dài.
7. **Kiểm tra file nộp:** không có NaN/Inf, giá trị là xác suất trong [0, 1] (không làm tròn thành 0/1), đủ 299,984 dòng.

## Git workflow

- Mỗi thành viên làm việc trên **nhánh riêng theo tên** (`a-<ten>`, `b-<ten>`, `c-<ten>`).
- `main` chỉ chứa code đã chạy được. Đưa code vào `main` bằng **Pull Request**.
- Trước khi bắt đầu làm, cập nhật nhánh của mình từ `main`:

```bash
git checkout b-<ten>
git fetch origin
git merge origin/main          # hoặc: git rebase origin/main
# ... làm việc ...
git add -A
git commit -m "exp: xgb_b_v2 cv=0.9xxx"
git push origin b-<ten>        # rồi mở PR vào main trên GitHub
```

Gợi ý tiền tố commit: `feat:` (thêm chức năng), `exp:` (thí nghiệm), `fix:`, `docs:`.

## Kết quả

| exp_id | Mô tả & Họ thuật toán | CV AUC | Public LB | Private LB | Trạng thái |
|---|---|---|---|---|---|
| `lgbm_a_v1` | LightGBM Baseline (24 raw features, 5-fold Stratified) **[ML]** | **0.94544** ± 0.00321 | **0.94568** | **0.94258** | Baseline |
| `lgbm_a_v2` | LightGBM v2 Tuned (`num_leaves=31`, `colsample=0.7`, `lr=0.04`) **[ML]** | **0.94647** ± 0.00311 | **0.94654** | **0.94315** | Giai đoạn 2 |
| `cat_c_v1` | CatBoost Tuned (`depth=4`, `l2_reg=3.0`, `lr=0.06`) **[ML]** | **0.94665** ± 0.00283 | **0.94736** | **0.94382** | Giai đoạn 2 |
| `xgb_b_v1` | XGBoost Tuned GPU (`max_depth=4`, `colsample=0.8`, `mcw=20`) **[ML]** | **0.94697** ± 0.00301 | **0.94759** | **0.94398** | Giai đoạn 2 |
| `mlp_c_v1` | PyTorch Tabular MLP (Entity Embeddings + BatchNorm + SiLU) **[DL]** | **0.94167** ± 0.00359 | **0.94326** | **0.93807** | Giai đoạn 2 |
| `ens_c_v1` | Ensemble Rank Average nội bộ v1 (LGBM v2 + XGB v1 + CatBoost v1) **[ML]** | **0.94732** ± 0.00280 | **0.94760** | **0.94407** | Ensemble v1 |
| `glm_c_v1` | Digit-TE Logistic GLM (Inner-Fold TE Logits + QuantileTransformer) **[ML]** | **0.94981** ± 0.00323 | **0.94984** | **0.94682** | Nâng cấp Digit-TE |
| `lgbm_a_v4` | Standalone Shallow LightGBM Digit-TE (`num_leaves=6`, `colsample=0.4`) **[ML]** | **0.95022** ± 0.00339 | **0.95089** | **0.94759** | Nâng cấp Digit-TE |
| `mlp_c_v2` | PyTorch Wide&Deep Periodic TabResNet (Periodic + Entity Embeddings) **[DL]** | **0.95021** ± 0.00316 | **0.95052** | **0.94749** | Nâng cấp DL (v2) |
| `cat_c_v2` | GLM-Boosted CatBoost Digit-TE (`depth=3`, `lr=0.04`) **[ML]** | **0.95062** ± 0.00307 | **0.95064** | **0.94771** | Nâng cấp Digit-TE |
| `lgbm_a_v3` | GLM-Boosted Shallow LightGBM Digit-TE (`num_leaves=4`, `lr=0.02`) **[ML]** | **0.95084** ± 0.00310 | **0.95094** | **0.94803** | Best OOF vòng 3 |
| `xgb_b_v2` | GLM-Boosted Shallow XGBoost GPU Digit-TE (`max_depth=3`, `lr=0.02`) **[ML]** | **0.95073** ± 0.00311 | **0.95110** | **0.94806** | Best LB vòng 3 |
| `ens_c_v2` | Ensemble Hill-Climb Probit-Rank (Nested-CV 10 Pure ML+DL Models) **[ML+DL]** | **0.95104** ± 0.00316 | **0.95121** | **0.94810** | Ensemble v2 |
| `ens_c_v3_balanced` | Ensemble Balanced Probit 6 Models (LGBM v3/v4 + XGB v2/v3 + CatBoost v2 + TabResNet DL) **[ML+DL]** | **0.95104** ± 0.00314 | **0.95123** | **0.94814** | Ensemble v3 |
| `glm_c_v2` / `glm_c_v3` | Spline + Hybrid Digit-TE GLM (`fe_v2` / `fe_v1+v2`) **[ML]** | **0.95011** ± 0.00314 | — | — | Nâng cấp Linear |
| `mlp_c_v3` | Multi-Seed DCNv2 CrossNet + Periodic TabResNet + Prior-Shift Calibration **[DL]** | **0.95019** ± 0.00338 | — | — | Nâng cấp DL |
| `realmlp_c_v1` / `tabm_c_v1` / `mlp_plr_c_v1` | Colab T4 PyTabKit DL Suite (`RealMLP` / `TabM-mini k=24` / `MLP-PLR`) **[DL]** | **0.95003** / **0.94992** / **0.94978** | — | — | Colab DL Diversity |
| `realmlp_c_v2` | 🔥 **Colab T4 Wide Mish RealMLP v2** (`[384,384,384]`, `use_ls=False`, PLR 24×6, 2 seeds) **[DL]** | **0.95049** ± 0.00317 | **0.95057** | **0.94814** | **Best Deep Learning** |
| `cat_c_v4` | Hybrid `fe_v1+fe_v2` GLM-v1 Residual CatBoost GPU (`depth=4`, `border=254`) **[ML]** | **0.95058** ± 0.00316 | — | — | Nâng cấp Hybrid |
| `xgb_b_v6` | Hybrid `fe_v1+fe_v2` GLM-v1 Residual XGBoost GPU (`max_depth=3`, 2 seeds) **[ML]** | **0.95091** ± 0.00306 | — | — | **Best XGBoost** |
| `lgbm_a_v10` | 🚀 **Hybrid `fe_v1+fe_v2` GLM-v1 Residual LightGBM** (`num_leaves=6`, 2 seeds) **[ML]** | **0.95098** ± 0.00301 | **0.95125** | **0.94820** | **Bài nộp chính #2 (Best Single)** |
| `ens_c_v4_balanced` | 🛡️ **Balanced-Diverse Meta-Blend** (62% GBDT + 32% Pure DL + 6% GLM, 25 models) **[ML+DL]** | **0.95118** ± 0.00317 | **0.95123** | **0.94845** | Hedge cân bằng đa dạng |
| `ens_c_v4` | 🏆 **Nested-CV Non-Neg Hybrid BCE-Opt (25 Pure ML+DL Models)** **[ML+DL]** | **0.95121** ± 0.00316 | **0.95131** | **0.94847** | **Bài nộp chính #1 (Best Overall)** |
