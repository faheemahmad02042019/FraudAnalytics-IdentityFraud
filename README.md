# Identity Fraud Detection — Transaction & Identity Data Analysis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Dataset-IEEE%20CIS%20Fraud-orange" />
  <img src="https://img.shields.io/badge/Transactions-590%2C540-blueviolet" />
  <img src="https://img.shields.io/badge/ROC--AUC-0.881-brightgreen" />
</p>

> **Author:** Faheem Ahmad
> **Affiliation:** Clarkson University, Potsdam, New York, USA
> **Course:** Fraud Analytics

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
   - [Data Sources](#data-sources)
   - [Feature Description](#feature-description)
   - [Class Imbalance](#class-imbalance)
3. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
   - [Data Merging](#1-data-merging)
   - [Missing Value Analysis](#2-missing-value-analysis)
   - [Feature Reduction](#3-feature-reduction)
   - [Encoding & Imputation](#4-encoding--imputation)
   - [Outlier Handling (IQR Winsorization)](#5-outlier-handling-iqr-winsorization)
4. [Model Training](#model-training)
   - [Baseline Random Forest](#baseline-random-forest)
   - [SMOTE-Balanced Random Forest](#smote-balanced-random-forest)
5. [Results & Evaluation](#results--evaluation)
   - [Baseline Performance](#baseline-performance)
   - [SMOTE Performance](#smote-performance)
   - [Confusion Matrices](#confusion-matrices)
   - [Performance Comparison](#performance-comparison)
   - [Precision-Recall Trade-off](#precision-recall-trade-off)
6. [Key Findings](#key-findings)
7. [Visualizations](#visualizations)
8. [Tools & Libraries](#tools--libraries)
9. [Project Structure](#project-structure)
10. [How to Run](#how-to-run)
11. [License](#license)

---

## Overview

This project builds and evaluates a **fraud detection model** using real-world identity and transaction data from the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) challenge. The goal is to detect **identity fraud** in online transactions by merging transaction-level features with identity-related signals (device info, browser, email domain, etc.).

The analysis covers the **full ML pipeline**:
- **Data merging** of transaction and identity datasets (590,540 transactions × 434 features)
- **Aggressive feature reduction** — dropping 208 columns with >75% missing values
- **Smart imputation** — mean for symmetric features, median for skewed features (based on skewness threshold)
- **IQR-based outlier clipping (winsorization)** to reduce the influence of extreme values
- **One-hot encoding** for categorical features with unknown-category handling
- **Baseline Random Forest** achieving 97% accuracy but only 8% fraud recall
- **SMOTE oversampling** to address class imbalance, boosting fraud recall from 8% to **75%**

---

## Dataset

### Data Sources

The dataset originates from the **IEEE Computational Intelligence Society (IEEE-CIS) Fraud Detection** competition on Kaggle and consists of two files:

| File | Rows | Columns | Description |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | Transaction-level features + fraud label (`isFraud`) |
| `train_identity.csv` | 144,233 | 41 | Identity features (device, browser, OS, email) for a subset of transactions |
| **Merged dataset** | **590,540** | **434** | Left join on `TransactionID` |

> **Note:** Only ~24% of transactions have associated identity information. The remaining 76% have NaN values for all identity columns after the merge.

### Feature Description

| Feature Group | Examples | Count | Description |
|---|---|---|---|
| **Transaction Core** | `TransactionAmt`, `TransactionDT`, `ProductCD` | 5 | Transaction amount, timestamp, product category |
| **Card Info** | `card1`–`card6` | 6 | Card type, category, issuing bank (anonymized) |
| **Address** | `addr1`, `addr2` | 2 | Billing address region codes |
| **Email Domains** | `P_emaildomain`, `R_emaildomain` | 2 | Purchaser and recipient email domains |
| **Count Features (C)** | `C1`–`C14` | 14 | Counting variables (e.g., address matches, card uses) |
| **Time Delta (D)** | `D1`–`D15` | 15 | Days between previous transactions |
| **Match Features (M)** | `M1`–`M9` | 9 | True/False match indicators |
| **Vesta Features (V)** | `V1`–`V339` | 339 | Vesta-engineered anonymized risk features |
| **Identity Features** | `id_01`–`id_38`, `DeviceType`, `DeviceInfo` | 41 | Device fingerprint, browser, screen resolution, proxy flags |
| **Target** | `isFraud` | 1 | Binary label — `0` = Legitimate, `1` = Fraud |

### Class Imbalance

<p align="center">
  <img src="plots/class_distribution.png" width="85%" />
</p>
<p align="center"><i>Left: Transaction count by class | Right: Proportion of fraud vs. legitimate transactions</i></p>

| Class | Count | Percentage |
|---|---|---|
| Legitimate (0) | 569,877 | 96.50% |
| Fraud (1) | 20,663 | 3.50% |

The dataset exhibits **significant class imbalance** — fraudulent transactions represent only **3.50%** of all records. This imbalance causes standard classifiers to achieve high accuracy by simply predicting "not fraud" for everything, making techniques like SMOTE critical for real-world fraud detection.

---

## Data Preprocessing Pipeline

<p align="center">
  <img src="plots/preprocessing_pipeline.png" width="85%" />
</p>
<p align="center"><i>End-to-end data preprocessing and modeling pipeline</i></p>

### 1. Data Merging

```python
df = pd.merge(transaction_df, identity_df, how='left', on='TransactionID')
# Result: 590,540 rows × 434 columns
```

- **Left join** ensures all transactions are retained, even those without identity data
- Identity features are NaN for ~76% of transactions (those without a match in `train_identity.csv`)

### 2. Missing Value Analysis

<p align="center">
  <img src="plots/missing_values_analysis.png" width="85%" />
</p>
<p align="center"><i>Top 20 columns by missing value percentage — red bars exceed the 75% drop threshold</i></p>

**Key observations:**
- **208 columns** have >75% missing values and are dropped entirely
- Most dropped columns are identity features (`id_21`–`id_38`), which are only available for the ~24% of transactions that have identity data
- `DeviceInfo` has the highest missing rate at **79.9%**
- After dropping, the dataset reduces from **434 to 226 columns**

### 3. Feature Reduction

<p align="center">
  <img src="plots/feature_reduction_pipeline.png" width="65%" />
</p>
<p align="center"><i>Feature count at each stage of the preprocessing pipeline</i></p>

| Stage | Features | Reduction |
|---|---|---|
| Raw merged dataset | 434 | — |
| After dropping >75% missing | 226 | -208 columns (48%) |
| After preprocessing (final) | 226 | Encoded + imputed |

### 4. Encoding & Imputation

The preprocessing pipeline uses **sklearn ColumnTransformer** with separate strategies for numeric and categorical features:

**Numeric Features:**
- **Skewness-based imputation:** Features with |skewness| < 1 use **mean** imputation; features with |skewness| >= 1 use **median** imputation (robust to outliers)
- **IQR clipping** after imputation (see below)
- **StandardScaler** for z-score normalization

**Categorical Features:**
- **Mode imputation** (`SimpleImputer(strategy='most_frequent')`)
- **One-hot encoding** with `drop='first'` to avoid multicollinearity and `handle_unknown='ignore'` for unseen categories at test time

> **Important:** All imputers and scalers are **fit on training data only** and applied to both train and test sets — preventing data leakage.

### 5. Outlier Handling (IQR Winsorization)

A custom **IQRClipper** transformer is applied after imputation:

```python
class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)
```

- Clips extreme values to `[Q1 - 1.5 × IQR, Q3 + 1.5 × IQR]` bounds
- **Winsorization** (clipping) is preferred over removal because it preserves sample size
- Fitted on training data only to prevent leakage

---

## Model Training

### Baseline Random Forest

```python
RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
```

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 100 | Ensemble of 100 decision trees |
| `max_depth` | 8 | Limits tree depth to prevent overfitting |
| `random_state` | 42 | Reproducibility |

- **Train/test split:** 80/20 with **stratified sampling** to preserve class distribution
- Pipeline: ColumnTransformer (impute + clip + scale + encode) → Random Forest

### SMOTE-Balanced Random Forest

```python
ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42, k_neighbors=5)),
    ("model", RandomForestClassifier(
        n_estimators=100, max_depth=8,
        class_weight="balanced_subsample", n_jobs=-1
    ))
])
```

| Enhancement | Description |
|---|---|
| **SMOTE** | Generates synthetic minority (fraud) samples using k=5 nearest neighbors |
| `class_weight='balanced_subsample'` | Further adjusts tree-level class weights per bootstrap sample |
| `n_jobs=-1` | Utilizes all CPU cores for parallel training |

> **Critical:** SMOTE is applied **inside the pipeline** so it only affects training data — test data remains untouched and unmodified.

---

## Results & Evaluation

### Baseline Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| No Fraud (0) | 0.97 | 1.00 | 0.98 | 113,975 |
| **Fraud (1)** | **0.91** | **0.08** | **0.15** | **4,133** |
| **Accuracy** | | | **0.97** | 118,108 |
| **ROC-AUC** | | | **0.881** | |

### SMOTE Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| No Fraud (0) | 0.99 | 0.86 | 0.92 | 113,975 |
| **Fraud (1)** | **0.16** | **0.75** | **0.27** | **4,133** |
| **Accuracy** | | | **0.85** | 118,108 |
| **ROC-AUC** | | | **0.881** | |

### Confusion Matrices

<p align="center">
  <img src="plots/confusion_matrix_baseline.png" width="48%" />
  <img src="plots/confusion_matrix_smote.png" width="48%" />
</p>
<p align="center"><i>Left: Baseline Random Forest — high precision, very low recall | Right: SMOTE-balanced — dramatically improved recall at the cost of precision</i></p>

**Baseline (Left):**
- **TN = 113,942** | **FP = 33** — Almost no false alarms
- **FN = 3,802** | **TP = 331** — Misses **92%** of actual fraud
- The model is extremely conservative — it almost never predicts fraud

**SMOTE (Right):**
- **TN = 97,700** | **FP = 16,275** — More false alarms (14.3% of legitimate transactions flagged)
- **FN = 1,033** | **TP = 3,100** — Catches **75%** of actual fraud
- The model is now aggressive — it flags more transactions but catches far more real fraud

### Performance Comparison

<p align="center">
  <img src="plots/performance_comparison.png" width="90%" />
</p>
<p align="center"><i>Left: Fraud class metrics (precision, recall, F1) | Right: Overall model performance (accuracy, ROC-AUC)</i></p>

**Key comparisons:**

| Metric | Baseline | SMOTE | Change |
|---|---|---|---|
| Fraud Precision | 0.91 | 0.16 | -82% (more false alarms) |
| **Fraud Recall** | **0.08** | **0.75** | **+838% (catches 9.4x more fraud)** |
| Fraud F1-Score | 0.15 | 0.27 | +80% |
| Overall Accuracy | 0.97 | 0.85 | -12% |
| ROC-AUC | 0.881 | 0.881 | No change |

### Precision-Recall Trade-off

<p align="center">
  <img src="plots/precision_recall_tradeoff.png" width="75%" />
</p>
<p align="center"><i>The fundamental precision-recall trade-off in fraud detection — SMOTE dramatically shifts the balance toward recall</i></p>

**Why this trade-off matters in fraud detection:**

| Scenario | Precision-Focused (Baseline) | Recall-Focused (SMOTE) |
|---|---|---|
| **What it does** | Flags very few transactions, but most flags are correct | Flags many transactions, catching most actual fraud |
| **False alarms** | ~33 legitimate transactions flagged | ~16,275 legitimate transactions flagged |
| **Missed fraud** | ~3,802 frauds slip through | ~1,033 frauds slip through |
| **Best for** | Low-volume manual review teams | Organizations where missing fraud is costly |
| **Risk** | Financial losses from undetected fraud | Customer friction from excessive false alarms |

> **In real-world fraud detection, recall is typically prioritized** — the cost of missing a fraudulent transaction ($500–$5,000+ per incident) far exceeds the cost of investigating a false alarm (~$5–$10 per alert). The SMOTE model is therefore **preferred for deployment**.

---

## Key Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Identity data is sparse** — only 24% of transactions have identity features | 449,555+ NaN values in identity columns |
| 2 | **208 of 434 features are mostly empty** (>75% NaN) | Dropped to reduce noise and dimensionality |
| 3 | **Baseline RF achieves 97% accuracy but only 8% fraud recall** | High accuracy is misleading due to class imbalance |
| 4 | **SMOTE boosts fraud recall from 8% to 75%** (9.4x improvement) | At the cost of precision dropping from 91% to 16% |
| 5 | **ROC-AUC is unchanged (0.881) with SMOTE** | The model's discrimination ability is the same — only the threshold shifts |
| 6 | **IQR winsorization prevents extreme outlier influence** | Custom transformer clips values before scaling |
| 7 | **Skewness-based imputation is smarter than uniform strategy** | Mean for symmetric features, median for skewed features |
| 8 | **Class imbalance (96.5% vs 3.5%) makes accuracy misleading** | A "predict all legitimate" model would score 96.5% accuracy |
| 9 | **Feature anonymization doesn't prevent effective modeling** | RF achieves 0.881 AUC despite V1–V339 being opaque |
| 10 | **Recall-focused models are preferred for fraud detection** | Missing fraud is far more costly than investigating false alarms |

---

## Visualizations

All visualizations are available in the [`plots/`](plots/) directory.

| Plot | Description |
|---|---|
| `plots/class_distribution.png` | Transaction class distribution (bar + pie chart) |
| `plots/missing_values_analysis.png` | Top 20 columns by missing value percentage |
| `plots/feature_reduction_pipeline.png` | Feature count at each preprocessing stage |
| `plots/preprocessing_pipeline.png` | End-to-end pipeline flowchart |
| `plots/confusion_matrix_baseline.png` | Confusion matrix — baseline Random Forest |
| `plots/confusion_matrix_smote.png` | Confusion matrix — SMOTE-balanced Random Forest |
| `plots/performance_comparison.png` | Side-by-side metrics comparison (baseline vs SMOTE) |
| `plots/precision_recall_tradeoff.png` | Precision vs recall trade-off visualization |

---

## Tools & Libraries

| Library | Purpose |
|---|---|
| **pandas** | Data loading, merging, manipulation |
| **numpy** | Numerical operations, array processing |
| **scikit-learn** | Pipeline, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder, RandomForestClassifier, train_test_split, classification_report, roc_auc_score |
| **imbalanced-learn** | SMOTE oversampling, ImbPipeline |
| **matplotlib** | Visualization engine |

---

## Project Structure

```
FraudAnalytics-IdentityFraud/
│
├── FraudAnalytics_IdentityFraud.ipynb         # Main Jupyter notebook (with outputs)
├── README.md                                   # This file
├── plots/
│   ├── class_distribution.png                  # Class distribution (bar + pie)
│   ├── missing_values_analysis.png             # Missing value analysis (top 20 columns)
│   ├── feature_reduction_pipeline.png          # Feature count at each stage
│   ├── preprocessing_pipeline.png              # End-to-end pipeline flowchart
│   ├── confusion_matrix_baseline.png           # Confusion matrix (baseline RF)
│   ├── confusion_matrix_smote.png              # Confusion matrix (SMOTE RF)
│   ├── performance_comparison.png              # Metrics comparison (baseline vs SMOTE)
│   └── precision_recall_tradeoff.png           # Precision vs Recall trade-off
├── LICENSE                                     # MIT License
└── .gitignore                                  # Git ignore rules
```

---

## How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
```

### Dataset Setup

1. Download the **IEEE-CIS Fraud Detection** dataset from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data)
2. Place `train_transaction.csv` and `train_identity.csv` in the project root directory
3. The transaction file is ~700 MB and the identity file is ~30 MB

### Running the Notebook

```bash
jupyter notebook FraudAnalytics_IdentityFraud.ipynb
```

> **Note:** The merged dataset requires approximately **3 GB of RAM** (590,540 rows × 434 columns). SMOTE oversampling will temporarily double the training set size. Ensure you have at least **8 GB of free RAM** available.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>Built at Clarkson University | Fraud Analytics Course</i>
</p>
