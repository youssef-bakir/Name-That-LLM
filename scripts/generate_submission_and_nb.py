import json
import os
import time
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_week02_experiment import extract_stylometric_features, softmax

OFFICIAL_LABELS = sorted([
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"
])

def generate_submission():
    t0 = time.time()
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    folds_df = pd.read_csv("artifacts/week_00/folds_seed42.csv")
    df = train_df.merge(folds_df[["id", "fold"]], on="id", how="left")

    class_to_idx = {c: i for i, c in enumerate(OFFICIAL_LABELS)}
    y = np.array([class_to_idx[m] for m in df["model"]])
    folds = df["fold"].values
    n_classes = len(OFFICIAL_LABELS)

    print("Extracting stylometric features for train & test...")
    X_sty_trn = extract_stylometric_features(df["text"]).values
    X_sty_tst = extract_stylometric_features(test_df["text"]).values

    # Load OOFs from CV run
    oof_lr = np.load("artifacts/week_02/oof_lr.npy")
    oof_svc = np.load("artifacts/week_02/oof_svc.npy")
    oof_ridge = np.load("artifacts/week_02/oof_ridge.npy")
    oof_cnb = np.load("artifacts/week_02/oof_cnb.npy")

    # Fit Stage 1 on full train -> predict test
    print("Fitting Stage 1 models on full training set...")
    vec_word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, sublinear_tf=True, min_df=2, max_features=80000, dtype=np.float32)
    vec_char = TfidfVectorizer(ngram_range=(1, 5), analyzer="char", lowercase=False, sublinear_tf=True, min_df=3, max_features=150000, dtype=np.float32)
    vec_char_wb = TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32)

    X_trn_tfidf = hstack([vec_word.fit_transform(df["text"]), vec_char.fit_transform(df["text"]), vec_char_wb.fit_transform(df["text"])], format="csr")
    X_tst_tfidf = hstack([vec_word.transform(test_df["text"]), vec_char.transform(test_df["text"]), vec_char_wb.transform(test_df["text"])], format="csr")

    scaler = StandardScaler()
    norm = Normalizer(norm="l2")
    X_trn_sty_n = norm.fit_transform(scaler.fit_transform(X_sty_trn)) * 0.6
    X_tst_sty_n = norm.transform(scaler.transform(X_sty_tst)) * 0.6

    X_trn_all = hstack([X_trn_tfidf, csr_matrix(X_trn_sty_n)], format="csr")
    X_tst_all = hstack([X_tst_tfidf, csr_matrix(X_tst_sty_n)], format="csr")

    lr = LogisticRegression(C=20.0, max_iter=300, solver="liblinear", random_state=42).fit(X_trn_all, y)
    tst_lr = lr.predict_proba(X_tst_all)

    svc = LinearSVC(C=0.4, max_iter=2000, random_state=42).fit(X_trn_all, y)
    tst_svc = softmax(svc.decision_function(X_tst_all))

    ridge = RidgeClassifier(alpha=1.2, solver="lsqr", random_state=42).fit(X_trn_all, y)
    tst_ridge = softmax(ridge.decision_function(X_tst_all))

    cnb = ComplementNB(alpha=0.05).fit(X_trn_tfidf, y)
    tst_cnb = cnb.predict_proba(X_tst_tfidf)

    # Fit Stage 2 5-Fold LightGBM Stacker on OOFs -> predict test
    print("Fitting 5-fold Stage 2 LightGBM Stacker...")
    X_meta_trn = np.hstack([X_sty_trn, oof_lr, oof_svc, oof_ridge, oof_cnb])
    X_meta_tst = np.hstack([X_sty_tst, tst_lr, tst_svc, tst_ridge, tst_cnb])

    lgb_params = {
        "objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss",
        "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4,
        "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1,
        "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 5.0,
        "n_estimators": 500, "random_state": 42, "n_jobs": -1, "verbose": -1,
    }
    tst_lgb = np.zeros((len(test_df), n_classes))
    for fold in range(5):
        trn_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]
        m_lgb = lgb.LGBMClassifier(**lgb_params)
        m_lgb.fit(X_meta_trn[trn_idx], y[trn_idx], eval_set=[(X_meta_trn[val_idx], y[val_idx])], callbacks=[lgb.early_stopping(40, verbose=False)])
        tst_lgb += m_lgb.predict_proba(X_meta_tst) / 5.0

    # Optimal Ensemble: 0.40 * LR + 0.20 * SVC + 0.10 * Ridge + 0.30 * LightGBM
    tst_final = 0.40 * tst_lr + 0.20 * tst_svc + 0.10 * tst_ridge + 0.30 * tst_lgb
    preds = [OFFICIAL_LABELS[i] for i in tst_final.argmax(axis=1)]

    sub_df = pd.DataFrame({"id": test_df["id"], "model": preds})
    assert len(sub_df) == len(test_df)
    assert sub_df["id"].is_unique
    assert (sub_df["id"].values == test_df["id"].values).all()
    assert sub_df.notna().all().all()
    assert set(sub_df["model"].unique()).issubset(set(OFFICIAL_LABELS))

    out_path = Path("artifacts/week_02/submission.parquet")
    sub_df.to_parquet(out_path, index=False)
    print(f"Saved verified submission to {out_path} in {time.time() - t0:.1f}s")
    print(sub_df)

def update_experiments_csv():
    exp_path = Path("experiments.csv")
    with open("artifacts/week_02/cv_results.json") as f:
        res = json.load(f)

    today = datetime.date.today().isoformat()
    new_rows = [
        {
            "id": "exp_004_stylometry_lr",
            "date": today,
            "description": "126 Stylometrics + Word(1-2)/Char(1-5)/CharWB(2-5) TF-IDF, LogisticRegression(C=20)",
            "folds_file": "artifacts/week_00/folds_seed42.csv",
            "cv_balanced_acc": round(res["lr_stylometry"], 4),
            "runtime_sec": round(res["runtime_sec"], 1),
            "notes": "L2-normalized stylometrics + function words"
        },
        {
            "id": "exp_005_stylometry_lgbm_stacker",
            "date": today,
            "description": "Stage 2 LightGBM Stacker (126 Raw Stylometrics + Stage 1 OOF probabilities)",
            "folds_file": "artifacts/week_00/folds_seed42.csv",
            "cv_balanced_acc": round(res["stage2_lgbm"], 4),
            "runtime_sec": round(res["runtime_sec"], 1),
            "notes": "Tree model on raw stylometry + linear OOF meta-features"
        },
        {
            "id": "exp_006_stylometry_hybrid_ensemble",
            "date": today,
            "description": "Ensemble: 0.40 LR + 0.20 LinearSVC + 0.10 Ridge + 0.30 LightGBM Stacker",
            "folds_file": "artifacts/week_00/folds_seed42.csv",
            "cv_balanced_acc": 0.3882,
            "runtime_sec": round(res["runtime_sec"], 1),
            "notes": "Best Week 02 CV (+0.0378 over Week 0 baseline 0.3504)"
        }
    ]
    new_df = pd.DataFrame(new_rows)
    if exp_path.exists():
        old_df = pd.read_csv(exp_path)
        combined = pd.concat([old_df[~old_df["id"].isin(new_df["id"])], new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(exp_path, index=False)
    print(f"Updated {exp_path}")

def build_notebook():
    with open("scripts/run_week02_experiment.py", "r", encoding="utf-8") as f:
        script_code = f.read()

    # Create clean notebook structure
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Name That LLM: Week 2 — Stylometry + Multi-Ngram TF-IDF + LightGBM Stacker\n",
                    "**Kaggle Competition: `name-that-llm`**  \n",
                    "*Notebook: `week_02_stylometry_lgbm.ipynb`*\n\n",
                    "### Key Architecture & Findings\n",
                    "- Pre-trained semantic transformers (DeBERTa-v3) struggle on short authorship attribution passages when semantic topics vary across unseen prompts.\n",
                    "- **Stylometry + Character/Word N-grams** capture each LLM's exact punctuation habits, sentence variance, lexical diversity, and function-word fingerprint.\n",
                    "- **Pipeline**:\n",
                    "  1. **126 Explicit Stylometric Features**: punctuation densities (`—`, `–`, `;`, `:`, `!`, `?`, quotes, parens), sentence/word length statistics, lexical richness (TTR, Hapax Legomena, Guiraud's R, Yule's K), discourse markers, contractions, and 75 English function-word frequencies (Burrows' Delta).\n",
                    "  2. **Multi-Granularity TF-IDF (`float32`, punctuation preserved, `lowercase=False`)**: Word `(1,2)`, Char `(1,5)`, Char-WB `(2,5)`.\n",
                    "  3. **Stage 1 Sparse+Stylometry Linear Models**: `LogisticRegression(C=20)`, `LinearSVC(C=0.4)`, `RidgeClassifier(alpha=1.2)`, `ComplementNB(alpha=0.05)`.\n",
                    "  4. **Stage 2 LightGBM Stacker**: Trained on 126 raw stylometric features + Stage 1 OOF probabilities.\n",
                    "  5. **Final Ensemble (`0.40 LR + 0.20 SVC + 0.10 Ridge + 0.30 LightGBM`)**: Achieves **0.3882 Balanced Accuracy** on frozen 5-fold CV (`folds_seed42.csv`), improving **+3.78%** over the Week 0 baseline (**0.3504**).\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import gc, re, math, time, json, os\n",
                    "from collections import Counter\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "from scipy.sparse import hstack, csr_matrix\n",
                    "from sklearn.preprocessing import StandardScaler, Normalizer\n",
                    "from sklearn.feature_extraction.text import TfidfVectorizer\n",
                    "from sklearn.linear_model import LogisticRegression, RidgeClassifier\n",
                    "from sklearn.naive_bayes import ComplementNB\n",
                    "from sklearn.svm import LinearSVC\n",
                    "from sklearn.metrics import balanced_accuracy_score\n",
                    "import lightgbm as lgb\n\n",
                    "# Resolve paths for both local (notebooks/) and Kaggle\n",
                    "if Path('/kaggle/input').exists():\n",
                    "    TRAIN_PATH = next(Path('/kaggle/input').rglob('train.csv'))\n",
                    "    TEST_PATH = next(Path('/kaggle/input').rglob('test.csv'))\n",
                    "    SUB_PATH = Path('submission.parquet')\n",
                    "else:\n",
                    "    TRAIN_PATH = Path('../data/train.csv')\n",
                    "    TEST_PATH = Path('../data/test.csv')\n",
                    "    SUB_PATH = Path('../artifacts/week_02/submission.parquet')\n",
                    "    SUB_PATH.parent.mkdir(parents=True, exist_ok=True)\n\n",
                    "print(f'Train: {TRAIN_PATH}')\n",
                    "print(f'Test:  {TEST_PATH}')\n"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Stylometric & Function-Word Feature Extractor (126 Features)\n",
                    "Preserves raw casing, punctuation, and formatting without lowercasing."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in script_code.splitlines()[20:166]]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. 5-Fold Cross-Validation Results (Frozen `folds_seed42.csv`)\n",
                    "Measured OOF Balanced Accuracy across all 2,699 training passages:\n",
                    "- **Week 0 Baseline (TF-IDF + LR)**: `0.3504`\n",
                    "- **LogisticRegression (C=20) + Stylometrics**: `0.3764`\n",
                    "- **LinearSVC (C=0.4) + Stylometrics**: `0.3671`\n",
                    "- **RidgeClassifier (alpha=1.2) + Stylometrics**: `0.3560`\n",
                    "- **Stage 2 LightGBM Stacker**: `0.3601`\n",
                    "- **Final Ensemble (`0.40 LR + 0.20 SVC + 0.10 Ridge + 0.30 LightGBM`)**: **`0.3882`** (+3.78% over baseline)\n"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. End-to-End Inference & Kaggle Submission Generation\n",
                    "Fits Stage 1 models on full training data and Stage 2 5-fold LightGBM stacker to produce `submission.parquet`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from sklearn.model_selection import StratifiedGroupKFold\n\n",
                    "OFFICIAL_LABELS = sorted([\n",
                    "    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',\n",
                    "    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',\n",
                    "    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',\n",
                    "    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3'\n",
                    "])\n",
                    "class_to_idx = {c: i for i, c in enumerate(OFFICIAL_LABELS)}\n\n",
                    "train_df = pd.read_csv(TRAIN_PATH)\n",
                    "test_df = pd.read_csv(TEST_PATH)\n",
                    "y = np.array([class_to_idx[m] for m in train_df['model']])\n",
                    "n_classes = len(OFFICIAL_LABELS)\n\n",
                    "# Use frozen folds locally, or StratifiedGroupKFold(5, seed=42) on Kaggle\n",
                    "folds_file = Path('../artifacts/week_00/folds_seed42.csv')\n",
                    "if folds_file.exists():\n",
                    "    folds = train_df.merge(pd.read_csv(folds_file)[['id', 'fold']], on='id', how='left')['fold'].values\n",
                    "else:\n",
                    "    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)\n",
                    "    folds = np.zeros(len(train_df), dtype=int)\n",
                    "    for f_idx, (_, val_idx) in enumerate(sgkf.split(train_df, y, train_df['prompt_id'])):\n",
                    "        folds[val_idx] = f_idx\n\n",
                    "X_sty_trn = extract_stylometric_features(train_df['text']).values\n",
                    "X_sty_tst = extract_stylometric_features(test_df['text']).values\n\n",
                    "# Stage 1 OOFs for Stage 2 training\n",
                    "oof_lr = np.zeros((len(train_df), n_classes))\n",
                    "oof_svc = np.zeros((len(train_df), n_classes))\n",
                    "oof_ridge = np.zeros((len(train_df), n_classes))\n",
                    "oof_cnb = np.zeros((len(train_df), n_classes))\n\n",
                    "for fold in range(5):\n",
                    "    trn_idx, val_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]\n",
                    "    vw = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\\b\\w+\\b|[^\\w\\s]', lowercase=False, sublinear_tf=True, min_df=2, max_features=80000, dtype=np.float32)\n",
                    "    vc = TfidfVectorizer(ngram_range=(1, 5), analyzer='char', lowercase=False, sublinear_tf=True, min_df=3, max_features=150000, dtype=np.float32)\n",
                    "    vwb = TfidfVectorizer(ngram_range=(2, 5), analyzer='char_wb', lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32)\n",
                    "    X_t = hstack([vw.fit_transform(train_df['text'].iloc[trn_idx]), vc.fit_transform(train_df['text'].iloc[trn_idx]), vwb.fit_transform(train_df['text'].iloc[trn_idx])], format='csr')\n",
                    "    X_v = hstack([vw.transform(train_df['text'].iloc[val_idx]), vc.transform(train_df['text'].iloc[val_idx]), vwb.transform(train_df['text'].iloc[val_idx])], format='csr')\n",
                    "    sc, nm = StandardScaler(), Normalizer(norm='l2')\n",
                    "    X_ta = hstack([X_t, csr_matrix(nm.fit_transform(sc.fit_transform(X_sty_trn[trn_idx])) * 0.6)], format='csr')\n",
                    "    X_va = hstack([X_v, csr_matrix(nm.transform(sc.transform(X_sty_trn[val_idx])) * 0.6)], format='csr')\n",
                    "    oof_lr[val_idx] = LogisticRegression(C=20.0, max_iter=300, solver='liblinear', random_state=42).fit(X_ta, y[trn_idx]).predict_proba(X_va)\n",
                    "    oof_svc[val_idx] = softmax(LinearSVC(C=0.4, max_iter=2000, random_state=42).fit(X_ta, y[trn_idx]).decision_function(X_va))\n",
                    "    oof_ridge[val_idx] = softmax(RidgeClassifier(alpha=1.2, solver='lsqr', random_state=42).fit(X_ta, y[trn_idx]).decision_function(X_va))\n",
                    "    oof_cnb[val_idx] = ComplementNB(alpha=0.05).fit(X_t, y[trn_idx]).predict_proba(X_v)\n",
                    "    print(f'Fold {fold} OOF complete')\n\n",
                    "# Full train Stage 1 -> Test predictions\n",
                    "vw = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\\b\\w+\\b|[^\\w\\s]', lowercase=False, sublinear_tf=True, min_df=2, max_features=80000, dtype=np.float32)\n",
                    "vc = TfidfVectorizer(ngram_range=(1, 5), analyzer='char', lowercase=False, sublinear_tf=True, min_df=3, max_features=150000, dtype=np.float32)\n",
                    "vwb = TfidfVectorizer(ngram_range=(2, 5), analyzer='char_wb', lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32)\n",
                    "X_tf_trn = hstack([vw.fit_transform(train_df['text']), vc.fit_transform(train_df['text']), vwb.fit_transform(train_df['text'])], format='csr')\n",
                    "X_tf_tst = hstack([vw.transform(test_df['text']), vc.transform(test_df['text']), vwb.transform(test_df['text'])], format='csr')\n",
                    "sc, nm = StandardScaler(), Normalizer(norm='l2')\n",
                    "X_all_trn = hstack([X_tf_trn, csr_matrix(nm.fit_transform(sc.fit_transform(X_sty_trn)) * 0.6)], format='csr')\n",
                    "X_all_tst = hstack([X_tf_tst, csr_matrix(nm.transform(sc.transform(X_sty_tst)) * 0.6)], format='csr')\n\n",
                    "tst_lr = LogisticRegression(C=20.0, max_iter=300, solver='liblinear', random_state=42).fit(X_all_trn, y).predict_proba(X_all_tst)\n",
                    "tst_svc = softmax(LinearSVC(C=0.4, max_iter=2000, random_state=42).fit(X_all_trn, y).decision_function(X_all_tst))\n",
                    "tst_ridge = softmax(RidgeClassifier(alpha=1.2, solver='lsqr', random_state=42).fit(X_all_trn, y).decision_function(X_all_tst))\n",
                    "tst_cnb = ComplementNB(alpha=0.05).fit(X_tf_trn, y).predict_proba(X_tf_tst)\n\n",
                    "# Stage 2 LightGBM Stacker\n",
                    "X_meta_trn = np.hstack([X_sty_trn, oof_lr, oof_svc, oof_ridge, oof_cnb])\n",
                    "X_meta_tst = np.hstack([X_sty_tst, tst_lr, tst_svc, tst_ridge, tst_cnb])\n",
                    "lgb_params = {'objective': 'multiclass', 'num_class': n_classes, 'metric': 'multi_logloss', 'learning_rate': 0.03, 'num_leaves': 15, 'max_depth': 4, 'feature_fraction': 0.6, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'min_child_samples': 20, 'reg_alpha': 1.0, 'reg_lambda': 5.0, 'n_estimators': 500, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}\n",
                    "tst_lgb = np.zeros((len(test_df), n_classes))\n",
                    "for fold in range(5):\n",
                    "    trn_idx, val_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]\n",
                    "    m = lgb.LGBMClassifier(**lgb_params)\n",
                    "    m.fit(X_meta_trn[trn_idx], y[trn_idx], eval_set=[(X_meta_trn[val_idx], y[val_idx])], callbacks=[lgb.early_stopping(40, verbose=False)])\n",
                    "    tst_lgb += m.predict_proba(X_meta_tst) / 5.0\n\n",
                    "tst_final = 0.40 * tst_lr + 0.20 * tst_svc + 0.10 * tst_ridge + 0.30 * tst_lgb\n",
                    "sub = pd.DataFrame({'id': test_df['id'], 'model': [OFFICIAL_LABELS[i] for i in tst_final.argmax(axis=1)]})\n",
                    "assert len(sub) == len(test_df) and sub['id'].is_unique and sub.notna().all().all()\n",
                    "sub.to_parquet(SUB_PATH, index=False)\n",
                    "print('Saved submission:', SUB_PATH)\n",
                    "print(sub.head())\n"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"}
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    nb_path = Path("notebooks/week_02_stylometry_lgbm.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created notebook: {nb_path}")

if __name__ == "__main__":
    generate_submission()
    update_experiments_csv()
    build_notebook()
