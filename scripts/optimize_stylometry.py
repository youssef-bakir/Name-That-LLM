import re
import math
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from sklearn.svm import LinearSVC
import lightgbm as lgb
import os
import json

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.feature_extractor import extract_stylometric_features

def main():
    train_df = pd.read_csv("data/train.csv")
    folds_df = pd.read_csv("artifacts/week_00/folds_seed42.csv")
    df = train_df.merge(folds_df[['id', 'fold']], on='id', how='left')
    
    classes = sorted(df['model'].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[m] for m in df['model']])
    folds = df['fold'].values
    n_classes = len(classes)
    n_samples = len(df)
    
    print(f"Loaded {n_samples} samples across 5 folds.")
    
    # 1. Stylometric features
    print("Extracting 55+ stylometric features...")
    sty_df = extract_stylometric_features(df['text'])
    scaler = StandardScaler()
    X_sty = scaler.fit_transform(sty_df.values)
    
    # 2. Vectorizers (matching & exceeding Week 0)
    print("Fitting Word & Char TF-IDF...")
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b|[^\w\s]",
        lowercase=False,
        sublinear_tf=True,
        min_df=2
    )
    vec_char = TfidfVectorizer(
        ngram_range=(1, 5),
        analyzer="char",
        lowercase=False,
        sublinear_tf=True,
        min_df=3,
        max_features=300000
    )
    
    X_word = vec_word.fit_transform(df['text'])
    X_char = vec_char.fit_transform(df['text'])
    X_text = hstack([X_word, X_char], format="csr")
    X_full = hstack([X_text, csr_matrix(X_sty)], format="csr")
    print(f"X_text shape: {X_text.shape}, X_full shape: {X_full.shape}")
    
    # Evaluate across models on 5-fold CV
    models = {
        "lr_c30_text_only": lambda: LogisticRegression(C=30, max_iter=300, solver="liblinear", random_state=42),
        "lr_c30_with_sty": lambda: LogisticRegression(C=30, max_iter=300, solver="liblinear", random_state=42),
        "svc_c05_with_sty": lambda: LinearSVC(C=0.5, random_state=42),
        "ridge_a1_with_sty": lambda: RidgeClassifier(alpha=1.5, random_state=42),
    }
    
    oof_preds = {m: np.zeros(n_samples, dtype=int) for m in models}
    oof_scores = {m: np.zeros((n_samples, n_classes), dtype=float) for m in models}
    
    print("\nRunning 5-fold cross validation...")
    for fold in range(5):
        trn_mask = (folds != fold)
        val_mask = (folds == fold)
        y_trn = y[trn_mask]
        
        # A) LR text only
        m = models["lr_c30_text_only"]()
        m.fit(X_text[trn_mask], y_trn)
        s = m.decision_function(X_text[val_mask])
        oof_scores["lr_c30_text_only"][val_mask] = s
        oof_preds["lr_c30_text_only"][val_mask] = s.argmax(axis=1)
        
        # B) LR with Stylometrics
        m = models["lr_c30_with_sty"]()
        m.fit(X_full[trn_mask], y_trn)
        s = m.decision_function(X_full[val_mask])
        oof_scores["lr_c30_with_sty"][val_mask] = s
        oof_preds["lr_c30_with_sty"][val_mask] = s.argmax(axis=1)
        
        # C) LinearSVC with Stylometrics
        m = models["svc_c05_with_sty"]()
        m.fit(X_full[trn_mask], y_trn)
        s = m.decision_function(X_full[val_mask])
        oof_scores["svc_c05_with_sty"][val_mask] = s
        oof_preds["svc_c05_with_sty"][val_mask] = s.argmax(axis=1)
        
        # D) Ridge with Stylometrics
        m = models["ridge_a1_with_sty"]()
        m.fit(X_full[trn_mask], y_trn)
        s = m.decision_function(X_full[val_mask])
        oof_scores["ridge_a1_with_sty"][val_mask] = s
        oof_preds["ridge_a1_with_sty"][val_mask] = s.argmax(axis=1)
        
        print(f"Fold {fold} complete.")
        
    print("\n=== CV RESULTS (Balanced Accuracy) ===")
    for name in models:
        score = balanced_accuracy_score(y, oof_preds[name])
        print(f"  {name:25s}: {score:.4f} ({score*100:.2f}%)")
        
    # Evaluate Ensembles
    # 1. LR + SVC
    # Normalize decision scores with softmax or z-score per row
    def softmax(x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)
        
    prob_lr = softmax(oof_scores["lr_c30_with_sty"])
    prob_svc = softmax(oof_scores["svc_c05_with_sty"])
    prob_ridge = softmax(oof_scores["ridge_a1_with_sty"])
    
    score_lr_svc = balanced_accuracy_score(y, (0.5 * prob_lr + 0.5 * prob_svc).argmax(axis=1))
    score_all3 = balanced_accuracy_score(y, (0.45 * prob_lr + 0.35 * prob_svc + 0.20 * prob_ridge).argmax(axis=1))
    
    print(f"\n  Ensemble (LR + SVC):              {score_lr_svc:.4f} ({score_lr_svc*100:.2f}%)")
    print(f"  Ensemble (LR + SVC + Ridge):      {score_all3:.4f} ({score_all3*100:.2f}%)")

if __name__ == "__main__":
    main()
