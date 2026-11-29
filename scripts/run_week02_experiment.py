import gc
import re
import math
import time
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb

# Top English function words for Burrows' Delta / authorship attribution
FUNCTION_WORDS = [
    "the", "and", "of", "to", "a", "in", "that", "is", "it", "for",
    "as", "with", "on", "was", "by", "this", "are", "from", "or", "an",
    "but", "not", "be", "have", "which", "one", "you", "all", "their", "more",
    "can", "will", "if", "so", "when", "what", "there", "we", "they", "would",
    "about", "like", "into", "than", "other", "could", "its", "also", "even",
    "these", "may", "such", "many", "most", "some", "only", "very", "much",
    "well", "just", "because", "through", "over", "between", "while", "where",
    "how", "each", "both", "however", "therefore", "thus", "moreover", "furthermore"
]

DISCOURSE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r'\bhowever\b', r'\bfurthermore\b', r'\bmoreover\b', r'\bin summary\b',
        r'\boverall\b', r'\bspecifically\b', r'\bfirstly\b', r'\bsecondly\b',
        r'\bfinally\b', r'\bindeed\b', r'\bnotably\b', r'\btherefore\b',
        r'\bthus\b', r'\bconsequently\b', r'\bin addition\b', r'\bto illustrate\b',
        r'\bfor instance\b', r'\bfor example\b', r'\bin conclusion\b', r'\bin fact\b',
        r'\brather\b', r'\bparticularly\b', r'\bessentially\b', r'\bultimately\b',
        r'\bimportantly\b', r'\badditionally\b', r'\balternatively\b', r'\bmeanwhile\b'
    ]
]

CONTRACTIONS_RGX = re.compile(
    r"\b(can't|won't|don't|doesn't|didn't|it's|i'm|you're|we're|they're|i've|you've|we've|they've|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|couldn't|shouldn't|wouldn't)\b",
    re.IGNORECASE
)


def extract_stylometric_features(texts):
    """Extract rich stylometric, punctuation, structural, lexical, and function-word features."""
    records = []
    for text in texts:
        t_len = len(text)
        if t_len == 0:
            records.append({})
            continue

        words = re.findall(r"\b[A-Za-z0-9_'-]+\b", text)
        n_words = max(len(words), 1)
        word_lens = [len(w) for w in words] if words else [0]

        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        n_sentences = max(len(sentences), 1)
        sent_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences] if sentences else [0]
        sent_char_counts = [len(s) for s in sentences] if sentences else [0]

        # Punctuation
        c_emdash = text.count("—") + text.count("–")
        c_dash = text.count("-")
        c_comma = text.count(",")
        c_semicolon = text.count(";")
        c_colon = text.count(":")
        c_excl = text.count("!")
        c_quest = text.count("?")
        c_quote_dbl = text.count('"') + text.count("“") + text.count("”")
        c_quote_sgl = text.count("'") + text.count("’") + text.count("‘")
        c_paren = text.count("(") + text.count(")")
        c_bracket = text.count("[") + text.count("]")
        c_slash = text.count("/") + text.count("\\")
        c_ellipsis = len(re.findall(r"\.{3,}|…", text))
        c_period = text.count(".")

        # Markdown / formatting
        c_hash = text.count("#")
        c_asterisk = text.count("*")
        c_underscore = text.count("_")
        c_backtick = text.count("`")

        # Casing & character classes
        n_upper = sum(1 for c in text if c.isupper())
        n_lower = sum(1 for c in text if c.islower())
        n_digits = sum(1 for c in text if c.isdigit())
        n_spaces = sum(1 for c in text if c.isspace())
        n_all_caps = sum(1 for w in words if w.isupper() and len(w) > 1)
        n_title = sum(1 for w in words if w.istitle())

        # Lexical diversity
        lower_words = [w.lower() for w in words]
        word_counts = Counter(lower_words)
        n_unique = len(word_counts)
        ttr = n_unique / n_words
        hapax = sum(1 for cnt in word_counts.values() if cnt == 1)
        hapax_ratio = hapax / n_words
        guiraud = n_unique / math.sqrt(n_words)
        m2 = sum(cnt ** 2 for cnt in word_counts.values())
        yules_k = 10000.0 * (m2 - n_words) / (n_words ** 2) if n_words > 1 else 0.0

        # Discourse & contractions
        n_contractions = len(CONTRACTIONS_RGX.findall(text))
        n_discourse = sum(len(rgx.findall(text)) for rgx in DISCOURSE_PATTERNS)

        feat = {
            "char_count": float(t_len),
            "word_count": float(len(words)),
            "sentence_count": float(n_sentences),
            "mean_sent_len_words": float(np.mean(sent_word_counts)),
            "std_sent_len_words": float(np.std(sent_word_counts)),
            "max_sent_len_words": float(np.max(sent_word_counts)),
            "min_sent_len_words": float(np.min(sent_word_counts)),
            "mean_sent_len_chars": float(np.mean(sent_char_counts)),
            "std_sent_len_chars": float(np.std(sent_char_counts)),
            "short_sent_ratio": float(sum(1 for c in sent_word_counts if c <= 6) / n_sentences),
            "long_sent_ratio": float(sum(1 for c in sent_word_counts if c >= 25) / n_sentences),
            "mean_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "max_word_len": float(np.max(word_lens)),
            "long_words_ratio": float(sum(1 for wl in word_lens if wl >= 8) / n_words),
            "short_words_ratio": float(sum(1 for wl in word_lens if wl <= 3) / n_words),
            "emdash_per_word": float(c_emdash / n_words),
            "dash_per_word": float(c_dash / n_words),
            "comma_per_word": float(c_comma / n_words),
            "semicolon_per_word": float(c_semicolon / n_words),
            "colon_per_word": float(c_colon / n_words),
            "excl_per_word": float(c_excl / n_words),
            "quest_per_word": float(c_quest / n_words),
            "quote_dbl_per_word": float(c_quote_dbl / n_words),
            "quote_sgl_per_word": float(c_quote_sgl / n_words),
            "parens_per_word": float(c_paren / n_words),
            "brackets_per_word": float(c_bracket / n_words),
            "slash_per_word": float(c_slash / n_words),
            "ellipsis_per_word": float(c_ellipsis / n_words),
            "period_per_word": float(c_period / n_words),
            "raw_emdash": float(c_emdash),
            "raw_semicolon": float(c_semicolon),
            "raw_colon": float(c_colon),
            "raw_excl": float(c_excl),
            "raw_quest": float(c_quest),
            "hash_count": float(c_hash),
            "asterisk_per_word": float(c_asterisk / n_words),
            "underscore_per_word": float(c_underscore / n_words),
            "backtick_count": float(c_backtick),
            "upper_char_ratio": float(n_upper / t_len),
            "lower_char_ratio": float(n_lower / t_len),
            "digit_char_ratio": float(n_digits / t_len),
            "space_char_ratio": float(n_spaces / t_len),
            "punct_char_ratio": float((t_len - n_upper - n_lower - n_digits - n_spaces) / t_len),
            "all_caps_words_ratio": float(n_all_caps / n_words),
            "title_words_ratio": float(n_title / n_words),
            "type_token_ratio": float(ttr),
            "hapax_ratio": float(hapax_ratio),
            "guiraud_index": float(guiraud),
            "yules_k": float(yules_k),
            "contractions_per_word": float(n_contractions / n_words),
            "discourse_per_word": float(n_discourse / n_words),
        }

        # Add function word frequencies
        for fw in FUNCTION_WORDS:
            feat[f"fw_{fw}"] = float(word_counts.get(fw, 0) / n_words)

        records.append(feat)

    return pd.DataFrame(records).fillna(0.0)


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def main():
    t0 = time.time()
    train_df = pd.read_csv("data/train.csv")
    folds_df = pd.read_csv("artifacts/week_00/folds_seed42.csv")
    df = train_df.merge(folds_df[["id", "fold"]], on="id", how="left")

    classes = sorted(df["model"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[m] for m in df["model"]])
    folds = df["fold"].values
    n_classes = len(classes)
    n_samples = len(df)

    print(f"Loaded {n_samples} rows, {n_classes} classes. Class counts min/max: {np.bincount(y).min()}/{np.bincount(y).max()}")

    print("Extracting stylometric + function-word features...")
    sty_df = extract_stylometric_features(df["text"])
    X_sty_raw = sty_df.values
    print(f"Extracted {X_sty_raw.shape[1]} stylometric features in {time.time() - t0:.1f}s")

    oof_lr = np.zeros((n_samples, n_classes))
    oof_svc = np.zeros((n_samples, n_classes))
    oof_ridge = np.zeros((n_samples, n_classes))
    oof_cnb = np.zeros((n_samples, n_classes))

    print("\nRunning leak-free 5-fold Stage 1 (TF-IDF + L2-normalized Stylometrics)...")
    for fold in range(5):
        tf = time.time()
        trn_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]

        trn_texts = df["text"].iloc[trn_idx]
        val_texts = df["text"].iloc[val_idx]
        y_trn, y_val = y[trn_idx], y[val_idx]

        # Leak-free TF-IDF inside fold (float32 for low memory)
        vec_word = TfidfVectorizer(
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b|[^\w\s]",
            lowercase=False,
            sublinear_tf=True,
            min_df=2,
            max_features=80000,
            dtype=np.float32
        )
        vec_char = TfidfVectorizer(
            ngram_range=(1, 5),
            analyzer="char",
            lowercase=False,
            sublinear_tf=True,
            min_df=3,
            max_features=150000,
            dtype=np.float32
        )
        vec_char_wb = TfidfVectorizer(
            ngram_range=(2, 5),
            analyzer="char_wb",
            lowercase=False,
            sublinear_tf=True,
            min_df=3,
            max_features=80000,
            dtype=np.float32
        )

        X_trn_tfidf = hstack([
            vec_word.fit_transform(trn_texts),
            vec_char.fit_transform(trn_texts),
            vec_char_wb.fit_transform(trn_texts),
        ], format="csr")

        X_val_tfidf = hstack([
            vec_word.transform(val_texts),
            vec_char.transform(val_texts),
            vec_char_wb.transform(val_texts),
        ], format="csr")

        # Scale + L2 normalize stylometric features so norm matches TF-IDF (~1.0)
        scaler = StandardScaler()
        norm = Normalizer(norm="l2")
        X_trn_sty = norm.fit_transform(scaler.fit_transform(X_sty_raw[trn_idx])) * 0.6
        X_val_sty = norm.transform(scaler.transform(X_sty_raw[val_idx])) * 0.6

        X_trn_all = hstack([X_trn_tfidf, csr_matrix(X_trn_sty)], format="csr")
        X_val_all = hstack([X_val_tfidf, csr_matrix(X_val_sty)], format="csr")

        # 1. LogisticRegression (liblinear coordinate descent is low-memory and fast on L2-normalized features)
        lr = LogisticRegression(C=20.0, max_iter=300, solver="liblinear", random_state=42)
        lr.fit(X_trn_all, y_trn)
        oof_lr[val_idx] = lr.predict_proba(X_val_all)
        del lr; gc.collect()

        # 2. LinearSVC (fast on normalized features)
        svc = LinearSVC(C=0.4, max_iter=2000, random_state=42)
        svc.fit(X_trn_all, y_trn)
        oof_svc[val_idx] = softmax(svc.decision_function(X_val_all))
        del svc; gc.collect()

        # 3. RidgeClassifier (lsqr solver is super fast)
        ridge = RidgeClassifier(alpha=1.2, solver="lsqr", random_state=42)
        ridge.fit(X_trn_all, y_trn)
        oof_ridge[val_idx] = softmax(ridge.decision_function(X_val_all))
        del ridge; gc.collect()

        # 4. ComplementNB on non-negative TF-IDF
        cnb = ComplementNB(alpha=0.05)
        cnb.fit(X_trn_tfidf, y_trn)
        oof_cnb[val_idx] = cnb.predict_proba(X_val_tfidf)
        del cnb, X_trn_tfidf, X_val_tfidf, X_trn_all, X_val_all; gc.collect()

        b_lr = balanced_accuracy_score(y_val, oof_lr[val_idx].argmax(axis=1))
        b_svc = balanced_accuracy_score(y_val, oof_svc[val_idx].argmax(axis=1))
        b_ridge = balanced_accuracy_score(y_val, oof_ridge[val_idx].argmax(axis=1))
        b_cnb = balanced_accuracy_score(y_val, oof_cnb[val_idx].argmax(axis=1))
        print(f"Fold {fold} ({time.time() - tf:.1f}s): LR={b_lr:.4f} | SVC={b_svc:.4f} | Ridge={b_ridge:.4f} | CNB={b_cnb:.4f}")

    s_lr = balanced_accuracy_score(y, oof_lr.argmax(axis=1))
    s_svc = balanced_accuracy_score(y, oof_svc.argmax(axis=1))
    s_ridge = balanced_accuracy_score(y, oof_ridge.argmax(axis=1))
    s_cnb = balanced_accuracy_score(y, oof_cnb.argmax(axis=1))

    print("\n=== STAGE 1 OOF BALANCED ACCURACY ===")
    print(f"  LogisticRegression (C=15): {s_lr:.4f}")
    print(f"  LinearSVC (C=0.4):         {s_svc:.4f}")
    print(f"  RidgeClassifier (a=1.2):   {s_ridge:.4f}")
    print(f"  ComplementNB (a=0.05):     {s_cnb:.4f}")

    # Stage 1 Blend
    oof_s1_blend = 0.40 * oof_lr + 0.30 * oof_svc + 0.20 * oof_ridge + 0.10 * oof_cnb
    s_blend = balanced_accuracy_score(y, oof_s1_blend.argmax(axis=1))
    print(f"  Stage 1 Weighted Blend:    {s_blend:.4f}")

    # Stage 2: LightGBM on Raw Stylometrics + Stage 1 OOF probabilities
    print("\nRunning Stage 2 LightGBM (Raw Stylometrics + Stage 1 OOF meta-features)...")
    X_meta = np.hstack([X_sty_raw, oof_lr, oof_svc, oof_ridge, oof_cnb])
    oof_lgb = np.zeros((n_samples, n_classes))

    lgb_params = {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_child_samples": 20,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    for fold in range(5):
        trn_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(
            X_meta[trn_idx], y[trn_idx],
            eval_set=[(X_meta[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        oof_lgb[val_idx] = model_lgb.predict_proba(X_meta[val_idx])

    s_lgb = balanced_accuracy_score(y, oof_lgb.argmax(axis=1))
    print(f"  Stage 2 LightGBM Stacker:  {s_lgb:.4f}")

    # Final Hybrid Blend (Stage 1 + Stage 2 LightGBM)
    best_w, best_score = 0.5, 0.0
    for w in np.linspace(0.0, 1.0, 21):
        p = w * oof_s1_blend + (1.0 - w) * oof_lgb
        sc = balanced_accuracy_score(y, p.argmax(axis=1))
        if sc > best_score:
            best_score = sc
            best_w = w
    print(f"  Final Hybrid (w={best_w:.2f} S1 + {1-best_w:.2f} LGBM): {best_score:.4f}")

    # Save OOFs and results
    os.makedirs("artifacts/week_02", exist_ok=True)
    np.save("artifacts/week_02/oof_lr.npy", oof_lr)
    np.save("artifacts/week_02/oof_svc.npy", oof_svc)
    np.save("artifacts/week_02/oof_ridge.npy", oof_ridge)
    np.save("artifacts/week_02/oof_cnb.npy", oof_cnb)
    np.save("artifacts/week_02/oof_lgb.npy", oof_lgb)
    np.save("artifacts/week_02/oof_final.npy", best_w * oof_s1_blend + (1.0 - best_w) * oof_lgb)

    results = {
        "baseline_week00": 0.3504,
        "lr_stylometry": float(s_lr),
        "svc_stylometry": float(s_svc),
        "ridge_stylometry": float(s_ridge),
        "cnb_tfidf": float(s_cnb),
        "stage1_blend": float(s_blend),
        "stage2_lgbm": float(s_lgb),
        "final_hybrid_cv": float(best_score),
        "best_w_stage1": float(best_w),
        "runtime_sec": float(time.time() - t0)
    }
    with open("artifacts/week_02/cv_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to artifacts/week_02/cv_results.json")


if __name__ == "__main__":
    main()
