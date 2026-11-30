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
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb
import xgboost as xgb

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

HYPHEN_COMPOUND_RGX = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
PAREN_SPAN_RGX = re.compile(r"\([^)]{1,120}\)")
QUOTE_SPAN_RGX = re.compile(r'"[^"]{1,150}"')


def extract_advanced_stylometrics(texts):
    """Extract 140+ stylometric, structural, punctuation, hyphenation, and function-word features."""
    records = []
    opener_texts = []
    punct_seq_texts = []

    for text in texts:
        t_len = len(text)
        if t_len == 0:
            records.append({})
            opener_texts.append("")
            punct_seq_texts.append("")
            continue

        words = re.findall(r"\b[A-Za-z0-9_'-]+\b", text)
        n_words = max(len(words), 1)
        word_lens = [len(w) for w in words] if words else [0]

        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        n_sentences = max(len(sentences), 1)
        sent_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences] if sentences else [0]
        sent_char_counts = [len(s) for s in sentences] if sentences else [0]

        # Sentence openers & closers for dedicated TF-IDF view
        openers = []
        for s in sentences:
            sw = re.findall(r"\b[A-Za-z0-9_'-]+\b", s)
            if len(sw) >= 2:
                openers.append(f"OPEN_{sw[0]}_{sw[1]}")
                openers.append(f"OPEN1_{sw[0]}")
                openers.append(f"CLOSE1_{sw[-1]}")
            elif len(sw) == 1:
                openers.append(f"OPEN1_{sw[0]}")
        opener_texts.append(" ".join(openers))

        # Pure punctuation sequence (captures rhythm like , , — . ; , .)
        puncts_only = re.findall(r"[^\w\s]", text)
        punct_seq_texts.append(" ".join(puncts_only))

        # Punctuation counts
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

        # Compound / span structures
        hyphen_compounds = HYPHEN_COMPOUND_RGX.findall(text)
        paren_spans = PAREN_SPAN_RGX.findall(text)
        quote_spans = QUOTE_SPAN_RGX.findall(text)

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
        dis_legomena = sum(1 for cnt in word_counts.values() if cnt == 2)
        guiraud = n_unique / math.sqrt(n_words)
        m2 = sum(cnt ** 2 for cnt in word_counts.values())
        yules_k = 10000.0 * (m2 - n_words) / (n_words ** 2) if n_words > 1 else 0.0

        # Discourse & contractions
        n_contractions = len(CONTRACTIONS_RGX.findall(text))
        n_discourse = sum(len(rgx.findall(text)) for rgx in DISCOURSE_PATTERNS)

        # Comma before "and" / "but" (Oxford comma & clause style)
        c_oxford = len(re.findall(r",\s+(and|or|but)\b", text, re.IGNORECASE))
        c_comma_which = len(re.findall(r",\s+(which|where|who)\b", text, re.IGNORECASE))

        feat = {
            "char_count": float(t_len),
            "word_count": float(len(words)),
            "sentence_count": float(n_sentences),
            "mean_sent_len_words": float(np.mean(sent_word_counts)),
            "std_sent_len_words": float(np.std(sent_word_counts)),
            "max_sent_len_words": float(np.max(sent_word_counts)),
            "min_sent_len_words": float(np.min(sent_word_counts)),
            "range_sent_len_words": float(np.max(sent_word_counts) - np.min(sent_word_counts)),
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
            "oxford_comma_per_word": float(c_oxford / n_words),
            "comma_which_per_word": float(c_comma_which / n_words),
            "hyphen_compounds_per_word": float(len(hyphen_compounds) / n_words),
            "paren_spans_count": float(len(paren_spans)),
            "paren_mean_len": float(np.mean([len(p) for p in paren_spans])) if paren_spans else 0.0,
            "quote_spans_count": float(len(quote_spans)),
            "quote_mean_len": float(np.mean([len(q) for q in quote_spans])) if quote_spans else 0.0,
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
            "dis_legomena_ratio": float(dis_legomena / n_words),
            "guiraud_index": float(guiraud),
            "yules_k": float(yules_k),
            "contractions_per_word": float(n_contractions / n_words),
            "discourse_per_word": float(n_discourse / n_words),
        }

        for fw in FUNCTION_WORDS:
            feat[f"fw_{fw}"] = float(word_counts.get(fw, 0) / n_words)

        records.append(feat)

    return pd.DataFrame(records).fillna(0.0), opener_texts, punct_seq_texts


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

    # Family mapping
    families = sorted(list(set(c.split("-")[0] for c in classes)))
    fam_to_idx = {f: i for i, f in enumerate(families)}
    y_fam = np.array([fam_to_idx[c.split("-")[0]] for c in df["model"]])
    n_fams = len(families)
    class_to_fam = np.array([fam_to_idx[c.split("-")[0]] for c in classes])

    print(f"Loaded {n_samples} rows, {n_classes} classes, {n_fams} families: {families}")
    print("Extracting 136+ advanced stylometric features + openers + punct sequences...")
    sty_df, opener_texts, punct_seq_texts = extract_advanced_stylometrics(df["text"])
    X_sty_raw = sty_df.values
    opener_ser = pd.Series(opener_texts)
    punct_ser = pd.Series(punct_seq_texts)
    print(f"Extracted {X_sty_raw.shape[1]} stylometric features in {time.time() - t0:.1f}s")

    # Multi-view OOF arrays
    oof_word_lr = np.zeros((n_samples, n_classes))
    oof_char_lr = np.zeros((n_samples, n_classes))
    oof_char_svc = np.zeros((n_samples, n_classes))
    oof_struct_lr = np.zeros((n_samples, n_classes))
    oof_full_lr = np.zeros((n_samples, n_classes))
    oof_full_ridge = np.zeros((n_samples, n_classes))

    # Hierarchical OOF arrays
    oof_fam_probs = np.zeros((n_samples, n_fams))
    oof_hier_probs = np.zeros((n_samples, n_classes))

    print("\nRunning leak-free 5-fold Multi-View + Hierarchical Stage 1...")
    for fold in range(5):
        tf = time.time()
        trn_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]
        y_trn, y_val = y[trn_idx], y[val_idx]

        # View 1: Word (1-3) preserving punctuation
        v_word = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, sublinear_tf=True, min_df=2, max_features=120000, dtype=np.float32)
        Xw_trn = v_word.fit_transform(df["text"].iloc[trn_idx])
        Xw_val = v_word.transform(df["text"].iloc[val_idx])

        # View 2: Char (1-5) + Char-WB (2-5)
        v_char = TfidfVectorizer(ngram_range=(1, 5), analyzer="char", lowercase=False, sublinear_tf=True, min_df=3, max_features=180000, dtype=np.float32)
        v_cwb = TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", lowercase=False, sublinear_tf=True, min_df=3, max_features=100000, dtype=np.float32)
        Xc_trn = hstack([v_char.fit_transform(df["text"].iloc[trn_idx]), v_cwb.fit_transform(df["text"].iloc[trn_idx])], format="csr")
        Xc_val = hstack([v_char.transform(df["text"].iloc[val_idx]), v_cwb.transform(df["text"].iloc[val_idx])], format="csr")

        # View 3: Structural (Openers + Punctuation Sequence + L2-Stylometrics)
        v_open = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32)
        v_pseq = TfidfVectorizer(ngram_range=(2, 5), token_pattern=r"\S+", lowercase=False, sublinear_tf=True, min_df=3, max_features=15000, dtype=np.float32)
        sc = StandardScaler()
        nm = Normalizer(norm="l2")
        Xs_trn = nm.fit_transform(sc.fit_transform(X_sty_raw[trn_idx])) * 0.8
        Xs_val = nm.transform(sc.transform(X_sty_raw[val_idx])) * 0.8

        Xst_trn = hstack([v_open.fit_transform(opener_ser.iloc[trn_idx]), v_pseq.fit_transform(punct_ser.iloc[trn_idx]), csr_matrix(Xs_trn)], format="csr")
        Xst_val = hstack([v_open.transform(opener_ser.iloc[val_idx]), v_pseq.transform(punct_ser.iloc[val_idx]), csr_matrix(Xs_val)], format="csr")

        # Combined All Views
        Xall_trn = hstack([Xw_trn, Xc_trn, Xst_trn], format="csr")
        Xall_val = hstack([Xw_val, Xc_val, Xst_val], format="csr")

        # Dedicated View Experts
        oof_word_lr[val_idx] = LogisticRegression(C=15.0, max_iter=300, solver="liblinear", random_state=42).fit(Xw_trn, y_trn).predict_proba(Xw_val)
        oof_char_lr[val_idx] = LogisticRegression(C=20.0, max_iter=300, solver="liblinear", random_state=42).fit(Xc_trn, y_trn).predict_proba(Xc_val)
        oof_char_svc[val_idx] = softmax(LinearSVC(C=0.4, max_iter=2000, random_state=42).fit(Xc_trn, y_trn).decision_function(Xc_val))
        oof_struct_lr[val_idx] = LogisticRegression(C=5.0, max_iter=300, solver="liblinear", random_state=42).fit(Xst_trn, y_trn).predict_proba(Xst_val)

        # Combined Views
        oof_full_lr[val_idx] = LogisticRegression(C=20.0, max_iter=300, solver="liblinear", random_state=42).fit(Xall_trn, y_trn).predict_proba(Xall_val)
        oof_full_ridge[val_idx] = softmax(RidgeClassifier(alpha=1.2, solver="lsqr", random_state=42).fit(Xall_trn, y_trn).decision_function(Xall_val))

        # Hierarchical Family + Intra-Family Specialists
        fam_clf = LogisticRegression(C=15.0, max_iter=300, solver="liblinear", random_state=42)
        fam_clf.fit(Xall_trn, y_fam[trn_idx])
        p_fam_val = fam_clf.predict_proba(Xall_val)
        oof_fam_probs[val_idx] = p_fam_val

        for fam_id in range(n_fams):
            fam_classes = np.where(class_to_fam == fam_id)[0]
            if len(fam_classes) == 1:
                oof_hier_probs[val_idx, fam_classes[0]] = p_fam_val[:, fam_id]
            else:
                # Train specialist strictly on training samples belonging to this family
                in_fam_mask = np.isin(y_trn, fam_classes)
                sub_X = Xall_trn[in_fam_mask]
                sub_y = y_trn[in_fam_mask]
                sub_clf = LogisticRegression(C=15.0, max_iter=300, solver="liblinear", random_state=42)
                sub_clf.fit(sub_X, sub_y)
                p_sub = sub_clf.predict_proba(Xall_val)
                for col_j, cls_id in enumerate(sub_clf.classes_):
                    oof_hier_probs[val_idx, cls_id] = p_fam_val[:, fam_id] * p_sub[:, col_j]

        del Xw_trn, Xw_val, Xc_trn, Xc_val, Xst_trn, Xst_val, Xall_trn, Xall_val
        gc.collect()

        b_full = balanced_accuracy_score(y_val, oof_full_lr[val_idx].argmax(axis=1))
        b_hier = balanced_accuracy_score(y_val, oof_hier_probs[val_idx].argmax(axis=1))
        b_fam = balanced_accuracy_score(y_fam[val_idx], oof_fam_probs[val_idx].argmax(axis=1))
        print(f"Fold {fold} ({time.time()-tf:.1f}s): Family={b_fam:.4f} | Full_LR={b_full:.4f} | Hier_LR={b_hier:.4f}")

    print("\n=== STAGE 1 MULTI-VIEW OOF BALANCED ACCURACY ===")
    views = {
        "Word_LR": oof_word_lr,
        "Char_LR": oof_char_lr,
        "Char_SVC": oof_char_svc,
        "Struct_LR": oof_struct_lr,
        "Full_LR": oof_full_lr,
        "Full_Ridge": oof_full_ridge,
        "Hierarchical_LR": oof_hier_probs,
    }
    for name, arr in views.items():
        print(f"  {name:18s}: {balanced_accuracy_score(y, arr.argmax(axis=1)):.4f}")
    print(f"  Family Accuracy   : {balanced_accuracy_score(y_fam, oof_fam_probs.argmax(axis=1)):.4f}")

    # Stage 2: Multi-Model Meta-Stackers (LightGBM + XGBoost + Meta-LR)
    print("\nTraining Stage 2 Meta-Stackers (LightGBM + XGBoost + Meta-LR)...")
    X_meta = np.hstack([
        X_sty_raw,
        oof_word_lr, oof_char_lr, oof_char_svc, oof_struct_lr,
        oof_full_lr, oof_full_ridge, oof_hier_probs, oof_fam_probs
    ])

    oof_lgb = np.zeros((n_samples, n_classes))
    oof_xgb = np.zeros((n_samples, n_classes))
    oof_mlp = np.zeros((n_samples, n_classes))

    lgb_params = {
        "objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss",
        "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4,
        "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1,
        "min_child_samples": 20, "reg_alpha": 1.5, "reg_lambda": 5.0,
        "n_estimators": 600, "random_state": 42, "n_jobs": -1, "verbose": -1,
    }
    xgb_params = {
        "objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss",
        "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.5,
        "min_child_weight": 3, "reg_alpha": 1.5, "reg_lambda": 5.0,
        "n_estimators": 600, "random_state": 42, "n_jobs": -1, "early_stopping_rounds": 40,
    }

    for fold in range(5):
        trn_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]

        m_lgb = lgb.LGBMClassifier(**lgb_params)
        m_lgb.fit(X_meta[trn_idx], y[trn_idx], eval_set=[(X_meta[val_idx], y[val_idx])], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_lgb[val_idx] = m_lgb.predict_proba(X_meta[val_idx])

        m_xgb = xgb.XGBClassifier(**xgb_params)
        m_xgb.fit(X_meta[trn_idx], y[trn_idx], eval_set=[(X_meta[val_idx], y[val_idx])], verbose=False)
        oof_xgb[val_idx] = m_xgb.predict_proba(X_meta[val_idx])

        sc_m = StandardScaler()
        m_mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0, max_iter=300, early_stopping=True, random_state=42)
        m_mlp.fit(sc_m.fit_transform(X_meta[trn_idx]), y[trn_idx])
        oof_mlp[val_idx] = m_mlp.predict_proba(sc_m.transform(X_meta[val_idx]))

    s_lgb = balanced_accuracy_score(y, oof_lgb.argmax(axis=1))
    s_xgb = balanced_accuracy_score(y, oof_xgb.argmax(axis=1))
    s_mlp = balanced_accuracy_score(y, oof_mlp.argmax(axis=1))
    print(f"  Stage 2 LightGBM : {s_lgb:.4f}")
    print(f"  Stage 2 XGBoost  : {s_xgb:.4f}")
    print(f"  Stage 2 MLP      : {s_mlp:.4f}")

    # Blend Stage 1 + Stage 2
    oof_s1_blend = 0.30 * oof_full_lr + 0.20 * oof_char_lr + 0.15 * oof_char_svc + 0.10 * oof_word_lr + 0.15 * oof_hier_probs + 0.10 * oof_full_ridge
    s1_b = balanced_accuracy_score(y, oof_s1_blend.argmax(axis=1))
    oof_s2_blend = 0.45 * oof_lgb + 0.45 * oof_xgb + 0.10 * oof_mlp
    s2_b = balanced_accuracy_score(y, oof_s2_blend.argmax(axis=1))

    best_w, best_sc = 0.5, 0.0
    for w in np.linspace(0.0, 1.0, 21):
        p = w * oof_s1_blend + (1 - w) * oof_s2_blend
        sc_v = balanced_accuracy_score(y, p.argmax(axis=1))
        if sc_v > best_sc:
            best_sc, best_w = sc_v, w

    print(f"\n=== FINAL WEEK 03 ENSEMBLE ===")
    print(f"  Stage 1 Multi-View Blend : {s1_b:.4f}")
    print(f"  Stage 2 Multi-GBDT Blend : {s2_b:.4f}")
    print(f"  Final Hybrid (w={best_w:.2f})    : {best_sc:.4f}")

    os.makedirs("artifacts/week_03", exist_ok=True)
    np.save("artifacts/week_03/oof_s1_blend.npy", oof_s1_blend)
    np.save("artifacts/week_03/oof_s2_blend.npy", oof_s2_blend)
    np.save("artifacts/week_03/oof_final.npy", best_w * oof_s1_blend + (1 - best_w) * oof_s2_blend)

    with open("artifacts/week_03/cv_results.json", "w") as f:
        json.dump({
            "week00_baseline": 0.3504,
            "week02_cv": 0.3882,
            "family_accuracy": float(balanced_accuracy_score(y_fam, oof_fam_probs.argmax(axis=1))),
            "stage1_multiview_cv": float(s1_b),
            "stage2_lgb_cv": float(s_lgb),
            "stage2_xgb_cv": float(s_xgb),
            "stage2_mlp_cv": float(s_mlp),
            "stage2_blend_cv": float(s2_b),
            "final_week03_cv": float(best_sc),
            "best_w_s1": float(best_w),
            "runtime_sec": float(time.time() - t0)
        }, f, indent=2)
    print(f"Saved Week 03 CV results in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
