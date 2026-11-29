import re
import math
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb
import os
import json

def extract_rich_stylometrics(texts):
    records = []
    
    discourse_list = [
        r'\bhowever\b', r'\bfurthermore\b', r'\bmoreover\b', r'\bin summary\b',
        r'\boverall\b', r'\bspecifically\b', r'\bfirstly\b', r'\bsecondly\b',
        r'\bfinally\b', r'\bindeed\b', r'\bnotably\b', r'\btherefore\b',
        r'\bthus\b', r'\bconsequently\b', r'\bin addition\b', r'\bto illustrate\b',
        r'\bfor instance\b', r'\bfor example\b', r'\bin conclusion\b', r'\bin fact\b',
        r'\brather\b', r'\bparticularly\b', r'\bessentially\b', r'\bultimately\b',
        r'\bimportantly\b', r'\badditionally\b', r'\balternatively\b', r'\bmeanwhile\b'
    ]
    discourse_regexes = [re.compile(p, re.IGNORECASE) for p in discourse_list]
    
    contractions_pattern = re.compile(
        r"\b(can't|won't|don't|doesn't|didn't|it's|i'm|you're|we're|they're|i've|you've|we've|they've|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|couldn't|shouldn't|wouldn't)\b", 
        re.IGNORECASE
    )

    for text in texts:
        t_len = len(text)
        if t_len == 0:
            records.append({f"feat_{i}": 0.0 for i in range(65)})
            continue
            
        words = re.findall(r'\b[A-Za-z0-9_\'-]+\b', text)
        n_words = len(words)
        word_lens = [len(w) for w in words] if n_words > 0 else [0]
        
        # Sentences split by [.!?]+
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        n_sentences = max(len(sentences), 1)
        sent_word_counts = [len(re.findall(r'\b\w+\b', s)) for s in sentences] if sentences else [0]
        sent_char_counts = [len(s) for s in sentences] if sentences else [0]
        
        # Punctuation counts
        c_emdash = text.count('—') + text.count('–')
        c_dash = text.count('-')
        c_comma = text.count(',')
        c_semicolon = text.count(';')
        c_colon = text.count(':')
        c_excl = text.count('!')
        c_quest = text.count('?')
        c_quote_dbl = text.count('"')
        c_quote_sgl = text.count("'")
        c_paren_open = text.count('(')
        c_paren_close = text.count(')')
        c_bracket = text.count('[') + text.count(']')
        c_brace = text.count('{') + text.count('}')
        c_slash = text.count('/') + text.count('\\')
        c_ellipsis = len(re.findall(r'\.{3,}|…', text))
        c_period = text.count('.')
        
        # Markdown & structure features
        c_hash = text.count('#')
        c_asterisk = text.count('*')
        c_underscore = text.count('_')
        c_backtick = text.count('`')
        c_triple_backtick = text.count('```')
        c_gt = text.count('>')
        
        # Casing & digits
        n_upper = sum(1 for c in text if c.isupper())
        n_lower = sum(1 for c in text if c.islower())
        n_digits = sum(1 for c in text if c.isdigit())
        n_spaces = sum(1 for c in text if c.isspace())
        n_all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
        n_title_words = sum(1 for w in words if w.istitle())
        
        # Lexical diversity
        word_counts = Counter(w.lower() for w in words)
        n_unique_words = len(word_counts)
        ttr = n_unique_words / n_words if n_words > 0 else 0.0
        hapax = sum(1 for w, cnt in word_counts.items() if cnt == 1)
        hapax_ratio = hapax / n_words if n_words > 0 else 0.0
        guiraud = n_unique_words / math.sqrt(n_words) if n_words > 0 else 0.0
        
        # Yule's K characteristic
        m1 = n_words
        m2 = sum(cnt ** 2 for cnt in word_counts.values())
        yules_k = 10000 * (m2 - m1) / (m1 ** 2) if m1 > 1 else 0.0
        
        # Contractions and discourse
        n_contractions = len(contractions_pattern.findall(text))
        n_discourse = sum(len(rgx.findall(text)) for rgx in discourse_regexes)
        
        # Word length distributions
        long_words = sum(1 for wl in word_lens if wl >= 8)
        short_words = sum(1 for wl in word_lens if wl <= 3)
        
        feat = {
            # Length metrics
            "char_count": float(t_len),
            "word_count": float(n_words),
            "sentence_count": float(n_sentences),
            
            # Sentence level stats
            "mean_sent_len_words": float(np.mean(sent_word_counts)),
            "std_sent_len_words": float(np.std(sent_word_counts)),
            "max_sent_len_words": float(np.max(sent_word_counts)),
            "min_sent_len_words": float(np.min(sent_word_counts)),
            "mean_sent_len_chars": float(np.mean(sent_char_counts)),
            "std_sent_len_chars": float(np.std(sent_char_counts)),
            "short_sentences_ratio": float(sum(1 for cnt in sent_word_counts if cnt <= 6) / n_sentences),
            "long_sentences_ratio": float(sum(1 for cnt in sent_word_counts if cnt >= 25) / n_sentences),
            
            # Word level stats
            "mean_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "max_word_len": float(np.max(word_lens)),
            "long_words_ratio": float(long_words / max(n_words, 1)),
            "short_words_ratio": float(short_words / max(n_words, 1)),
            
            # Punctuation frequencies normalized by word count
            "emdash_per_word": float(c_emdash / max(n_words, 1)),
            "dash_per_word": float(c_dash / max(n_words, 1)),
            "comma_per_word": float(c_comma / max(n_words, 1)),
            "semicolon_per_word": float(c_semicolon / max(n_words, 1)),
            "colon_per_word": float(c_colon / max(n_words, 1)),
            "excl_per_word": float(c_excl / max(n_words, 1)),
            "quest_per_word": float(c_quest / max(n_words, 1)),
            "quote_dbl_per_word": float(c_quote_dbl / max(n_words, 1)),
            "quote_sgl_per_word": float(c_quote_sgl / max(n_words, 1)),
            "parens_per_word": float((c_paren_open + c_paren_close) / max(n_words, 1)),
            "brackets_per_word": float(c_bracket / max(n_words, 1)),
            "braces_per_word": float(c_brace / max(n_words, 1)),
            "slash_per_word": float(c_slash / max(n_words, 1)),
            "ellipsis_per_word": float(c_ellipsis / max(n_words, 1)),
            "period_per_word": float(c_period / max(n_words, 1)),
            
            # Punctuation frequencies normalized by char count
            "emdash_per_char": float(c_emdash / t_len),
            "comma_per_char": float(c_comma / t_len),
            "semicolon_per_char": float(c_semicolon / t_len),
            "colon_per_char": float(c_colon / t_len),
            
            # Raw punctuation counts
            "raw_emdash": float(c_emdash),
            "raw_semicolon": float(c_semicolon),
            "raw_colon": float(c_colon),
            "raw_excl": float(c_excl),
            "raw_quest": float(c_quest),
            
            # Markdown and layout
            "hash_count": float(c_hash),
            "asterisk_per_word": float(c_asterisk / max(n_words, 1)),
            "underscore_per_word": float(c_underscore / max(n_words, 1)),
            "backtick_count": float(c_backtick),
            "codeblock_count": float(c_triple_backtick),
            "gt_count": float(c_gt),
            
            # Casing & character ratios
            "upper_char_ratio": float(n_upper / t_len),
            "lower_char_ratio": float(n_lower / t_len),
            "digit_char_ratio": float(n_digits / t_len),
            "space_char_ratio": float(n_spaces / t_len),
            "punct_char_ratio": float((t_len - n_upper - n_lower - n_digits - n_spaces) / t_len),
            "all_caps_words_ratio": float(n_all_caps_words / max(n_words, 1)),
            "title_words_ratio": float(n_title_words / max(n_words, 1)),
            
            # Lexical diversity
            "type_token_ratio": float(ttr),
            "hapax_ratio": float(hapax_ratio),
            "guiraud_index": float(guiraud),
            "yules_k": float(yules_k),
            
            # Discourse and contractions
            "contractions_per_word": float(n_contractions / max(n_words, 1)),
            "discourse_per_word": float(n_discourse / max(n_words, 1)),
            "raw_contractions": float(n_contractions),
            "raw_discourse": float(n_discourse),
        }
        records.append(feat)
        
    return pd.DataFrame(records)

def main():
    print("=== Training Stylometry + N-Grams + LightGBM / Logistic CV Pipeline ===")
    train_df = pd.read_csv("data/train.csv")
    folds_df = pd.read_csv("artifacts/week_00/folds_seed42.csv")
    df = train_df.merge(folds_df[['id', 'fold']], on='id', how='left')
    
    classes = sorted(df['model'].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[m] for m in df['model']])
    folds = df['fold'].values
    n_classes = len(classes)
    n_samples = len(df)
    
    print(f"Dataset shape: {df.shape}, Classes: {n_classes}")
    
    # Extract stylometrics
    print("\n1. Extracting stylometric features...")
    sty_df = extract_rich_stylometrics(df['text'])
    sty_features = sty_df.columns.tolist()
    print(f"Extracted {len(sty_features)} features.")
    
    # 2. Text Vectorizers
    print("\n2. Fitting TF-IDF Vectorizers...")
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b|[!?,:;\-.]",
        min_df=2,
        sublinear_tf=True,
        max_features=12000
    )
    char_vec = TfidfVectorizer(
        analyzer='char',
        ngram_range=(1, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=25000
    )
    
    X_word = word_vec.fit_transform(df['text'])
    X_char = char_vec.fit_transform(df['text'])
    X_tfidf = hstack([X_word, X_char]).tocsr()
    print(f"Sparse TF-IDF shape: {X_tfidf.shape}")
    
    # 3. TruncatedSVD for Dense Embeddings
    print("\n3. Computing SVD components for tree models...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_svd = svd.fit_transform(X_tfidf)
    print(f"SVD shape: {X_svd.shape}, Explained variance: {svd.explained_variance_ratio_.sum():.4f}")
    
    # Combine Stylometrics + SVD
    scaler = StandardScaler()
    X_sty_scaled = scaler.fit_transform(sty_df.values)
    X_dense = np.hstack([X_sty_scaled, X_svd])
    print(f"Dense Feature matrix shape: {X_dense.shape}")
    
    # 4. Out-of-Fold Training & Evaluation
    oof_lr = np.zeros((n_samples, n_classes))
    oof_lgb = np.zeros((n_samples, n_classes))
    oof_lgb_dense_only = np.zeros((n_samples, n_classes))
    oof_hybrid = np.zeros((n_samples, n_classes))
    
    lgb_params = {
        'objective': 'multiclass',
        'num_class': n_classes,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.04,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.75,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'min_child_samples': 15,
        'verbose': -1,
        'n_estimators': 350,
        'random_state': 42,
        'n_jobs': -1
    }
    
    print("\n4. Running 5-Fold Cross Validation...")
    for fold in range(5):
        train_idx = np.where(folds != fold)[0]
        val_idx = np.where(folds == fold)[0]
        
        y_tr, y_va = y[train_idx], y[val_idx]
        
        # A) Logistic Regression on Sparse TF-IDF + Stylometrics
        X_sp_sty = csr_matrix(X_sty_scaled)
        X_all_sparse = hstack([X_tfidf, X_sp_sty]).tocsr()
        
        lr = LogisticRegression(C=2.5, max_iter=1000, random_state=42, solver='lbfgs')
        lr.fit(X_all_sparse[train_idx], y_tr)
        probs_lr = lr.predict_proba(X_all_sparse[val_idx])
        oof_lr[val_idx] = probs_lr
        
        # B) LightGBM on Dense (Stylometrics + SVD)
        X_tr_dense, X_va_dense = X_dense[train_idx], X_dense[val_idx]
        
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(
            X_tr_dense, y_tr,
            eval_set=[(X_va_dense, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        probs_lgb = model_lgb.predict_proba(X_va_dense)
        oof_lgb[val_idx] = probs_lgb
        
        # C) Blend: LogisticRegression + LightGBM
        # 70% LR + 30% LGBM
        probs_blend = 0.65 * probs_lr + 0.35 * probs_lgb
        oof_hybrid[val_idx] = probs_blend
        
        bacc_lr = balanced_accuracy_score(y_va, probs_lr.argmax(axis=1))
        bacc_lgb = balanced_accuracy_score(y_va, probs_lgb.argmax(axis=1))
        bacc_blend = balanced_accuracy_score(y_va, probs_blend.argmax(axis=1))
        
        print(f"Fold {fold}: LR BAcc={bacc_lr:.4f} | LGB Dense BAcc={bacc_lgb:.4f} | Blend BAcc={bacc_blend:.4f}")

    # Overall CV scores
    total_bacc_lr = balanced_accuracy_score(y, oof_lr.argmax(axis=1))
    total_bacc_lgb = balanced_accuracy_score(y, oof_lgb.argmax(axis=1))
    total_bacc_blend = balanced_accuracy_score(y, oof_hybrid.argmax(axis=1))
    
    print("\n" + "="*50)
    print(f"OVERALL 5-FOLD CV RESULTS:")
    print(f"Week 0 Baseline (TF-IDF + LR):               0.3504")
    print(f"TF-IDF + Stylometrics + Logistic Regression: {total_bacc_lr:.4f}")
    print(f"Stylometrics + SVD + LightGBM:              {total_bacc_lgb:.4f}")
    print(f"Hybrid Blend (LR + LightGBM):               {total_bacc_blend:.4f}")
    print("="*50)
    
    # Let's also search for optimal ensemble weight alpha
    best_alpha, best_score = 0.5, 0.0
    for alpha in np.linspace(0.0, 1.0, 21):
        blended = alpha * oof_lr + (1 - alpha) * oof_lgb
        score = balanced_accuracy_score(y, blended.argmax(axis=1))
        if score > best_score:
            best_score = score
            best_alpha = alpha
    print(f"\nOptimal Ensemble: alpha={best_alpha:.2f} (LR) + {1-best_alpha:.2f} (LGBM) => CV Balanced Accuracy: {best_score:.4f}")
    
    # Save OOF predictions
    os.makedirs("artifacts/week_02", exist_ok=True)
    np.save("artifacts/week_02/oof_lr.npy", oof_lr)
    np.save("artifacts/week_02/oof_lgb.npy", oof_lgb)
    np.save("artifacts/week_02/oof_blend.npy", oof_hybrid)
    
    # Save metrics report
    report = {
        "baseline_cv": 0.3504,
        "lr_stylometry_cv": float(total_bacc_lr),
        "lgbm_stylometry_cv": float(total_bacc_lgb),
        "hybrid_blend_cv": float(best_score),
        "optimal_alpha_lr": float(best_alpha)
    }
    with open("artifacts/week_02/cv_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print("CV metrics saved to artifacts/week_02/cv_results.json")

if __name__ == "__main__":
    main()
