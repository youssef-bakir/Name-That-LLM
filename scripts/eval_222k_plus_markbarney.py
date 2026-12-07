import copy
import gc
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score

t0 = time.time()
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
folds = pd.read_csv("data/train_folds.csv")
assert (tr["id"].values == folds["id"].values).all()
tr["fold"] = folds["fold"].values
CLASSES = sorted(tr["model"].unique().tolist())

# Baseline OOF (from artifacts/week_10/oof_222k_logreg.npy)
oof_base = np.load("artifacts/week_10/oof_222k_logreg.npy")
y_tr = tr["model"].values
y_idx = np.array([CLASSES.index(c) for c in y_tr])
bacc_base = balanced_accuracy_score(y_idx, oof_base.argmax(1))
rec_base = recall_score(y_idx, oof_base.argmax(1), average=None, labels=list(range(18)))

pool = pd.read_parquet(
    "data_ext/open_pool/ntl_open_pool.parquet",
    engine="fastparquet",
    columns=[
        "text", "model", "flag_kb_proxy_after_ruling", "max_cos_train",
        "max_sim_train_prompt", "flag_near_train_prompt", "flag_train_prompt_regen",
    ],
)

def norm_prefix(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())[:120]

tr_prefixes = set(tr["text"].map(norm_prefix))
clean = (
    pool[
        pool["model"].isin(CLASSES)
        & (~pool["flag_kb_proxy_after_ruling"].fillna(True))
        & (pool["max_cos_train"].fillna(1.0) < 0.35)
        & (pool["max_sim_train_prompt"].fillna(1.0) < 0.45)
        & (~pool["flag_near_train_prompt"].fillna(True))
        & (~pool["flag_train_prompt_regen"].fillna(True))
        & (~pool["text"].map(norm_prefix).isin(tr_prefixes))
    ][["text", "model"]]
    .copy()
)
clean["w_src"] = 1.0
del pool
gc.collect()

mb = pd.read_csv("data_ext/claude_5models/passages.csv")[["text", "model"]].copy()
mb = mb[mb["model"].isin(CLASSES) & (~mb["text"].map(norm_prefix).isin(tr_prefixes))].copy()
mb["w_src"] = 0.5
mb_models = set(mb["model"].unique())

comb = pd.concat([clean, mb], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
print(f"Combined pool: clean={len(clean)} + markbarney={len(mb)} -> {len(comb)} ({time.time()-t0:.1f}s)")

vw = HashingVectorizer(ngram_range=(1, 2), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)
vc = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)

def featurize(texts):
    return hstack([vw.transform(texts), vc.transform(texts)]).tocsr()

X_tr = featurize(tr["text"].fillna("").astype(str))

# Balanced class weights computed on effective weight sum per class
eff_counts = comb.groupby("model")["w_src"].sum().to_dict()
total_eff = sum(eff_counts.values())
cls_w = {c: (total_eff / (len(CLASSES) * eff_counts[c])) for c in CLASSES}

BS = 10000
clf_pool = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=42)
for start in range(0, len(comb), BS):
    end = min(start + BS, len(comb))
    Xb = featurize(comb["text"].iloc[start:end].fillna("").astype(str))
    yb = comb["model"].iloc[start:end].values
    ws = comb["w_src"].iloc[start:end].values
    wb = np.array([cls_w[c] * w for c, w in zip(yb, ws)], dtype=np.float32)
    clf_pool.partial_fit(Xb, yb, classes=np.array(CLASSES), sample_weight=wb)

oof_new = np.zeros((len(tr), len(CLASSES)), dtype=np.float32)
for f in range(5):
    trn_m = tr["fold"].values != f
    val_m = tr["fold"].values == f
    clf = copy.deepcopy(clf_pool)
    clf.partial_fit(X_tr[trn_m], y_tr[trn_m], classes=np.array(CLASSES), sample_weight=np.ones(trn_m.sum(), dtype=np.float32))
    oof_new[val_m] = clf.predict_proba(X_tr[val_m])

bacc_new = balanced_accuracy_score(y_idx, oof_new.argmax(1))
rec_new = recall_score(y_idx, oof_new.argmax(1), average=None, labels=list(range(18)))
np.save("artifacts/week_10/oof_222k_markbarney_logreg.npy", oof_new)

print(f"\n*** OOF Balanced Accuracy: Baseline={bacc_base:.4f} -> +Markbarney(w=0.5)={bacc_new:.4f} (delta={bacc_new-bacc_base:+.4f}) ***")
print("\n=== Per-Class Recall (Before vs After) ===")
print(f"{'Model':24s} {'InMB':>4s} {'Before':>8s} {'After':>8s} {'Delta':>8s}")
for i, c in enumerate(CLASSES):
    in_mb = "YES" if c in mb_models else "NO"
    print(f"{c:24s} {in_mb:>4s} {rec_base[i]:8.4f} {rec_new[i]:8.4f} {rec_new[i]-rec_base[i]:+8.4f}")
