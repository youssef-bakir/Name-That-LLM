import copy
import gc
import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score

t0 = time.time()
out_dir = Path("artifacts/week_10")
out_dir.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
folds = pd.read_csv("data/train_folds.csv")
assert (tr["id"].values == folds["id"].values).all(), "train_folds.csv ID order mismatch!"
tr["fold"] = folds["fold"].values

te = pd.read_csv("data/test.csv").reset_index(drop=True)
CLASSES = sorted(tr["model"].unique().tolist())
assert len(CLASSES) == 18

pool = pd.read_parquet(
    "data_ext/open_pool/ntl_open_pool.parquet",
    engine="fastparquet",
    columns=[
        "text",
        "model",
        "flag_kb_proxy_after_ruling",
        "max_cos_train",
        "max_sim_train_prompt",
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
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
    .sample(frac=1.0, random_state=42)
    .reset_index(drop=True)
)
del pool
gc.collect()
print(f"Clean pool: {len(clean)} rows ({time.time()-t0:.1f}s)")

vw = HashingVectorizer(ngram_range=(1, 2), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)
vc = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)

def featurize(texts):
    return hstack([vw.transform(texts), vc.transform(texts)]).tocsr()

X_tr = featurize(tr["text"].fillna("").astype(str))
y_tr = tr["model"].values
X_te = featurize(te["text"].fillna("").astype(str))

n_pool = len(clean)
cls_counts = clean["model"].value_counts().to_dict()
cls_w = {c: (n_pool / (len(CLASSES) * cls_counts[c])) for c in CLASSES}

BS = 10000
clf_pool = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=42)

t1 = time.time()
for start in range(0, n_pool, BS):
    end = min(start + BS, n_pool)
    Xb = featurize(clean["text"].iloc[start:end])
    yb = clean["model"].iloc[start:end].values
    wb = np.array([cls_w[c] for c in yb], dtype=np.float32)
    clf_pool.partial_fit(Xb, yb, classes=np.array(CLASSES), sample_weight=wb)
    if (start // BS) % 5 == 0:
        print(f"  Streamed {end}/{n_pool} ({time.time()-t1:.1f}s)")

oof_probs = np.zeros((len(tr), len(CLASSES)), dtype=np.float32)
test_probs = np.zeros((len(te), len(CLASSES)), dtype=np.float32)

for f in range(5):
    trn_mask = tr["fold"].values != f
    val_mask = tr["fold"].values == f
    clf = copy.deepcopy(clf_pool)
    w_trn = np.ones(trn_mask.sum(), dtype=np.float32)
    clf.partial_fit(X_tr[trn_mask], y_tr[trn_mask], classes=np.array(CLASSES), sample_weight=w_trn)
    assert list(clf.classes_) == CLASSES
    oof_probs[val_mask] = clf.predict_proba(X_tr[val_mask])
    test_probs += clf.predict_proba(X_te) / 5.0
    fold_bacc = balanced_accuracy_score(y_tr[val_mask], np.array(CLASSES)[oof_probs[val_mask].argmax(1)])
    print(f"  Fold {f} Val BAcc: {fold_bacc:.4f}")

oof_bacc = balanced_accuracy_score(y_tr, np.array(CLASSES)[oof_probs.argmax(1)])
assert oof_probs.shape == (len(tr), 18) and np.isfinite(oof_probs).all()
assert test_probs.shape == (len(te), 18) and np.isfinite(test_probs).all()

np.save(out_dir / "oof_222k_logreg.npy", oof_probs)
np.save(out_dir / "test_222k_logreg.npy", test_probs)
(out_dir / "meta.json").write_text(
    json.dumps(
        {
            "classes": CLASSES,
            "train_ids": tr["id"].astype(str).tolist(),
            "test_ids": te["id"].astype(str).tolist(),
            "oof_bacc": float(oof_bacc),
            "runtime_s": float(time.time() - t0),
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"*** 222k LogReg 5-Fold OOF Balanced Accuracy: {oof_bacc:.4f} (total {time.time()-t0:.1f}s) ***")
