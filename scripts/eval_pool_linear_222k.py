import gc
import re
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score

t0 = time.time()
tr = pd.read_csv('data/train.csv').sort_values('id').reset_index(drop=True)
folds = pd.read_csv('data/train_folds.csv')
assert (tr['id'].values == folds['id'].values).all()
tr['fold'] = folds['fold'].values
test = pd.read_csv('data/test.csv').sort_values('id').reset_index(drop=True)

pool = pd.read_parquet('data_ext/open_pool/ntl_open_pool.parquet', engine='fastparquet', columns=['text', 'model', 'flag_kb_proxy_after_ruling', 'max_cos_train', 'max_sim_train_prompt', 'flag_near_train_prompt', 'flag_train_prompt_regen'])
CLASSES = sorted(tr['model'].unique().tolist())

def norm_prefix(s):
    return re.sub(r'[^a-z0-9]+', '', str(s).lower())[:120]

tr_prefixes = set(tr['text'].map(norm_prefix))
clean = pool[
    pool['model'].isin(CLASSES)
    & (~pool['flag_kb_proxy_after_ruling'].fillna(True))
    & (pool['max_cos_train'].fillna(1.0) < 0.35)
    & (pool['max_sim_train_prompt'].fillna(1.0) < 0.45)
    & (~pool['flag_near_train_prompt'].fillna(True))
    & (~pool['flag_train_prompt_regen'].fillna(True))
    & (~pool['text'].map(norm_prefix).isin(tr_prefixes))
][['text', 'model']].sample(frac=1.0, random_state=42).reset_index(drop=True)
del pool
gc.collect()
print(f"Clean pool (shuffled): {len(clean)} rows ({time.time()-t0:.1f}s)")

vw = HashingVectorizer(ngram_range=(1, 2), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)
vc = HashingVectorizer(analyzer='char', ngram_range=(3, 4), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)

def featurize(texts):
    return hstack([vw.transform(texts), vc.transform(texts)]).tocsr()

X_tr = featurize(tr['text'])
X_test = featurize(test['text'])
y_tr = tr['model'].values

n_pool = len(clean)
cls_counts = clean['model'].value_counts().to_dict()
cls_w = {c: (n_pool / (len(CLASSES) * cls_counts[c])) for c in CLASSES}

import copy
BS = 10000
clf_pool = SGDClassifier(loss='log_loss', alpha=1e-5, random_state=42)

t1 = time.time()
for start in range(0, n_pool, BS):
    end = min(start + BS, n_pool)
    Xb = featurize(clean['text'].iloc[start:end])
    yb = clean['model'].iloc[start:end].values
    wb = np.array([cls_w[c] for c in yb], dtype=np.float32)
    clf_pool.partial_fit(Xb, yb, classes=np.array(CLASSES), sample_weight=wb)
    if (start // BS) % 5 == 0:
        print(f"  Streamed {end}/{n_pool} ({time.time()-t1:.1f}s)")

pred_pool_only = clf_pool.predict(X_tr)
print(f"*** Pool-Only (222k) -> train.csv BAcc: {balanced_accuracy_score(y_tr, pred_pool_only):.4f} ({time.time()-t1:.1f}s)")

oof_preds = np.empty(len(tr), dtype=object)
oof_probs = np.zeros((len(tr), len(CLASSES)), dtype=np.float32)
for f in range(5):
    trn_mask = (tr['fold'].values != f)
    val_mask = (tr['fold'].values == f)
    clf = copy.deepcopy(clf_pool)
    w_trn = np.full(trn_mask.sum(), 5.0, dtype=np.float32)
    for _ in range(5):
        clf.partial_fit(X_tr[trn_mask], y_tr[trn_mask], classes=np.array(CLASSES), sample_weight=w_trn)
    probs = clf.predict_proba(X_tr[val_mask])
    oof_probs[val_mask] = probs
    oof_preds[val_mask] = np.array(CLASSES)[probs.argmax(1)]
    print(f"  Fold {f} Val BAcc: {balanced_accuracy_score(y_tr[val_mask], oof_preds[val_mask]):.4f}")

bacc = balanced_accuracy_score(y_tr, oof_preds)
print(f"*** Full 222k Pool + 5-Fold Train OOF BAcc: {bacc:.4f} (total {time.time()-t0:.1f}s) ***")

test_clf = copy.deepcopy(clf_pool)
w_full = np.full(len(y_tr), 5.0, dtype=np.float32)
for _ in range(5):
    test_clf.partial_fit(X_tr, y_tr, classes=np.array(CLASSES), sample_weight=w_full)
test_probs = test_clf.predict_proba(X_test)
assert np.array_equal(test_clf.classes_, np.array(CLASSES))
assert oof_probs.shape == (len(tr), len(CLASSES))
assert test_probs.shape == (len(test), len(CLASSES))
assert np.isfinite(oof_probs).all() and np.isfinite(test_probs).all()

out_path = 'data_ext/open_pool/linear_222k_oof_and_test_v1.npz'
np.savez(
    out_path,
    oof_probabilities=oof_probs,
    oof_ids=tr['id'].to_numpy(dtype=str),
    test_probabilities=test_probs,
    test_ids=test['id'].to_numpy(dtype=str),
    classes=np.asarray(CLASSES),
)
print(f"Saved aligned OOF and test probabilities to {out_path}")
