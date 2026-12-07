import gc
import json
import re
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

t0 = time.time()
ds_dir = Path("artifacts/week_10_ds")
ds_dir.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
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

vw = HashingVectorizer(ngram_range=(1, 2), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)
vc = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, lowercase=False, dtype=np.float32, alternate_sign=False)

def featurize(texts):
    return hstack([vw.transform(texts), vc.transform(texts)]).tocsr()

n_pool = len(clean)
cls_counts = clean["model"].value_counts().to_dict()
cls_w = {c: (n_pool / (len(CLASSES) * cls_counts[c])) for c in CLASSES}

BS = 10000
clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=42)

for start in range(0, n_pool, BS):
    end = min(start + BS, n_pool)
    Xb = featurize(clean["text"].iloc[start:end])
    yb = clean["model"].iloc[start:end].values
    wb = np.array([cls_w[c] for c in yb], dtype=np.float32)
    clf.partial_fit(Xb, yb, classes=np.array(CLASSES), sample_weight=wb)
    if (start // BS) % 5 == 0:
        print(f"  Streamed {end}/{n_pool} ({time.time()-t0:.1f}s)")

# Final pass over all 2,699 official train rows (w=1.0)
X_tr = featurize(tr["text"].fillna("").astype(str))
y_tr = tr["model"].values
clf.partial_fit(X_tr, y_tr, classes=np.array(CLASSES), sample_weight=np.ones(len(tr), dtype=np.float32))
assert list(clf.classes_) == CLASSES

bundle = {
    "model": clf,
    "vw": vw,
    "vc": vc,
    "classes": CLASSES,
}
joblib.dump(bundle, ds_dir / "logreg_222k_bundle.joblib", compress=3)

infer_code = '''import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

def predict_probs(test_csv_path, bundle_path, out_npy_path=None):
    test_df = pd.read_csv(test_csv_path).reset_index(drop=True)
    bundle = joblib.load(bundle_path)
    vw, vc, clf, classes = bundle["vw"], bundle["vc"], bundle["model"], bundle["classes"]
    assert list(clf.classes_) == classes
    assert len(classes) == 18
    texts = test_df["text"].fillna("").astype(str)
    X = hstack([vw.transform(texts), vc.transform(texts)]).tocsr()
    probs = clf.predict_proba(X).astype(np.float32)
    assert probs.shape == (len(test_df), 18), f"Unexpected shape {probs.shape}"
    assert np.isfinite(probs).all(), "NaN/Inf in predicted probabilities!"
    if out_npy_path:
        np.save(out_npy_path, probs)
    return probs, test_df["id"].astype(str).tolist(), classes

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--out_npy", required=True)
    args = p.parse_args()
    probs, ids, classes = predict_probs(args.test_csv, args.bundle, args.out_npy)
    print(f"Saved {args.out_npy} shape={probs.shape} finite={np.isfinite(probs).all()}")
'''
(ds_dir / "infer_logreg_222k.py").write_text(infer_code, encoding="utf-8")

meta = {
    "title": "NTL Week 10 LogReg 222k",
    "id": "abdallahayman22/ntl-week10-logreg-222k",
    "licenses": [{"name": "CC0-1.0"}],
}
(ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"Saved bundle & metadata to {ds_dir} in {time.time()-t0:.1f}s")
