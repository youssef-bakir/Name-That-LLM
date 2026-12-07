import argparse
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
