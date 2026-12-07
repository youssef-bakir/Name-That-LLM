"""Train the demo model on the full training set and save it to demo/model.joblib.

Run from the repository root:
    python demo/train_demo_model.py          # train and save
    python demo/train_demo_model.py --cv     # also report 5-fold CV on the frozen folds (slower)
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import NameThatLLMClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--folds", default=str(ROOT / "artifacts" / "week_00" / "folds_seed42.csv"))
    ap.add_argument("--out", default=str(ROOT / "demo" / "model.joblib"))
    ap.add_argument("--cv", action="store_true", help="report 5-fold CV before training the final model")
    args = ap.parse_args()

    df = pd.read_csv(args.train)
    print(f"Loaded {len(df)} passages, {df['model'].nunique()} models")

    if args.cv:
        folds = pd.read_csv(args.folds)
        fold_col = "fold" if "fold" in folds.columns else folds.columns[-1]
        fold = df[["id"]].merge(folds[["id", fold_col]], on="id", how="left")[fold_col].values
        preds = pd.Series(index=df.index, dtype=object)
        for k in sorted(set(fold)):
            trn, val = fold != k, fold == k
            m = NameThatLLMClassifier().fit(df.loc[trn, "text"], df.loc[trn, "model"])
            preds[val] = m.predict(df.loc[val, "text"])
            print(f"  fold {k}: {balanced_accuracy_score(df.loc[val, 'model'], preds[val]):.4f}")
        print(f"CV balanced accuracy: {balanced_accuracy_score(df['model'], preds):.4f}")

    t = time.time()
    model = NameThatLLMClassifier().fit(df["text"], df["model"])
    joblib.dump(model, args.out, compress=3)
    print(f"Saved {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
