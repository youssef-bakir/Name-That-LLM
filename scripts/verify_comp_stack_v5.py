from kaggle.api.kaggle_api_extended import KaggleApi
import json
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report

api = KaggleApi()
api.authenticate()
api.kernels_output(
    'abdallahayman22/name-that-llm-week-10-comp-stack-oof',
    'kaggle_week10_comp_stack/output',
    file_pattern=r'(comp_.*\.npy|comp_meta\.json)$',
    force=True,
    quiet=False,
)

tr = pd.read_csv('data/train.csv').reset_index(drop=True)
folds = pd.read_csv('data/train_folds.csv')
id2fold = dict(zip(folds['id'], folds['fold']))
tr['fold'] = tr['id'].map(id2fold)
val_df = tr[tr['fold'] == 0].reset_index(drop=True)
CLASSES = sorted(tr['model'].unique().tolist())

logits = np.load('kaggle_week10_comp_stack/output/comp_logit.npy')
meta = json.load(open('kaggle_week10_comp_stack/output/comp_meta.json'))

assert logits.shape == (len(val_df), 18), f"Shape mismatch: {logits.shape} vs {(len(val_df), 18)}"
assert meta['labels'] == CLASSES, f"Labels mismatch: {meta['labels']}"
assert meta['ids'] == val_df['id'].astype(str).tolist(), "ID order mismatch!"
assert np.isfinite(logits).all(), "NaN or Inf found in logits!"

preds = [CLASSES[i] for i in logits.argmax(1)]
bacc = balanced_accuracy_score(val_df['model'], preds)
print("=== ALL ASSERTIONS PASSED ===")
print(f"Logits shape: {logits.shape} | finite: True | runtime_meta: {meta.get('seconds'):.1f}s")
print(f"*** COMP_STACK (noq35) Fold 0 OOF Balanced Accuracy: {bacc:.4f} ***")
print(classification_report(val_df['model'], preds, digits=3))

log_lines = open('kaggle_week10_comp_stack/output/name-that-llm-week-10-comp-stack-oof.log', encoding='utf-8').read().splitlines()
for l in log_lines[-25:]:
    if 'COMP_STACK' in l or 'SMOKE' in l or 'COMP STACK DONE' in l or 'Writing' in l:
        print(l[:220])
