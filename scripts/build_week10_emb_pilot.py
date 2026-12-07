import json
from pathlib import Path

nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

def md(text):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

def code(text):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)})

md(
    "# Name That LLM — Week 10: Frozen Multi-Layer Embeddings Pilot (20k Clean Open Pool)\n\n"
    "1. Strict leakage filter on `ntl_open_pool.parquet` + canonical `GroupKFold(5)` on `train.csv`.\n"
    "2. **Speed Benchmark** on first 1,000 rows (`sec/1k`, projected `20k` & `222k` runtime).\n"
    "3. Extract **mean-pooled fp16** hidden states from layers `[8, 14, 20, 28]` of `Qwen2.5-1.5B-Instruct` in sharded `.npy` files (`5,000` rows/shard).\n"
    "4. Evaluate `Pool-Only -> train.csv` (per-layer & concatenated) + `Pool + Train (w=1.0)` on exact 5-fold OOF."
)

code("""import os, re, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoTokenizer, AutoModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

DATA_DIR = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
POOL_PATH = next(str(p) for p in Path('/kaggle/input').rglob('ntl_open_pool.parquet'))
QWEN_DIR = next(str(p.parent) for p in Path('/kaggle/input').rglob('config.json') if 'qwen' in str(p).lower())
print('DATA_DIR:', DATA_DIR)
print('POOL_PATH:', POOL_PATH)
print('QWEN_DIR:', QWEN_DIR)
""")

code("""# 1. Canonical Folds + Strict Clean Pool (19,800 balanced rows = 1,100/model)
train_df = pd.read_csv(f'{DATA_DIR}/train.csv').sort_values('id').reset_index(drop=True)
CLASSES = sorted(train_df['model'].unique().tolist())
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}

gkf = GroupKFold(n_splits=5)
train_df['fold'] = -1
for f, (_, va_idx) in enumerate(gkf.split(train_df, train_df['model'], train_df['prompt_id'])):
    train_df.loc[va_idx, 'fold'] = f
assert (train_df['fold'] >= 0).all()

pool_df = pd.read_parquet(POOL_PATH, columns=['id', 'text', 'model', 'flag_kb_proxy_after_ruling', 'max_cos_train', 'max_sim_train_prompt', 'flag_near_train_prompt', 'flag_train_prompt_regen'])
def norm_prefix(s): return re.sub(r'[^a-z0-9]+', '', str(s).lower())[:120]
tr_prefixes = set(train_df['text'].map(norm_prefix))

clean_pool = pool_df[
    pool_df['model'].isin(CLASSES)
    & (~pool_df['flag_kb_proxy_after_ruling'].fillna(True))
    & (pool_df['max_cos_train'].fillna(1.0) < 0.35)
    & (pool_df['max_sim_train_prompt'].fillna(1.0) < 0.45)
    & (~pool_df['flag_near_train_prompt'].fillna(True))
    & (~pool_df['flag_train_prompt_regen'].fillna(True))
    & (~pool_df['text'].map(norm_prefix).isin(tr_prefixes))
].copy().reset_index(drop=True)
del pool_df; gc.collect()

PER_CLS = 1100  # 1,100 * 18 = 19,800 (~20k)
pilot_pool = (
    clean_pool.groupby('model', group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), PER_CLS), random_state=42))
    .sample(frac=1.0, random_state=42)
    .reset_index(drop=True)
)
print(f'Clean pool: {len(clean_pool)} | 20k Pilot sample: {len(pilot_pool)}')
""")

code("""# 2. Load Qwen2.5-1.5B-Instruct (FP16) & Extract Sharded Multi-Layer Embeddings
LAYERS = [8, 14, 20, 28]
MAX_LEN = 320
BS = 32

tok = AutoTokenizer.from_pretrained(QWEN_DIR, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'

mdl = AutoModel.from_pretrained(QWEN_DIR, torch_dtype=torch.float16, output_hidden_states=True).to(device)
mdl.eval()
print('Loaded Qwen layers:', mdl.config.num_hidden_layers, '| hidden_size:', mdl.config.hidden_size)

@torch.inference_mode()
def extract_batch_emb(texts):
    n = len(texts)
    H = mdl.config.hidden_size
    out_arr = np.zeros((n, len(LAYERS), H), dtype=np.float16)
    # Sort by length for faster inference, then restore order
    order = np.argsort([len(t) for t in texts])
    for i in range(0, n, BS):
        idxs = order[i:i+BS]
        batch_txt = [str(texts[j]) for j in idxs]
        enc = tok(batch_txt, truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attn = enc['attention_mask'].to(device)
        hs = mdl(input_ids=input_ids, attention_mask=attn).hidden_states
        m = attn.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1e-6)
        layer_vecs = []
        for l_idx in LAYERS:
            pooled = (hs[l_idx].float() * m).sum(dim=1) / denom
            pooled = F.normalize(pooled, p=2, dim=-1)
            layer_vecs.append(pooled.half().cpu().numpy())
        out_arr[idxs] = np.stack(layer_vecs, axis=1)
    return out_arr

# Speed benchmark on first 1,000 rows
t_bench = time.time()
_ = extract_batch_emb(pilot_pool['text'].iloc[:1000].tolist())
sec_1k = time.time() - t_bench
print(f'*** SPEED BENCHMARK: {sec_1k:.2f}s per 1,000 rows | Projected 20k: {sec_1k*20/60:.1f} min | Projected 222k: {sec_1k*222.6/3600:.2f} hours ***')

# Extract train.csv (2,699 rows)
os.makedirs('/kaggle/working/emb_shards', exist_ok=True)
t0 = time.time()
X_tr_layers = extract_batch_emb(train_df['text'].tolist())
np.save('/kaggle/working/emb_shards/train_emb_fp16.npy', X_tr_layers)
print(f'Extracted train.csv {X_tr_layers.shape} in {time.time()-t0:.1f}s')

# Extract 20k Pilot Pool in shards of 5,000
SHARD_SZ = 5000
pool_shards = []
for s_idx, start in enumerate(range(0, len(pilot_pool), SHARD_SZ)):
    end = min(start + SHARD_SZ, len(pilot_pool))
    ts = time.time()
    emb_s = extract_batch_emb(pilot_pool['text'].iloc[start:end].tolist())
    np.save(f'/kaggle/working/emb_shards/pool_shard_{s_idx}.npy', emb_s)
    pool_shards.append(emb_s)
    print(f'  Saved shard {s_idx} [{start}:{end}] shape={emb_s.shape} in {time.time()-ts:.1f}s')

X_pool_layers = np.concatenate(pool_shards, axis=0)
y_pool = pilot_pool['model'].map(CLS2IDX).values
y_tr = train_df['model'].map(CLS2IDX).values
""")

code("""# 3. Evaluate Frozen Multi-Layer Embeddings: Per-Layer & Concatenated
print('=== A. Pool-Only (19,800) -> train.csv (2,699) ===')
for li, l_num in enumerate(LAYERS):
    Xp = X_pool_layers[:, li, :].astype(np.float32)
    Xt = X_tr_layers[:, li, :].astype(np.float32)
    clf = LogisticRegression(C=2.0, max_iter=300, solver='lbfgs', random_state=42)
    clf.fit(Xp, y_pool)
    bacc = balanced_accuracy_score(y_tr, clf.predict(Xt))
    print(f'  Layer {l_num:2d} -> train.csv BAcc: {bacc:.4f}')

# Concatenated all 4 layers (6,144 dims)
Xp_all = X_pool_layers.reshape(len(X_pool_layers), -1).astype(np.float32)
Xt_all = X_tr_layers.reshape(len(X_tr_layers), -1).astype(np.float32)
clf_all = LogisticRegression(C=1.0, max_iter=300, solver='lbfgs', random_state=42)
clf_all.fit(Xp_all, y_pool)
probs_pool_only = clf_all.predict_proba(Xt_all)
bacc_all = balanced_accuracy_score(y_tr, probs_pool_only.argmax(1))
print(f'*** Concat Layers {LAYERS} Pool-Only -> train.csv BAcc: {bacc_all:.4f} ***')
np.save('/kaggle/working/emb_shards/oof_pool_only_probs.npy', probs_pool_only)

# Exact 5-Fold Comparison: Pool-Only vs Pool + 4 Train Folds (w=1.0)
print('\\n=== B. Exact 5-Fold OOF Comparison ===')
fold_bacc_pool = []
oof_plus_trn = np.zeros((len(train_df), len(CLASSES)), dtype=np.float32)
for f in range(5):
    trn_m = (train_df['fold'].values != f)
    val_m = (train_df['fold'].values == f)
    fold_bacc_pool.append(balanced_accuracy_score(y_tr[val_m], probs_pool_only[val_m].argmax(1)))
    X_comb = np.vstack([Xp_all, Xt_all[trn_m]])
    y_comb = np.concatenate([y_pool, y_tr[trn_m]])
    clf_f = LogisticRegression(C=1.0, max_iter=300, solver='lbfgs', random_state=42+f)
    clf_f.fit(X_comb, y_comb)
    oof_plus_trn[val_m] = clf_f.predict_proba(Xt_all[val_m])

print(f'  5-Fold Avg (Pool-Only):          {np.mean(fold_bacc_pool):.4f}')
print(f'  5-Fold OOF (Pool + Train w=1.0): {balanced_accuracy_score(y_tr, oof_plus_trn.argmax(1)):.4f}')
np.save('/kaggle/working/emb_shards/oof_pool_plus_trn_probs.npy', oof_plus_trn)
""")

Path("notebooks").mkdir(exist_ok=True)
Path("kaggle_week10_emb_pilot").mkdir(exist_ok=True)
nb_path = Path("notebooks/week_10_emb_pilot_20k.ipynb")
nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
(Path("kaggle_week10_emb_pilot") / "week_10_emb_pilot_20k.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

meta = {
    "id": "abdallahayman22/name-that-llm-week-10-emb-pilot-20k",
    "title": "Name That LLM - Week 10 Emb Pilot 20k",
    "code_file": "week_10_emb_pilot_20k.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "machine_shape": "NvidiaTeslaT4",
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [
        "crtproduction/name-that-llm-open-pool"
    ],
    "competition_sources": [
        "name-that-llm"
    ],
    "kernel_sources": [],
    "model_sources": [
        "qwen-lm/qwen2.5/transformers/1.5b-instruct/1"
    ]
}
(Path("kaggle_week10_emb_pilot") / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Built Week 10 20k Emb Pilot successfully!")
