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
    "# Name That LLM — Week 10 Pilot: DeBERTa-v3-large + Weighted Multi-Layer Pooling on Clean Open Pool\n\n"
    "1. Strict leakage filter on `ntl_open_pool.parquet` (removing `flag_kb_proxy_after_ruling`, `max_cos_train >= 0.35`, `max_sim_train_prompt >= 0.45`, and normalized 120-char prefix overlap).\n"
    "2. Fixed canonical `GroupKFold(5)` on `prompt_id` (sorted by `id`) matching `data/train_folds.csv`.\n"
    "3. **All 24 layers unfrozen** with Layer-wise LR Decay (`LLRD=0.92`), **Weighted Multi-Layer Pooling** across all 24 hidden layers, **Typography Token Injection**, and **Multi-Sample Dropout**.\n"
    "4. Pilot on **9,000 balanced pool rows (500/model) + Fold 0 train** (3 epochs, FP32 + grad checkpointing) to verify Val BAcc >> `0.4185` (Week 7 Fold 0) before full-scale 5-fold training."
)

code("""import os, re, time, json, math, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

DATA_DIR = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
POOL_PATH = next(str(p) for p in Path('/kaggle/input').rglob('ntl_open_pool.parquet'))
DEB_DIR = next(str(p.parent) for p in Path('/kaggle/input').rglob('config.json') if 'deberta' in str(p).lower())
print('DATA_DIR:', DATA_DIR)
print('POOL_PATH:', POOL_PATH)
print('DEB_DIR:', DEB_DIR)
""")

code("""# 1. Canonical Train Folds & Strict Leakage-Free Open Pool Filtering
train_df = pd.read_csv(f'{DATA_DIR}/train.csv').sort_values('id').reset_index(drop=True)
CLASSES = sorted(train_df['model'].unique().tolist())
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == 18, f'Expected 18 classes, got {len(CLASSES)}'

gkf = GroupKFold(n_splits=5)
train_df['fold'] = -1
for f, (_, va_idx) in enumerate(gkf.split(train_df, train_df['model'], train_df['prompt_id'])):
    train_df.loc[va_idx, 'fold'] = f
assert (train_df['fold'] >= 0).all()
print('Train fold counts:', train_df['fold'].value_counts().sort_index().to_dict())

pool_df = pd.read_parquet(POOL_PATH)
n_raw = len(pool_df)
# Strict filters
m_label = pool_df['model'].isin(CLASSES)
m_kb = ~pool_df['flag_kb_proxy_after_ruling'].fillna(True)
m_cos = (pool_df['max_cos_train'].fillna(1.0) < 0.35) & (pool_df['max_sim_train_prompt'].fillna(1.0) < 0.45)
m_flags = (~pool_df['flag_near_train_prompt'].fillna(True)) & (~pool_df['flag_train_prompt_regen'].fillna(True))

def norm_prefix(s):
    return re.sub(r'[^a-z0-9]+', '', str(s).lower())[:120]

tr_prefixes = set(train_df['text'].map(norm_prefix))
m_prefix = ~pool_df['text'].map(norm_prefix).isin(tr_prefixes)

clean_pool = pool_df[m_label & m_kb & m_cos & m_flags & m_prefix].copy().reset_index(drop=True)
print(f'Pool filtering: raw={n_raw} -> clean={len(clean_pool)} (removed {n_raw - len(clean_pool)})')
print('  removed by label:', (~m_label).sum(), '| kb_proxy:', (~m_kb).sum(),
      '| cos/sim:', (~m_cos).sum(), '| flags:', (~m_flags).sum(), '| prefix120:', (~m_prefix).sum())

# Sample 500 per model = 9,000 rows for fast 1-hour Fold-0 pilot
PILOT_PER_CLASS = 500
pilot_pool = (
    clean_pool.groupby('model', group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), PILOT_PER_CLASS), random_state=42))
    .reset_index(drop=True)
)
print('Pilot pool shape:', pilot_pool.shape)
print(pilot_pool['model'].value_counts().sort_index().to_dict())
""")

code("""# 2. Typography-Preserving Token Injection + Dataset
TYPO_MAP = [
    (' \\u2014 ', ' [EM_SP] '),
    ('\\u2014', ' [EM_NOSP] '),
    ('\\u2019', '[CURLY_APOS]'),
    ("'", '[STR_APOS]'),
    ('\\u201c', '[CURLY_OQ]'),
    ('\\u201d', '[CURLY_CQ]'),
    ('"', '[STR_Q]'),
]
SPECIAL_TOKENS = ['[EM_SP]', '[EM_NOSP]', '[CURLY_APOS]', '[STR_APOS]', '[CURLY_OQ]', '[CURLY_CQ]', '[STR_Q]']

def inject_typography(text):
    s = str(text)
    for k, v in TYPO_MAP:
        s = s.replace(k, v)
    return s

tok = AutoTokenizer.from_pretrained(DEB_DIR, use_fast=False)
num_added = tok.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS})
print('Added typography tokens:', num_added, '| New vocab size:', len(tok))

class TextClsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=320):
        self.texts = [inject_typography(t) for t in texts]
        self.labels = labels
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(self.texts[idx], truncation=True, max_length=self.max_len, padding=False)
        item = {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask']}
        if self.labels is not None:
            item['labels'] = int(self.labels[idx])
        return item

def collate_fn(batch):
    max_l = max(len(x['input_ids']) for x in batch)
    pad_id = tok.pad_token_id or 0
    ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_l), dtype=torch.long)
    for i, x in enumerate(batch):
        l = len(x['input_ids'])
        ids[i, :l] = torch.tensor(x['input_ids'], dtype=torch.long)
        mask[i, :l] = torch.tensor(x['attention_mask'], dtype=torch.long)
    out = {'input_ids': ids, 'attention_mask': mask}
    if 'labels' in batch[0]:
        out['labels'] = torch.tensor([x['labels'] for x in batch], dtype=torch.long)
    return out
""")

code("""# 3. Weighted Multi-Layer Pooling DeBERTa-v3-large (All 24 Layers Unfrozen + Multi-Sample Dropout)
class WeightedLayerDeberta(nn.Module):
    def __init__(self, model_dir, vocab_size, num_classes=18):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_dir, output_hidden_states=True)
        self.backbone = AutoModel.from_pretrained(model_dir, config=cfg)
        self.backbone.resize_token_embeddings(vocab_size)
        self.backbone.gradient_checkpointing_enable()
        n_layers = cfg.num_hidden_layers  # 24 for large
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
        self.fc = nn.Linear(cfg.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # out.hidden_states: tuple of (emb, layer1, ..., layer24)
        hs = torch.stack(out.hidden_states[1:], dim=0)  # [24, B, L, H]
        w = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        mixed = (hs * w).sum(dim=0)  # [B, L, H]
        m = attention_mask.unsqueeze(-1).float()
        pooled = (mixed * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        logits = sum(self.fc(dp(pooled)) for dp in self.dropouts) / len(self.dropouts)
        return logits

def build_llrd_optimizer(model, top_lr=2e-5, head_lr=1e-4, llrd=0.92, weight_decay=0.01):
    no_decay = ('bias', 'LayerNorm.weight', 'LayerNorm.bias')
    groups = []
    # Head + layer_weights
    groups.append({'params': [model.layer_weights], 'lr': head_lr, 'weight_decay': 0.0})
    groups.append({'params': [p for n, p in model.fc.named_parameters() if not any(nd in n for nd in no_decay)],
                   'lr': head_lr, 'weight_decay': weight_decay})
    groups.append({'params': [p for n, p in model.fc.named_parameters() if any(nd in n for nd in no_decay)],
                   'lr': head_lr, 'weight_decay': 0.0})
    # Encoder layers 23..0
    n_layers = len(model.backbone.encoder.layer)
    for i in range(n_layers - 1, -1, -1):
        lr_i = top_lr * (llrd ** (n_layers - 1 - i))
        layer = model.backbone.encoder.layer[i]
        groups.append({'params': [p for n, p in layer.named_parameters() if not any(nd in n for nd in no_decay)],
                       'lr': lr_i, 'weight_decay': weight_decay})
        groups.append({'params': [p for n, p in layer.named_parameters() if any(nd in n for nd in no_decay)],
                       'lr': lr_i, 'weight_decay': 0.0})
    # Embeddings & rel_embeddings
    emb_lr = top_lr * (llrd ** n_layers)
    emb_params = [p for n, p in model.backbone.named_parameters() if not n.startswith('encoder.layer.')]
    groups.append({'params': emb_params, 'lr': emb_lr, 'weight_decay': 0.0})
    return torch.optim.AdamW(groups)
""")

code("""# 4. Run Fold 0 Pilot (Train on Clean Pilot Pool + Fold!=0, Validate on Fold==0)
FOLD = 0
trn_official = train_df[train_df['fold'] != FOLD].reset_index(drop=True)
val_official = train_df[train_df['fold'] == FOLD].reset_index(drop=True)

trn_texts = pd.concat([pilot_pool['text'], trn_official['text']], ignore_index=True)
trn_labels = np.concatenate([
    pilot_pool['model'].map(CLS2IDX).values,
    trn_official['model'].map(CLS2IDX).values,
])
val_texts = val_official['text'].values
val_labels = val_official['model'].map(CLS2IDX).values

trn_ds = TextClsDataset(trn_texts, trn_labels, tok, max_len=320)
val_ds = TextClsDataset(val_texts, val_labels, tok, max_len=320)

trn_loader = DataLoader(trn_ds, batch_size=8, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

model = WeightedLayerDeberta(DEB_DIR, len(tok), num_classes=len(CLASSES)).to(device)
EPOCHS = 3
GRAD_ACCUM = 2
total_steps = (len(trn_loader) // GRAD_ACCUM + 1) * EPOCHS
opt = build_llrd_optimizer(model, top_lr=2e-5, head_lr=1e-4, llrd=0.92)
sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)
crit = nn.CrossEntropyLoss(label_smoothing=0.05)

best_bacc = 0.0
best_logits = None
t0 = time.time()

for ep in range(EPOCHS):
    model.train()
    ep_loss, n_steps = 0.0, 0
    opt.zero_grad()
    for step, batch in enumerate(trn_loader):
        logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device))
        loss = crit(logits, batch['labels'].to(device)) / GRAD_ACCUM
        if torch.isnan(loss):
            raise RuntimeError(f'NaN loss encountered at epoch {ep} step {step}!')
        loss.backward()
        ep_loss += loss.item() * GRAD_ACCUM
        n_steps += 1
        if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(trn_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
    # Evaluate on official Fold 0
    model.eval()
    val_logits = []
    with torch.no_grad():
        for batch in val_loader:
            val_logits.append(model(batch['input_ids'].to(device), batch['attention_mask'].to(device)).cpu().numpy())
    val_logits = np.vstack(val_logits)
    val_bacc = balanced_accuracy_score(val_labels, val_logits.argmax(1))
    lw = F.softmax(model.layer_weights.detach().cpu(), dim=0).numpy()
    top_layers = np.argsort(lw)[-5:][::-1] + 1
    print(f'Epoch {ep+1}/{EPOCHS} | loss={ep_loss/n_steps:.4f} | Fold0 Val BAcc={val_bacc:.4f} | top_layers={top_layers.tolist()} | elapsed={time.time()-t0:.1f}s')

    if val_bacc > best_bacc:
        best_bacc = val_bacc
        best_logits = val_logits.copy()
        torch.save(model.state_dict(), '/kaggle/working/best_deb_pilot_f0.pt')
        np.save('/kaggle/working/val_logits_f0.npy', best_logits)

    # Safety stop guard after epoch 1
    if ep == 0 and val_bacc < 0.25:
        raise RuntimeError(f'Early guard triggered: Epoch 1 Val BAcc {val_bacc:.4f} < 0.25!')

print(f'*** PILOT COMPLETE | Best Fold 0 Val BAcc: {best_bacc:.4f} (Week 7 Fold 0 was 0.4185) ***')
""")

Path("notebooks").mkdir(exist_ok=True)
Path("kaggle_week10_pilot").mkdir(exist_ok=True)
nb_path = Path("notebooks/week_10_deb_pool_pilot.ipynb")
nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
(Path("kaggle_week10_pilot") / "week_10_deb_pool_pilot.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

meta = {
    "id": "abdallahayman22/name-that-llm-week-10-deb-pool-pilot",
    "title": "Name That LLM - Week 10 Deb Pool Pilot",
    "code_file": "week_10_deb_pool_pilot.ipynb",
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
        "illuminatep/deberta-v3-plain/transformers/large/1"
    ]
}
(Path("kaggle_week10_pilot") / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Built Week 10 Pilot notebook & metadata successfully!")
