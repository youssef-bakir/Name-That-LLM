import json
from pathlib import Path

src_nb = json.loads(Path("notebooks/week_09_multi_backbone_pb115.ipynb").read_text(encoding="utf-8"))

# Extract helper cells from Week 09:
# 2: pinned_assets.py, 3: env bootstrap, 6: pipe.py, 7: gauss.py, 14: adapter.py, 21: comp_stack.py
keep_indices = [2, 3, 6, 7, 14, 21]
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Name That LLM — Week 10 Phase 1: Standalone `comp_stack.py` Fold-1 OOF Evaluation\n\n",
            "1. Patches `find_checkpoint` in `comp_stack.py` to require actual weight files (`safetensors`/`bin`/`pt`/`gguf`), exclude `qwen-3-embedding`, and prefer `8b-base` for `qwen3` `hidden=4096`.\n",
            "2. Preserves original `train.csv` order for `TR[:3]` anchor parity and evaluates on canonical `GroupKFold(5)` **Fold 1** (`540` rows).\n",
            "3. Runs 50-row smoke test first (`np.isfinite` & shape `(50, 18)`), then full 540-row Fold 1 OOF."
        ]
    }
]

for idx in keep_indices:
    c = dict(src_nb["cells"][idx])
    c["outputs"] = []
    c["execution_count"] = None
    if idx == 21:
        src_txt = "".join(c["source"])
        old_fn = """def find_checkpoint(model_type, hidden=None, dir_name=None):
    pattern = f'/kaggle/input/**/{dir_name}/config.json' if dir_name else '/kaggle/input/**/config.json'
    for cfg in sorted(glob.glob(pattern, recursive=True), key=lambda _p, _m={"ntl-glm53-iq3xxs-segs-a": "/kaggle/input/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a", "ntl-glm53-iq3xxs-segs-b": "/kaggle/input/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b", "ntl-flash-iq3xxs-segs": "/kaggle/input/datasets/jinghengwu/ntl-flash-iq3xxs-segs", "ntl-olmo2-native24-final-inference-assets": "/kaggle/input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets", "ntl-spectral-style-heads-paired-4404": "/kaggle/input/datasets/kirilltym/ntl-spectral-style-heads-paired-4404", "nlm-enc-v5": "/kaggle/input/datasets/dhruvtibarewal/nlm-enc-v5", "qwen35-9b-safetensors": "/kaggle/input/datasets/bbucxi/qwen35-9b-safetensors", "ntl-glm-likelihood-train": "/kaggle/input/notebooks/estopadilla/ntl-glm-likelihood-train"}: next((_m[_s] + _p[len(_s) + 14:] for _s in _m if _p.startswith("/kaggle/input/" + _s + "/")), _p)):
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if dir_name or (c.get('model_type') == model_type and (hidden is None or c.get('hidden_size') == hidden)):
            return os.path.dirname(cfg)
    return None"""

        new_fn = """def _has_weights(d):
    for ext in ('*.safetensors', '*.bin', '*.pt', '*.gguf'):
        if glob.glob(os.path.join(d, ext)):
            return True
    return False

def find_checkpoint(model_type, hidden=None, dir_name=None):
    pattern = f'/kaggle/input/**/{dir_name}/config.json' if dir_name else '/kaggle/input/**/config.json'
    cands = sorted(glob.glob(pattern, recursive=True), key=lambda _p, _m={"ntl-glm53-iq3xxs-segs-a": "/kaggle/input/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a", "ntl-glm53-iq3xxs-segs-b": "/kaggle/input/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b", "ntl-flash-iq3xxs-segs": "/kaggle/input/datasets/jinghengwu/ntl-flash-iq3xxs-segs", "ntl-olmo2-native24-final-inference-assets": "/kaggle/input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets", "ntl-spectral-style-heads-paired-4404": "/kaggle/input/datasets/kirilltym/ntl-spectral-style-heads-paired-4404", "nlm-enc-v5": "/kaggle/input/datasets/dhruvtibarewal/nlm-enc-v5", "qwen35-9b-safetensors": "/kaggle/input/datasets/bbucxi/qwen35-9b-safetensors", "ntl-glm-likelihood-train": "/kaggle/input/notebooks/estopadilla/ntl-glm-likelihood-train"}: next((_m[_s] + _p[len(_s) + 14:] for _s in _m if _p.startswith("/kaggle/input/" + _s + "/")), _p))
    if dir_name is None:
        # Exclude embedding models and prefer -base checkpoints when available
        cands = [p for p in cands if 'embedding' not in p.lower()]
        cands = sorted(cands, key=lambda p: (0 if '-base' in p.lower() else 1, p))
    for cfg in cands:
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if dir_name or (c.get('model_type') == model_type and (hidden is None or c.get('hidden_size') == hidden)):
            ckpt_dir = os.path.dirname(cfg)
            if _has_weights(ckpt_dir):
                print(f'  [find_checkpoint] selected {ckpt_dir} (model_type={model_type}, hidden={hidden}, dir_name={dir_name})', flush=True)
                return ckpt_dir
            else:
                print(f'  [find_checkpoint] skipped weightless dir {ckpt_dir}', flush=True)
    return None"""
        assert old_fn in src_txt, "Could not locate find_checkpoint in cell 21!"
        src_txt = src_txt.replace(old_fn, new_fn, 1)
        old_anc = "ours = features(TR[:3], 3)"
        new_anc = "ours = features(pd.read_csv(next(p for p in ['/kaggle/input/competitions/name-that-llm/train.csv', '/kaggle/input/name-that-llm/train.csv'] if os.path.exists(p)))['text'].fillna('').astype(str).iloc[:3].tolist(), 3)"
        assert old_anc in src_txt, "Could not locate anchor parity line!"
        src_txt = src_txt.replace(old_anc, new_anc, 1)
        c["source"] = src_txt.splitlines(True)
    cells.append(c)

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# 1. Prepare canonical GroupKFold(5) Fold 1 split (preserving original train.csv row order so TR[:3] matches anchor_features)\n",
        "import os, subprocess, sys, time, json\n",
        "import numpy as np, pandas as pd\n",
        "from sklearn.model_selection import GroupKFold\n",
        "from sklearn.metrics import balanced_accuracy_score, classification_report\n",
        "\n",
        "tr_orig = pd.read_csv(os.path.join(DATA, 'train.csv')).reset_index(drop=True)\n",
        "tr_sorted = tr_orig.sort_values('id').reset_index(drop=True)\n",
        "CLASSES = sorted(tr_sorted['model'].unique().tolist())\n",
        "gkf = GroupKFold(n_splits=5)\n",
        "tr_sorted['fold'] = -1\n",
        "for f, (_, va_idx) in enumerate(gkf.split(tr_sorted, tr_sorted['model'], tr_sorted['prompt_id'])):\n",
        "    tr_sorted.loc[va_idx, 'fold'] = f\n",
        "id2fold = dict(zip(tr_sorted['id'], tr_sorted['fold']))\n",
        "tr_orig['fold'] = tr_orig['id'].map(id2fold)\n",
        "\n",
        "EVAL_FOLD = 0\n",
        "trn_df = tr_orig[tr_orig['fold'] != EVAL_FOLD].drop(columns=['fold']).reset_index(drop=True)\n",
        "val_df = tr_orig[tr_orig['fold'] == EVAL_FOLD].drop(columns=['fold']).reset_index(drop=True)\n",
        "\n",
        "# 2. 50-row Smoke Test BEFORE full Fold 1\n",
        "os.makedirs('/kaggle/temp/rehearsal_smoke', exist_ok=True)\n",
        "trn_df.to_csv('/kaggle/temp/rehearsal_smoke/train.csv', index=False)\n",
        "val_df.head(50)[['id', 'text']].to_csv('/kaggle/temp/rehearsal_smoke/test.csv', index=False)\n",
        "t_sm = time.time()\n",
        "env_sm = dict(os.environ, NTL_REHEARSAL_DATA='/kaggle/temp/rehearsal_smoke', NTL_DROP_Q35='1')\n",
        "env_sm.pop('NTL_SMOKE', None)\n",
        "proc_sm = subprocess.run([sys.executable, 'comp_stack.py'], env=env_sm)\n",
        "assert proc_sm.returncode == 0, f'50-row smoke test failed with {proc_sm.returncode}'\n",
        "sm_logits = np.load('/kaggle/working/comp_logit.npy')\n",
        "assert sm_logits.shape == (50, 18), f'Smoke shape mismatch: {sm_logits.shape}'\n",
        "assert np.isfinite(sm_logits).all(), 'Smoke logits contain NaN or Inf!'\n",
        "print(f'*** 50-ROW SMOKE TEST PASSED in {time.time()-t_sm:.1f}s | shape={sm_logits.shape} ***', flush=True)\n",
        "\n",
        "# 3. Full 540-row Fold 1 OOF Evaluation\n",
        "os.makedirs('/kaggle/temp/rehearsal', exist_ok=True)\n",
        "trn_df.to_csv('/kaggle/temp/rehearsal/train.csv', index=False)\n",
        "val_df[['id', 'text']].to_csv('/kaggle/temp/rehearsal/test.csv', index=False)\n",
        "t0 = time.time()\n",
        "env = dict(os.environ, NTL_REHEARSAL_DATA='/kaggle/temp/rehearsal', NTL_DROP_Q35='1')\n",
        "env.pop('NTL_SMOKE', None)\n",
        "proc = subprocess.run([sys.executable, 'comp_stack.py'], env=env)\n",
        "assert proc.returncode == 0, f'comp_stack.py failed with {proc.returncode}'\n",
        "\n",
        "logits = np.load('/kaggle/working/comp_logit.npy')\n",
        "meta = json.load(open('/kaggle/working/comp_meta.json'))\n",
        "assert logits.shape == (len(val_df), 18), f'Logits shape mismatch: {logits.shape}'\n",
        "assert meta['labels'] == CLASSES, f'Class order mismatch: {meta[\"labels\"]}'\n",
        "assert meta['ids'] == val_df['id'].astype(str).tolist(), 'ID order mismatch!'\n",
        "assert np.isfinite(logits).all(), 'Fold 1 logits contain NaN or Inf!'\n",
        "np.save('/kaggle/working/comp_fold1_oof_logits.npy', logits)\n",
        "\n",
        "preds = [CLASSES[i] for i in logits.argmax(1)]\n",
        "bacc = balanced_accuracy_score(val_df['model'], preds)\n",
        "print(f'*** COMP_STACK Fold 1 OOF Balanced Accuracy: {bacc:.4f} (runtime {time.time()-t0:.1f}s) ***', flush=True)\n",
        "print(classification_report(val_df['model'], preds, digits=3))\n"
    ]
})

out_nb = {
    "cells": cells,
    "metadata": src_nb.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 4
}

Path("notebooks").mkdir(exist_ok=True)
Path("kaggle_week10_comp_stack").mkdir(exist_ok=True)
Path("notebooks/week_10_comp_stack_oof.ipynb").write_text(json.dumps(out_nb, indent=2), encoding="utf-8")
Path("kaggle_week10_comp_stack/week_10_comp_stack_oof.ipynb").write_text(json.dumps(out_nb, indent=2), encoding="utf-8")

meta = json.loads(Path("kaggle_week09/kernel-metadata.json").read_text(encoding="utf-8"))
meta["id"] = "abdallahayman22/name-that-llm-week-10-comp-stack-oof"
meta["title"] = "Name That LLM - Week 10 Comp Stack OOF"
meta["code_file"] = "week_10_comp_stack_oof.ipynb"
meta["is_private"] = True
Path("kaggle_week10_comp_stack/kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Rebuilt kaggle_week10_comp_stack (v3: exclude embedding + prefer 8b-base + Fold 1 TR[:3] parity)!")
