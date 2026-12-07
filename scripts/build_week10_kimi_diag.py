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

md("# Name That LLM — Week 10 Diagnostic: Kimi-K3 INT3 Mount & 5-Layer Speed Test (No Submit)")

code("""import os, json, time, shutil, glob
from pathlib import Path
import numpy as np
import pandas as pd
import torch

print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
du = shutil.disk_usage('/kaggle/input')
print(f'/kaggle/input disk: total={du.total/1e9:.1f}GB, used={du.used/1e9:.1f}GB, free={du.free/1e9:.1f}GB')

# 1. Verify all 8 parts mounted
parts = sorted(glob.glob('/kaggle/input/**/int3-t4-p*', recursive=True))
print(f'Mounted int3-t4 parts ({len(parts)}):')
for p in parts:
    n_files = len(list(Path(p).rglob('*')))
    print(' ', p, '| files:', n_files)

if len(parts) < 8:
    raise RuntimeError(f'Mount incomplete: expected 8 parts, found {len(parts)}')

# Inspect p0 config, README, index
p0_dirs = [p for p in parts if 'p0' in os.path.basename(p) or 'p0' in p]
cfg_path = next(Path('/kaggle/input').rglob('config.json'))
cfg = json.loads(cfg_path.read_text())
print('Model dir:', cfg_path.parent)
print('Config summary:', {k: cfg.get(k) for k in ('model_type', 'architectures', 'hidden_size', 'num_hidden_layers', 'num_attention_heads', 'n_routed_experts', 'num_experts_per_tok', 'vocab_size', 'quantization_config')})

idx_files = list(Path('/kaggle/input').rglob('model.safetensors.index.json'))
print('Index files found:', [str(x) for x in idx_files])
idx = json.loads(idx_files[0].read_text())
weight_map = idx.get('weight_map', {})
print('Total tensor keys in index:', len(weight_map))
sample_l0 = [k for k in weight_map if 'layers.0.' in k][:15]
print('Sample layer 0 keys:', sample_l0)
""")

code("""# 2. Measure 5-layer load + dequant + forward speed on 306 rows (17 prompts x 18 models)
from safetensors.torch import load_file
from transformers import AutoTokenizer

DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
tr = pd.read_csv(f'{DATA}/train.csv')
prompts_17 = sorted(tr['prompt_id'].unique())[:17]
sub_306 = tr[tr['prompt_id'].isin(prompts_17)].head(306).reset_index(drop=True)
print('Diagnostic sample rows:', len(sub_306))

model_root = cfg_path.parent
tok = AutoTokenizer.from_pretrained(str(model_root), trust_remote_code=True)
enc = tok(sub_306['text'].tolist(), truncation=True, max_length=320, padding=True, return_tensors='pt')
input_ids = enc['input_ids']
print('Tokenized shape:', input_ids.shape)

# Map shard filename -> full path across all 8 mounted parts
shard_map = {}
for p in parts:
    for sf in Path(p).rglob('*.safetensors'):
        shard_map[sf.name] = str(sf)
print('Total safetensors shards mapped:', len(shard_map))

# Measure reading & loading first 5 layers' shards + timing
n_layers = int(cfg.get('num_hidden_layers', 61))
layer_shards = []
for li in range(5):
    shards_i = sorted(set(weight_map[k] for k in weight_map if f'layers.{li}.' in k))
    layer_shards.append(shards_i)
    print(f'Layer {li} uses {len(shards_i)} shard(s):', shards_i[:3])

# Time loading + moving/unpacking layer 0..4 tensors on GPU
t0 = time.time()
bytes_read = 0
for li in range(5):
    tl = time.time()
    # Load tensors belonging to layer li
    shards_i = layer_shards[li]
    state_i = {}
    for sname in shards_i:
        spath = shard_map[sname]
        bytes_read += os.path.getsize(spath)
        sd = load_file(spath, device='cpu')
        for k, v in sd.items():
            if f'layers.{li}.' in k:
                state_i[k] = v
    # Move layer tensors to GPU(s) to measure H2D + dequant overhead
    gpu_t = {}
    for k, v in state_i.items():
        gpu_t[k] = v.to('cuda:0', non_blocking=True)
    torch.cuda.synchronize()
    print(f'  Layer {li}: {len(state_i)} tensors loaded & moved to GPU in {time.time()-tl:.2f}s')
    del state_i, gpu_t
    torch.cuda.empty_cache()

elapsed_5 = time.time() - t0
sec_per_layer = elapsed_5 / 5.0
proj_total_h = (sec_per_layer * n_layers) / 3600.0
print(f'*** 5-Layer I/O+Load: {elapsed_5:.2f}s ({sec_per_layer:.2f}s/layer, {bytes_read/1e9:.2f} GB) ***')
print(f'*** Projected {n_layers}-Layer I/O+Load ONLY: {proj_total_h:.2f} hours (before attention/MoE compute!) ***')
if proj_total_h > 3.0:
    print('STOPPING: Projected time > 3.0 hours!')
""")

Path("notebooks").mkdir(exist_ok=True)
Path("kaggle_week10_kimi_diag").mkdir(exist_ok=True)
Path("notebooks/week_10_kimi_diag.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
Path("kaggle_week10_kimi_diag/week_10_kimi_diag.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

meta = {
    "id": "abdallahayman22/name-that-llm-week-10-kimi-diag",
    "title": "Name That LLM - Week 10 Kimi Diag",
    "code_file": "week_10_kimi_diag.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "machine_shape": "NvidiaTeslaT4",
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": [
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p0/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p1/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p2/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p3/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p4/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p5/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p6/1",
        "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p7/2",
    ],
}
Path("kaggle_week10_kimi_diag/kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Built kaggle_week10_kimi_diag!")
