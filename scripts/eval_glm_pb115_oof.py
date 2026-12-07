import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

exp_dir = Path("data_ext/exp_ievafil")
sys.path.insert(0, str(exp_dir))
import cv_harness as h

d = h.load_train()
y = d.y.to_numpy()

DUMP = Path("data_ext/oof_dump")
def load_reader(name):
    a = np.load(DUMP / f"oof_dump_{name}.npz", allow_pickle=True)
    lp = a["lp"].astype(np.float64)
    ll = lp[:, np.arange(len(y)), y]
    g = d.groupby("prompt_id").indices
    worst = {p: int(ll[:, ix].mean(1).argmin()) for p, ix in g.items()}
    fold = d.prompt_id.map(worst).to_numpy()
    return lp[fold, np.arange(len(y))], fold

C = {}
FOLDS = {}
for n in ("q14v5", "q8v5", "ll8v5"):
    oof, fold = load_reader(n)
    C[n] = np.clip(oof, -30, 0)
    FOLDS[n] = fold

names = list(C)
folds = FOLDS[names[0]]
fit_readers, w_readers = h.nested_weighted_blend(C, names, y, folds)
ba_readers = h.ba(y, fit_readers.argmax(1))

import shutil, pandas as pd
_orig_rp = pd.read_parquet
pd.read_parquet = lambda *a, **kw: _orig_rp(*a, engine="fastparquet", **{k: v for k, v in kw.items() if k != "engine"})
dst_pb = Path("data_ext/ntl-prefixb-full-115")
if not dst_pb.exists():
    shutil.copytree("data_ext/pb115", dst_pb)
G = h.load_glm_features(d)
assert G is not None, "GLM PB-115 features not found in data_ext/pb115!"
print("GLM PB-115 feature matrix:", G.shape)
gl = h.fit_oof(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)), G, y, folds)
print("GLM PB-115 standalone OOF BA:", round(h.ba(y, gl.argmax(1)), 4))

c2 = dict(C)
c2["glm"] = gl
f3, w3 = h.nested_weighted_blend(c2, names + ["glm"], y, folds)
ba_plus = h.ba(y, f3.argmax(1))
bt = h.paired_boot(y, fit_readers.argmax(1), f3.argmax(1), d.prompt_id, n=2000)
print(f"\n*** 3 Readers -> +GLM PB-115 (100% rows): {ba_readers:.4f} -> {ba_plus:.4f} | weights={dict(zip(names+['glm'], np.round(w3, 3)))} ***")
print(f"*** Paired Prompt-Clustered Bootstrap (n=2000): diff={bt[0]:+.4f}, 95% CI=[{bt[1]:+.4f}, {bt[2]:+.4f}], P(diff>0)={bt[3]:.4f} ***")
