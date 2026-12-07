import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_softmax

# 1. Extract cv_harness.py from ievafil notebook into data_ext/exp_ievafil/
exp_dir = Path("data_ext/exp_ievafil")
exp_dir.mkdir(parents=True, exist_ok=True)
nb = json.loads(Path("ref_kernels/ievafil_oof/ntl-honest-oof-replay.ipynb").read_text(encoding="utf-8"))

cv_code = "".join(nb["cells"][3]["source"])
# Remove %%writefile line
cv_lines = [l for l in cv_code.splitlines() if not l.strip().startswith("%%writefile")]
cv_text = "\n".join(cv_lines)
# Point ROOT in cv_harness.py to project root
cv_text = cv_text.replace("ROOT = Path(__file__).resolve().parents[1]", "ROOT = Path(r'E:/name-that-llm')")
cv_text = cv_text.replace("EXT = ROOT / 'data' / 'ext'", "EXT = ROOT / 'data_ext'")
cv_text = cv_text.replace('EXT = ROOT / "data" / "ext"', 'EXT = ROOT / "data_ext"')
(exp_dir / "cv_harness.py").write_text(cv_text, encoding="utf-8")

sys.path.insert(0, str(exp_dir))
import cv_harness as h

d = h.load_train()
y = d.y.to_numpy()
print("Loaded train via cv_harness:", d.shape, "| labels count:", len(h.LABELS))

# 2. Load true OOF readers from kaushikkaushik/ntl-honest-oof-l24-readers
DUMP = Path("data_ext/oof_dump")
def load_reader(name):
    a = np.load(DUMP / f"oof_dump_{name}.npz", allow_pickle=True)
    assert int(a["folds_done"]) == 5
    assert (a["ids"] == d.id.astype(str).values).all() and list(a["labels"]) == h.LABELS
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
    print(f"  {n:<8s} OOF BA: {h.ba(y, oof.argmax(1)):.4f}")

names = list(C)
folds = FOLDS[names[0]]
fit_readers, w_readers = h.nested_weighted_blend(C, names, y, folds)
ba_readers = h.ba(y, fit_readers.argmax(1))
print(f"\nReaders Nested Weighted Blend OOF BA: {ba_readers:.4f} | weights={dict(zip(names, np.round(w_readers, 3)))}")

# 3. Align our oof_222k_logreg.npy (sorted by id) to d.id order
meta_222k = json.loads(Path("artifacts/week_10/meta.json").read_text(encoding="utf-8"))
assert meta_222k["classes"] == h.LABELS
probs_222k = np.load("artifacts/week_10/oof_222k_logreg.npy")
id2row = {rid: i for i, rid in enumerate(meta_222k["train_ids"])}
idx_map = [id2row[rid] for rid in d.id.astype(str).tolist()]
probs_aligned = probs_222k[idx_map]
lp_222k = np.clip(np.log(np.clip(probs_aligned, 1e-12, 1.0)), -30, 0)
lp_222k = log_softmax(lp_222k, axis=1)
print(f"  222k_logreg OOF BA (aligned): {h.ba(y, lp_222k.argmax(1)):.4f}")

# 4. Marginal value of 222k_logreg on top of 3 readers (nested weighted blend + paired prompt-clustered bootstrap)
CC = dict(C)
CC["logreg_222k"] = lp_222k
fit_plus, w_plus = h.nested_weighted_blend(CC, names + ["logreg_222k"], y, folds)
ba_plus = h.ba(y, fit_plus.argmax(1))
diff, lo, hi, p_gt0 = h.paired_boot(y, fit_readers.argmax(1), fit_plus.argmax(1), d.prompt_id, n=2000)
print(f"\n*** +222k_logreg on top of 3 Readers: {ba_readers:.4f} -> {ba_plus:.4f} | weights={dict(zip(names + ['logreg_222k'], np.round(w_plus, 3)))} ***")
print(f"*** Paired Prompt-Clustered Bootstrap (n=2000): diff={diff:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}], P(diff>0)={p_gt0:.4f} ***")

# 5. Also test fixed w=0.1 log-prob blend (matching our Week 10 submission 59434506!)
lp_readers_norm = log_softmax(fit_readers, axis=1)
lp_fixed_01 = 0.9 * lp_readers_norm + 0.1 * lp_222k
diff_01, lo_01, hi_01, p_01 = h.paired_boot(y, fit_readers.argmax(1), lp_fixed_01.argmax(1), d.prompt_id, n=2000)
print(f"*** Fixed 0.9/0.1 Blend vs 3 Readers: {ba_readers:.4f} -> {h.ba(y, lp_fixed_01.argmax(1)):.4f} | diff={diff_01:+.4f}, 95% CI=[{lo_01:+.4f}, {hi_01:+.4f}], P(diff>0)={p_01:.4f} ***")
