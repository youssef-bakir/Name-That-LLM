import json
from pathlib import Path

src_nb = json.loads(Path("notebooks/week_09_multi_backbone_pb115.ipynb").read_text(encoding="utf-8"))
cell36 = "".join(src_nb["cells"][36]["source"])

helper_def = """def _blend_222k_logreg(P_in, texts_in, lbs):
    _P_backup = P_in.copy()
    try:
        import joblib as _jl_lr
        from scipy.sparse import hstack as _sp_hstack
        from scipy.special import logsumexp as _lse_lr
        _lr_t0 = time.monotonic()
        print(f"Pre-blend P_final: shape={P_in.shape}, dtype={P_in.dtype}, row0_sum={float(P_in[0].sum()):.6f}", flush=True)
        _lr_bp = next(str(p) for p in Path("/kaggle/input").rglob("logreg_222k_bundle.joblib"))
        _lr_b = _jl_lr.load(_lr_bp)
        assert _lr_b["classes"] == lbs, f"Class order mismatch: {_lr_b['classes']}"
        _X_lr = _sp_hstack([_lr_b["vw"].transform(texts_in), _lr_b["vc"].transform(texts_in)]).tocsr()
        _probs_lr = _lr_b["model"].predict_proba(_X_lr).astype(np.float64)
        assert _probs_lr.shape == (len(texts_in), len(lbs)), f"LR shape mismatch: {_probs_lr.shape}"
        assert np.isfinite(_probs_lr).all(), "NaN/Inf in 222k LogReg probabilities!"
        _lp_w9 = np.log(np.clip(P_in, 1e-12, 1.0))
        _lp_w9 -= _lse_lr(_lp_w9, axis=1, keepdims=True)
        _lp_lr = np.log(np.clip(_probs_lr, 1e-12, 1.0))
        _lp_lr -= _lse_lr(_lp_lr, axis=1, keepdims=True)
        _lp_blend = 0.9 * _lp_w9 + 0.1 * _lp_lr
        _lp_blend -= _lse_lr(_lp_blend, axis=1, keepdims=True)
        _P_out = np.exp(_lp_blend).astype(P_in.dtype)
        _P_out /= _P_out.sum(1, keepdims=True)
        assert _P_out.shape == (len(texts_in), 18) and np.isfinite(_P_out).all(), "NaN/Inf after 0.1 LogReg blend!"
        print(f"Post-blend P_final: shape={_P_out.shape}, dtype={_P_out.dtype}, row0_exp_lp_sum={float(np.exp(_lp_blend[0]).sum()):.6f}, row0_sum={float(_P_out[0].sum()):.6f}", flush=True)
        print(f"Week 10 222k LogReg (w=0.1 log-prob) blended in {time.monotonic() - _lr_t0:.2f}s", flush=True)
        return _P_out
    except Exception as _lr_err:
        print(f"[WARN] 222k LogReg blend failed, falling back to Week 09 P_final: {_lr_err}", flush=True)
        return _P_backup

"""

# Insert helper before `if not FAST_COMMIT:` or at top of cell 36 after imports
anchor_top = "    _q27_channels = read_confirmation"
assert anchor_top in cell36
cell36 = helper_def + cell36
cell36 = cell36.replace(
    anchor_top,
    "    P_final = _blend_222k_logreg(P_final, _texts_q, labels)\n"
    "    current_preds = np.asarray(labels)[P_final.argmax(1)]\n\n" + anchor_top,
    1,
)

smoke_target = """    _f_test = fable_return(np.zeros((len(_q), len(_lbs))), np.zeros((len(_q), len(_lbs))), _lbs)
    assert len(_f_test) == len(_q)"""

smoke_add = """    _f_test = fable_return(np.zeros((len(_q), len(_lbs))), np.zeros((len(_q), len(_lbs))), _lbs)
    assert len(_f_test) == len(_q)
    _P_sm_in = np.full((len(_q), len(_lbs)), 1.0 / len(_lbs), dtype=np.float64)
    _P_sm_out = _blend_222k_logreg(_P_sm_in, _q.text.fillna("").astype(str).tolist(), _lbs)
    assert _P_sm_out.shape == (len(_q), 18) and np.isfinite(_P_sm_out).all()"""

assert smoke_target in cell36
cell36 = cell36.replace(smoke_target, smoke_add, 1)

src_nb["cells"][36]["source"] = cell36.splitlines(True)

Path("notebooks").mkdir(exist_ok=True)
Path("kaggle_week10_hybrid").mkdir(exist_ok=True)
Path("notebooks/week_10_hybrid_logreg_01.ipynb").write_text(json.dumps(src_nb, indent=2), encoding="utf-8")
Path("kaggle_week10_hybrid/week_10_hybrid_logreg_01.ipynb").write_text(json.dumps(src_nb, indent=2), encoding="utf-8")

meta = json.loads(Path("kaggle_week09/kernel-metadata.json").read_text(encoding="utf-8"))
meta["id"] = "abdallahayman22/name-that-llm-week-10-hybrid-logreg-01"
meta["title"] = "Name That LLM - Week 10 Hybrid LogReg 01"
meta["code_file"] = "week_10_hybrid_logreg_01.ipynb"
meta["is_private"] = True
if "abdallahayman22/ntl-week10-logreg-222k" not in meta["dataset_sources"]:
    meta["dataset_sources"].append("abdallahayman22/ntl-week10-logreg-222k")
Path("kaggle_week10_hybrid/kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Rebuilt Week 10 Hybrid with shared _blend_222k_logreg helper!")
