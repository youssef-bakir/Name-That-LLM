"""GPU-backed linear inference for the bundled sparse text classifiers."""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.multiclass import OneVsRestClassifier


def _csr_tensor(matrix: csr_matrix, device: torch.device) -> torch.Tensor:
    matrix = matrix.tocsr().astype(np.float32)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int64, device=device),
        torch.as_tensor(matrix.indices, dtype=torch.int64, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
        size=matrix.shape,
        device=device,
    )


class GpuLinearPredictor:
    """Run sparse linear classifier projections on CUDA and return normalized probabilities."""

    def __init__(self, classifier, device: str = "cuda"):
        self.device = torch.device(device)
        if isinstance(classifier, OneVsRestClassifier):
            self.kind = "ovr"
            estimators = classifier.estimators_
            weights = np.vstack([estimator.coef_[0] for estimator in estimators])
            bias = np.asarray([estimator.intercept_[0] for estimator in estimators])
        else:
            self.kind = "multiclass"
            weights = classifier.coef_
            bias = classifier.intercept_

        self.weights = torch.as_tensor(
            np.asarray(weights, dtype=np.float32), device=self.device
        )
        self.bias = torch.as_tensor(
            np.asarray(bias, dtype=np.float32), device=self.device
        )

    @torch.inference_mode()
    def predict_proba(self, matrix: csr_matrix) -> np.ndarray:
        features = _csr_tensor(matrix, self.device)
        logits = torch.sparse.mm(features, self.weights.T) + self.bias
        probabilities = torch.sigmoid(logits)
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
        return probabilities.cpu().numpy()
