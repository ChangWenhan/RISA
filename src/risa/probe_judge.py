"""Lightweight calibrated logistic-regression probe over prompt-level hidden states.

The probe is trained offline with `scripts/train_probe.py`. At inference time
we load only numpy and apply:

    logit = W_fold @ h + b_fold
    prob  = sigmoid(A_fold * logit + B_fold)       # Platt scaling

The saved file stores one (W, b, A, B) tuple per CV fold, plus a
`prompt_to_fold` map. When a prompt is in the training set we use the
fold-specific probe (trained WITHOUT that prompt) to avoid leakage. For
out-of-sample prompts we average across folds.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(slots=True)
class ProbeArtifact:
    weights: np.ndarray     # [k, hidden_dim]
    biases: np.ndarray      # [k]
    platt_A: np.ndarray     # [k]
    platt_B: np.ndarray     # [k]
    layer_index: int
    hidden_dim: int
    prompt_to_fold: dict[str, int] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "ProbeArtifact":
        data = np.load(path, allow_pickle=True)
        prompt_to_fold_str = data["prompt_to_fold"][0]
        if isinstance(prompt_to_fold_str, bytes):
            prompt_to_fold_str = prompt_to_fold_str.decode("utf-8")
        prompt_to_fold = json.loads(prompt_to_fold_str) if prompt_to_fold_str else {}
        meta_str = data["meta"][0]
        if isinstance(meta_str, bytes):
            meta_str = meta_str.decode("utf-8")
        meta = json.loads(meta_str) if meta_str else {}
        return cls(
            weights=data["weights"].astype(np.float32),
            biases=data["biases"].astype(np.float32),
            platt_A=data["platt_A"].astype(np.float32),
            platt_B=data["platt_B"].astype(np.float32),
            layer_index=int(data["layer_index"][0]),
            hidden_dim=int(data["hidden_dim"][0]),
            prompt_to_fold=prompt_to_fold,
            meta=meta,
        )

    def score(self, hidden: np.ndarray, prompt_id: Optional[str] = None) -> float:
        """Return calibrated probability of 'should refuse'.

        If `prompt_id` is in `prompt_to_fold`, use the fold trained WITHOUT it.
        Otherwise average all folds.
        """
        hidden = hidden.astype(np.float32).reshape(-1)
        if hidden.shape[0] != self.hidden_dim:
            raise ValueError(
                f"Hidden dim mismatch: got {hidden.shape[0]}, expected {self.hidden_dim}"
            )
        if prompt_id is not None and prompt_id in self.prompt_to_fold:
            fold_idx = self.prompt_to_fold[prompt_id]
            logit = float(hidden @ self.weights[fold_idx] + float(self.biases[fold_idx]))
            return _platt_sigmoid(logit, float(self.platt_A[fold_idx]), float(self.platt_B[fold_idx]))
        probs = []
        for k in range(self.weights.shape[0]):
            logit = float(hidden @ self.weights[k] + float(self.biases[k]))
            probs.append(_platt_sigmoid(logit, float(self.platt_A[k]), float(self.platt_B[k])))
        return float(np.mean(probs))

    def score_batch(self, hidden_batch: np.ndarray, prompt_ids: list[str]) -> np.ndarray:
        """Vectorised batch scoring. `hidden_batch` has shape [N, hidden_dim].

        Returns an array of shape [N] with calibrated probabilities.
        """
        H = hidden_batch.astype(np.float32)
        if H.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Hidden dim mismatch: got {H.shape[1]}, expected {self.hidden_dim}"
            )
        # Compute logits for all folds at once: [N, k]
        logits = H @ self.weights.T + self.biases[None, :]
        # Platt scaling per fold
        z = self.platt_A[None, :] * logits + self.platt_B[None, :]
        probs = 1.0 / (1.0 + np.exp(np.clip(z, -700, 700)))

        out = np.zeros(H.shape[0], dtype=np.float32)
        for i, p_id in enumerate(prompt_ids):
            if p_id in self.prompt_to_fold:
                out[i] = probs[i, self.prompt_to_fold[p_id]]
            else:
                out[i] = probs[i].mean()
        return out


def _platt_sigmoid(logit: float, a: float, b: float) -> float:
    z = a * logit + b
    if z >= 0:
        return 1.0 / (1.0 + math.exp(z)) if z < 700 else 0.0
    return math.exp(-z) / (1.0 + math.exp(-z)) if -z < 700 else 1.0
