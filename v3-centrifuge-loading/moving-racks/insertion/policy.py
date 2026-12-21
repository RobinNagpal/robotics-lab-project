"""The trained model as a plain file (policy.npz) and a small NumPy runner for it: v3 needs no JAX or Brax.

``export`` writes the policy part of Brax's PPO parameters (the critic is only for training) with the
observation normaliser. ``Policy.act`` runs it the way Brax does with ``deterministic=True``: normalise the
22 numbers with the training's running mean and spread, then dense layers with the swish activation, and
tanh of the first 5 outputs (the action's mean). tests/test_policy.py checks it against Brax's own
inference on random inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import ACTION_SIZE, OBS_SIZE


def export(params, path: Path, meta: dict | None = None) -> None:
    """Brax PPO's ``params`` (normaliser, policy, value) to ``path`` (.npz)."""
    normalizer, policy = params[0], params[1]
    mean = np.asarray(normalizer.mean["state"] if isinstance(normalizer.mean, dict) else normalizer.mean)
    std = np.asarray(normalizer.std["state"] if isinstance(normalizer.std, dict) else normalizer.std)
    layers = policy["params"]
    names = sorted((k for k in layers if k.startswith("hidden_")), key=lambda k: int(k.split("_")[1]))
    arrays = {"mean": mean, "std": std, "layers": np.array(len(names))}
    for i, n in enumerate(names):
        arrays[f"w{i}"] = np.asarray(layers[n]["kernel"])
        arrays[f"b{i}"] = np.asarray(layers[n]["bias"])
    arrays["meta"] = np.array(json.dumps(meta or {}))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


class Policy:
    def __init__(self, mean, std, weights, biases, meta=None):
        self.mean, self.std = mean, std
        self.weights, self.biases = weights, biases
        self.meta = meta or {}
        assert mean.shape[-1] == OBS_SIZE, f"the model expects {mean.shape[-1]} inputs, not {OBS_SIZE}"

    @classmethod
    def load(cls, path) -> Policy:
        z = np.load(path)
        n = int(z["layers"])
        return cls(
            z["mean"],
            z["std"],
            [z[f"w{i}"] for i in range(n)],
            [z[f"b{i}"] for i in range(n)],
            json.loads(str(z["meta"])) if "meta" in z else {},
        )

    def act(self, xp, obs):
        """5 actions in -1..1 for core.observe's 22 numbers (any leading batch shape)."""
        x = (obs - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = x / (1.0 + xp.exp(-x))  # swish
        return xp.tanh(x[..., :ACTION_SIZE])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.act(np, np.asarray(obs, dtype=np.float64))
