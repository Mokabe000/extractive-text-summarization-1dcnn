import numpy as np


class Embedding:
    """Couche d'embedding : indices (S, L) -> vecteurs (S, L, dim)."""

    def __init__(self, vocab_size, dim=100, pad_idx=0, scale=0.01, seed=0):
        rng = np.random.default_rng(seed)
        self.E = rng.normal(0.0, scale, size=(vocab_size, dim))
        self.pad_idx = pad_idx
        self.E[pad_idx] = 0.0
        self.dE = np.zeros_like(self.E)
        self._idx = None

    def forward(self, idx):
        """idx : tableau d'entiers de forme (S, L)."""
        self._idx = idx
        return self.E[idx]  # (S, L, dim)

    def backward(self, dX):
        """dX : gradient de forme (S, L, dim). Remplit self.dE."""
        self.dE = np.zeros_like(self.E)
        np.add.at(self.dE, self._idx, dX)  # somme sur les occurrences répétées
        self.dE[self.pad_idx] = 0.0        # le PAD n'apprend pas

    def reset_pad(self):
        """À appeler après chaque mise à jour des poids."""
        self.E[self.pad_idx] = 0.0

    def params(self):
        return [(self.E, self.dE)]