import numpy as np


def he_init(n_in, n_out, rng):
    """He et al. (2015) : W ~ N(0, 2 / n_in)."""
    return rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))


class Dense:
    def __init__(self, n_in, n_out, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = he_init(n_in, n_out, rng)
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b            # y = xW + b

    def backward(self, dy):
        self.dW = self._x.T @ dy               # dW = x^T · dy
        self.db = dy.sum(axis=0)               # db = somme de dy sur le batch
        return dy @ self.W.T                   # dx = dy · W^T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class Dropout:
    """Dropout inversé : masque ~ Bernoulli(1-p), divisé par (1-p)."""
    def __init__(self, p=0.5, rng=None):
        assert 0.0 <= p < 1.0
        self.p = p
        self.rng = rng or np.random.default_rng(0)
        self.training = True
        self._mask = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dy):
        return dy if self._mask is None else dy * self._mask