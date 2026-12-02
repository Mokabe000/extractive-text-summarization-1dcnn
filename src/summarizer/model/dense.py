import numpy as np


def he_init(n_in, n_out, rng):
    """He et al. (2015) : W ~ N(0, 2 / n_in)."""
    return rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))


class Dense:
    """Couche Dense supportant des entrées de forme (..., D_in).
    Les dimensions initiales sont traitées comme dimensions de batch.
    """

    def __init__(self, n_in, n_out, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = he_init(n_in, n_out, rng)  # (n_in, n_out)
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None
        self._x_shape = None

    def forward(self, x):
        """
        x : (..., D_in)
        Retourne : (..., D_out)
        """
        self._x = x
        self._x_shape = x.shape
        # Flatten batch dims: (B1, B2, ..., D_in) -> (B, D_in) where B = B1*B2*...
        batch_shape = x.shape[:-1]
        D_in = x.shape[-1]
        x_flat = x.reshape(-1, D_in)  # (B, D_in)
        out_flat = x_flat @ self.W + self.b  # (B, D_out)
        return out_flat.reshape(batch_shape + (self.W.shape[1],))

    def backward(self, dy):
        """
        dy : (..., D_out)
        Retourne : dx de forme (..., D_in)
        """
        x = self._x
        # Flatten batch dims
        batch_shape = x.shape[:-1]
        D_in = x.shape[-1]
        D_out = dy.shape[-1]
        x_flat = x.reshape(-1, D_in)  # (B, D_in)
        dy_flat = dy.reshape(-1, D_out)  # (B, D_out)

        # dW = x_flat.T @ dy_flat  -> (D_in, D_out)
        self.dW = x_flat.T @ dy_flat
        # db = sum over batch
        self.db = dy_flat.sum(axis=0)
        # dx = dy_flat @ W.T  -> (B, D_in)
        dx_flat = dy_flat @ self.W.T
        return dx_flat.reshape(batch_shape + (D_in,))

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