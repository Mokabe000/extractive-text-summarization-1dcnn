import numpy as np

class KimSentenceEncoder:
    def __init__(self, vocab_size, embedding_dim=100, num_filters=100,
                 filter_sizes=(1, 2, 3), pad_id=0, seed=0):
        rng = np.random.default_rng(seed)
        self.D, self.F = embedding_dim, num_filters
        self.filter_sizes = tuple(filter_sizes)
        self.pad_id = pad_id
        self.emb = rng.normal(0, 0.1, (vocab_size, embedding_dim))
        self.W = {fs: rng.normal(0, np.sqrt(2.0 / (fs * embedding_dim)),
                                 (fs, embedding_dim, num_filters))
                  for fs in self.filter_sizes}                 # He init
        self.b = {fs: np.zeros(num_filters) for fs in self.filter_sizes}

    def forward(self, X, mask=None):
        """X : (S, L) indices. Retourne (S, 300).
        Une phrase ou un document (S, L) se traite en un seul appel."""
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None]
        if mask is None:
            mask = X != self.pad_id
        S, L = X.shape
        E = self.emb[X]                                        # (S, L, D)
        self.cache = {"X": X, "E": E, "layers": {}}
        outs = []
        for fs in self.filter_sizes:
            T = L - fs + 1
            if T <= 0:                                         # phrase plus courte que le filtre
                outs.append(np.zeros((S, self.F)))
                self.cache["layers"][fs] = None
                continue
            Z = self.b[fs] + sum(E[:, k:k+T] @ self.W[fs][k] for k in range(fs))  # (S, T, F)
            # fenêtre valide = aucun token de padding dedans
            valid = np.logical_and.reduce([mask[:, k:k+T] for k in range(fs)])    # (S, T)
            A = np.where(valid[..., None], np.maximum(Z, 0), 0.0)
            idx = A.argmax(axis=1)                                                 # (S, F)
            outs.append(np.take_along_axis(A, idx[:, None, :], axis=1)[:, 0, :])
            self.cache["layers"][fs] = (Z, valid, idx, T)
        return np.concatenate(outs, axis=1)

    def backward(self, dout):
        """dout : (S, 300). Retourne les gradients {emb, W[fs], b[fs]}."""
        c = self.cache
        E, X = c["E"], c["X"]
        S = E.shape[0]
        dE = np.zeros_like(E)
        grads = {"W": {}, "b": {}}
        s_ix, f_ix = np.meshgrid(np.arange(S), np.arange(self.F), indexing="ij")
        for j, fs in enumerate(self.filter_sizes):
            grads["W"][fs] = np.zeros_like(self.W[fs])
            grads["b"][fs] = np.zeros(self.F)
            layer = c["layers"][fs]
            if layer is None:
                continue
            Z, valid, idx, T = layer
            d = dout[:, j*self.F:(j+1)*self.F]                 # (S, F)
            gate = (Z[s_ix, idx, f_ix] > 0) & valid[s_ix, idx]
            dZ = np.zeros_like(Z)
            dZ[s_ix, idx, f_ix] = d * gate
            grads["b"][fs] = dZ.sum(axis=(0, 1))
            for k in range(fs):
                grads["W"][fs][k] = np.einsum("std,stf->df", E[:, k:k+T], dZ)
                dE[:, k:k+T] += dZ @ self.W[fs][k].T
        dEmb = np.zeros_like(self.emb)
        np.add.at(dEmb, X, dE)
        grads["emb"] = dEmb
        return grads