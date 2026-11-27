import numpy as np


class KimSentenceEncoder:
    """Encodeur de phrase type Kim (2014) : Embedding -> Conv1D (largeurs 1,2,3) -> ReLU -> max-over-time -> concat.

    Interface:
        forward(X, mask=None) -> (S, num_filters * len(filter_sizes))
        backward(dout) -> dict avec clés "emb", "W"[fs], "b"[fs]
    """

    def __init__(self, vocab_size, embedding_dim=100, num_filters=100,
                 filter_sizes=(1, 2, 3), pad_id=0, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.D = embedding_dim
        self.F = num_filters
        self.filter_sizes = tuple(filter_sizes)
        self.pad_id = pad_id

        # Embeddings
        self.emb = rng.normal(0.0, 0.1, (vocab_size, embedding_dim))
        self.emb[pad_id] = 0.0

        # Filtres convolutifs par largeur
        self.W = {
            fs: rng.normal(0.0, np.sqrt(2.0 / (fs * embedding_dim)),
                           (fs, embedding_dim, num_filters))
            for fs in self.filter_sizes
        }
        self.b = {fs: np.zeros(num_filters) for fs in self.filter_sizes}

        # Gradients
        self.demb = np.zeros_like(self.emb)
        self.dW = {fs: np.zeros_like(self.W[fs]) for fs in self.filter_sizes}
        self.db = {fs: np.zeros_like(self.b[fs]) for fs in self.filter_sizes}

        self._cache = None

    def forward(self, X, mask=None):
        """
        X : (S, L) indices de mots (int32)
        mask : (S, L) bool, True = vrai token, False = padding
        Retourne : (S, D_out) où D_out = num_filters * len(filter_sizes)
        """
        X = np.asarray(X, dtype=np.int32)
        if X.ndim == 1:
            X = X[None, :]  # (1, L)

        S, L = X.shape

        if mask is None:
            mask = (X != self.pad_id)
        mask = np.asarray(mask, dtype=bool)

        # Embedding lookup
        E = self.emb[X]  # (S, L, D)
        self._cache = {"X": X, "E": E, "mask": mask, "layers": {}}

        outs = []
        for fs in self.filter_sizes:
            T = L - fs + 1
            if T <= 0:
                # Phrase plus courte que le filtre -> sortie nulle
                outs.append(np.zeros((S, self.F), dtype=np.float64))
                self._cache["layers"][fs] = None
                continue

            # Convolution : somme sur k=0..fs-1 de E[:, k:k+T] @ W[fs][k]
            # Z shape: (S, T, F)
            Z = self.b[fs] + sum(E[:, k:k+T] @ self.W[fs][k] for k in range(fs))

            # Fenêtre valide = aucun padding dedans
            valid = np.logical_and.reduce([mask[:, k:k+T] for k in range(fs)])  # (S, T)

            # ReLU + masquage des fenêtres invalides
            A = np.where(valid[..., None], np.maximum(Z, 0.0), 0.0)

            # Max-over-time pooling
            idx = A.argmax(axis=1)  # (S, F)
            out = np.take_along_axis(A, idx[:, None, :], axis=1)[:, 0, :]  # (S, F)
            outs.append(out)

            self._cache["layers"][fs] = (Z, valid, idx, T)

        return np.concatenate(outs, axis=1)  # (S, D_out)

    def backward(self, dout):
        """
        dout : (S, D_out) gradient de la perte par rapport à la sortie
        Retourne : dict gradients (pour compatibilité) et remplit self.demb, self.dW, self.db
        """
        c = self._cache
        if c is None:
            raise RuntimeError("forward() doit être appelé avant backward()")

        X = c["X"]
        E = c["E"]
        mask = c["mask"]
        S, L, D = E.shape

        # Initialiser gradients
        self.demb = np.zeros_like(self.emb)
        dE = np.zeros_like(E)
        grads_W = {}
        grads_b = {}

        s_ix, f_ix = np.meshgrid(np.arange(S), np.arange(self.F), indexing="ij")

        for j, fs in enumerate(self.filter_sizes):
            self.dW[fs] = np.zeros_like(self.W[fs])
            self.db[fs] = np.zeros(self.F)
            grads_W[fs] = np.zeros_like(self.W[fs])
            grads_b[fs] = np.zeros(self.F)

            layer = c["layers"][fs]
            if layer is None:
                continue

            Z, valid, idx, T = layer
            d = dout[:, j * self.F:(j + 1) * self.F]  # (S, F)

            # Gradient à travers max-over-time + ReLU + masque
            gate = (Z[s_ix, idx, f_ix] > 0) & valid[s_ix, idx]
            dZ = np.zeros_like(Z)
            dZ[s_ix, idx, f_ix] = d * gate

            # Biais
            self.db[fs] = dZ.sum(axis=(0, 1))
            grads_b[fs] = self.db[fs].copy()

            # Filtres et dE
            for k in range(fs):
                # dW[fs][k] : (D, F) = sum_{s,t} E[s, t+k] * dZ[s, t]
                # Einsum: std, stf -> df
                self.dW[fs][k] = np.einsum("std,stf->df", E[:, k:k+T], dZ)
                grads_W[fs][k] = self.dW[fs][k].copy()

                # dE[:, k:k+T] += dZ @ W[fs][k].T
                dE[:, k:k+T] += dZ @ self.W[fs][k].T

        # Gradient des embeddings
        np.add.at(self.demb, X, dE)
        self.demb[self.pad_id] = 0.0

        return {"emb": self.demb, "W": grads_W, "b": grads_b}

    def params(self):
        """Retourne liste de tuples (param, grad) pour l'optimiseur."""
        params = [(self.emb, self.demb)]
        for fs in self.filter_sizes:
            params.append((self.W[fs], self.dW[fs]))
            params.append((self.b[fs], self.db[fs]))
        return params

    def reset_pad(self):
        self.emb[self.pad_id] = 0.0