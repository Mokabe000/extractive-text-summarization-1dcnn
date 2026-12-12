"""
T18 - Encodeur de phrase de type Kim (2014), NumPy uniquement.

Assemble : embedding -> 3 Conv1D (largeurs 1, 2, 3 ; 100 filtres chacune)
        -> ReLU (T16) -> max-over-time (T16) -> concaténation (3 x 100 = 300).

Traitement par document
-----------------------
Embedding, convolution et ReLU travaillent sur le tenseur (S, T, F) du document
entier. Le max-over-time (T16, couche par phrase) est appelé phrase par phrase
avec une instance par phrase. Pour l'appelant, un document = un seul forward(X).

Remplissage
-----------
Une fenêtre qui recouvre un token de padding est invalide et passée en masque
au pooling de T16 : elle n'est jamais choisie comme maximum. Si une phrase n'a
aucune fenêtre valide pour une largeur, le pooling n'est pas appelé (T16 rendrait
-1e9) et le vecteur vaut 0 pour cette largeur.

Interface
---------
forward(X, mask=None) : X (S, L) d'indices -> (S, 300).
backward(dout)        : dout (S, 300) -> {"emb", "W"[fs], "b"[fs]}.

Tests : tests/test_kim_encoder.py
Références : Kim (2014) https://arxiv.org/abs/1408.5882
             Zhang & Wallace (2015) https://arxiv.org/abs/1510.03820
"""

import numpy as np
from .pooling import ReLUScratch, MaxOverTimePoolingScratch   # T16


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
                  for fs in self.filter_sizes}                      # init He
        self.b = {fs: np.zeros(num_filters) for fs in self.filter_sizes}
        self.relu = {fs: ReLUScratch() for fs in self.filter_sizes}  # T16

        # Gradients (initialises à zéro ; remplis par backward())
        self.demb = np.zeros_like(self.emb)
        self.dW = {fs: np.zeros_like(self.W[fs]) for fs in self.filter_sizes}
        self.db = {fs: np.zeros_like(self.b[fs]) for fs in self.filter_sizes}

    def reset_pad(self):
        """Remet la ligne de padding de l'embedding à zéro."""
        self.emb[self.pad_id] = 0.0

    def forward(self, X, mask=None):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None]
        if mask is None:
            mask = X != self.pad_id
        S, L = X.shape
        E = self.emb[X]                                              # (S, L, D)
        self.cache = {"X": X, "E": E, "T": {}, "valid": {}, "pools": {}}
        outs = []
        for fs in self.filter_sizes:
            T = L - fs + 1
            self.cache["T"][fs] = T
            if T <= 0:                                               # phrase plus courte que le filtre
                outs.append(np.zeros((S, self.F)))
                continue
            # convolution 1D sur tout le document : (S, T, F)
            Z = self.b[fs] + sum(E[:, k:k+T] @ self.W[fs][k] for k in range(fs))
            valid = np.logical_and.reduce([mask[:, k:k+T] for k in range(fs)])  # (S, T)
            A = self.relu[fs].forward(Z)                             # T16 : ReLU, un seul appel
            pools = [MaxOverTimePoolingScratch() for _ in range(S)]  # T16 : une instance par phrase
            out = np.zeros((S, self.F))
            for s in range(S):
                if valid[s].any():
                    out[s] = pools[s].forward(A[s], mask=valid[s][:, None])
            self.cache["valid"][fs], self.cache["pools"][fs] = valid, pools
            outs.append(out)
        return np.concatenate(outs, axis=1)                          # (S, 300)

    def backward(self, dout):
        E, X = self.cache["E"], self.cache["X"]
        S = E.shape[0]
        dE = np.zeros_like(E)
        grads = {"W": {}, "b": {}}
        for j, fs in enumerate(self.filter_sizes):
            grads["W"][fs] = np.zeros_like(self.W[fs])
            grads["b"][fs] = np.zeros(self.F)
            T = self.cache["T"][fs]
            if T <= 0:
                continue
            valid, pools = self.cache["valid"][fs], self.cache["pools"][fs]
            d = dout[:, j*self.F:(j+1)*self.F]                       # (S, F)
            dpool = np.zeros((S, T, self.F))
            for s in range(S):
                if valid[s].any():
                    dpool[s] = pools[s].backward(d[s])               # T16 : backward pooling
            dZ = self.relu[fs].backward(dpool)                       # T16 : backward ReLU
            grads["b"][fs] = dZ.sum(axis=(0, 1))
            for k in range(fs):
                grads["W"][fs][k] = np.einsum("std,stf->df", E[:, k:k+T], dZ)
                dE[:, k:k+T] += dZ @ self.W[fs][k].T
        dEmb = np.zeros_like(self.emb)
        np.add.at(dEmb, X, dE)
        grads["emb"] = dEmb

        # Stocker les gradients pour l'optimiseur (T21)
        self.demb = dEmb
        self.dW = {fs: grads["W"][fs] for fs in self.filter_sizes}
        self.db = {fs: grads["b"][fs] for fs in self.filter_sizes}

        return grads

    def params(self):
        """Retourne la liste de tuples (parametre, gradient) pour l'optimiseur."""
        params = [(self.emb, self.demb)]
        for fs in self.filter_sizes:
            params.append((self.W[fs], self.dW[fs]))
            params.append((self.b[fs], self.db[fs]))
        return params
