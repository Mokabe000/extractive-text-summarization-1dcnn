"""Génération de mini-lots pour l'entraînement (T21).

Ce module fournit un générateur d'indices pour itérer sur les documents
par mini-lots, avec mélange aléatoire à chaque époque.
"""

import numpy as np


def iterate_minibatches(n_docs, batch_size, rng, shuffle=True):
    """
    Générateur de mini-lots d'indices de documents.

    Args:
        n_docs: nombre total de documents dans le jeu de données.
        batch_size: taille de chaque mini-lot (entre 8 et 32 inclus).
        rng: générateur aléatoire NumPy (np.random.Generator) pour la reproductibilité.
        shuffle: si True, mélange les indices à chaque époque.

    Yields:
        np.ndarray: tableau d'indices de forme (batch_size,) ou plus petit pour le dernier lot.

    Raises:
        ValueError: si batch_size n'est pas dans [8, 32] (sauf si n_docs < 8).
    """
    # Validation de batch_size
    if n_docs >= 8:
        if not (8 <= batch_size <= 32):
            raise ValueError(f"batch_size doit être entre 8 et 32, reçu {batch_size}")
    else:
        # Si moins de 8 documents, on autorise n'importe quelle taille
        # mais on la borne à n_docs pour avoir un seul lot
        batch_size = n_docs

    # Indices de base
    indices = np.arange(n_docs, dtype=np.int32)

    if shuffle:
        # Nouveau mélange à chaque époque via le rng fourni
        rng.shuffle(indices)

    # Itérer par lots
    for start in range(0, n_docs, batch_size):
        end = min(start + batch_size, n_docs)
        yield indices[start:end]


# Pour compatibilité avec l'interface attendue (optionnel)
class MinibatchIterator:
    """Itérateur réutilisable sur les mini-lots (garde l'état de l'époque)."""

    def __init__(self, n_docs, batch_size, rng, shuffle=True):
        self.n_docs = n_docs
        self.batch_size = batch_size
        self.rng = rng
        self.shuffle = shuffle
        self._indices = None
        self._pos = 0

    def __iter__(self):
        # Nouveau mélange à chaque nouvelle itération (nouvelle époque)
        self._indices = np.arange(self.n_docs, dtype=np.int32)
        if self.shuffle:
            self.rng.shuffle(self._indices)
        self._pos = 0
        return self

    def __next__(self):
        if self._pos >= self.n_docs:
            raise StopIteration
        end = min(self._pos + self.batch_size, self.n_docs)
        batch = self._indices[self._pos:end]
        self._pos = end
        return batch