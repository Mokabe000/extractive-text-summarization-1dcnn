"""Optimiseur SGD (Stochastic Gradient Descent) pour T21.

Mise à jour simple : θ ← θ - lr * g
"""

import numpy as np


class SGD:
    """
    Descente de gradient stochastique.

    Attributes:
        lr: taux d'apprentissage (learning rate).
    """

    def __init__(self, lr):
        """
        Args:
            lr: taux d'apprentissage, scalaire positif.
        """
        if lr <= 0:
            raise ValueError(f"lr doit être > 0, reçu {lr}")
        self.lr = float(lr)

    def step(self, params, grads):
        """
        Effectue une mise à jour des paramètres.

        Args:
            params: liste de tableaux NumPy (poids, biais, etc.) à mettre à jour EN PLACE.
            grads: liste de tableaux NumPy de même forme que params (gradients).

        Returns:
            None (modifie params en place).
        """
        for p, g in zip(params, grads):
            # Vérification de forme
            if p.shape != g.shape:
                raise ValueError(
                    f"Forme param {p.shape} != forme grad {g.shape}"
                )
            # Mise à jour in-place : θ = θ - lr * g
            p -= self.lr * g