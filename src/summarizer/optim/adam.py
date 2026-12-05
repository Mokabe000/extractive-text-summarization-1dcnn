"""Optimiseur Adam pour T21.

Implémentation conforme à Kingma & Ba (2015) :
- m = beta1 * m + (1 - beta1) * g      (moment d'ordre 1)
- v = beta2 * v + (1 - beta2) * g**2   (moment d'ordre 2, non centré)
- m_hat = m / (1 - beta1**t)           (correction du biais)
- v_hat = v / (1 - beta2**t)
- θ = θ - lr * m_hat / (sqrt(v_hat) + eps)
"""

import numpy as np


class Adam:
    """
    Optimiseur Adam avec correction du biais.

    Attributes:
        lr: taux d'apprentissage (défaut 0.001).
        beta1: coefficient pour le moment d'ordre 1 (défaut 0.9).
        beta2: coefficient pour le moment d'ordre 2 (défaut 0.999).
        eps: terme de stabilité numérique (défaut 1e-8).
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        Args:
            lr: taux d'apprentissage.
            beta1: décroissance exponentielle pour m.
            beta2: décroissance exponentielle pour v.
            eps: epsilon pour éviter la division par zéro.
        """
        if lr <= 0:
            raise ValueError(f"lr doit être > 0, reçu {lr}")
        if not (0 <= beta1 < 1):
            raise ValueError(f"beta1 doit être dans [0, 1), reçu {beta1}")
        if not (0 <= beta2 < 1):
            raise ValueError(f"beta2 doit être dans [0, 1), reçu {beta2}")
        if eps <= 0:
            raise ValueError(f"eps doit être > 0, reçu {eps}")

        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)

        # État par paramètre : m, v, t
        # On utilise des dictionnaires indexés par id() du paramètre
        self._m = {}   # moment d'ordre 1
        self._v = {}   # moment d'ordre 2
        self._t = 0    # compteur d'itérations (global)

    def step(self, params, grads):
        """
        Effectue une mise à jour Adam des paramètres.

        Args:
            params: liste de tableaux NumPy à mettre à jour EN PLACE.
            grads: liste de tableaux NumPy de même forme que params.

        Returns:
            None (modifie params en place).
        """
        self._t += 1
        t = self._t
        b1 = self.beta1
        b2 = self.beta2

        # Correction du biais
        one_minus_b1_t = 1.0 - b1 ** t
        one_minus_b2_t = 1.0 - b2 ** t

        for p, g in zip(params, grads):
            if p.shape != g.shape:
                raise ValueError(
                    f"Forme param {p.shape} != forme grad {g.shape}"
                )

            # Clé unique pour ce paramètre
            key = id(p)

            # Initialisation de l'état si premier passage
            if key not in self._m:
                self._m[key] = np.zeros_like(p)
                self._v[key] = np.zeros_like(p)

            # Récupération des moments
            m = self._m[key]
            v = self._v[key]

            # Mise à jour des moments (vectorisée)
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)

            # Correction du biais
            m_hat = m / one_minus_b1_t
            v_hat = v / one_minus_b2_t

            # Mise à jour du paramètre
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def reset_state(self):
        """Réinitialise l'état de l'optimiseur (utile pour recommencer un entraînement)."""
        self._m.clear()
        self._v.clear()
        self._t = 0