"""Briques communes : sigmoïde stable et entropie croisée binaire pondérée.

-----------
z    : scores (logits) par phrase, forme (B, S)
y    : étiquettes binaires {0, 1}, même forme
mask : 1 pour une vraie phrase, 0 pour une phrase de remplissage (padding)
w    : pos_weight, poids de la classe positive (w > 1 si les positifs sont rares)
"""

import numpy as np

EPS = 1e-7


def sigmoid(z):
    """Sigmoïde stable : p = 1 / (1 + exp(-z)).

    Pour z >= 0 on calcule 1 / (1 + exp(-z)) ; pour z < 0 on utilise
    exp(z) / (1 + exp(z)), ce qui évite le débordement de exp(-z) quand z << 0.
    """
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _prepare_mask(z, mask):
    if mask is None:
        return np.ones_like(z, dtype=np.float64)
    return np.asarray(mask, dtype=np.float64)


def bce_loss(z, y, pos_weight=1.0, mask=None):
    """Entropie croisée binaire pondérée, calculée sur les vraies phrases.

    L = - moyenne[ w*y*log(p) + (1 - y)*log(1 - p) ]
    La moyenne porte sur les phrases non masquées uniquement.
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = _prepare_mask(z, mask)

    p = np.clip(sigmoid(z), EPS, 1.0 - EPS)  # évite log(0)
    per_item = -(pos_weight * y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

    n = max(m.sum(), 1.0)  # évite la division par 0 si tout est masqué
    return float((per_item * m).sum() / n)


def bce_grad(z, y, pos_weight=1.0, mask=None):
    """Gradient de la perte par rapport à z.

    Par phrase : p * (w*y + 1 - y) - w*y   (= p - y si w = 1),
    puis multiplication par le masque et division par le nombre de vraies
    phrases (dérivée de la moyenne).
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = _prepare_mask(z, mask)

    p = sigmoid(z)
    grad = p * (pos_weight * y + 1.0 - y) - pos_weight * y

    n = max(m.sum(), 1.0)
    return grad * m / n


def bce_loss_and_grad(z, y, pos_weight=1.0, mask=None):
    """Raccourci : renvoie (perte, gradient)."""
    return bce_loss(z, y, pos_weight, mask), bce_grad(z, y, pos_weight, mask)


def compute_pos_weight(y, mask=None):
    """Estime w = (#négatifs) / (#positifs) sur les vraies phrases."""
    y = np.asarray(y, dtype=np.float64)
    m = _prepare_mask(y, mask)
    pos = (y * m).sum()
    neg = ((1.0 - y) * m).sum()
    return float(neg / max(pos, 1.0))