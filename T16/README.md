# T16 : ReLU et Max-pooling sur la durée (avant et arrière)

## Description du fonctionnement

Ce module implémente de manière vectorisée avec NumPy les couches d'activation et de pooling temporel nécessaires au traitement de texte par le CNN 1D.

### 1. Activation ReLU
- **Passe Avant** : Application de la fonction non linéaire $h = \max(0, x)$.
- **Passe Arrière** : Rétropropagation sélective du gradient amont uniquement pour les neurones activés ($x > 0$).

### 2. Max-over-time Pooling avec Masque
- **Masquage du Remplissage (Padding)** : Afin d'éviter que les jetons de bourrage (`<pad>` issus de la T09) ne faussent l'extraction des caractéristiques, un masque binaire est appliqué. Les valeurs temporelles de rembourrage sont substituées par une valeur plancher de $-10^9$ avant la recherche du maximum.
- **Passe Avant** : Réduction temporelle pour extraire la plus forte activation globale par filtre sur la phrase : $v_k = \max_t h_{t,k}$.
- **Passe Arrière** : Le gradient est acheminé de façon exclusive vers la position temporelle exacte du maximum trouvée à l'étape `argmax_t`.

## Résultats de la Validation
- **Masquage du padding** : Conforme (les valeurs aberrantes injectées dans la zone de padding ont été ignorées).
- **Somme des gradients** : Conservée.
- **Écart Forward vs PyTorch** : $3.07 \times 10^{-8}$ (Tolérance $1e-6$ respectée).
- **Écart Backward vs PyTorch** : $0.00 \times 10^{00}$ (Tolérance $1e-6$ respectée).
