# T18 - Encodeur de phrase de type Kim (2014)

> **Outils autorisés :** NumPy uniquement.  
> **Références scientifiques :**  
> - Kim (2014), *Convolutional Neural Networks for Sentence Classification* — [https://arxiv.org/abs/1408.5882](https://arxiv.org/abs/1408.5882)  
> - Zhang & Wallace (2015), *A Sensitivity Analysis of CNNs for Sentence Classification* — [https://arxiv.org/abs/1510.03820](https://arxiv.org/abs/1510.03820)

---

## Rôle
Transforme chaque phrase (suite d'indices de mots) en un vecteur de **300 valeurs** selon le pipeline suivant :
$$\text{embedding} \longrightarrow 3 \text{ Conv1D (largeurs 1, 2, 3 ; 100 filtres chacune)} \longrightarrow \text{ReLU} \longrightarrow \text{max-over-time} \longrightarrow \text{concaténation } (3 \times 100 = 300)$$

Un document complet ($S$ phrases, $S \times L$ indices) est traité en un seul appel, sans boucle explicite sur les phrases ni sur les fenêtres : `forward(X)` renvoie un tenseur de forme $(S, 300)$.

---

## Méthode
Chaque largeur de filtre capte un type de $n$-gramme (mot, bigramme, trigramme). Le *max-over-time pooling* conserve, pour chaque filtre, sa meilleure réponse sur l'ensemble de la phrase : le vecteur final résume ainsi *« quels motifs la phrase contient »*, quelle que soit leur position.

---

## Remplissage (Padding)
Une fenêtre qui recouvre au moins un token de remplissage ($\text{padding}$) est déclarée invalide et mise à $0$ avant le max. Comme $\text{ReLU} \ge 0$, cela ne modifie jamais le maximum : **le vecteur d'une phrase est donc strictement identique avec ou sans remplissage**. Une phrase plus courte que la taille du filtre génère un vecteur nul pour cette largeur.

---

## Interface
- `forward(X, mask=None)` : Prend $X$ de forme $(S, L)$ (indices de mots) $\rightarrow$ renvoie $(S, 300)$ (conserve un cache interne).
- `backward(dout)` : Prend `dout` de forme $(S, 300) \rightarrow$ renvoie les gradients `{"emb", "W"[fs], "b"[fs]}`.

### Paramètres
- **Embeddings** : de dimensions $(\text{vocab}, D)$.
- **Filtres** : $W[fs]$ de forme $(fs, D, F)$ avec initialisation de He.
- **Biais** : $b[fs]$ de forme $(F,)$.  

L'architecture (nombre de filtres, largeurs) est entièrement ajustable via le constructeur.

---

## Tests
Voir `tests/test_kim_encoder.py` (vérification des formes de tenseurs, invariance au remplissage, et test du gradient numérique sur de petites dimensions).