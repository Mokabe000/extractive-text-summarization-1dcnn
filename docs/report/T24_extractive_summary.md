# T24 — Sélection et assemblage final du résumé extractif

**Outils :** NumPy uniquement
**Fichiers :** `selector.py` (implémentation), `test_selector.py` (tests)

---

## 1. Objectif

À partir des **scores de pertinence** prédits pour chaque phrase d'un document, produire le **résumé extractif** :

1. garder les $k$ phrases les mieux notées ($k = 3$ par défaut) ;
2. les remettre dans leur **ordre d'origine** ;
3. ignorer les phrases de remplissage (*padding*) et les phrases de moins de 5 mots ;
4. (option) éviter les redondances grâce à un filtre MMR + un seuil de similarité cosinus.

**Avantage de l'extractif :** on ne copie que des phrases du texte, donc le résumé ne contient aucun fait inventé. Remettre l'ordre original préserve la cohérence de lecture.

---

## 2. Interface

```python
extract_summary(
    sentences,                 # list[str]      : phrases du document
    scores,                    # np.ndarray (n,): score de pertinence par phrase
    sentence_mask,             # np.ndarray (n,): 1 = vraie phrase, 0 = padding
    sentence_vectors=None,     # np.ndarray (n,d): active le filtre de redondance
    k=3,
    min_words=5,
    lambda_mmr=0.7,
    similarity_threshold=0.85,
    strict=True,
) -> list[str]
```

| Paramètre | Rôle |
|---|---|
| `k` | nombre de phrases à retenir |
| `min_words` | longueur minimale (en mots) d'une phrase éligible |
| `lambda_mmr` | poids de la pertinence dans le MMR (1 = pertinence seule) |
| `similarity_threshold` | similarité cosinus maximale tolérée entre deux phrases retenues |
| `strict` | `True` : le seuil prime (peut renvoyer < k phrases) ; `False` : complète jusqu'à k |

---

## 3. Algorithme et mathématiques

### 3.1 Phrases éligibles

Soit un document de $n$ phrases $s_0, \dots, s_{n-1}$, de scores $r_i$ et de masque $m_i \in \{0, 1\}$.
L'ensemble des phrases éligibles est :

$$
V = \{\, i \mid m_i > 0 \ \text{ et } \ \text{nb\_mots}(s_i) \ge \texttt{min\_words} \,\}
$$

On pose $m = |V|$ et $k' = \min(k, m)$. Si $k' = 0$, le résumé est vide.

### 3.2 Cas simple : top-$k$ sans filtre de redondance

Sans `sentence_vectors`, on prend les $k'$ indices de $V$ ayant les plus grands scores :

$$
S = \operatorname*{arg\,top\text{-}k'}_{i \in V} \; r_i
$$

Implémentation : `np.argsort(valid_scores)[-k:]`.

### 3.3 Cas avec redondance : MMR + rejet dur

#### Similarité cosinus

Chaque vecteur est normalisé en L2 : $\hat{v}_i = v_i / \lVert v_i \rVert$ (un vecteur nul reste nul). La similarité cosinus devient alors un simple produit scalaire :

$$
\cos(i, j) = \hat{v}_i \cdot \hat{v}_j \in [-1, 1]
$$

#### Normalisation min-max de la pertinence

Les scores du modèle peuvent être des logits non bornés, alors que le cosinus est dans $[-1, 1]$. Pour rendre les deux termes comparables, on normalise la pertinence sur les phrases éligibles :

$$
\tilde{r}_i = \frac{r_i - \min_{j \in V} r_j}{\max_{j \in V} r_j - \min_{j \in V} r_j} \in [0, 1]
$$

(si tous les scores sont égaux, on pose $\tilde{r}_i = 1$).

#### Score MMR (Carbonell & Goldstein, 1998)

À chaque itération, avec $S$ l'ensemble des phrases déjà retenues et $\lambda$ = `lambda_mmr` :

$$
\text{MMR}(i) = \lambda \cdot \tilde{r}_i \;-\; (1 - \lambda) \cdot \max_{j \in S} \cos(i, j)
$$

avec $\max_{j \in S} \cos(i, j) = 0$ si $S = \emptyset$.

- $\lambda \to 1$ : on privilégie la pertinence (comportement top-$k$).
- $\lambda \to 0$ : on privilégie la diversité.

#### Rejet dur (garantie du critère de redondance)

Le MMR seul **pénalise** la similarité mais n'**interdit** rien : deux phrases très proches mais très bien notées pourraient être retenues ensemble. On ajoute donc une règle de rejet :

$$
\text{candidate } i \text{ rejetée} \iff \max_{j \in S} \cos(i, j) > \texttt{similarity\_threshold}
$$

#### Boucle de sélection (glouton)

```
S ← ∅
tant que |S| < k' et il reste des candidates :
    pour chaque candidate i non retenue :
        sim_max ← max_{j∈S} cos(i, j)      (0 si S est vide)
        si sim_max > seuil : ignorer i      (rejet dur)
        sinon : calculer MMR(i)
    choisir i* = argmax MMR(i)
    si aucune candidate valide :
        strict=True  → arrêt (on renvoie moins de k phrases)
        strict=False → on prend la candidate la moins similaire à S
                       (à égalité, la mieux notée)
    S ← S ∪ {i*}
```

**Propriété garantie (`strict=True`) :** pour toute paire $(i, j)$ de phrases retenues, $\cos(i, j) \le \texttt{similarity\_threshold}$.

### 3.4 Remise dans l'ordre d'origine

Les indices retenus sont triés par ordre croissant, puis on renvoie $[s_i \mid i \in \text{sort}(S)]$. Le résumé suit ainsi l'ordre de lecture du document, quel que soit l'ordre de sélection.

### 3.5 Complexité

- Sans filtre : $O(m \log m)$ (tri des scores).
- Avec filtre : $O(k \cdot m \cdot k \cdot d)$, soit environ $O(k^2 m d)$ avec $d$ la dimension des vecteurs. Pour $k = 3$, c'est négligeable.

---

## 4. Conflit entre critères d'acceptation

Les critères « exactement $k$ phrases » et « aucune paire au-dessus du seuil » peuvent être incompatibles (ex. un document où presque toutes les phrases sont des quasi-doublons).

| Mode | Comportement | Critère qui prime |
|---|---|---|
| `strict=True` (défaut) | renvoie moins de $k$ phrases si besoin | seuil de similarité |
| `strict=False` | complète jusqu'à $k$, seuil possiblement dépassé | nombre de phrases |

À valider avec le responsable du ticket.

---

## 5. Exemple pas à pas

Document de 5 lignes, $k = 3$, $\lambda = 0.7$, seuil $= 0.85$ :

| i | Phrase | Score | Masque | Éligible ? |
|---|---|---|---|---|
| 0 | « Le chat dort sur le canapé du salon. » | 0.90 | 1 | oui |
| 1 | « Le chat dort sur le canapé du salon aussi. » | 0.88 | 1 | oui |
| 2 | « Court. » | 0.99 | 1 | non (< 5 mots) |
| 3 | « La bourse a fortement progressé ce matin à Paris. » | 0.60 | 1 | oui |
| 4 | « » | 0.00 | 0 | non (padding) |

Éligibles : $V = \{0, 1, 3\}$.

**Normalisation min-max** (min = 0.60, max = 0.90) : $\tilde{r}_0 = 1$, $\tilde{r}_1 \approx 0.933$, $\tilde{r}_3 = 0$.

**Itération 1** ($S = \emptyset$, similarité = 0) : MMR(0) = 0.70, MMR(1) ≈ 0.653, MMR(3) = 0 → on retient **0**.

**Itération 2** :
- $\cos(1, 0) \approx 0.995 > 0.85$ → **rejetée** (quasi-doublon) ;
- $\cos(3, 0) = 0$ → MMR(3) = $0.7 \times 0 - 0.3 \times 0 = 0$ → on retient **3**.

**Itération 3** : il ne reste que la phrase 1, déjà rejetée → aucune candidate valide, `strict=True` → arrêt.

**Résultat :** indices $\{0, 3\}$, triés → `[phrase 0, phrase 3]` (2 phrases au lieu de 3, volontairement).

---

## 6. Correspondance critères d'acceptation ↔ tests

| Critère | Test(s) |
|---|---|
| Exactement $k$ phrases (ou toutes si moins), jamais de padding | `test_exactly_k_sentences_without_filter`, `test_fewer_sentences_than_k_returns_all_valid`, `test_never_returns_padding`, `test_empty_when_no_valid_sentence` |
| Ordre d'origine | `test_original_order_is_kept`, `test_redundancy_filter_keeps_original_order` |
| Phrases < 5 mots ignorées | `test_short_sentences_are_ignored`, `test_min_words_is_configurable` |
| Aucune paire au-dessus du seuil | `test_redundancy_filter_respects_threshold`, `test_non_strict_completes_to_k` |
| Validation des entrées | `test_size_mismatch_raises` |

Lancer les tests : `pytest test_extract_summary.py -v`

---

## 7. Limites

- Le seuil et $\lambda$ sont fixés à la main, sans optimisation sur un jeu de validation.
- La qualité du filtre dépend de la qualité des `sentence_vectors` (si deux phrases redondantes ont des vecteurs éloignés, elles passeront).
- Le comptage des mots utilise `str.split()` : la ponctuation collée aux mots n'est pas traitée spécialement.
- Le résumé n'a pas de contrainte de longueur en caractères, seulement en nombre de phrases.

---

## 8. Références

- Nallapati et al. (2017), *SummaRuNNer: A Recurrent Neural Network based Sequence Model for Extractive Summarization of Documents* — https://arxiv.org/abs/1611.04230
- Carbonell & Goldstein (1998), *The use of MMR, diversity-based reranking* — https://dl.acm.org/doi/10.1145/290941.291025