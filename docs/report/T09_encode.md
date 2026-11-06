# T09 : Encodage des documents en tableaux d'entiers (S, L) + masque

> **Responsable :** Hosea | **Durée :** 2 jours | **Chemin critique :** oui (marge 0 j)
> **Dépend de :** T06 (segmentation des phrases), T08 (vocabulaire)
> **Utilisé par :** T10 (perte), T16 (max-pooling), T24 (sélection des phrases)
> **Fichiers :** `encode.py` (code) et `test_encode.py` (tests)

---

## 1. En une phrase

Cette tâche transforme **un document (du texte)** en **une grille de nombres de taille fixe (30 phrases × 50 mots)**, accompagnée d'un **masque** qui indique quelles lignes de la grille sont de vraies phrases et lesquelles sont du remplissage.

---

## 2. Pourquoi cette tâche existe

Un réseau de neurones (notre CNN) ne comprend pas le texte : il ne manipule que des **nombres**. De plus, il exige des entrées **toutes de la même taille**. Or nos documents sont tous différents :

- un article a 8 phrases, un autre en a 45 ;
- une phrase a 6 mots, une autre en a 90.

Il faut donc :

1. **Convertir chaque mot en nombre** (grâce au vocabulaire : mot → indice) ;
2. **Uniformiser la taille** : couper ce qui dépasse, compléter ce qui manque avec des zéros ;
3. **Mémoriser ce qui est vrai et ce qui est du remplissage** : c'est le rôle du masque.

---

## 3. Où se place T09 dans le pipeline

```
texte brut
   │
   ▼  T06  segment_sentences(texte)
liste de phrases (chaînes)
   │
   ▼  tokenize(phrase)
liste de listes de mots           [["la","guerre",...], ["ainsi","donc",...], ...]
   │
   ▼  vocabulaire (T08) : mot -> indice
liste de listes d'indices         [[2,3,4,...], [39,40,41,...], ...]
   │
   ▼  T09  encode(...)            ◄── CETTE TÂCHE
(matrix, mask)
   │
   ├──► T16  max-pooling
   ├──► T10  perte
   └──► T24  sélection des phrases
```

---

## 4. Glossaire

| Terme | Signification |
|---|---|
| **S** | Nombre maximal de phrases par document (30 par défaut) |
| **L** | Nombre maximal de mots par phrase (50 par défaut) |
| **Indice** | Le numéro d'un mot dans le vocabulaire (ex. « guerre » → 3) |
| **`<PAD>`** | Mot spécial de remplissage, toujours d'indice **0** |
| **`<UNK>`** | Mot spécial pour les mots inconnus, d'indice **1** |
| **Troncature** | Couper ce qui dépasse S phrases ou L mots |
| **Padding (remplissage)** | Compléter avec des 0 pour atteindre la taille fixe |
| **Masque de phrase** | Tableau de 0 et de 1, de taille S : 1 = vraie phrase, 0 = remplissage |

---

## 5. Ce que fait `encode`, avec un exemple

Prenons un petit cas : **S = 4** et **L = 5**, et le document déjà converti en indices :

```python
document = [[5, 7, 9],     # phrase 1 : 3 mots
            [3, 4]]        # phrase 2 : 2 mots
```

Résultat :

```
matrix (4 × 5)                 mask (4,)
[5, 7, 9, 0, 0]                  1     ← vraie phrase
[3, 4, 0, 0, 0]                  1     ← vraie phrase
[0, 0, 0, 0, 0]                  0     ← remplissage
[0, 0, 0, 0, 0]                  0     ← remplissage
```

- Les **0 à droite** d'une ligne sont du remplissage de **mots** ;
- Les **lignes entières de 0** en bas sont du remplissage de **phrases** ;
- La **somme du masque** vaut **2** : le nombre de vraies phrases.

### Et si le document est trop grand ?

Avec **S = 2** et **L = 3**, sur le document `[[1,2,3,4,5], [6,7], [8,9]]` :

```
matrix (2 × 3)       mask
[1, 2, 3]              1     ← la phrase 1 est coupée après 3 mots (4 et 5 perdus)
[6, 7, 0]              1
```

La 3e phrase est perdue (troncature de phrases). Rien n'est affiché pour elle.

---

## 6. Algorithme pas à pas

```python
def encode(document_sentences, max_sentences=30, max_words_per_sentence=50,
           pad_index=0, vocab_size=None):
```

1. **Filtrer** les phrases vides et garder au plus `max_sentences` phrases.
2. **Créer** une matrice `(S, L)` remplie de `pad_index` (des 0), et un masque `(S,)` rempli de 0.
3. **Pour chaque vraie phrase `i`** :
   - garder au plus `L` mots (`n = min(len(phrase), L)`) ;
   - écrire ces `n` indices au début de la ligne `i` : `matrix[i, :n] = phrase[:n]` ;
   - mettre `mask[i] = 1`.
4. **Vérifier** (si `vocab_size` est donné) qu'aucun indice n'est hors du vocabulaire.
5. **Renvoyer** `(matrix, mask)`.

> **Point clé :** les zéros ne sont pas « ajoutés » à la fin. La matrice est créée pleine de zéros dès le départ, puis les vrais mots **écrasent** le début de chaque ligne. Les cases non touchées gardent leur 0.

---

## 7. Le masque de phrase (le point le plus important)

### Ce que c'est

Un tableau de **S valeurs** (une par ligne de la matrice) : `1` si la ligne est une vraie phrase, `0` si c'est du remplissage.

### Attention : ce n'est PAS un masque de mots

| | Masque de **phrase** (notre choix) | Masque de **mots** |
|---|---|---|
| Forme | `(30,)` | `(30, 50)` |
| Somme | nombre de vraies phrases | nombre de mots |
| Demandé par le ticket | **Oui** | Non |

Si un module a besoin d'un masque par mot, il se déduit sans rien stocker :

```python
masque_mots = (matrix != 0)      # vrai si la case contient un vrai mot
```

### Pourquoi on en a besoin

Le `0` n'est pas « rien » pour le réseau : il est transformé en vecteur comme n'importe quel mot, donc il peut **fausser les calculs**. Le masque dit au réseau d'ignorer les lignes de remplissage :

| Module | Utilisation du masque |
|---|---|
| **T16** (max-pooling) | Le maximum est calculé **uniquement sur les vraies phrases** |
| **T10** (perte) | Les phrases de remplissage ne comptent pas dans l'erreur |
| **T24** (sélection) | On ne choisit jamais une phrase de remplissage comme « importante » |

### Exemple d'usage (max-pooling avec NumPy)

```python
scores = np.array([0.8, 0.3, 0.9, 0.1, 0.1])   # un score par ligne
mask   = np.array([1,   1,   1,   0,   0  ])   # 3 vraies phrases

scores_masques = np.where(mask == 1, scores, -np.inf)
resultat = scores_masques.max()                 # 0.9  (les lignes de remplissage ne peuvent pas gagner)
```

---

## 8. Comment appeler `encode` depuis un autre module

### Version complète (à connaître)

```python
from encode import tokenize, encode
from src.summarizer.segmentation.split_text import segment_sentences

phrases  = segment_sentences(texte)                          # T06
tokens   = [tokenize(s) for s in phrases]                    # mots
document = [[vocab.get(w, 1) for w in sent] for sent in tokens]   # indices (1 = <UNK>)

matrix, mask = encode(document, vocab_size=len(vocab))
```

### Règles à respecter

- **Utiliser `vocab.get(w, 1)`** et **pas** `vocab[w]` : un mot inconnu provoquerait une erreur.
- Le **`vocab` doit être le même** que celui de l'entraînement. Sinon les indices ne correspondent plus aux bons mots.
- La **tokenisation doit être identique** partout (mesure de T04, entraînement, prédiction). Voir la section 11.
- `encode` reçoit des **indices**, jamais du texte.

### Version courte (fonction d'aide, recommandée)

Pour éviter de recopier ces lignes dans chaque module, on peut ajouter dans `encode.py` :

```python
def encode_text(text, vocab, max_sentences=30, max_words_per_sentence=50):
    phrases = segment_sentences(text)
    document = [[vocab.get(w, UNK_INDEX) for w in tokenize(s)] for s in phrases]
    return encode(document, max_sentences, max_words_per_sentence,
                  vocab_size=len(vocab))
```

Les autres modules écrivent alors une seule ligne : `matrix, mask = encode_text(texte, vocab)`.

---

## 9. Décisions de conception

| Décision | Raison |
|---|---|
| Le masque est **par phrase** `(S,)` | C'est ce que demande le ticket ; la somme doit égaler le nombre de vraies phrases |
| Les **phrases vides sont retirées** avant l'encodage | Sinon elles occupent une ligne sans être comptées : la matrice et le masque seraient incohérents |
| `<PAD>` = **0** et `<UNK>` = **1** | Le 0 sert de remplissage ; aucun vrai mot ne doit avoir l'indice 0 |
| Contrôle `vocab_size` | Un indice hors vocabulaire fait planter la couche d'embedding, ou pire, lit la mauvaise ligne sans erreur |
| `dtype=np.int32` | Suffisant pour des indices et plus léger que `int64` |
| `S = 30` et `L = 50` | Valeurs par défaut du ticket, **à ajuster d'après la distribution mesurée en T04** (par exemple le 95ᵉ percentile) |
| Fonction `decode` | Sert à vérifier que l'encodage ne perd rien (hors troncature) |

---

## 10. Critères d'acceptation et tests

Tous les tests sont dans `test_encode.py`.

| Critère du ticket | Test correspondant |
|---|---|
| Sorties de forme (30, 50), somme du masque = nombre de vraies phrases | `test_forme_et_masque`, `test_masque_toutes_formes_de_document` |
| Aucun indice ≥ taille du vocabulaire | `test_indices_dans_le_vocabulaire`, `test_indice_hors_vocabulaire_detecte` |
| Décoder un document court retrouve ses mots | `test_aller_retour_document_court`, `test_aller_retour_vrai_paragraphe` |
| Temps d'encodage de 1 000 documents mesuré | `test_temps_1000_documents` |
| (en plus) Troncature et remplissage | `test_troncature_des_mots`, `test_troncature_des_phrases`, `test_remplissage_des_mots` |

### Lancer les tests

```
pytest test_encode.py -s
```

ou, sans pytest :

```
python test_encode.py
```

### Temps d'encodage de 1 000 documents

- Mesure sur un même document répété 1 000 fois : environ **0,02 à 0,03 s**.
- **Valeur officielle à noter ici :** ______ s (moyenne de 5 essais sur 1 000 documents différents, donnée par `test_temps_1000_documents`).

---

## 11. Pièges connus et limites

**1. La tokenisation découpe les apostrophes et les traits d'union.**
`l'économie` devient `l` + `économie`, et `porte-parole` devient `porte` + `parole`. Une phrase compte donc plus de « mots » que dans le texte d'origine. **Conséquence :** la valeur de L choisie en T04 doit être mesurée avec **cette même tokenisation**, sinon les longueurs mesurées ne correspondent pas aux longueurs encodées.

**2. Les phrases soudées sans ponctuation ne peuvent pas être séparées.**
Exemple réel : « ... Soudan du Sud Rapport accablant de l'ONU ... Soudan du Sud En octobre dernier ... ». Le segmenteur (T06) coupe sur `. ! ?` suivis d'une majuscule : sans point, il ne coupe pas. Ces très longues phrases sont **tronquées à L mots**, donc de l'information est perdue. Ce n'est pas un bug de T09.

**3. Si `S` ou `L` sont trop petits, il n'y aura aucun zéro.**
Avec (5, 12) sur notre texte d'essai, tout est tronqué et la matrice n'a aucun remplissage. Avec (15, 30) ou (30, 50), on voit bien les trois mécanismes (remplissage de phrases, remplissage de mots, troncature).

**4. Ne pas confondre `<PAD>` et un vrai mot.**
Le vocabulaire doit réserver l'indice 0 au `<PAD>`. Sinon, `matrix != 0` et `decode` donneront des résultats faux.

**5. Ne pas chercher le masque en regardant si une ligne est pleine de 0.**
Cela marche seulement si le 0 est strictement réservé au `<PAD>`. Utiliser toujours le masque renvoyé par `encode`.

---

## 12. Questions fréquentes

**Q : `encode` prend-il du texte ?**
Non. Il prend une liste de listes d'**indices**. Le texte doit d'abord passer par `segment_sentences`, `tokenize` et le vocabulaire.

**Q : Que se passe-t-il si le document a plus de 30 phrases ?**
Les phrases au-delà de la 30ᵉ sont ignorées. Le masque vaut alors 1 sur les 30 lignes.

**Q : Que se passe-t-il pour un document vide ?**
La matrice est entièrement à 0 et le masque aussi (somme = 0).

**Q : Pourquoi la somme du masque doit-elle égaler le nombre de vraies phrases ?**
C'est le contrat qui permet à T10, T16 et T24 de faire confiance au masque. C'est vérifié par les tests.

**Q : Comment savoir si une ligne est une vraie phrase ?**
En lisant `mask[i]` : `1` = vraie phrase, `0` = remplissage.

---

## 13. Références

- Kim (2014), *Convolutional Neural Networks for Sentence Classification* : https://arxiv.org/abs/1408.5882
- NumPy, `numpy.pad` : https://numpy.org/doc/stable/reference/generated/numpy.pad.html