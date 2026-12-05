# T28 — Pipeline d'inférence : `summarize(texte, k=3)`

**Outils :** NumPy uniquement
**Fichiers :** `summarizer/inference/pipeline.py` (implémentation), `tests/unit/test_pipeline.py` (tests)

---

## 1. Objectif

Exposer une fonction unique qui transforme un **texte brut** en **résumé extractif** de $k$ phrases, en enchaînant toutes les étapes déjà développées :

```
texte brut
  → nettoyage (T05)
  → segmentation en phrases (T06)
  → tokenisation en mots (T07)
  → indices de mots (vocabulaire sauvegardé) + matrice et masque (T09)
  → modèle 1D-CNN → vecteurs de phrases
  → classifieur de phrases → scores
  → sélection top-k / MMR (T24)
  → résumé
```

Aucun nouvel algorithme : T28 est un **enchaînement** des étapes précédentes.

**Point clé :** le prétraitement doit être strictement identique à celui de l'entraînement (mêmes fonctions, même vocabulaire sauvegardé, mêmes `max_sentences` et `max_words`). Sinon les indices de mots sont incohérents et les scores n'ont plus de sens.

---

## 2. Interface

```python
class ExtractiveSummarizer:
    def __init__(self, model, vocab, scorer=None, max_sentences=30, max_words=50): ...
    def analyze(self, text) -> tuple | None: ...
    def summarize(self, text, k=3) -> list[str]: ...
```

| Élément | Rôle |
|---|---|
| `model` | modèle 1D-CNN : `model.forward(matrix, mask=...)` → vecteurs de phrases |
| `vocab` | vocabulaire **sauvegardé à l'entraînement** (`mot → indice`, avec `<PAD>` et `<UNK>`) |
| `scorer` | fonction `(vecteurs de phrases) → scores (S,)` : classifieur dense + sigmoïde entraîné. Si absent, on utilise `model.predict_scores` s'il existe, sinon une erreur explicite est levée |
| `max_sentences`, `max_words` | mêmes valeurs qu'à l'entraînement (30 et 50 par défaut) |
| `analyze(text)` | prétraite et score un texte ; renvoie `(sentences, scores, sentence_mask, sentence_vectors)` ou `None` si texte vide |
| `summarize(text, k)` | renvoie la liste des phrases du résumé, dans l'ordre d'origine |

---

## 3. Déroulement détaillé

1. **Texte vide** (`None`, `""`, espaces seuls) → `[]`.
2. **Nettoyage + segmentation** : `segment_sentences(clean(text))`.
3. **Texte court** : si le nombre de phrases est $\le k$, on renvoie **le texte entier** (toutes les phrases), sans passer par le modèle.
4. **Troncature** à `max_sentences` phrases. La matrice produite par `encode` est limitée à `max_sentences` lignes ; il faut donc tronquer la liste de phrases de la même façon pour que phrases, scores, masque et vecteurs restent alignés (sinon `extract_summary` lève une `ValueError`).
5. **Indices** : chaque mot est converti via le vocabulaire sauvegardé, les mots inconnus deviennent `<UNK>`.
6. **Encodage matriciel** (T09) : matrice `(max_sentences, max_words)` + masque de phrases.
7. **Modèle** : vecteurs de phrases `(S, d)` (la forme `(1, S, d)` est aussi acceptée).
8. **Scores** : un score de pertinence par phrase via le classifieur entraîné.
9. **Sélection** (T24) : `extract_summary(..., k=k, min_words=5)` → phrases retenues, ordre d'origine.

---

## 4. Cas limites

| Cas | Comportement |
|---|---|
| Texte vide / `None` / espaces | `[]` |
| Texte sans phrase détectée | `[]` |
| $\le k$ phrases | texte entier (toutes les phrases) |
| Texte sans ponctuation | traité comme une seule phrase → renvoyé tel quel |
| Plus de `max_sentences` phrases | seules les `max_sentences` premières sont candidates (comme à l'entraînement) |
| Phrases quasi identiques | le filtre de redondance de T24 peut renvoyer **moins de $k$ phrases** (voir section 5) |
| Mots hors vocabulaire | `<UNK>` |

---

## 5. Décision à valider : `strict` (T24) vs « k phrases » (T28)

Le critère 1 de T28 demande « k phrases », alors que `extract_summary` en mode `strict=True` (défaut) donne la priorité au seuil de similarité et peut en renvoyer moins pour un document très redondant.

| Choix | Effet |
|---|---|
| `strict=True` (actuel) | seuil de similarité toujours respecté, résumé parfois < k phrases |
| `strict=False` | toujours k phrases, seuil possiblement dépassé |

Dans les deux cas, **`summarize()` et le chemin d'évaluation doivent utiliser le même réglage** (critère 3). C'est garanti par construction : l'évaluation appelle `analyze()` puis `extract_summary()` avec les mêmes paramètres.

---

## 6. Cohérence avec le chemin d'évaluation

`analyze()` est la **seule** implémentation du prétraitement + scoring. `summarize()` s'appuie dessus, et l'évaluation (T24) doit faire de même :

```python
sentences, scores, mask, vectors = summarizer.analyze(text)
expected = extract_summary(sentences, scores, mask, vectors, k=3, min_words=5)
assert summarizer.summarize(text, k=3) == expected
```

Cela garantit que le résumé produit en production est identique à celui évalué.

---

## 7. Correspondance critères d'acceptation ↔ tests

| Critère | Test(s) |
|---|---|
| `summarize(texte, k=3)` renvoie $k$ phrases pour 5 textes anglais hors jeu de données | `test_returns_k_sentences` (5 textes en paramètre) |
| Texte vide, moins de $k$ phrases, sans ponctuation : pas de plantage | `test_empty_text`, `test_fewer_than_k_sentences_returns_whole_text`, `test_fewer_than_k_with_short_sentences_still_returns_all`, `test_text_without_punctuation`, `test_document_longer_than_max_sentences` |
| Mêmes phrases que le chemin d'évaluation | `test_same_sentences_as_evaluation_path`, `test_summary_keeps_original_order` |
| Temps de réponse sur ~800 mots (objectif < 2 s) | `test_response_time_800_words` + script de mesure avec le vrai modèle |

Lancer : `pytest tests/unit/test_pipeline.py -v`

**Remarque sur les tests :** ils utilisent un modèle *stub* déterministe (embedding moyen + sigmoïde). Ils valident le **pipeline**, pas la qualité du modèle. Pour que le test de la troncature à `max_sentences` soit valide, les phrases générées doivent être distinctes (sinon T24 les rejette comme doublons) et commencer par une majuscule (sinon le segmenteur ne les découpe pas).

---

## 8. Mesure du temps de réponse

Le test automatique ne mesure que le prétraitement et la sélection (modèle stub). Pour le critère 4, mesurer avec le **vrai modèle** sur un article d'environ 800 mots :

```python
import time
from summarizer.inference.pipeline import ExtractiveSummarizer

s = ExtractiveSummarizer(model, vocab, scorer=scorer)
text = open("article_800_mots.txt", encoding="utf-8").read()

times = []
for _ in range(10):
    t = time.perf_counter()
    s.summarize(text, k=3)
    times.append(time.perf_counter() - t)
print(f"moyenne {sum(times)/len(times):.3f} s | max {max(times):.3f} s")
```

À reporter dans le ticket :

| Mesure | Valeur | Objectif |
|---|---|---|
| Temps moyen (10 exécutions) | _à compléter_ | < 2 s |
| Temps max | _à compléter_ | < 2 s |
| Machine / CPU | _à compléter_ | |

---

## 9. Limites

- Le résumé est limité aux **`max_sentences` premières phrases** du document.
- La segmentation (T06) repose sur des règles : un texte dont les phrases commencent par une minuscule (listes, titres, tweets) peut être lu comme une seule phrase.
- Si `clean()` modifie le texte (minuscules, ponctuation retirée), les phrases renvoyées sont les phrases **nettoyées**, pas celles du texte original.
- Le vocabulaire est figé : les mots nouveaux deviennent `<UNK>`, ce qui dégrade la qualité sur des domaines éloignés de l'entraînement.
- Phrases en double ou quasi identiques : le résumé peut avoir moins de $k$ phrases en mode `strict=True`.

---

## 10. Références

- Tickets T05 à T09 (nettoyage, segmentation, tokenisation, vocabulaire, encodage) et leurs références.
- T24 : Nallapati et al. (2017), *SummaRuNNer* — https://arxiv.org/abs/1611.04230 ; Carbonell & Goldstein (1998), *The use of MMR, diversity-based reranking* — https://dl.acm.org/doi/10.1145/290941.291025