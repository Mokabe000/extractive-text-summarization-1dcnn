# T13 - Sous-ensembles aléatoires des découpages officiels

## Objectif

Limiter le temps d'entraînement NumPy (sans GPU) en tirant des sous-ensembles
des découpages officiels de CNN/DailyMail 3.0.0 : 20 000 documents
d'entraînement, 2 000 de validation, 2 000 de test. Le jeu de test n'est
utilisé qu'en T26 (note finale).

## Méthode

- Échantillonnage **sans remise**, par permutation complète des indices puis
  troncature (`np.random.default_rng`, algorithm = permutation d'indices).
- Une graine fixée (`DEFAULT_SEED = 13`) rend le tirage déterministe.
- Un flux aléatoire indépendant par découpage (graine dérivée
  `[seed, offset]`) : ajouter ou retirer un découpage ne change pas les
  tirages des autres.
- Les indices sont triés pour conserver l'ordre officiel des documents.
- L'identifiant global d'un document sélectionné est le couple
  `(découpage, indice)`. Les découpages officiels étant disjoints, aucun
  identifiant ne peut apparaître dans deux sous-ensembles ; la fonction
  `check_disjoint` lève sinon.
- Pour figer le tirage (et ne jamais réutiliser le test avant T26), les
  indices sont écrits sur disque via `save_subsets` (`data/processed/subsets.json`)
  et relus via `load_subsets`.

## API

```python
from summarizer.preprocessing.subsample import build_subsets, save_subsets, load_subsets

split_sizes = {"train": 287_113, "validation": 13_368, "test": 11_490}
subsets = build_subsets(split_sizes, seed=13)
# subsets["train"] : np.ndarray d'indices -> dataset["train"].select(subsets["train"])

save_subsets(subsets, "data/processed/subsets.json", seed=13)
loaded = load_subsets("data/processed/subsets.json")  # mêmes sous-ensembles
```

## Critères d'acceptation

- [x] Tailles exactes par défaut : 20 000 / 2 000 / 2 000 (test
  `test_default_sizes_exact`).
- [x] Aucun identifiant de document dans deux ensembles (tests
  `test_no_overlap_between_subsets`, `test_check_disjoint_detects_overlap`).
- [x] Même graine -> mêmes sous-ensembles (test `test_determinism_same_seed`).
- [x] Indices triés, sans doublon, dans les bornes (tests associés).
- [x] Rejet des tailles trop grandes / négatives / découpages manquants ou
  inconnus.
- [x] Persistance déterministe (`save_subsets` / `load_subsets`).

## Reproduction

```bash
PYTHONPATH=src python -m pytest tests/unit/test_subsets.py -v
PYTHONPATH=src python scripts/build_subsets.py
```

## Limites connues

- La non-fuite repose sur le fait que les trois découpages officiels sont
  disjoints (vérifié par T04). Si un corpus personnalisé contient des
  doublons inter-découpages, `check_disjoint` les détecte via les couples
  `(découpage, indice)`... uniquement si les indices sont distincts ; pour un
  corpus externe, fournir des identifiants explicites et adapter.
- Réduire les tailles demandées (« si le calcul est trop lent ») se fait
  via `sizes=...` ou `--config`, sans toucher au code.
