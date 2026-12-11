"""T13 - Sous-ensembles aléatoires des découpages officiels.

Échantillonnage sans remise (permutation d'indices, NumPy) depuis les trois
découpages officiels : 20 000 documents d'entraînement, 2 000 de validation,
2 000 de test par défaut. La graine est fixée : relancer le tirage redonne
exactement les mêmes sous-ensembles.

Les découpages officiels sont disjoints par construction. L'identifiant d'un
document sélectionné est donc le couple ``(découpage, indice)``, ce qui rend
la vérification de non-chevauchement explicite.

Le jeu de test n'est pas utilisé avant T26 : on génère les indices une fois
puis on les écrit sur disque avec :func:`save_subsets` (relus par
:func:`load_subsets` le moment venu).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

SPLITS = ("train", "validation", "test")
DEFAULT_SIZES = {"train": 20_000, "validation": 2_000, "test": 2_000}
DEFAULT_SEED = 13


def sample_indices(
    n_documents: int,
    n_keep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Tire ``n_keep`` indices distincts parmi ``n_documents``, sans remise.

    Algorithme : permutation complète des indices puis troncature (ticket T13).
    Les indices sont triés pour conserver l'ordre officiel des documents ; seul
    le sous-ensemble compte, pas l'ordre de tirage.
    """
    if n_documents < 0:
        raise ValueError("n_documents doit être >= 0")
    if n_keep < 0:
        raise ValueError("n_keep doit être >= 0")
    if n_keep > n_documents:
        raise ValueError(
            f"Impossible de tirer {n_keep} documents parmi {n_documents} "
            "sans remise (réduire la taille demandée)"
        )
    return np.sort(rng.permutation(n_documents)[:n_keep])


def build_subsets(
    split_sizes: Mapping[str, int],
    sizes: Optional[Mapping[str, int]] = None,
    seed: int = DEFAULT_SEED,
) -> Dict[str, np.ndarray]:
    """Construit les sous-ensembles des trois découpages officiels.

    Paramètres
    ----------
    split_sizes : taille de chaque découpage officiel (``train``,
        ``validation``, ``test``). Pour CNN/DailyMail 3.0.0 : 287 113,
        13 368 et 11 490.
    sizes : taille de chaque sous-ensemble ; les découpages absents prennent
        la valeur par défaut (20 000 / 2 000 / 2 000).
    seed : graine fixée, identique pour tous les découpages mais flux
        aléatoires indépendants (un flux par découpage).

    Retourne ``{nom_du_découpage: indices triés (np.ndarray)}``. Les indices
    servent directement à ``dataset[split].select(indices)``.
    """
    if seed < 0:
        raise ValueError("seed doit être >= 0")

    missing = [name for name in SPLITS if name not in split_sizes]
    extra = [name for name in split_sizes if name not in SPLITS]
    if missing or extra:
        raise ValueError(
            f"Découpages attendus : {SPLITS} ; reçus : {tuple(split_sizes)}"
        )

    requested = dict(DEFAULT_SIZES if sizes is None else sizes)
    unknown = [name for name in requested if name not in SPLITS]
    if unknown:
        raise ValueError(f"Découpage(s) inconnu(s) dans sizes : {unknown}")

    subsets: Dict[str, np.ndarray] = {}
    for offset, name in enumerate(SPLITS):
        n_documents = split_sizes[name]
        n_keep = requested.get(name, DEFAULT_SIZES[name])
        if not isinstance(n_documents, (int, np.integer)) or isinstance(n_documents, bool):
            raise TypeError(f"split_sizes[{name!r}] doit être un entier")
        if not isinstance(n_keep, (int, np.integer)) or isinstance(n_keep, bool):
            raise TypeError(f"sizes[{name!r}] doit être un entier")

        # Un flux par découpage : ajouter/retirer un découpage ne change pas
        # les tirages des autres.
        rng = np.random.default_rng([seed, offset])
        subsets[name] = sample_indices(int(n_documents), int(n_keep), rng)

    return subsets


def document_keys(subsets: Mapping[str, Sequence[int]]) -> Dict[str, set]:
    """Identifiants globaux ``"<découpage>:<indice>"`` de chaque sous-ensemble."""
    return {
        name: {f"{name}:{int(index)}" for index in indices}
        for name, indices in subsets.items()
    }


def check_disjoint(subsets: Mapping[str, Sequence[int]]) -> None:
    """Vérifie qu'aucun identifiant n'apparaît dans deux ensembles.

    Les éléments des sous-ensembles sont traités comme identifiants globaux :
    un même identifiant présent dans deux ensembles déclenche une ValueError.
    """
    by_key: Dict[str, str] = {}
    for name, indices in subsets.items():
        for value in indices:
            if value in by_key:
                raise ValueError(
                    f"Document {value!r} présent dans {by_key[value]!r} et {name!r}"
                )
            by_key[value] = name


def save_subsets(
    subsets: Mapping[str, Sequence[int]],
    path: str | Path,
    *,
    seed: Optional[int] = None,
) -> Path:
    """Écrit les indices sur disque (JSON), pour figer notamment le test (T26)."""
    path = Path(path)
    payload = {
        "seed": seed,
        "sizes": {name: len(indices) for name, indices in subsets.items()},
        "splits": {
            name: [int(index) for index in indices]
            for name, indices in subsets.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_subsets(path: str | Path) -> Dict[str, np.ndarray]:
    """Relit les indices écrits par :func:`save_subsets` (mêmes sous-ensembles)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    subsets = {
        name: np.asarray(indices, dtype=np.int64)
        for name, indices in payload["splits"].items()
    }
    return subsets
