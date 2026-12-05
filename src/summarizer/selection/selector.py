"""
T24 (sélection et assemblage final du résumé extractif).

Rôle
----
À partir des scores de pertinence prédits pour chaque phrase, ce script sélectionne
les k phrases les mieux notées (k = 3 par défaut), les remet dans leur ordre
d'origine et les concatène pour former le résumé extractif. Il ignore les phrases
de remplissage (padding) et les phrases trop courtes (moins de 5 mots), et intègre
optionnellement un filtre de redondance (MMR + rejet dur par seuil de similarité
cosinus) pour éviter les répétitions.

Choix de conception
-------------------
- Le filtre de redondance combine deux mécanismes :
    * un rejet dur : une phrase dont la similarité cosinus avec une phrase déjà
      retenue dépasse `similarity_threshold` est écartée ;
    * un classement MMR (Carbonell & Goldstein, 1998) parmi les candidates restantes.
- Les scores sont normalisés (min-max) avant le MMR pour que pertinence et
  similarité soient sur la même échelle.
- Conflit possible entre « exactement k phrases » et « aucune paire au-dessus du
  seuil » : par défaut (strict=True) le seuil est prioritaire, donc le résumé peut
  contenir moins de k phrases. Avec strict=False, on complète jusqu'à k avec les
  phrases les moins similaires (le seuil peut alors être dépassé).

Interface
---------
extract_summary(sentences, scores, sentence_mask, sentence_vectors, k, min_words, ...)
    -> Retourne la liste des phrases sélectionnées, dans leur ordre d'origine.

Références
----------
- Nallapati et al. (2017), SummaRuNNer: A Recurrent Neural Network based Sequence
  Model for Extractive Summarization of Documents — https://arxiv.org/abs/1611.04230
- Carbonell & Goldstein (1998), The use of MMR, diversity-based reranking —
  https://dl.acm.org/doi/10.1145/290941.291025
"""

import numpy as np


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Normalise L2 chaque ligne (les vecteurs nuls restent nuls)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def extract_summary(
    sentences: list[str],
    scores: np.ndarray,
    sentence_mask: np.ndarray,
    sentence_vectors: np.ndarray = None,
    k: int = 3,
    min_words: int = 5,
    lambda_mmr: float = 0.7,
    similarity_threshold: float = 0.85,
    strict: bool = True,
) -> list[str]:
    """
    Sélectionne les k meilleures phrases, les remet dans l'ordre d'origine.

    Paramètres
    ----------
    sentences : liste des phrases du document (padding inclus éventuellement).
    scores : score de pertinence prédit par phrase.
    sentence_mask : 1 (ou > 0) pour une vraie phrase, 0 pour du padding.
    sentence_vectors : (optionnel) vecteurs des phrases ; active le filtre de redondance.
    k : nombre de phrases à retenir.
    min_words : nombre minimal de mots pour qu'une phrase soit éligible.
    lambda_mmr : poids de la pertinence dans le MMR (1 = pertinence seule).
    similarity_threshold : similarité cosinus maximale tolérée entre deux phrases retenues.
    strict : True  -> le seuil est toujours respecté (peut renvoyer < k phrases) ;
             False -> complète jusqu'à k avec les phrases les moins similaires.
    """
    scores = np.asarray(scores, dtype=float)
    sentence_mask = np.asarray(sentence_mask)

    n = len(sentences)
    if len(scores) < n or len(sentence_mask) < n:
        raise ValueError("scores et sentence_mask doivent couvrir toutes les phrases.")
    if sentence_vectors is not None and len(sentence_vectors) < n:
        raise ValueError("sentence_vectors doit couvrir toutes les phrases.")

    # 1. Phrases valides : non-padding et >= min_words mots
    valid = np.array(
        [i for i in range(n)
         if sentence_mask[i] > 0 and len(sentences[i].split()) >= min_words],
        dtype=int,
    )
    k = min(k, len(valid))
    if k <= 0:
        return []

    valid_scores = scores[valid]

    # 2. Sélection
    if sentence_vectors is None:
        # Top-k simple par argsort
        top = np.argsort(valid_scores)[-k:]
        selected = valid[top].tolist()
    else:
        vecs = _normalize_rows(np.asarray(sentence_vectors, dtype=float))

        # Normalisation min-max : pertinence et similarité sur la même échelle
        rng = valid_scores.max() - valid_scores.min()
        if rng > 0:
            rel = (valid_scores - valid_scores.min()) / rng
        else:
            rel = np.ones_like(valid_scores)

        selected = []                      # indices d'origine
        remaining = list(range(len(valid)))

        while len(selected) < k and remaining:
            best_local, best_mmr = None, -np.inf
            for loc in remaining:
                if selected:
                    max_sim = max(float(vecs[valid[loc]] @ vecs[s]) for s in selected)
                else:
                    max_sim = 0.0

                if max_sim > similarity_threshold:   # rejet dur
                    continue

                mmr = lambda_mmr * rel[loc] - (1 - lambda_mmr) * max_sim
                if mmr > best_mmr:
                    best_mmr, best_local = mmr, loc

            if best_local is None:                   # plus aucune candidate valide
                if strict:
                    break
                # Mode non strict : on prend la moins similaire (puis la mieux notée)
                best_local = min(
                    remaining,
                    key=lambda l: (
                        max(float(vecs[valid[l]] @ vecs[s]) for s in selected),
                        -rel[l],
                    ),
                )

            selected.append(int(valid[best_local]))
            remaining.remove(best_local)

    # 3. Remettre les phrases dans leur ordre d'origine
    selected.sort()
    return [sentences[i] for i in selected]
