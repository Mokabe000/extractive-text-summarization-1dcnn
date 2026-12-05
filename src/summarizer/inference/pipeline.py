"""
T28 — Pipeline d'inférence : résumé extractif d'un texte brut.

Enchaîne : nettoyage (T05) -> phrases (T06) -> mots (T07) -> indices (T09,
vocabulaire sauvegardé) -> modèle -> sélection top-k / MMR (T24) -> résumé.

Le même prétraitement qu'à l'entraînement est appliqué, sinon les indices de
mots seraient incohérents.

Cas limites :
  - texte vide / None / espaces seuls      -> []
  - texte avec <= k phrases                -> texte entier (toutes les phrases)
  - texte sans ponctuation                 -> traité comme une seule phrase
  - document > max_sentences phrases       -> seules les max_sentences premières
                                              phrases sont candidates (comme à
                                              l'entraînement)

Chemin d'évaluation : `analyze()` expose phrases, scores, masque et vecteurs.
L'évaluation (T24) doit passer par elle pour garantir les mêmes phrases que
`summarize()`.

Références : voir les tickets T05 à T09 et T24.
"""

from typing import Callable, Optional

import numpy as np

from summarizer.preprocessing.cleaner import clean
from summarizer.segmentation.split_text import segment_sentences
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.features.encoder import encode
from summarizer.selection.selector import extract_summary


class ExtractiveSummarizer:
    def __init__(
        self,
        model,
        vocab: dict,
        scorer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        max_sentences: int = 30,
        max_words: int = 50,
    ):
        """
        model  : modèle 1D-CNN, `model.forward(matrix, mask=...)` -> vecteurs de phrases.
        vocab  : vocabulaire SAUVEGARDÉ à l'entraînement (mot -> indice).
        scorer : fonction (vecteurs de phrases) -> scores (S,), p.ex. le classifieur
                 dense + sigmoïde entraîné. Si None, on utilise
                 `model.predict_scores(matrix, mask=...)` s'il existe.
        """
        self.model = model
        self.vocab = vocab
        self.scorer = scorer
        self.max_sentences = max_sentences
        self.max_words = max_words
        self.pad_id = vocab.get("<PAD>", 0)
        self.unk_id = vocab.get("<UNK>", 1)

    # ------------------------------------------------------------------ #
    def analyze(self, text: str):
        """
        Prétraite et score un texte.

        Retourne (sentences, scores, sentence_mask, sentence_vectors), tous alignés
        et de longueur n = min(nb_phrases, max_sentences). Retourne None si le texte
        est vide ou ne contient aucune phrase.
        """
        if not text or not text.strip():
            return None

        sentences = segment_sentences(clean(text))             # T05 + T06
        if not sentences:
            return None
        sentences = sentences[: self.max_sentences]            # aligne avec encode()
        n = len(sentences)

        tokenized = [tokenize(s) for s in sentences]           # T07
        document_indices = [                                   # indices (vocab sauvegardé)
            [self.vocab.get(w, self.unk_id) for w in sent]
            for sent in tokenized
        ]

        matrix, sentence_mask = encode(                        # T09
            document_indices,
            max_sentences=self.max_sentences,
            max_words_per_sentence=self.max_words,
            pad_index=self.pad_id,
        )

        word_mask = matrix != self.pad_id
        vectors = np.asarray(self.model.forward(matrix, mask=word_mask))
        if vectors.ndim == 3:                                  # (1, S, d) -> (S, d)
            vectors = vectors[0]

        if self.scorer is not None:
            scores = self.scorer(vectors)
        elif hasattr(self.model, "predict_scores"):
            scores = self.model.predict_scores(matrix, mask=word_mask)
        else:
            raise ValueError(
                "Aucun classifieur de phrases : passer `scorer=` ou implémenter "
                "`model.predict_scores`."
            )
        scores = np.asarray(scores, dtype=float).reshape(-1)

        return (
            sentences,
            scores[:n],
            np.asarray(sentence_mask).reshape(-1)[:n],
            vectors[:n],
        )

    # ------------------------------------------------------------------ #
    def summarize(self, text: str, k: int = 3) -> list[str]:
        """Résumé extractif de k phrases (liste de phrases, ordre d'origine)."""
        if not text or not text.strip():
            return []

        # Texte court : on renvoie le texte entier sans passer par le modèle
        sentences = segment_sentences(clean(text))
        if not sentences:
            return []
        if len(sentences) <= k:
            return sentences

        sentences, scores, mask, vectors = self.analyze(text)
        return extract_summary(
            sentences=sentences,
            scores=scores,
            sentence_mask=mask,
            sentence_vectors=vectors,
            k=k,
            min_words=5,
        )