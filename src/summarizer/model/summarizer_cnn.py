"""Modèle complet 1D-CNN pour résumé extractif (T20).

Pipeline :
    indices de mots (B, S, L)
      -> KimSentenceEncoder (T18)    : (B, S, D_sent)
      -> DocumentContextEncoder (T19): (B, S, D_ctx)
      -> Dense(64) + ReLU            : (B, S, 64)
      -> Dropout
      -> Dense(1) + Sigmoid          : (B, S) scores dans [0, 1]

Tout en NumPy, from scratch.
"""

import numpy as np
from src.summarizer.model.sentence_encoder import KimSentenceEncoder
from src.summarizer.model.document_context import DocumentContextEncoder
from src.summarizer.model.dense import Dense, Dropout
from src.summarizer.model.losses import sigmoid, bce_loss, bce_grad, bce_loss_and_grad


class SummarizerCNN:
    """Modèle 1D-CNN pour résumé extractif phrase par phrase."""

    def __init__(self, vocab_size, max_sentences=30, max_words_per_sentence=50,
                 embedding_dim=100, sentence_filters=100, sentence_filter_sizes=(1, 2, 3),
                 context_filters=100, context_filter_sizes=(2, 3, 4), context_output_dim=300,
                 dense_hidden=64, dropout_rate=0.2, pad_id=0, seed=0):
        """
        Args:
            vocab_size: taille du vocabulaire
            max_sentences: nombre max de phrases par document (S)
            max_words_per_sentence: nombre max de mots par phrase (L)
            embedding_dim: dimension des embeddings de mots
            sentence_filters: nombre de filtres par taille dans l'encodeur de phrase
            sentence_filter_sizes: tailles de filtres pour l'encodeur de phrase (n-grammes de mots)
            context_filters: nombre de filtres par taille dans l'encodeur de contexte
            context_filter_sizes: tailles de filtres pour le contexte document (n-grammes de phrases)
            context_output_dim: dimension de sortie de l'encodeur de contexte
            dense_hidden: taille de la couche dense cachée (64 par défaut)
            dropout_rate: taux de dropout
            pad_id: index du token de padding
            seed: graine aléatoire
        """
        rng = np.random.default_rng(seed)

        # Dimensions
        self.vocab_size = vocab_size
        self.max_sentences = max_sentences
        self.max_words_per_sentence = max_words_per_sentence
        self.pad_id = pad_id

        # Sentence encoder (T18) : indices -> vecteurs de phrases
        self.sentence_encoder = KimSentenceEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_filters=sentence_filters,
            filter_sizes=sentence_filter_sizes,
            pad_id=pad_id,
            seed=seed
        )
        sentence_out_dim = sentence_filters * len(sentence_filter_sizes)

        # Document context encoder (T19) : vecteurs de phrases -> vecteurs enrichis
        self.context_encoder = DocumentContextEncoder(
            input_dim=sentence_out_dim,
            output_dim=context_output_dim,
            num_filters=context_filters,
            filter_sizes=context_filter_sizes,
            pad_id=pad_id,
            seed=seed + 1
        )

        # Classifier : Dense(64) -> ReLU -> Dropout -> Dense(1) -> Sigmoid
        self.dense1 = Dense(context_output_dim, dense_hidden, rng=rng)
        self.dropout = Dropout(p=dropout_rate, rng=rng)
        self.dense2 = Dense(dense_hidden, 1, rng=rng)

        # Cache pour backward
        self._cache = None

    def forward(self, x, mask=None, training=True):
        """
        Forward pass complet.

        Args:
            x: indices de mots, forme (B, S, L) ou (S, L) pour un seul document
            mask: masque de phrases, forme (B, S) ou (S,), 1 = vraie phrase, 0 = padding
            training: mode entraînement (active dropout)

        Returns:
            scores: probabilités par phrase, forme (B, S) ou (S,), valeurs dans [0, 1]
        """
        x = np.asarray(x, dtype=np.int32)
        single = x.ndim == 2
        if single:
            x = x[None, ...]  # (1, S, L)

        B, S, L = x.shape
        assert S <= self.max_sentences, f"S={S} > max_sentences={self.max_sentences}"
        assert L <= self.max_words_per_sentence, f"L={L} > max_words_per_sentence={self.max_words_per_sentence}"

        # Masque de phrases
        if mask is None:
            # Par défaut : phrase valide si elle a au moins un token non-pad
            mask = (x != self.pad_id).any(axis=2)
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim == 1:
            mask = mask[None, ...]

        # Masque de mots (pour sentence_encoder)
        word_mask = (x != self.pad_id)

        # 1. Sentence encoder : (B, S, L) -> (B, S, D_sent)
        sent_vectors = []
        for b in range(B):
            sent_vec = self.sentence_encoder.forward(x[b], mask=word_mask[b])
            sent_vectors.append(sent_vec)
        sent_vectors = np.stack(sent_vectors, axis=0)  # (B, S, D_sent)

        # 2. Document context encoder : (B, S, D_sent) -> (B, S, D_ctx)
        ctx_vectors = self.context_encoder.forward(sent_vectors, mask=mask)

        # 3. Classifier
        # Dense1
        h1 = self.dense1.forward(ctx_vectors)  # (B, S, 64)
        h1_relu = np.maximum(h1, 0.0)  # ReLU

        # Dropout
        self.dropout.training = training
        h1_drop = self.dropout.forward(h1_relu)

        # Dense2
        logits = self.dense2.forward(h1_drop)  # (B, S, 1)
        logits = logits.squeeze(-1)  # (B, S)

        # Sigmoid
        scores = sigmoid(logits)  # (B, S)

        # Masquer les scores des phrases de padding (optionnel, pour clarté)
        scores = np.where(mask, scores, 0.0)

        # Cache pour backward
        self._cache = {
            "x": x,
            "mask": mask,
            "word_mask": word_mask,
            "sent_vectors": sent_vectors,
            "ctx_vectors": ctx_vectors,
            "h1": h1,
            "h1_relu": h1_relu,
            "h1_drop": h1_drop,
            "logits": logits,
            "scores": scores,
            "single": single
        }

        if single:
            return scores[0]
        return scores

    def backward(self, y, mask=None):
        """
        Backward pass : calcule les gradients par rapport à la perte BCE masquée.

        Args:
            y: étiquettes binaires, forme (B, S) ou (S,)
            mask: masque de phrases (optionnel, utilise celui du forward si non fourni)

        Returns:
            loss: valeur scalaire de la perte
        """
        c = self._cache
        if c is None:
            raise RuntimeError("forward() doit être appelé avant backward()")

        x = c["x"]
        fwd_mask = c["mask"]
        word_mask = c["word_mask"]
        sent_vectors = c["sent_vectors"]
        ctx_vectors = c["ctx_vectors"]
        h1 = c["h1"]
        h1_relu = c["h1_relu"]
        h1_drop = c["h1_drop"]
        logits = c["logits"]
        scores = c["scores"]
        single = c["single"]

        B, S = logits.shape

        if mask is None:
            mask = fwd_mask
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim == 1:
            mask = mask[None, ...]

        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[None, ...]

        # Perte BCE masquée + gradient par rapport aux logits
        loss, dlogits = bce_loss_and_grad(logits, y, pos_weight=1.0, mask=mask)  # dlogits: (B, S)

        # Gradient par rapport à dense2
        dlogits_expanded = dlogits[..., None]  # (B, S, 1)
        dh1_drop = self.dense2.backward(dlogits_expanded)  # (B, S, 64)

        # Gradient par rapport à dropout
        dh1_relu = self.dropout.backward(dh1_drop)  # (B, S, 64)

        # Gradient par rapport à ReLU
        dh1 = dh1_relu * (h1 > 0)

        # Gradient par rapport à dense1
        dctx_vectors = self.dense1.backward(dh1)  # (B, S, D_ctx)

        # Gradient par rapport à context_encoder
        ctx_grads = self.context_encoder.backward(dctx_vectors)

        # Gradient par rapport à sentence_encoder
        # dctx_vectors a été propagé jusqu'aux sent_vectors via context_encoder
        dsent_vectors = ctx_grads["dX"]  # (B, S, D_sent)

        # Backward par phrase pour sentence_encoder
        for b in range(B):
            self.sentence_encoder.backward(dsent_vectors[b])

        if single:
            return float(loss)
        return float(loss)

    def compute_loss(self, scores, y, mask=None):
        """Calcule la perte BCE masquée (sans backward)."""
        if mask is None:
            mask = self._cache["mask"]
        return bce_loss(self._cache["logits"], y, pos_weight=1.0, mask=mask)

    def params(self):
        """Retourne tous les paramètres et gradients pour l'optimiseur."""
        params = []
        # Sentence encoder params
        params.extend(self.sentence_encoder.params())
        # Context encoder params
        params.extend(self.context_encoder.params())
        # Dense layers
        params.extend(self.dense1.params())
        params.extend(self.dense2.params())
        return params

    def grads(self):
        """Retourne tous les gradients (après backward)."""
        grads = {}
        # Les gradients sont stockés dans les objets eux-mêmes
        return grads

    def set_training(self, training=True):
        """Active/désactive le mode entraînement (pour dropout)."""
        self.dropout.training = training

    def predict_scores(self, matrix, mask=None):
        """Retourne les scores de probabilité par phrase pour une matrice d'indices.

        Args:
            matrix: indices de mots, forme (S, L) ou (B, S, L).
            mask: masque de phrases, forme (S,) ou (B, S).

        Returns:
            scores: probabilités par phrase, forme (S,) ou (B, S), valeurs dans [0, 1].
        """
        return self.forward(matrix, mask=mask, training=False)

    def reset_pad(self):
        """Remet les embeddings de padding à zéro."""
        self.sentence_encoder.reset_pad()


def create_model_from_config(config):
    """Crée un SummarizerCNN à partir d'un dictionnaire de configuration."""
    return SummarizerCNN(
        vocab_size=config.get("vocab_size", 10000),
        max_sentences=config.get("max_sentences", 30),
        max_words_per_sentence=config.get("max_words_per_sentence", 50),
        embedding_dim=config.get("embedding_dim", 100),
        sentence_filters=config.get("sentence_filters", 100),
        sentence_filter_sizes=tuple(config.get("sentence_filter_sizes", [1, 2, 3])),
        context_filters=config.get("context_filters", 100),
        context_filter_sizes=tuple(config.get("context_filter_sizes", [2, 3, 4])),
        context_output_dim=config.get("context_output_dim", 300),
        dense_hidden=config.get("dense_hidden", 64),
        dropout_rate=config.get("dropout_rate", 0.2),
        pad_id=config.get("pad_id", 0),
        seed=config.get("seed", 0)
    )