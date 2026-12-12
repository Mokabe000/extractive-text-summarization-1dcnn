"""T27 - Sauvegarde et chargement du modèle, vocabulaire et hyperparamètres.

Formats :
- poids   : ``weights.npz`` (NumPy, un tableau par parametre)
- vocab   : ``vocab.json``  (dictionnaire mot -> indice)
- config  : ``config.json`` (hyperparamètres du modèle)

Le rechargement restaure exactement les poids, de sorte que le modèle
rechargé produit les mêmes scores (écart < 1e-9).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from summarizer.model.summarizer_cnn import SummarizerCNN, create_model_from_config


def save_model(
    model: SummarizerCNN,
    vocab: dict[str, int],
    config: dict[str, Any],
    path: str | Path,
) -> Path:
    """Enregistre le modèle, le vocabulaire et la configuration.

    Args:
        model: instance de SummarizerCNN entrainee.
        vocab: dictionnaire mot -> indice (sauvegarde a l'entrainement).
        config: dictionnaire d'hyperparamètres utilisé pour creer le modèle.
        path: repertoire de destination (cree si necessaire).

    Retourne le chemin du repertoire enregistre.
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Poids dans un fichier .npz (un tableau par parametre)
    params = model.params()
    arrays = {}
    for i, (param, _) in enumerate(params):
        arrays[f"arr{i}"] = param
    np.savez_compressed(out / "weights.npz", **arrays)

    # 2. Vocabulaire dans un fichier .json
    with open(out / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    # 3. Configuration dans un fichier .json
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    return out


def load_model(path: str | Path) -> tuple[SummarizerCNN, dict[str, int], dict[str, Any]]:
    """Recharge un modèle sauvegarde par :func:`save_model`.

    Args:
        path: repertoire contenant ``weights.npz``, ``vocab.json``,
              ``config.json``.

    Retourne ``(model, vocab, config)``. Le modèle est en mode évaluation
    (dropout desactive).

    Raises:
        FileNotFoundError: si l'un des fichiers manque.
        ValueError: si un fichier est incomplet ou incohérent.
    """
    out = Path(path)
    weights_path = out / "weights.npz"
    vocab_path = out / "vocab.json"
    config_path = out / "config.json"

    for p in (weights_path, vocab_path, config_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier manquant : {p}")

    # 1. Configuration
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 2. Reconstruction du modèle à partir de la config
    model = create_model_from_config(config)

    # 3. Poids
    npz = np.load(weights_path)
    model_params = model.params()
    if len(model_params) != len(npz.files):
        raise ValueError(
            f"Incohérence : le modèle attend {len(model_params)} paramètres, "
            f"mais le fichier en contient {len(npz.files)}."
        )

    for i, (param, _) in enumerate(model_params):
        key = f"arr{i}"
        if key not in npz:
            raise ValueError(f"Tableau manquant dans weights.npz : {key}")
        saved = npz[key]
        if saved.shape != param.shape:
            raise ValueError(
                f"Forme incohérente pour {key} : "
                f"attendu {param.shape}, trouvé {saved.shape}"
            )
        param[:] = saved

    model.set_training(False)

    # 4. Vocabulaire
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    return model, vocab, config


def verify_reload(
    model: SummarizerCNN,
    vocab: dict[str, int],
    config: dict[str, Any],
    path: str | Path,
    n_docs: int = 100,
    tol: float = 1e-9,
) -> bool:
    """Vérifie que le modèle rechargé donne exactement les mêmes scores.

    Args:
        model: modèle original (entraîné).
        vocab: vocabulaire original.
        config: configuration originale.
        path: répertoire de sauvegarde.
        n_docs: nombre de documents aléatoires pour le test.
        tol: tolérance sur l'écart de scores.

    Retourne True si tous les scores sont identiques dans la tolérance.
    """
    from summarizer.preprocessing.cleaner import clean
    from summarizer.segmentation.split_text import segment_sentences
    from summarizer.preprocessing.tokenizer import tokenize
    from summarizer.features.encoder import encode

    # Recharger le modèle depuis le disque
    reloaded, _, _ = load_model(path)

    max_diff = 0.0

    # Générer quelques documents synthétiques deterministes pour la comparaison
    rng = np.random.default_rng(0)
    pad_id = vocab.get("<PAD>", 0)
    unk_id = vocab.get("<UNK>", 1)
    vocab_list = list(vocab.keys())
    real_words = [w for w in vocab_list if w not in ("<PAD>", "<UNK>")]

    for _ in range(n_docs):
        n_sent = int(rng.integers(1, 6))
        n_words = int(rng.integers(1, 11))
        doc_indices = [
            [vocab.get(w, unk_id) for w in rng.choice(real_words, size=n_words, replace=True)]
            for _ in range(n_sent)
        ]
        matrix, mask = encode(
            doc_indices,
            max_sentences=config.get("max_sentences", 30),
            max_words_per_sentence=config.get("max_words_per_sentence", 50),
            pad_index=pad_id,
            vocab_size=config.get("vocab_size", len(vocab)),
        )

        s1 = model.forward(matrix, mask=mask.astype(bool), training=False)
        s2 = reloaded.forward(matrix, mask=mask.astype(bool), training=False)

        diff = float(np.max(np.abs(s1 - s2)))
        max_diff = max(max_diff, diff)

    return max_diff < tol


if __name__ == "__main__":
    import tempfile

    # Démo rapide de sauvegarde / chargement
    vocab = {"<PAD>": 0, "<UNK>": 1, "hello": 2, "world": 3}
    config = {
        "vocab_size": 100,
        "max_sentences": 5,
        "max_words_per_sentence": 8,
        "embedding_dim": 8,
        "sentence_filters": 4,
        "sentence_filter_sizes": [1, 2],
        "context_filters": 4,
        "context_filter_sizes": [2],
        "context_output_dim": 8,
        "dense_hidden": 4,
        "dropout_rate": 0.0,
        "pad_id": 0,
        "seed": 42,
    }

    model = create_model_from_config(config)

    with tempfile.TemporaryDirectory() as tmp:
        save_model(model, vocab, config, tmp)
        m2, v2, c2 = load_model(tmp)
        ok = verify_reload(model, vocab, config, tmp)
        print(f"Rechargement identique : {ok} (max_diff < 1e-9)")
