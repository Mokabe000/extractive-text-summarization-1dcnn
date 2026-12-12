"""T08 — Construction du vocabulaire par langue (Anglais / Français).

Utilise build_vocab() de src/summarizer/vocabulary/builder.py sur les tokens
issus du nettoyage (T05), segmentation (T06) et tokenisation (T07).

Sauvegarde pour chaque langue :
- experiments/runs/best_model_<lang>/vocab.json
- experiments/runs/best_model_<lang>/config.json
- experiments/runs/best_model_<lang>/weights.npz (modèle non entraîné, poids init)

Usage :
    python scripts/build_vocab.py --lang fr
    python scripts/build_vocab.py --lang en
    python scripts/build_vocab.py --lang all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from summarizer.preprocessing.cleaner import clean
from summarizer.segmentation.split_text import segment_sentences
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.vocabulary.builder import build_vocab
from summarizer.model.summarizer_cnn import create_model_from_config
from summarizer.utils.checkpoint import save_model


# ---------------------------------------------------------------------------
# Sources de données par langue
# ---------------------------------------------------------------------------

EN_EXAMPLE_TEXTS = []


def _load_en_articles(max_docs: int | None = None) -> list[str]:
    """Charge les articles bruts anglais depuis tests/unit/data/raw_en/."""
    raw_dir = ROOT / "tests" / "unit" / "data" / "raw_en"
    files = sorted(raw_dir.glob("article_*.txt"))
    if max_docs is not None:
        files = files[:max_docs]
    articles = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if text:
            articles.append(text)
    return articles


def _load_fr_articles(max_docs: int | None = None) -> list[str]:
    """Charge les articles bruts français depuis tests/unit/data/raw_fr/."""
    raw_dir = ROOT / "tests" / "unit" / "data" / "raw_fr"
    files = sorted(raw_dir.glob("article_*.txt"))
    if max_docs is not None:
        files = files[:max_docs]
    articles = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if text:
            articles.append(text)
    return articles


def _tokenize_documents(documents: list[str]) -> list[list[str]]:
    """Nettoie, segmente et tokenise une liste de documents."""
    all_tokens_per_doc: list[list[str]] = []
    for doc in documents:
        cleaned = clean(doc)
        sentences = segment_sentences(cleaned)
        doc_tokens: list[str] = []
        for sent in sentences:
            doc_tokens.extend(tokenize(sent))
        all_tokens_per_doc.append(doc_tokens)
    return all_tokens_per_doc


# ---------------------------------------------------------------------------
# Configuration par défaut du modèle (T09 / T18 / T20)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "max_sentences": 30,
    "max_words_per_sentence": 50,
    "embedding_dim": 100,
    "sentence_filters": 100,
    "sentence_filter_sizes": [1, 2, 3],
    "context_filters": 100,
    "context_filter_sizes": [2, 3, 4],
    "context_output_dim": 300,
    "dense_hidden": 64,
    "dropout_rate": 0.2,
    "pad_id": 0,
    "seed": 42,
}


def build_and_save_lang(lang: str, max_docs: int | None = None) -> Path:
    """Construit le vocabulaire et sauvegarde le modèle pour une langue.

    Args:
        lang: "en" ou "fr".
        max_docs: nombre max de documents à utiliser (None = tous).

    Retourne le répertoire de sauvegarde.
    """
    if lang == "en":
        documents = _load_en_articles(max_docs=max_docs)
        lang_label = "anglais"
    elif lang == "fr":
        documents = _load_fr_articles(max_docs=max_docs)
        lang_label = "français"
    else:
        raise ValueError(f"Langue non supportée : {lang}. Utilisez 'en' ou 'fr'.")

    print(f"[T08] Construction du vocabulaire {lang_label} ({len(documents)} documents)...")

    # Tokenisation des documents (T05 + T06 + T07)
    tokenized_docs = _tokenize_documents(documents)

    # Construction du vocabulaire (T08) — entraînement uniquement
    word2idx, idx2word = build_vocab(tokenized_docs, max_words=30_000)

    vocab_size = len(word2idx)
    print(f"[T08] Taille du vocabulaire {lang_label} : {vocab_size} mots")

    # Configuration du modèle
    config = dict(DEFAULT_CONFIG)
    config["vocab_size"] = vocab_size

    # Création du modèle (poids aléatoires, non entraînés)
    model = create_model_from_config(config)

    # Répertoire de sortie par langue
    out_dir = ROOT / "experiments" / "runs" / f"best_model_{lang}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sauvegarde (T27)
    save_model(model, word2idx, config, out_dir)
    print(f"[T27] Modèle {lang_label} sauvegardé dans : {out_dir}")
    print(f"       - weights.npz")
    print(f"       - vocab.json ({vocab_size} mots)")
    print(f"       - config.json")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="T08 - Construction du vocabulaire par langue")
    parser.add_argument("--lang", choices=["en", "fr", "all"], default="all",
                        help="Langue pour laquelle construire le vocabulaire")
    parser.add_argument("--max-docs", type=int, default=None,
                        help="Nombre max de documents à utiliser (pour les tests)")
    args = parser.parse_args()

    if args.lang == "all":
        build_and_save_lang("en", max_docs=args.max_docs)
        build_and_save_lang("fr", max_docs=args.max_docs)
    else:
        build_and_save_lang(args.lang, max_docs=args.max_docs)


if __name__ == "__main__":
    main()
