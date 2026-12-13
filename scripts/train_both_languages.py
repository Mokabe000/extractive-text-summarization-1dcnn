"""
Script d'entraînement complet pour les deux langues (anglais et français).

Ce script :
1. Lance les T04 respectifs pour charger les données (CNN/DailyMail pour l'anglais,
   MLSum pour le français).
2. Construit le vocabulaire pour chaque langue (T08) sur 200 documents.
3. Fabrique les étiquettes d'entraînement via l'oracle glouton ROUGE (T12).
4. Entraîne un modèle 1D-CNN sur 400 documents par langue.
5. Sauvegarde le modèle (poids + vocabulaire + config) via T27 dans
   experiments/runs/best_model_en/ et experiments/runs/best_model_fr/.

Usage :
    python scripts/train_both_languages.py
"""

from __future__ import annotations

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
from summarizer.features.encoder import encode
from summarizer.model.summarizer_cnn import create_model_from_config
from summarizer.utils.checkpoint import save_model
from summarizer.optim.adam import Adam
from summarizer.labeling.oracle import oracle_glouton_document, OurRougeScorer


# ---------------------------------------------------------------------------
# Configuration par défaut (modèle léger pour démonstration)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "max_sentences": 30,
    "max_words_per_sentence": 50,
    "embedding_dim": 64,
    "sentence_filters": 32,
    "sentence_filter_sizes": [1, 2, 3],
    "context_filters": 32,
    "context_filter_sizes": [2, 3, 4],
    "context_output_dim": 96,
    "dense_hidden": 64,
    "dropout_rate": 0.2,
    "pad_id": 0,
    "seed": 42,
}

MAX_DOCS_VOCAB = 200   # nombre de documents pour le vocabulaire (200 par langue)
MAX_DOCS_TRAIN = 600   # nombre de documents pour l'entraînement (400 par langue)
EPOCHS = 8             # nombre d'époques (démonstration)
BATCH_SIZE = 8         # taille du mini-batch


def tokenize_documents(documents):
    """Nettoie, segmente et tokenise une liste de documents.

    Retourne :
        tokenized_docs : liste de listes de listes de tokens
            (un document = liste de phrases = liste de tokens)
        clean_docs : liste de listes de phrases (strings)
    """
    tokenized_docs = []
    clean_docs = []
    for doc in documents:
        c = clean(doc)
        sents = segment_sentences(c)
        clean_docs.append(sents)
        doc_tokens = []
        for s in sents:
            doc_tokens.append(tokenize(s))
        tokenized_docs.append(doc_tokens)
    return tokenized_docs, clean_docs


def flatten_tokenized_docs(tokenized_docs):
    """Aplatit une structure de documents en listes plates de tokens.

    Entrée :  [[[t1,t2],[t3,t4]], [[t5,t6]], ...]  (doc -> phrases -> tokens)
    Sortie :  [[t1,t2,t3,t4], [t5,t6], ...]       (doc -> tokens plats)
    """
    flat_docs = []
    for doc_sentences in tokenized_docs:
        flat_doc = []
        for sent_tokens in doc_sentences:
            flat_doc.extend(sent_tokens)
        flat_docs.append(flat_doc)
    return flat_docs


def encode_documents(tokenized_docs, vocab, max_sentences, max_words,
                     pad_index, unk_index):
    """Encode une liste de documents (liste de listes de tokens par phrase)
    en matrices (S, L) + masques via features.encoder.encode.

    Retourne :
        matrices : liste de np.ndarray (S, L)
        masks : liste de np.ndarray (S,)
    """
    matrices = []
    masks = []
    for doc_sentences in tokenized_docs:
        # Convertir chaque phrase en indices
        doc_indices = []
        for sent_tokens in doc_sentences:
            indices = [vocab.get(w, unk_index) for w in sent_tokens]
            doc_indices.append(indices)

        matrix, mask = encode(
            doc_indices,
            max_sentences=max_sentences,
            max_words_per_sentence=max_words,
            pad_index=pad_index,
            vocab_size=len(vocab),
        )
        matrices.append(matrix)
        masks.append(mask)
    return matrices, masks


def build_labels_oracle(clean_docs, references, scorer):
    """Fabrique les étiquettes binaires par phrase via l'oracle glouton ROUGE (T12).

    Pour chaque document, l'oracle sélectionne itérativement jusqu'à 3 phrases
    qui maximisent le score ROUGE moyen (ROUGE-1 + ROUGE-2) / 2 avec le
    résumé de référence.

    Retourne :
        labels : liste de listes d'entiers (0/1) par document
    """
    labels = []
    for i, sents in enumerate(clean_docs):
        ref = references[i] if references and i < len(references) else ""
        if not ref or not ref.strip():
            # Pas de référence : fallback Lead-3 simplifié
            n = len(sents)
            k = min(3, n)
            label = [1 if j < k else 0 for j in range(n)]
            labels.append(label)
            continue

        etiquettes, _ = oracle_glouton_document(sents, ref, scorer)
        labels.append(etiquettes)

    return labels


def build_labels_lead3_fallback(clean_docs, max_labels=3):
    """Fallback : étiquette les k premières phrases comme positives (Lead-3 simplifié)."""
    labels = []
    for sents in clean_docs:
        n = len(sents)
        if n == 0:
            labels.append([])
            continue
        k = min(max_labels, n)
        label = [1 if j < k else 0 for j in range(n)]
        labels.append(label)
    return labels


def train_one_lang(lang, documents, references, vocab, config):
    """Entraîne un modèle pour une langue donnée et le sauvegarde via T27."""
    print(f"\n=== Entraînement {lang} ===")
    print(f"Documents : {len(documents)}")

    pad_index = vocab["<PAD>"]
    unk_index = vocab["<UNK>"]

    # Tokenisation
    tokenized_docs, clean_docs = tokenize_documents(documents)

    # Étiquettes : oracle glouton ROUGE si disponible, sinon Lead-3 fallback
    scorer = OurRougeScorer()

    if references is not None:
        print("  Utilisation de l'oracle glouton ROUGE (T12) pour les étiquettes...")
        labels = build_labels_oracle(clean_docs, references, scorer)
    else:
        print("  Pas de résumés de référence : fallback Lead-3 (étiquettes approximatives).")
        labels = build_labels_lead3_fallback(clean_docs)

    # Encodage via features.encoder.encode
    matrices, masks = encode_documents(
        tokenized_docs, vocab,
        config["max_sentences"],
        config["max_words_per_sentence"],
        pad_index,
        unk_index,
    )

    # Préparation des tenseurs
    X = np.stack(matrices, axis=0)  # (N, S, L)
    y = np.zeros((len(matrices), config["max_sentences"]), dtype=np.float64)
    mask_arr = np.stack(masks, axis=0)  # (N, S)

    for i, lab in enumerate(labels):
        n = min(len(lab), config["max_sentences"])
        y[i, :n] = np.array(lab[:n], dtype=np.float64)

    # Création du modèle
    model = create_model_from_config(config)
    optimizer = Adam(lr=1e-3)

    # Boucle d'entraînement simplifiée
    for epoch in range(1, EPOCHS + 1):
        epoch_losses = []
        perm = np.random.default_rng(42).permutation(len(X))
        for start in range(0, len(X), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(X))
            idx = perm[start:end]
            xb = X[idx]
            yb = y[idx]
            mb = mask_arr[idx]

            scores = model.forward(xb, mask=mb.astype(bool), training=True)
            loss = model.backward(yb, mask=mb.astype(bool))

            params_and_grads = model.params()
            params = [p for p, _ in params_and_grads]
            grads = [g for _, g in params_and_grads]
            optimizer.step(params, grads)
            epoch_losses.append(float(loss))

        model.reset_pad()
        print(f"  Époque {epoch}/{EPOCHS} - perte moyenne : {np.mean(epoch_losses):.4f}")

    # Sauvegarde via T27
    out_dir = ROOT / "experiments" / "runs" / f"best_model_{lang}"
    save_model(model, vocab, config, out_dir)
    print(f"  Modèle {lang} sauvegardé dans : {out_dir}")
    return out_dir


def load_english_data():
    """Tente de charger CNN/DailyMail via T04, sinon fallback sur raw_en."""
    try:
        from scripts.t04_cnn_dailymail import load_cnn_dailymail
        print("  [INFO] Tentative de chargement CNN/DailyMail via Hugging Face...")
        dataset = load_cnn_dailymail()
        docs = [ex["article"] for ex in dataset["train"].select(range(MAX_DOCS_TRAIN))]
        refs = [ex["highlights"] for ex in dataset["train"].select(range(MAX_DOCS_TRAIN))]
        print(f"  [OK] CNN/DailyMail chargé : {len(docs)} documents.")
        return docs, refs
    except Exception as e:
        print(f"  [WARNING] CNN/DailyMail inaccessible via Hugging Face : {e}")
        print("  [INFO] Fallback sur les données locales tests/unit/data/raw_en/")
        raw_dir = ROOT / "tests" / "unit" / "data" / "raw_en"
        files = sorted(raw_dir.glob("article_*.txt"))[:MAX_DOCS_TRAIN]
        docs = []
        for f in files:
            t = f.read_text(encoding="utf-8").strip()
            if t:
                docs.append(t)
        print(f"  [INFO] {len(docs)} documents locaux chargés (sans résumés de référence).")
        return docs, None


def load_french_data():
    """Tente de charger MLSum français via t04_mlsum_fr, sinon fallback sur raw_fr."""
    try:
        from scripts.t04_mlsum_fr import load_mlsum_fr
        print("  [INFO] Tentative de chargement MLSum français via Hugging Face...")
        dataset = load_mlsum_fr()
        docs = [ex["text"] for ex in dataset["train"].select(range(MAX_DOCS_TRAIN))]
        refs = [ex["summary"] for ex in dataset["train"].select(range(MAX_DOCS_TRAIN))]
        print(f"  [OK] MLSum français chargé : {len(docs)} documents.")
        return docs, refs
    except Exception as e:
        print(f"  [WARNING] MLSum français inaccessible via Hugging Face : {e}")
        print("  [INFO] Fallback sur les données locales tests/unit/data/raw_fr/")
        raw_dir = ROOT / "tests" / "unit" / "data" / "raw_fr"
        files = sorted(raw_dir.glob("article_*.txt"))[:MAX_DOCS_TRAIN]
        docs = []
        for f in files:
            t = f.read_text(encoding="utf-8").strip()
            if t:
                docs.append(t)
        print(f"  [INFO] {len(docs)} documents locaux chargés (sans résumés de référence).")
        return docs, None



def main():
    print("=" * 60)
    print("ENTRAÎNEMENT DES DEUX LANGUES (Anglais et Français)")
    print("=" * 60)
    print(f"Vocabulaire : {MAX_DOCS_VOCAB} documents par langue")
    print(f"Entraînement : {MAX_DOCS_TRAIN} documents par langue")
    print(f"Époches : {EPOCHS} | Mini-batch : {BATCH_SIZE}")
    print("Oracle glouton ROUGE : from scratch (src/summarizer/evaluation/rouge.py)")
    print("=" * 60)

    # ---- Anglais ----
    print("\n--- Chargement des données anglaises ---")
    docs_en, refs_en = load_english_data()
    if not docs_en:
        print("Aucun document anglais trouvé. Abandon.")
        return

    print(f"Construction du vocabulaire anglais ({MAX_DOCS_VOCAB} documents)...")
    tokenized_en, _ = tokenize_documents(docs_en[:MAX_DOCS_VOCAB])
    tokenized_en_flat = flatten_tokenized_docs(tokenized_en)
    word2idx_en, _ = build_vocab(tokenized_en_flat, max_words=30_000)
    config_en = dict(DEFAULT_CONFIG)
    config_en["vocab_size"] = len(word2idx_en)
    print(f"  Vocabulaire anglais : {len(word2idx_en)} mots")

    out_en = train_one_lang("en", docs_en, refs_en, word2idx_en, config_en)

    # ---- Français ----
    print("\n--- Chargement des données françaises ---")
    docs_fr, refs_fr = load_french_data()
    if not docs_fr:
        print("Aucun document français trouvé. Abandon.")
        return

    print(f"Construction du vocabulaire français ({MAX_DOCS_VOCAB} documents)...")
    tokenized_fr, _ = tokenize_documents(docs_fr[:MAX_DOCS_VOCAB])
    tokenized_fr_flat = flatten_tokenized_docs(tokenized_fr)
    word2idx_fr, _ = build_vocab(tokenized_fr_flat, max_words=30_000)
    config_fr = dict(DEFAULT_CONFIG)
    config_fr["vocab_size"] = len(word2idx_fr)
    print(f"  Vocabulaire français : {len(word2idx_fr)} mots")

    out_fr = train_one_lang("fr", docs_fr, refs_fr, word2idx_fr, config_fr)

    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT TERMINÉ")
    print(f"  Anglais : {out_en}")
    print(f"  Français : {out_fr}")
    print("=" * 60)


if __name__ == "__main__":
    main()
