
"""
T04 - Collecte et chargement de CNN/DailyMail 3.0.0.

Charge les trois découpages officiels du jeu de données, vérifie
les champs article et highlights, affiche trois exemples et produit
les statistiques descriptives nécessaires à la tâche T09.

Outils : Hugging Face datasets, Python, NumPy et Matplotlib.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset


DATASET_VERSION = "3.0.0"
BASE_URL = (
    "https://huggingface.co/datasets/"
    "abisee/cnn_dailymail/resolve/main/3.0.0/"
)

SPLITS = ("train", "validation", "test")
OUTPUT_PHRASES = "histogramme_phrases_document.png"
OUTPUT_WORDS = "histogramme_mots_phrase.png"


def load_cnn_dailymail():
    """Charge les trois découpages de CNN/DailyMail 3.0.0."""
    data_files = {
        "train": [
            f"{BASE_URL}train-00000-of-00003.parquet",
            f"{BASE_URL}train-00001-of-00003.parquet",
            f"{BASE_URL}train-00002-of-00003.parquet",
        ],
        "validation": [
            f"{BASE_URL}validation-00000-of-00001.parquet",
        ],
        "test": [
            f"{BASE_URL}test-00000-of-00001.parquet",
        ],
    }

    print(f"Chargement de CNN/DailyMail {DATASET_VERSION}...")
    dataset = load_dataset("parquet", data_files=data_files)

    for split_name in SPLITS:
        split = dataset[split_name]

        print(f"\n--- {split_name.upper()} ---")
        print(f"Nombre de documents : {len(split)}")
        print(f"Colonnes : {split.column_names}")

        required_columns = {"article", "highlights"}
        assert required_columns.issubset(split.column_names), (
            f"Colonnes manquantes dans {split_name}"
        )

    print("\nChargement des trois découpages terminé.")
    return dataset


def validate_dataset(dataset):
    """Vérifie que les articles et résumés de référence ne sont pas vides."""
    for split_name in SPLITS:
        split = dataset[split_name]
        empty_articles = 0
        empty_highlights = 0

        for example in split:
            article = example["article"]
            highlights = example["highlights"]

            if not isinstance(article, str) or not article.strip():
                empty_articles += 1

            if not isinstance(highlights, str) or not highlights.strip():
                empty_highlights += 1

        print(f"\n--- Vérification {split_name.upper()} ---")
        print(f"Articles vides : {empty_articles}")
        print(f"Résumés vides : {empty_highlights}")

        assert empty_articles == 0, f"Articles vides dans {split_name}"
        assert empty_highlights == 0, f"Résumés vides dans {split_name}"

    print("\nVérification des champs terminée.")


def display_examples(dataset, number=3):
    """Affiche des articles et leurs résumés de référence."""
    for index, example in enumerate(dataset["train"].select(range(number)), 1):
        print(f"\n{'=' * 60}")
        print(f"EXEMPLE {index}")
        print("\nARTICLE :")
        print(example["article"][:1500])
        print("\nRÉSUMÉ DE RÉFÉRENCE :")
        print(example["highlights"])


def analyze_text(dataset):
    """
    Calcule les distributions de phrases par article et de mots par phrase.

    Le découpage des phrases est approximatif et repose sur la ponctuation.
    Retourne les deux tableaux NumPy utilisés pour les statistiques et
    les histogrammes.
    """
    sentence_counts = []
    words_per_sentence = []

    print("\nAnalyse des phrases du découpage train...")

    for index, example in enumerate(dataset["train"], start=1):
        article = example["article"].strip()

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", article)
            if sentence.strip()
        ]

        sentence_counts.append(len(sentences))

        for sentence in sentences:
            words = re.findall(r"\b[\w'-]+\b", sentence)
            words_per_sentence.append(len(words))

        if index % 50000 == 0:
            print(f"{index} articles analysés")

    return np.array(sentence_counts), np.array(words_per_sentence)


def report_statistics(sentence_counts, words_per_sentence):
    """Affiche les médianes, percentiles et valeurs candidates pour T09."""
    percentile_sentences = np.percentile(sentence_counts, 95)
    percentile_words = np.percentile(words_per_sentence, 95)

    s_value = int(np.ceil(percentile_sentences))
    l_value = int(np.ceil(percentile_words))

    print("\n--- STATISTIQUES POUR T09 ---")
    print(f"Nombre d'articles analysés : {len(sentence_counts)}")
    print(f"Nombre de phrases analysées : {len(words_per_sentence)}")

    print("\nPhrases par document :")
    print(f"Médiane : {np.median(sentence_counts)}")
    print(f"95e percentile : {percentile_sentences}")
    print(f"S proposé : {s_value}")

    print("\nMots par phrase :")
    print(f"Médiane : {np.median(words_per_sentence)}")
    print(f"95e percentile : {percentile_words}")
    print(f"L proposé : {l_value}")


def save_histograms(sentence_counts, words_per_sentence):
    """Génère et enregistre les deux histogrammes demandés par T04."""
    plt.figure(figsize=(9, 5))
    plt.hist(sentence_counts, bins=50)
    plt.xlabel("Nombre de phrases par document")
    plt.ylabel("Nombre de documents")
    plt.title("CNN/DailyMail - Phrases par document (train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_PHRASES, dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(words_per_sentence, bins=50)
    plt.xlabel("Nombre de mots par phrase")
    plt.ylabel("Nombre de phrases")
    plt.title("CNN/DailyMail - Mots par phrase (train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_WORDS, dpi=150)
    plt.close()

    print("\nHistogrammes enregistrés :")
    print(f"- {OUTPUT_PHRASES}")
    print(f"- {OUTPUT_WORDS}")


def main():
    """Exécute les étapes de la tâche T04 dans l'ordre."""
    dataset = load_cnn_dailymail()
    validate_dataset(dataset)
    display_examples(dataset)

    sentence_counts, words_per_sentence = analyze_text(dataset)
    report_statistics(sentence_counts, words_per_sentence)
    save_histograms(sentence_counts, words_per_sentence)


if __name__ == "__main__":
    main()
