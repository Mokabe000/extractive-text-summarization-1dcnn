"""
T04bis - Collecte et chargement de MLSum (split français).

Charge le jeu de données MLSum en langue française depuis Hugging Face,
vérifie les champs texte et résumé, affiche trois exemples et produit
les statistiques descriptives nécessaires à la tâche T09.

Outils : Hugging Face datasets, Python, NumPy et Matplotlib.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset


DATASET_NAME = "zanellac/mlsum-partages"
DATASET_LANG = None
SPLITS = ("train", "validation", "test")
OUTPUT_PHRASES = "histogramme_phrases_document_mlsum_fr.png"
OUTPUT_WORDS = "histogramme_mots_phrase_mlsum_fr.png"


def load_mlsum_fr():
    """Charge les trois découpages de MLSum en français depuis Hugging Face."""
    print(f"Chargement de MLSum (fr) depuis Hugging Face ({DATASET_NAME})...")
    dataset = load_dataset(DATASET_NAME)

    for split_name in SPLITS:
        split = dataset[split_name]

        print(f"\n--- {split_name.upper()} ---")
        print(f"Nombre de documents : {len(split)}")
        print(f"Colonnes : {split.column_names}")

        required_columns = {"text", "summary"}
        assert required_columns.issubset(split.column_names), (
            f"Colonnes manquantes dans {split_name} : {split.column_names}"
        )

    print("\nChargement des trois découpages terminé.")
    return dataset


def validate_dataset(dataset):
    """Vérifie que les articles et résumés de référence ne sont pas vides."""
    for split_name in SPLITS:
        split = dataset[split_name]
        empty_articles = 0
        empty_summaries = 0

        for example in split:
            text = example["text"]
            summary = example["summary"]

            if not isinstance(text, str) or not text.strip():
                empty_articles += 1

            if not isinstance(summary, str) or not summary.strip():
                empty_summaries += 1

        print(f"\n--- Vérification {split_name.upper()} ---")
        print(f"Articles vides : {empty_articles}")
        print(f"Résumés vides : {empty_summaries}")

        assert empty_articles == 0, f"Articles vides dans {split_name}"
        assert empty_summaries == 0, f"Résumés vides dans {split_name}"

    print("\nVérification des champs terminée.")


def display_examples(dataset, number=3):
    """Affiche des articles et leurs résumés de référence."""
    for index, example in enumerate(dataset["train"].select(range(number)), 1):
        print(f"\n{'=' * 60}")
        print(f"EXEMPLE {index}")
        print("\nARTICLE :")
        print(example["text"][:1500])
        print("\nRÉSUMÉ DE RÉFÉRENCE :")
        print(example["summary"])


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
        text = example["text"].strip()

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]

        sentence_counts.append(len(sentences))

        for sentence in sentences:
            words = re.findall(r"\b[\w'-]+\b", sentence)
            words_per_sentence.append(len(words))

        if index % 5000 == 0:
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
    plt.title("MLSum (fr) - Phrases par document (train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_PHRASES, dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(words_per_sentence, bins=50)
    plt.xlabel("Nombre de mots par phrase")
    plt.ylabel("Nombre de phrases")
    plt.title("MLSum (fr) - Mots par phrase (train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_WORDS, dpi=150)
    plt.close()

    print("\nHistogrammes enregistrés :")
    print(f"- {OUTPUT_PHRASES}")
    print(f"- {OUTPUT_WORDS}")


def main():
    """Exécute les étapes de la tâche T04 pour MLSum français dans l'ordre."""
    dataset = load_mlsum_fr()
    validate_dataset(dataset)
    display_examples(dataset)

    sentence_counts, words_per_sentence = analyze_text(dataset)
    report_statistics(sentence_counts, words_per_sentence)
    save_histograms(sentence_counts, words_per_sentence)


if __name__ == "__main__":
    main()
