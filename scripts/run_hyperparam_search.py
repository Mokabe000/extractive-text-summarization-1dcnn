"""Script exécutable T23 : Recherche d'hyperparamètres et arrêt anticipé (NumPy + Matplotlib)."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.summarizer.model.summarizer_cnn import SummarizerCNN
from src.summarizer.training.tuning import (
    generate_search_configs,
    grid_search_hyperparameters,
    format_results_markdown_table,
)


def build_synthetic_dataset(n_docs=24, S=5, L=8, seed=42):
    """Génère un corpus synthétique structuré (train / val / test) pour valider le pipeline T23."""
    rng = np.random.default_rng(seed)
    vocab_salient = [
        "president", "announces", "economic", "reform", "plan",
        "climate", "summit", "reaches", "historic", "agreement",
        "scientists", "discover", "new", "renewable", "energy",
    ]
    vocab_filler = [
        "yesterday", "morning", "people", "walked", "street",
        "weather", "cloudy", "during", "afternoon", "meeting",
        "several", "observers", "noted", "minor", "details",
    ]
    word2id = {"<pad>": 0}
    for w in vocab_salient + vocab_filler:
        word2id[w] = len(word2id)

    X = np.zeros((n_docs, S, L), dtype=np.int32)
    y = np.zeros((n_docs, S), dtype=np.float64)
    mask = np.ones((n_docs, S), dtype=bool)
    sentences_all = []
    references_all = []

    for d in range(n_docs):
        doc_sents = []
        ref_sents = []
        salient_idx = set(rng.choice(S, size=2, replace=False))
        for s in range(S):
            if s in salient_idx:
                words = list(rng.choice(vocab_salient, size=L, replace=True))
                y[d, s] = 1.0
                ref_sents.append(" ".join(words))
            else:
                words = list(rng.choice(vocab_filler, size=L, replace=True))
            X[d, s] = [word2id[w] for w in words]
            doc_sents.append(" ".join(words))
        sentences_all.append(doc_sents)
        references_all.append(" ".join(ref_sents))

    split_train = int(0.6 * n_docs)
    split_val = int(0.8 * n_docs)

    train_data = {
        "X": X[:split_train],
        "y": y[:split_train],
        "mask": mask[:split_train],
    }
    val_data = {
        "X": X[split_train:split_val],
        "y": y[split_train:split_val],
        "mask": mask[split_train:split_val],
        "sentences": sentences_all[split_train:split_val],
        "references": references_all[split_train:split_val],
    }
    test_data = {
        "X": X[split_val:],
        "y": y[split_val:],
        "mask": mask[split_val:],
        "sentences": sentences_all[split_val:],
        "references": references_all[split_val:],
    }
    return len(word2id), train_data, val_data, test_data


def format_trial_label(r):
    if r["is_default"]:
        return f"E{r['trial']} (Défaut)"
    return f"E{r['trial']} (lr={r['lr']}, F={r['num_filters']}, do={r['dropout']})"


def plot_results_figure(results_table, output_path):
    """Génère un graphique Matplotlib comparant les ROUGE-1 de validation des essais."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels = [format_trial_label(r) for r in results_table]
    scores = [r["val_rouge1"] for r in results_table]
    best_val = max(scores)
    colors = [
        "#2e7d32" if s == best_val else ("#1565c0" if i == 0 else "#78909c")
        for i, s in enumerate(scores)
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.barh(labels[::-1], scores[::-1], color=colors[::-1])
    plt.xlabel("ROUGE-1 F1 (Validation)")
    plt.title("T23 — Recherche d'hyperparamètres (ROUGE-1 sur validation)")
    plt.xlim(0, max(scores) * 1.18 + 0.05)
    for bar, sc in zip(bars, scores[::-1]):
        plt.text(sc + 0.005, bar.get_y() + bar.get_height() / 2, f"{sc:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    vocab_size, train_data, val_data, test_data = build_synthetic_dataset()

    def model_builder(num_filters, dropout, seed):
        return SummarizerCNN(
            vocab_size=vocab_size,
            max_sentences=5,
            max_words_per_sentence=8,
            embedding_dim=16,
            sentence_filters=num_filters,
            sentence_filter_sizes=(1, 2, 3),
            context_filters=num_filters,
            context_filter_sizes=(2, 3),
            context_output_dim=32,
            dense_hidden=32,
            dropout_rate=dropout,
            pad_id=0,
            seed=seed,
        )

    configs = generate_search_configs(
        default_config={"lr": 1e-3, "num_filters": 16, "dropout": 0.2, "pos_weight": 1.0, "batch_size": 4}
    )
    for cfg in configs:
        if cfg["num_filters"] == 64:
            cfg["num_filters"] = 16
        elif cfg["num_filters"] == 100:
            cfg["num_filters"] = 32
        if cfg["batch_size"] in (8, 16):
            cfg["batch_size"] = 4 if cfg["batch_size"] == 16 else 2

    search_out = grid_search_hyperparameters(
        model_builder=model_builder,
        train_data=train_data,
        val_data=val_data,
        configs=configs,
        max_epochs=12,
        patience=3,
        seed=42,
    )

    print("\n=== TABLEAU DES ESSAIS T23 (VALIDATION UNIQUEMENT) ===")
    print(format_results_markdown_table(search_out["results_table"]))
    print(f"\nMeilleure configuration retenue : {search_out['best_config']}")
    print(f"ROUGE-1 Val Défaut : {search_out['default_val_rouge1']:.4f}")
    print(f"ROUGE-1 Val Retenu : {search_out['best_val_rouge1']:.4f}")

    os.makedirs("experiments/runs", exist_ok=True)
    with open("experiments/runs/t23_tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_config": search_out["best_config"],
                "best_val_rouge1": search_out["best_val_rouge1"],
                "default_val_rouge1": search_out["default_val_rouge1"],
                "results_table": search_out["results_table"],
            },
            f,
            indent=2,
        )

    plot_results_figure(search_out["results_table"], "experiments/figures/t23_hyperparams_rouge1.png")
    print("[INFO] Graphique sauvegardé dans experiments/figures/t23_hyperparams_rouge1.png")
