"""Réglage des hyperparamètres et arrêt anticipé (T23).

Implémentation from scratch (NumPy) :
- EarlyStopping avec patience=3 sur le ROUGE-1 de validation et restauration des meilleurs poids.
- Recherche sur grille réduite (>= 8 essais) sur lr, num_filters, dropout, pos_weight et batch_size.
- Sélection strictement basée sur la validation (le jeu de test reste intact).
"""

import itertools
import numpy as np
from src.summarizer.model.summarizer_cnn import SummarizerCNN
from src.summarizer.model.losses import bce_loss_and_grad
from src.summarizer.optim.adam import Adam
from src.summarizer.evaluation.rouge import rouge_n


class EarlyStopping:
    """Arrêt anticipé avec sauvegarde et restauration des poids de la meilleure époque."""

    def __init__(self, patience=3, min_delta=1e-6):
        """
        Args:
            patience: nombre d'époques consécutives sans amélioration avant arrêt.
            min_delta: amélioration minimale requise pour battre le meilleur score.
        """
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score = -np.inf
        self.best_epoch = -1
        self.best_weights = None
        self.counter = 0
        self.should_stop = False

    def _snapshot_weights(self, model):
        """Copie profonde de tous les tenseurs de paramètres du modèle."""
        return [p.copy() for p, _ in model.params()]

    def restore_best_weights(self, model):
        """Restaure en place les poids de la meilleure époque dans le modèle."""
        if self.best_weights is None:
            return False
        for (p, _), saved_p in zip(model.params(), self.best_weights):
            p[...] = saved_p
        return True

    def step(self, epoch, val_score, model):
        """Met à jour l'état après une époque et sauvegarde les poids si amélioration.

        Returns:
            bool: True si l'entraînement doit s'arrêter, False sinon.
        """
        if val_score > self.best_score + self.min_delta:
            self.best_score = float(val_score)
            self.best_epoch = int(epoch)
            self.best_weights = self._snapshot_weights(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def evaluate_rouge1(model, X_val, mask_val, val_sentences, val_references, top_k=3):
    """Calcule le score ROUGE-1 F1 moyen sur le jeu de validation."""
    scores = model.forward(X_val, mask=mask_val, training=False)  # (B, S)
    r1_list = []
    for b in range(len(X_val)):
        valid_idx = np.where(mask_val[b])[0]
        if len(valid_idx) == 0:
            r1_list.append(0.0)
            continue
        doc_scores = scores[b, valid_idx]
        k = min(top_k, len(valid_idx))
        # Indices des top-k phrases triés dans l'ordre d'apparition dans le document
        top_local = np.argsort(doc_scores)[::-1][:k]
        selected_idx = sorted(valid_idx[top_local])
        cand_summary = " ".join(val_sentences[b][i] for i in selected_idx)
        r1 = rouge_n(cand_summary, val_references[b], n=1)["f1"]
        r1_list.append(r1)
    return float(np.mean(r1_list)) if r1_list else 0.0


def train_with_early_stopping(
    model,
    train_data,
    val_data,
    lr=1e-3,
    pos_weight=1.0,
    batch_size=16,
    max_epochs=15,
    patience=3,
    seed=42,
):
    """Entraîne un SummarizerCNN avec mini-batches, Adam et arrêt anticipé sur ROUGE-1 val."""
    rng = np.random.default_rng(seed)
    optimizer = Adam(lr=lr)
    early_stopper = EarlyStopping(patience=patience)

    X_train, y_train, mask_train = train_data["X"], train_data["y"], train_data["mask"]
    X_val, mask_val = val_data["X"], val_data["mask"]
    val_sentences, val_references = val_data["sentences"], val_data["references"]

    n_train = len(X_train)
    history = []

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(n_train)
        epoch_losses = []

        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb, mb = X_train[idx], y_train[idx], mask_train[idx]

            preds = model.forward(xb, mask=mb, training=True)
            loss, grad_scores = bce_loss_and_grad(preds, yb, pos_weight=pos_weight, mask=mb)
            model.backward(grad_scores)

            params_and_grads = model.params()
            params = [p for p, _ in params_and_grads]
            grads = [g for _, g in params_and_grads]
            optimizer.step(params, grads)
            epoch_losses.append(float(loss))

        val_r1 = evaluate_rouge1(model, X_val, mask_val, val_sentences, val_references)
        train_loss = float(np.mean(epoch_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rouge1": val_r1})

        if early_stopper.step(epoch, val_r1, model):
            break

    # Restaurer systématiquement les poids de la meilleure époque
    early_stopper.restore_best_weights(model)

    return {
        "best_val_rouge1": early_stopper.best_score,
        "best_epoch": early_stopper.best_epoch,
        "stopped_epoch": len(history),
        "history": history,
    }


def generate_search_configs(default_config=None):
    """Génère une grille réduite d'au moins 8 configurations incluant la config par défaut."""
    base = {
        "lr": 1e-3,
        "num_filters": 64,
        "dropout": 0.2,
        "pos_weight": 1.0,
        "batch_size": 16,
    }
    if default_config:
        base.update(default_config)

    # Grille réduite couvrant les 5 hyperparamètres demandés sur Trello
    candidates = [
        dict(base),  # Essai 0 : configuration par défaut obligatoire
        {**base, "lr": 3e-3},
        {**base, "lr": 5e-4},
        {**base, "num_filters": 100},
        {**base, "dropout": 0.1},
        {**base, "dropout": 0.3},
        {**base, "pos_weight": 2.0},
        {**base, "batch_size": 8},
        {**base, "lr": 2e-3, "num_filters": 100, "pos_weight": 1.5},
    ]
    return candidates


def grid_search_hyperparameters(
    model_builder,
    train_data,
    val_data,
    configs=None,
    max_epochs=15,
    patience=3,
    seed=42,
):
    """Exécute la recherche d'hyperparamètres uniquement sur la validation (le test reste intact).

    Args:
        model_builder: fonction (num_filters, dropout, seed) -> SummarizerCNN
        train_data: dict {'X', 'y', 'mask'}
        val_data: dict {'X', 'mask', 'sentences', 'references'}
        configs: liste de dicts d'hyperparamètres (au moins 8 essais).

    Returns:
        dict avec 'best_config', 'best_val_rouge1', 'best_model', 'default_val_rouge1', 'results_table'.
    """
    if configs is None:
        configs = generate_search_configs()

    if len(configs) < 8:
        raise ValueError(f"Au moins 8 essais requis par Trello, reçu {len(configs)}")

    results_table = []
    best_idx = 0
    best_score = -np.inf
    best_model = None

    for trial_id, cfg in enumerate(configs):
        model = model_builder(
            num_filters=cfg["num_filters"],
            dropout=cfg["dropout"],
            seed=seed,
        )
        res = train_with_early_stopping(
            model=model,
            train_data=train_data,
            val_data=val_data,
            lr=cfg["lr"],
            pos_weight=cfg["pos_weight"],
            batch_size=cfg["batch_size"],
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
        )

        row = {
            "trial": trial_id + 1,
            "is_default": (trial_id == 0),
            "lr": cfg["lr"],
            "num_filters": cfg["num_filters"],
            "dropout": cfg["dropout"],
            "pos_weight": cfg["pos_weight"],
            "batch_size": cfg["batch_size"],
            "best_epoch": res["best_epoch"],
            "stopped_epoch": res["stopped_epoch"],
            "val_rouge1": res["best_val_rouge1"],
        }
        results_table.append(row)

        if res["best_val_rouge1"] > best_score:
            best_score = res["best_val_rouge1"]
            best_idx = trial_id
            best_model = model

    default_score = results_table[0]["val_rouge1"]

    return {
        "best_config": configs[best_idx],
        "best_val_rouge1": best_score,
        "default_val_rouge1": default_score,
        "best_model": best_model,
        "results_table": results_table,
    }


def format_results_markdown_table(results_table):
    """Formate les essais en tableau Markdown propre pour le rapport et Matplotlib."""
    header = (
        "| Essai | Config | lr | Filtres | Dropout | pos_weight | Batch | Meilleure Époque | Arrêt | ROUGE-1 Val |\n"
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    rows = []
    for r in results_table:
        tag = "Défaut" if r["is_default"] else f"Variante {r['trial'] - 1}"
        rows.append(
            f"| {r['trial']} | {tag} | {r['lr']} | {r['num_filters']} | "
            f"{r['dropout']} | {r['pos_weight']} | {r['batch_size']} | "
            f"{r['best_epoch']} | {r['stopped_epoch']} | **{r['val_rouge1']:.4f}** |"
        )
    return header + "\n".join(rows)
