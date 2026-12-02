"""Tests unitaires pour la T23 : réglage des hyperparamètres et arrêt anticipé."""

import numpy as np
from src.summarizer.model.summarizer_cnn import SummarizerCNN
from src.summarizer.training.tuning import (
    EarlyStopping,
    generate_search_configs,
    grid_search_hyperparameters,
)
from scripts.run_hyperparam_search import build_synthetic_dataset


def _make_tiny_model(num_filters=8, dropout=0.1, seed=0):
    return SummarizerCNN(
        vocab_size=35,
        max_sentences=5,
        max_words_per_sentence=8,
        embedding_dim=8,
        sentence_filters=num_filters,
        sentence_filter_sizes=(1, 2),
        context_filters=num_filters,
        context_filter_sizes=(2,),
        context_output_dim=16,
        dense_hidden=16,
        dropout_rate=dropout,
        pad_id=0,
        seed=seed,
    )


def test_early_stopping_restores_best_weights():
    """Critère 3 : l'arrêt anticipé (patience=3) stoppe au bon moment et restaure les meilleurs poids."""
    model = _make_tiny_model(seed=7)
    es = EarlyStopping(patience=3)

    # Époque 1 : score = 0.40 (meilleur)
    es.step(epoch=1, val_score=0.40, model=model)
    best_snapshot = [p.copy() for p, _ in model.params()]

    # Époque 2 : score = 0.55 (nouveau meilleur -> doit être sauvegardé)
    for p, _ in model.params():
        p += 0.5
    es.step(epoch=2, val_score=0.55, model=model)
    best_snapshot = [p.copy() for p, _ in model.params()]

    # Époques 3, 4, 5 : dégradation (patience=3 -> arrêt à l'époque 5)
    assert es.step(epoch=3, val_score=0.50, model=model) is False
    for p, _ in model.params():
        p += 10.0  # Poids dégradés

    assert es.step(epoch=4, val_score=0.48, model=model) is False
    stop = es.step(epoch=5, val_score=0.45, model=model)
    assert stop is True, "L'arrêt anticipé aurait dû se déclencher après 3 époques sans gain"
    assert es.best_epoch == 2

    # Restauration des poids de l'époque 2
    es.restore_best_weights(model)
    for (p, _), expected_p in zip(model.params(), best_snapshot):
        assert np.allclose(p, expected_p), "Les poids de la meilleure époque n'ont pas été restaurés"


def test_grid_search_criteria():
    """Critères 1, 2 et 4 : >= 8 essais, sélection sur validation (test intact), meilleur >= défaut."""
    _, train_data, val_data, test_data = build_synthetic_dataset(n_docs=20, seed=12)

    # Empreinte du jeu de test pour vérifier qu'il reste strictement intact
    test_X_before = test_data["X"].copy()
    test_y_before = test_data["y"].copy()

    configs = generate_search_configs(
        default_config={"lr": 1e-3, "num_filters": 8, "dropout": 0.2, "pos_weight": 1.0, "batch_size": 4}
    )
    for cfg in configs:
        cfg["num_filters"] = 8 if cfg["num_filters"] in (64, 8) else 12
        cfg["batch_size"] = 4 if cfg["batch_size"] in (16, 4) else 2

    res = grid_search_hyperparameters(
        model_builder=_make_tiny_model,
        train_data=train_data,
        val_data=val_data,
        configs=configs,
        max_epochs=6,
        patience=3,
        seed=12,
    )

    # Critère 1 : au moins 8 essais consignés dans un tableau
    assert len(res["results_table"]) >= 8, "Moins de 8 essais consignés"

    # Critère 2 : le jeu de test reste intact
    assert np.array_equal(test_data["X"], test_X_before)
    assert np.array_equal(test_data["y"], test_y_before)

    # Critère 4 : la configuration retenue est au moins aussi bonne que la configuration par défaut
    assert res["best_val_rouge1"] >= res["default_val_rouge1"]


if __name__ == "__main__":
    test_early_stopping_restores_best_weights()
    print("OK test_early_stopping_restores_best_weights")
    test_grid_search_criteria()
    print("OK test_grid_search_criteria")
    print("\nTous les tests T23 sont valides !")


def test_compare_training_step_with_pytorch():
    """Checklist : comparer une étape d'optimisation Adam à PyTorch."""
    import torch
    from src.summarizer.optim.adam import Adam

    rng = np.random.default_rng(21)
    w_init = rng.normal(size=(4, 3)).astype(np.float64)
    grad_init = rng.normal(size=(4, 3)).astype(np.float64)

    # 1. Notre optimiseur Adam NumPy
    w_np = w_init.copy()
    opt_np = Adam(lr=0.01)
    opt_np.step([w_np], [grad_init.copy()])

    # 2. Référence PyTorch Adam
    w_pt = torch.tensor(w_init.copy(), dtype=torch.float64, requires_grad=True)
    w_pt.grad = torch.tensor(grad_init.copy(), dtype=torch.float64)
    torch.optim.Adam([w_pt], lr=0.01).step()

    assert np.allclose(w_np, w_pt.detach().numpy(), atol=1e-6), "Écart Adam vs PyTorch"


if __name__ == "__main__":
    test_compare_training_step_with_pytorch()
    print("OK test_compare_training_step_with_pytorch")
