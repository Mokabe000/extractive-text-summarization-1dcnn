"""
Script de comparaison SGD vs Adam sur un problème quadratique jouet (T21).

Minimise f(x) = 0.5 * x^T A x - b^T x
avec A symétrique définie positive, minimum connu x* = A^{-1} b.

Sauvegarde la courbe de convergence dans experiments/figures/optimizers_quadratic.png
"""

import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Backend non-interactif
import matplotlib.pyplot as plt

# Ajouter src au path pour importer les optimiseurs
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from summarizer.optim.sgd import SGD
from summarizer.optim.adam import Adam


def make_quadratic_problem(dim=5, cond=10.0, seed=42):
    """
    Crée un problème quadratique f(x) = 0.5 x^T A x - b^T x.

    Args:
        dim: dimension du problème.
        cond: nombre de conditionnement de A (ratio max/min valeurs propres).
        seed: graine pour la reproductibilité.

    Returns:
        A: matrice symétrique définie positive (dim, dim).
        b: vecteur (dim,).
        x_star: minimum exact A^{-1} b.
    """
    rng = np.random.default_rng(seed)

    # Générer A avec valeurs propres contrôlées
    # A = Q^T D Q où D a des valeurs propres entre 1 et cond
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    eigvals = np.linspace(1.0, cond, dim)
    D = np.diag(eigvals)
    A = Q.T @ D @ Q

    # Vecteur b aléatoire
    b = rng.normal(size=dim)

    # Minimum exact
    x_star = np.linalg.solve(A, b)

    return A, b, x_star


def gradient(x, A, b):
    """Gradient de f(x) = 0.5 x^T A x - b^T x : ∇f = A x - b."""
    return A @ x - b


def distance_to_optimum(x, x_star):
    """Distance euclidienne au minimum."""
    return np.linalg.norm(x - x_star)


def run_optimizer(optimizer_class, optimizer_kwargs, A, b, x0, max_iters=10000, target_dist=1e-3):
    """
    Exécute un optimiseur sur le problème quadratique.

    Args:
        optimizer_class: classe de l'optimiseur (SGD ou Adam).
        optimizer_kwargs: arguments pour l'optimiseur.
        A, b: données du problème.
        x0: point de départ.
        max_iters: nombre maximum d'itérations.
        target_dist: distance cible pour arrêter.

    Returns:
        distances: liste des distances à x* à chaque itération.
        n_iters: nombre d'itérations pour atteindre target_dist (ou max_iters).
    """
    opt = optimizer_class(**optimizer_kwargs)
    x = x0.copy()
    x_star = np.linalg.solve(A, b)
    distances = []

    for i in range(max_iters):
        dist = distance_to_optimum(x, x_star)
        distances.append(dist)

        if dist < target_dist:
            return distances, i + 1

        g = gradient(x, A, b)
        # Interface: step(params, grads) où params et grads sont des listes
        opt.step([x], [g])

    # Dernière distance
    distances.append(distance_to_optimum(x, x_star))
    return distances, max_iters


def main():
    # Configuration du problème
    dim = 5
    cond = 10.0
    seed = 42

    print(f"Problème quadratique: dim={dim}, cond={cond}, seed={seed}")

    A, b, x_star = make_quadratic_problem(dim=dim, cond=cond, seed=seed)

    # Point de départ identique pour les deux optimiseurs
    rng = np.random.default_rng(seed + 1)
    x0 = rng.normal(size=dim) * 5.0  # Loin du minimum

    print(f"x0 = {x0}")
    print(f"x* = {x_star}")
    print(f"Distance initiale = {distance_to_optimum(x0, x_star):.6f}")

    # --- SGD ---
    # Pour SGD, il faut un lr assez petit pour converger sur ce problème
    # Le lr optimal dépend du conditionnement ; on utilise 1 / max(eigval)
    lr_sgd = 1.0 / cond  # ≈ 0.1
    print(f"\n--- SGD (lr={lr_sgd}) ---")
    dists_sgd, iters_sgd = run_optimizer(
        SGD, {"lr": lr_sgd}, A, b, x0, max_iters=5000, target_dist=1e-3
    )
    print(f"Itérations pour < 1e-3 : {iters_sgd}")
    print(f"Distance finale : {dists_sgd[-1]:.6f}")

    # --- Adam ---
    print(f"\n--- Adam (lr=0.01) ---")
    dists_adam, iters_adam = run_optimizer(
        Adam, {"lr": 0.01}, A, b, x0, max_iters=5000, target_dist=1e-3
    )
    print(f"Itérations pour < 1e-3 : {iters_adam}")
    print(f"Distance finale : {dists_adam[-1]:.6f}")

    # --- Tracé ---
    os.makedirs("experiments/figures", exist_ok=True)
    fig_path = "experiments/figures/optimizers_quadratic.png"

    plt.figure(figsize=(8, 5))
    plt.semilogy(dists_sgd, label=f"SGD (lr={lr_sgd})", linewidth=2)
    plt.semilogy(dists_adam, label="Adam (lr=0.01)", linewidth=2)
    plt.axhline(y=1e-3, color="k", linestyle="--", alpha=0.5, label="Seuil 1e-3")
    plt.xlabel("Itération")
    plt.ylabel("Distance au minimum ||x - x*||")
    plt.title(f"Convergence sur quadratique (dim={dim}, cond={cond})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print(f"\nFigure sauvegardée : {fig_path}")

    # Résumé
    print("\n=== Résumé ===")
    print(f"SGD : {iters_sgd} itérations pour atteindre distance < 1e-3")
    print(f"Adam : {iters_adam} itérations pour atteindre distance < 1e-3")

    if iters_sgd < 5000 and iters_adam < 5000:
        print("✓ Les deux optimiseurs convergent (distance < 1e-3)")
        return 0
    else:
        print("✗ Convergence non atteinte dans le nombre max d'itérations")
        return 1


if __name__ == "__main__":
    sys.exit(main())
