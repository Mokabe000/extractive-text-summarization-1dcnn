"""Tests unitaires pour les optimiseurs SGD et Adam (T21).

Contient aussi un test de comparaison avec torch.optim.Adam (PyTorch uniquement ici).
"""

import numpy as np
import pytest
from src.summarizer.optim.sgd import SGD
from src.summarizer.optim.adam import Adam


def make_quadratic_problem(dim=5, cond=10.0, seed=42):
    """Crée un problème quadratique f(x) = 0.5 x^T A x - b^T x."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    eigvals = np.linspace(1.0, cond, dim)
    D = np.diag(eigvals)
    A = Q.T @ D @ Q
    b = rng.normal(size=dim)
    x_star = np.linalg.solve(A, b)
    return A, b, x_star


def gradient(x, A, b):
    return A @ x - b


def distance_to_optimum(x, x_star):
    return np.linalg.norm(x - x_star)


def run_optimizer_steps(optimizer, x0, A, b, n_steps):
    """Exécute n_steps de l'optimiseur et retourne la trajectoire des paramètres."""
    x = x0.copy()
    trajectory = [x.copy()]
    for _ in range(n_steps):
        g = gradient(x, A, b)
        optimizer.step([x], [g])
        trajectory.append(x.copy())
    return trajectory


class TestSGD:
    """Tests pour l'optimiseur SGD."""

    def test_sgd_converges_on_quadratic(self):
        """SGD converge sur la fonction quadratique jouet."""
        dim = 5
        cond = 10.0
        A, b, x_star = make_quadratic_problem(dim=dim, cond=cond, seed=42)

        rng = np.random.default_rng(123)
        x0 = rng.normal(size=dim) * 5.0

        # LR adapté au conditionnement
        lr = 1.0 / cond
        sgd = SGD(lr=lr)

        x = x0.copy()
        for _ in range(5000):
            g = gradient(x, A, b)
            sgd.step([x], [g])

        dist = distance_to_optimum(x, x_star)
        assert dist < 1e-3, f"SGD n'a pas convergé: distance = {dist:.6f}"

    def test_sgd_lr_validation(self):
        """SGD rejette un lr <= 0."""
        with pytest.raises(ValueError, match="lr doit être > 0"):
            SGD(lr=0)
        with pytest.raises(ValueError, match="lr doit être > 0"):
            SGD(lr=-0.01)


class TestAdam:
    """Tests pour l'optimiseur Adam."""

    def test_adam_converges_on_quadratic(self):
        """Adam converge sur la fonction quadratique jouet."""
        dim = 5
        cond = 10.0
        A, b, x_star = make_quadratic_problem(dim=dim, cond=cond, seed=42)

        rng = np.random.default_rng(123)
        x0 = rng.normal(size=dim) * 5.0

        adam = Adam(lr=0.01)

        x = x0.copy()
        for _ in range(5000):
            g = gradient(x, A, b)
            adam.step([x], [g])

        dist = distance_to_optimum(x, x_star)
        assert dist < 1e-3, f"Adam n'a pas convergé: distance = {dist:.6f}"

    def test_adam_bias_correction_first_step(self):
        """Au premier pas, m_hat == g et le pas vaut ≈ lr * sign(g)."""
        adam = Adam(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
        x = np.array([1.0, -2.0, 3.0])
        g = np.array([0.5, -0.5, 0.5])  # Gradient constant

        x_before = x.copy()
        # Premier step
        adam.step([x], [g])

        # m = (1-beta1)*g = 0.1 * g
        # m_hat = m / (1-beta1) = g
        # v = (1-beta2)*g^2 = 0.001 * g^2
        # v_hat = v / (1-beta2) = g^2
        # update = lr * m_hat / (sqrt(v_hat) + eps) = 0.1 * g / (|g| + eps) ≈ 0.1 * sign(g)
        # x_new = x_old - update => x_new - x_old = -update ≈ -0.1 * sign(g)
        expected_step = -0.1 * np.sign(g)
        actual_step = x - x_before

        # Vérifier que le pas est proportionnel à sign(g)
        assert np.allclose(actual_step, expected_step, rtol=1e-2), \
            f"Biais non corrigé: step={actual_step}, attendu≈{expected_step}"

    def test_adam_param_validation(self):
        """Adam rejette des hyperparamètres invalides."""
        with pytest.raises(ValueError, match="lr doit être > 0"):
            Adam(lr=0)
        with pytest.raises(ValueError, match="beta1 doit être dans"):
            Adam(beta1=1.0)
        with pytest.raises(ValueError, match="beta2 doit être dans"):
            Adam(beta2=1.0)
        with pytest.raises(ValueError, match="eps doit être > 0"):
            Adam(eps=0)

    def test_adam_reset_state(self):
        """reset_state réinitialise l'optimiseur."""
        adam = Adam(lr=0.01)
        x = np.array([1.0, 2.0])
        g = np.array([0.1, 0.2])

        adam.step([x], [g])
        assert adam._t == 1

        adam.reset_state()
        assert adam._t == 0
        assert len(adam._m) == 0
        assert len(adam._v) == 0


class TestAdamVsTorch:
    """Test de comparaison avec torch.optim.Adam (PyTorch uniquement dans ce test)."""

    @pytest.mark.skipif(True, reason="Exécuter manuellement si torch installé")
    def test_adam_matches_torch_adam(self):
        """Adam donne les mêmes paramètres que torch.optim.Adam sur 10 itérations."""
        torch = pytest.importorskip("torch")

        # Problème quadratique simple 2D
        A = np.array([[10.0, 0.0], [0.0, 1.0]])  # cond = 10
        b = np.array([1.0, 2.0])
        x_star = np.linalg.solve(A, b)

        x0 = np.array([5.0, 5.0], dtype=np.float64)

        # Notre Adam
        adam = Adam(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
        x_numpy = x0.copy()

        # Torch Adam
        x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        opt_torch = torch.optim.Adam([x_torch], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

        for step in range(10):
            # NumPy
            g_np = gradient(x_numpy, A, b)
            adam.step([x_numpy], [g_np])

            # Torch
            opt_torch.zero_grad()
            loss = 0.5 * x_torch @ A @ x_torch - b @ x_torch
            loss.backward()
            opt_torch.step()

            # Comparer
            x_torch_np = x_torch.detach().numpy()
            diff = np.abs(x_numpy - x_torch_np).max()
            assert diff < 1e-6, f"Step {step}: diff={diff:.2e}, numpy={x_numpy}, torch={x_torch_np}"

    def test_adam_deterministic_with_same_gradients(self):
        """Adam est déterministe avec les mêmes gradients."""
        adam1 = Adam(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8)
        adam2 = Adam(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8)

        x1 = np.array([1.0, 2.0, 3.0])
        x2 = np.array([1.0, 2.0, 3.0])

        for _ in range(20):
            g = np.array([0.1, -0.2, 0.3])
            adam1.step([x1], [g])
            adam2.step([x2], [g])

        assert np.allclose(x1, x2)


class TestOptimizerInterface:
    """Tests de l'interface commune (step modifie en place)."""

    def test_step_modifies_in_place(self):
        """step() modifie les paramètres en place (pas de copie)."""
        sgd = SGD(lr=0.1)
        x = np.array([1.0, 2.0])
        x_id = id(x)
        g = np.array([0.5, -0.5])

        sgd.step([x], [g])

        # Le même objet doit avoir été modifié
        assert id(x) == x_id
        assert np.allclose(x, [0.95, 2.05])

    def test_step_shape_mismatch_raises(self):
        """step() lève une erreur si formes incompatibles."""
        sgd = SGD(lr=0.1)
        x = np.array([1.0, 2.0])
        g = np.array([0.5])  # Mauvaise forme

        with pytest.raises(ValueError, match="Forme param"):
            sgd.step([x], [g])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])