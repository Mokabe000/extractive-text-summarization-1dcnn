import numpy as np
from src.summarizer.model.document_context import DocumentContextEncoder


def test_shape_single_document():
    enc = DocumentContextEncoder(input_dim=300, output_dim=300, num_filters=100, filter_sizes=(2, 3))
    doc = np.random.default_rng(0).normal(size=(10, 300)).astype(np.float64)
    out = enc.forward(doc)
    assert out.shape == (10, 300)  # Même longueur S


def test_shape_batch():
    enc = DocumentContextEncoder(input_dim=300, output_dim=300, num_filters=100, filter_sizes=(2, 3))
    batch = np.random.default_rng(0).normal(size=(5, 10, 300)).astype(np.float64)
    out = enc.forward(batch)
    assert out.shape == (5, 10, 300)


def test_mask_zeroes_padding():
    """Les phrases masquées (padding) ne doivent pas influencer les vraies phrases."""
    enc = DocumentContextEncoder(input_dim=10, num_filters=5, filter_sizes=(2,), seed=42)
    # 3 vraies phrases + 2 padding
    X = np.random.default_rng(1).normal(size=(1, 5, 10)).astype(np.float64)
    mask = np.array([[True, True, True, False, False]])

    out_masked = enc.forward(X, mask=mask)

    # Modifier le padding ne doit pas changer la sortie sur les vraies phrases
    X2 = X.copy()
    X2[0, 3:] = 100.0  # valeurs très différentes sur le padding
    out_masked2 = enc.forward(X2, mask=mask)

    # Les 3 premières phrases doivent être identiques
    assert np.allclose(out_masked[:, :3], out_masked2[:, :3])


def test_gradient_check():
    enc = DocumentContextEncoder(input_dim=6, output_dim=6, num_filters=3, filter_sizes=(2,), seed=1)
    X = np.random.default_rng(0).normal(size=(2, 5, 6)).astype(np.float64)
    mask = np.array([[True, True, True, False, False],
                     [True, True, True, True, True]])
    R = np.random.default_rng(2).normal(size=(2, 5, 6)).astype(np.float64)

    def loss():
        return float(np.sum(enc.forward(X, mask=mask) * R))

    enc.forward(X, mask=mask)
    g = enc.backward(R)

    params = []
    for fs in enc.filter_sizes:
        params += [("W", enc.W[fs], g["W"][fs]),
                   ("b", enc.b[fs], g["b"][fs])]
    params += [("proj_W", enc.proj_W, g["proj_W"]),
               ("proj_b", enc.proj_b, g["proj_b"])]

    eps = 1e-6
    max_rel_err = 0.0
    for name, P, G in params:
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + eps
            lp = loss()
            P[i] = old - eps
            lm = loss()
            P[i] = old
            num = (lp - lm) / (2 * eps)
            if abs(G[i]) > 1e-10:
                rel_err = abs(num - G[i]) / abs(G[i])
                max_rel_err = max(max_rel_err, rel_err)
            else:
                assert abs(num) < 1e-4, (name, i, num, G[i])
    print(f"Max relative error: {max_rel_err}")
    assert max_rel_err < 1e-4


def test_gradient_check_multi_filter():
    enc = DocumentContextEncoder(input_dim=8, output_dim=8, num_filters=4, filter_sizes=(2, 3), seed=42)
    X = np.random.default_rng(0).normal(size=(1, 6, 8)).astype(np.float64)
    mask = np.ones((1, 6), dtype=bool)
    R = np.random.default_rng(1).normal(size=(1, 6, 8)).astype(np.float64)

    def loss():
        return float(np.sum(enc.forward(X, mask=mask) * R))

    enc.forward(X, mask=mask)
    g = enc.backward(R)

    params = []
    for fs in enc.filter_sizes:
        params += [("W", enc.W[fs], g["W"][fs]),
                   ("b", enc.b[fs], g["b"][fs])]
    params += [("proj_W", enc.proj_W, g["proj_W"]),
               ("proj_b", enc.proj_b, g["proj_b"])]

    eps = 1e-6
    max_rel_err = 0.0
    for name, P, G in params:
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + eps
            lp = loss()
            P[i] = old - eps
            lm = loss()
            P[i] = old
            num = (lp - lm) / (2 * eps)
            if abs(G[i]) > 1e-10:
                rel_err = abs(num - G[i]) / abs(G[i])
                max_rel_err = max(max_rel_err, rel_err)
    print(f"Max relative error: {max_rel_err}")
    assert max_rel_err < 1e-4


def test_output_differs_per_position():
    """Les positions de sortie doivent être différentes (pas de broadcast global)."""
    enc = DocumentContextEncoder(input_dim=10, output_dim=10, num_filters=5, filter_sizes=(2, 3), seed=42)
    X = np.random.default_rng(1).normal(size=(1, 5, 10)).astype(np.float64)
    mask = np.ones((1, 5), dtype=bool)
    out = enc.forward(X, mask=mask)
    # Vérifier que les positions sont différentes
    for i in range(4):
        for j in range(i+1, 5):
            assert not np.allclose(out[0, i], out[0, j]), f"Positions {i} and {j} are identical"


def test_masked_gradient_zero():
    """Gradient nul pour les positions masquées."""
    enc = DocumentContextEncoder(input_dim=10, output_dim=10, num_filters=5, filter_sizes=(2,), seed=42)
    X = np.random.default_rng(1).normal(size=(1, 5, 10)).astype(np.float64)
    mask = np.array([[True, True, True, False, False]])
    R = np.random.default_rng(2).normal(size=(1, 5, 10)).astype(np.float64)

    enc.forward(X, mask=mask)
    g = enc.backward(R)
    dX = g["dX"]
    
    # Gradient nul pour positions masquées
    assert np.allclose(dX[0, 3:], 0.0), "Gradient non-nul pour positions masquées"


if __name__ == "__main__":
    test_shape_single_document()
    print("OK test_shape_single_document")
    test_shape_batch()
    print("OK test_shape_batch")
    test_mask_zeroes_padding()
    print("OK test_mask_zeroes_padding")
    test_gradient_check()
    print("OK test_gradient_check")
    test_gradient_check_multi_filter()
    print("OK test_gradient_check_multi_filter")
    test_output_differs_per_position()
    print("OK test_output_differs_per_position")
    test_masked_gradient_zero()
    print("OK test_masked_gradient_zero")
    print("\nAll tests passed!")

# --- TESTS SPÉCIFIQUES CARTE TRELLO T19 (PositionalDocumentContext) ---
import torch
import torch.nn as nn
from src.summarizer.model.document_context import PositionalDocumentContext


def test_t19_shape_and_positions():
    """Critère 1 : dimension (S, D + K + 1) et position 0 pour 1ère, 1 pour dernière réelle."""
    enc = PositionalDocumentContext(input_dim=300, num_filters=100, seed=42)
    X = np.random.default_rng(0).normal(size=(6, 300)).astype(np.float64)
    # 4 vraies phrases + 2 phrases de remplissage
    mask = np.array([True, True, True, True, False, False])

    out = enc.forward(X, mask=mask)
    assert out.shape == (6, 401), f"Attendu (6, 401), obtenu {out.shape}"

    # Vérifier la colonne position (dernière colonne)
    positions = out[:, -1]
    assert np.isclose(positions[0], 0.0), f"Position 0 attendue, obtenu {positions[0]}"
    assert np.isclose(positions[3], 1.0), f"Position 1 attendue sur dernière réelle, obtenu {positions[3]}"
    assert np.allclose(positions[:4], [0.0, 1/3, 2/3, 1.0])


def test_t19_padding_does_not_affect_real_sentences():
    """Critère 2 : les phrases de remplissage n'influencent pas le score des vraies phrases."""
    enc = PositionalDocumentContext(input_dim=16, num_filters=8, seed=7)
    X1 = np.random.default_rng(1).normal(size=(5, 16)).astype(np.float64)
    mask = np.array([True, True, True, False, False])

    out1 = enc.forward(X1, mask=mask)

    X2 = X1.copy()
    X2[3:] = 999.0  # Valeurs extrêmes dans le padding
    out2 = enc.forward(X2, mask=mask)

    assert np.allclose(out1[:3], out2[:3]), "Le padding a influencé les vraies phrases !"


def test_t19_compare_with_pytorch():
    """Checklist : comparaison à la bibliothèque de référence (torch.nn.Conv1d + ReLU)."""
    enc = PositionalDocumentContext(input_dim=8, num_filters=4, seed=12)
    X = np.random.default_rng(3).normal(size=(5, 8)).astype(np.float64)
    out_np = enc.forward(X)  # Sans masque : toutes les phrases sont valides

    conv_pt = nn.Conv1d(in_channels=8, out_channels=4, kernel_size=3, padding=1, dtype=torch.float64)
    with torch.no_grad():
        conv_pt.weight.copy_(torch.tensor(enc.W.transpose(2, 1, 0)))
        conv_pt.bias.copy_(torch.tensor(enc.b))

    X_pt = torch.tensor(X.T).unsqueeze(0)  # (1, 8, 5)
    ctx_pt = torch.relu(conv_pt(X_pt)).squeeze(0).detach().numpy().T  # (5, 4)

    assert np.allclose(out_np[:, 8:12], ctx_pt, atol=1e-6), "Écart trop grand vs PyTorch"


def test_t19_numerical_gradient():
    """Critère 3 : gradient numérique correct sur la convolution entre phrases."""
    enc = PositionalDocumentContext(input_dim=6, num_filters=3, seed=5)
    X = np.random.default_rng(4).normal(size=(5, 6)).astype(np.float64)
    mask = np.array([True, True, True, True, False])
    R = np.random.default_rng(5).normal(size=(5, 10)).astype(np.float64)

    def loss():
        return float(np.sum(enc.forward(X, mask=mask) * R))

    enc.forward(X, mask=mask)
    grads = enc.backward(R)

    eps = 1e-6
    max_rel_err = 0.0
    for P, G in [(X, grads["dX"]), (enc.W, grads["dW"]), (enc.b, grads["db"])]:
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps
            lp = loss()
            P[idx] = old - eps
            lm = loss()
            P[idx] = old
            num = (lp - lm) / (2 * eps)
            if abs(G[idx]) > 1e-8:
                rel_err = abs(num - G[idx]) / abs(G[idx])
                max_rel_err = max(max_rel_err, rel_err)

    assert max_rel_err < 1e-5, f"Erreur relative gradient numérique trop élevée : {max_rel_err}"


if __name__ == "__main__":
    test_t19_shape_and_positions()
    print("OK test_t19_shape_and_positions")
    test_t19_padding_does_not_affect_real_sentences()
    print("OK test_t19_padding_does_not_affect_real_sentences")
    test_t19_compare_with_pytorch()
    print("OK test_t19_compare_with_pytorch")
    test_t19_numerical_gradient()
    print("OK test_t19_numerical_gradient")
    print("\nTous les tests T19 sont valides !")
