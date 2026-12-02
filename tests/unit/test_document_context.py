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