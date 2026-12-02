import numpy as np


class DocumentContextEncoder:
    """Encodeur de contexte document : applique des Conv1D sur la séquence de vecteurs de phrases
    en conservant la longueur de séquence (padding 'same').

    Prend en entrée les vecteurs de phrases (B, S, D_in) et produit des vecteurs enrichis (B, S, D_out)
    en capturant le contexte documentaire via des convolutions 1D sur la dimension des phrases.

    Interface:
        forward(X, mask=None) -> (B, S, D_out)
        backward(dout) -> dict gradients
    """

    def __init__(self, input_dim, output_dim=300, num_filters=100,
                 filter_sizes=(2, 3, 4), pad_id=0, seed=0):
        """
        Args:
            input_dim: dimension des vecteurs de phrases en entrée (ex: 300)
            output_dim: dimension de sortie souhaitée (ex: 300)
            num_filters: nombre de filtres par taille
            filter_sizes: tailles des filtres sur la dimension phrase (ex: 2, 3, 4 phrases)
            pad_id: non utilisé ici (masque passé explicitement)
            seed: graine aléatoire
        """
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.F = num_filters
        self.filter_sizes = tuple(filter_sizes)
        self.num_widths = len(filter_sizes)

        # Filtres convolutifs : (fs, input_dim, num_filters)
        self.W = {
            fs: rng.normal(0.0, np.sqrt(2.0 / (fs * input_dim)),
                           (fs, input_dim, num_filters))
            for fs in self.filter_sizes
        }
        self.b = {fs: np.zeros(num_filters) for fs in self.filter_sizes}

        # Projection finale pour atteindre output_dim exact
        conv_out_dim = num_filters * self.num_widths
        self.proj_W = rng.normal(0.0, np.sqrt(2.0 / conv_out_dim),
                                  (conv_out_dim, output_dim))
        self.proj_b = np.zeros(output_dim)

        # Gradients
        self.dW = {fs: np.zeros_like(self.W[fs]) for fs in self.filter_sizes}
        self.db = {fs: np.zeros_like(self.b[fs]) for fs in self.filter_sizes}
        self.dproj_W = np.zeros_like(self.proj_W)
        self.dproj_b = np.zeros_like(self.proj_b)

        self._cache = None

    def forward(self, X, mask=None):
        """
        X : (S, D_in) vecteurs de phrases (une séquence de phrases d'un document)
            ou (B, S, D_in) pour un batch de documents
        mask : (S,) ou (B, S) bool, True = vraie phrase, False = padding
        Retourne : (S, D_out) ou (B, S, D_out) avec D_out = output_dim
        """
        X = np.asarray(X, dtype=np.float64)

        # Gérer batch ou pas
        single = X.ndim == 2
        if single:
            X = X[None, ...]  # (1, S, D_in)

        B, S, D_in = X.shape
        assert D_in == self.input_dim, f"Expected input_dim={self.input_dim}, got {D_in}"

        if mask is None:
            mask = np.ones((B, S), dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim == 1:
            mask = mask[None, ...]

        self._cache = {"X": X, "mask": mask, "layers": {}}

        outs = []
        for fs in self.filter_sizes:
            # Padding 'same' : on padde la séquence pour garder la longueur S
            pad_left = fs - 1
            pad_right = 0
            X_pad = np.pad(X, ((0, 0), (pad_left, pad_right), (0, 0)), mode='constant')
            mask_pad = np.pad(mask, ((0, 0), (pad_left, pad_right)), mode='constant', constant_values=False)

            # Convolution 1D sur les phrases avec stride 1
            # Z = sum_{k=0}^{fs-1} X_pad[:, k:k+S] @ W[fs][k] + b[fs]
            # Z shape: (B, S, F)
            Z = self.b[fs] + sum(X_pad[:, k:k+S] @ self.W[fs][k] for k in range(fs))

            # Fenêtre valide = toutes les phrases de la fenêtre sont valides
            valid = np.logical_and.reduce([mask_pad[:, k:k+S] for k in range(fs)])  # (B, S)

            # ReLU + masquage
            A = np.where(valid[..., None], np.maximum(Z, 0.0), 0.0)

            outs.append(A)

            self._cache["layers"][fs] = (Z, valid, X_pad, mask_pad, pad_left)

        out_cat = np.concatenate(outs, axis=2)  # (B, S, conv_out_dim)

        # Projection finale vers output_dim
        out_proj = out_cat @ self.proj_W + self.proj_b  # (B, S, output_dim)

        # Stocker pour backward
        self._cache["out_cat"] = out_cat

        if single:
            return out_proj[0]  # (S, output_dim)
        return out_proj

    def backward(self, dout):
        """
        dout : (S, D_out) ou (B, S, D_out)
        Retourne dict gradients et remplit self.dW, self.db, self.dproj_W, self.dproj_b
        """
        c = self._cache
        if c is None:
            raise RuntimeError("forward() doit être appelé avant backward()")

        X = c["X"]
        mask = c["mask"]
        out_cat = c["out_cat"]  # (B, S, conv_out_dim)
        B, S, D_in = X.shape

        single = dout.ndim == 2
        if single:
            dout = dout[None, ...]  # (1, S, D_out)

        B2, S2, D_out = dout.shape
        assert B == B2 and S == S2, "Shape mismatch in backward"

        # Initialiser gradients
        self.dW = {fs: np.zeros_like(self.W[fs]) for fs in self.filter_sizes}
        self.db = {fs: np.zeros_like(self.b[fs]) for fs in self.filter_sizes}
        self.dproj_W = np.zeros_like(self.proj_W)
        self.dproj_b = np.zeros_like(self.proj_b)
        grads_W = {fs: np.zeros_like(self.W[fs]) for fs in self.filter_sizes}
        grads_b = {fs: np.zeros_like(self.b[fs]) for fs in self.filter_sizes}

        # Gradient par rapport à la projection
        self.dproj_W = np.einsum("bsd,bso->do", out_cat, dout)
        self.dproj_b = dout.sum(axis=(0, 1))

        # Gradient par rapport à out_cat
        dout_cat = dout @ self.proj_W.T  # (B, S, conv_out_dim)

        dX = np.zeros_like(X)

        for j, fs in enumerate(self.filter_sizes):
            Z, valid, X_pad, mask_pad, pad_left = c["layers"][fs]
            # Gradient pour ce filtre : slice correspondant dans dout_cat
            d = dout_cat[:, :, j * self.F:(j + 1) * self.F]  # (B, S, F)

            # Gradient à travers ReLU + masque
            gate = (Z > 0) & valid[..., None]  # (B, S, F)
            dZ = d * gate  # (B, S, F)

            # Biais
            self.db[fs] = dZ.sum(axis=(0, 1))
            grads_b[fs] = self.db[fs].copy()

            # Filtres et dX_pad
            # Accumuler le gradient dans dX_pad (shape: B, S + fs - 1, D_in)
            dX_pad = np.zeros((B, S + fs - 1, D_in))
            for k in range(fs):
                # dW[fs][k] : (D_in, F) = sum_{b,s} X_pad[b, s+k] * dZ[b, s]
                self.dW[fs][k] = np.einsum("bsd,bsf->df", X_pad[:, k:k+S], dZ)
                grads_W[fs][k] = self.dW[fs][k].copy()

                # dX_pad[:, k:k+S] += dZ @ W[fs][k].T
                dX_pad[:, k:k+S] += dZ @ self.W[fs][k].T

            # Extraire le gradient pour X original (sans padding)
            # X correspond à X_pad[:, pad_left:pad_left+S] = X_pad[:, fs-1:fs-1+S]
            dX += dX_pad[:, fs-1:fs-1+S]

        # IMPORTANT: Masquer le gradient d'entrée pour les phrases de padding
        dX = np.where(mask[..., None], dX, 0.0)

        if single:
            return {"dX": dX[0], "W": grads_W, "b": grads_b, "proj_W": self.dproj_W, "proj_b": self.dproj_b}
        return {"dX": dX, "W": grads_W, "b": grads_b, "proj_W": self.dproj_W, "proj_b": self.dproj_b}

    def params(self):
        """Retourne liste de tuples (param, grad) pour l'optimiseur."""
        params = []
        for fs in self.filter_sizes:
            params.append((self.W[fs], self.dW[fs]))
            params.append((self.b[fs], self.db[fs]))
        params.append((self.proj_W, self.dproj_W))
        params.append((self.proj_b, self.dproj_b))
        return params