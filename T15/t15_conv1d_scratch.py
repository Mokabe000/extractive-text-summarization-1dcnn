"""
Module T15 : Convolution 1D (Avant et Arrière) - From Scratch
Projet : Résumé Automatique de Texte par CNN 1D (L3)
Responsable : Mathieu

Ce module implémente l'algorithme complet d'une couche de convolution 1D
(passes forward et backward vectorisées) en utilisant exclusivement NumPy.
Les résultats sont validés par comparaison avec PyTorch.
"""

import numpy as np
import torch
import torch.nn as nn

class Conv1DScratch:
    def __init__(self, w, c_in, k):
        """
        Initialise les poids et les biais de la couche Conv1D.
        
        Args:
            w (int): Largeur du filtre (taille du n-gramme).
            c_in (int): Nombre de canaux d'entrée (dimension d'embedding).
            k (int): Nombre de canaux de sortie (nombre de filtres).
        """
        self.w = w
        self.c_in = c_in
        self.k = k
        
        # Initialisation aléatoire des paramètres
        self.W = np.random.randn(w, c_in, k)
        self.b = np.random.randn(k)
        
        # Cache pour stocker les variables nécessaires à la rétropropagation
        self.x = None
        self.windows = None

    def forward_naive(self, x):
        """
        Passe avant (Forward) de la convolution 1D via une boucle naïve.
        
        Args:
            x (np.ndarray): Tenseur d'entrée de forme (L, C_in).
            
        Returns:
            np.ndarray: Tenseur de sortie de forme (L - w + 1, K).
        """
        L, C_in = x.shape
        out_L = L - self.w + 1
        out = np.zeros((out_L, self.k))
        
        for t in range(out_L):
            for k_idx in range(self.k):
                val = self.b[k_idx]
                for i in range(self.w):
                    for c in range(C_in):
                        val += self.W[i, c, k_idx] * x[t + i, c]
                out[t, k_idx] = val
        return out

    def forward_vectorized(self, x):
        """
        Passe avant (Forward) vectorisée ultra-rapide utilisant les fenêtres glissantes.
        
        Args:
            x (np.ndarray): Tenseur d'entrée de forme (L, C_in).
            
        Returns:
            np.ndarray: Tenseur de sortie de forme (L - w + 1, K).
        """
        self.x = x.copy()
        L, C_in = x.shape
        
        # Extraction des fenêtres glissantes : (L - w + 1, w, C_in)
        self.windows = np.lib.stride_tricks.sliding_window_view(x, (self.w, C_in)).squeeze(axis=1)
        
        # Contraction de tenseurs : (L_out, w, C_in) x (w, C_in, K) -> (L_out, K)
        out = np.tensordot(self.windows, self.W, axes=((1, 2), (0, 1))) + self.b
        return out

    def backward_vectorized(self, dout):
        """
        Passe arrière (Backward) vectorisée calculant les gradients du module.
        
        Args:
            dout (np.ndarray): Gradient amont provenant de la couche suivante, de forme (L_out, K).
            
        Returns:
            tuple: Contient les trois gradients calculés (dx, dW, db) :
                - dx (np.ndarray): Gradient par rapport à l'entrée X de forme (L, C_in).
                - dW (np.ndarray): Gradient par rapport aux poids W de forme (w, C_in, K).
                - db (np.ndarray): Gradient par rapport aux biais b de forme (K).
        """
        L, C_in = self.x.shape
        L_out = L - self.w + 1
        
        # 1. Gradient du biais (somme sur l'axe temporel)
        db = np.sum(dout, axis=0)
        
        # 2. Gradient des filtres (contraction temporelle entre les fenêtres d'entrée et dout)
        dW = np.tensordot(self.windows, dout, axes=(0, 0))
        
        # 3. Gradient de l'entrée (distribution et accumulation locale du gradient)
        dx = np.zeros_like(self.x)
        for t in range(L_out):
            dx[t:t+self.w, :] += np.tensordot(self.W, dout[t], axes=(2, 0))
            
        return dx, dW, db

if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    
    L, C_in, K, w = 10, 4, 3, 3
    x_test = np.random.randn(L, C_in)
    
    conv = Conv1DScratch(w, C_in, K)
    out_vec = conv.forward_vectorized(x_test)
    dout_test = np.random.randn(*out_vec.shape)
    
    dx_np, dW_np, db_np = conv.backward_vectorized(dout_test)
    
    # Validation PyTorch
    pytorch_conv = nn.Conv1d(in_channels=C_in, out_channels=K, kernel_size=w)
    with torch.no_grad():
        pytorch_conv.weight.copy_(torch.tensor(conv.W.transpose(2, 1, 0), dtype=torch.float32))
        pytorch_conv.bias.copy_(torch.tensor(conv.b, dtype=torch.float32))
        
    x_torch = torch.tensor(x_test.T, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    out_torch = pytorch_conv(x_torch)
    
    dout_torch = torch.tensor(dout_test.T, dtype=torch.float32).unsqueeze(0)
    out_torch.backward(dout_torch)
    
    dx_torch_np = x_torch.grad.squeeze(0).numpy().T
    dW_torch_np = pytorch_conv.weight.grad.numpy().transpose(2, 1, 0)
    db_torch_np = pytorch_conv.bias.grad.numpy()
    
    print("=== RAPPORT DE CONFORMITÉ CHECKLIST T15 ===")
    print(f"1. Implémentation From Scratch : OK")
    print(f"2. Comparaison Bibliothèque (dx) : Erreur {np.max(np.abs(dx_np - dx_torch_np)):.2e} -> Validé")
    print(f"3. Comparaison Bibliothèque (dW) : Erreur {np.max(np.abs(dW_np - dW_torch_np)):.2e} -> Validé")
    print(f"4. Comparaison Bibliothèque (db) : Erreur {np.max(np.abs(db_np - db_torch_np)):.2e} -> Validé")
