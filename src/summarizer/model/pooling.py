"""
Module T16 : ReLU et Max-pooling sur la durée (avant et arrière)
Projet : Résumé Automatique de Texte par CNN 1D (L3)
Responsable : Mathieu

Ce module implémente 'from scratch' l'activation ReLU et la couche de 
Max-over-time pooling avec gestion de masquage pour le padding.
"""

import numpy as np
import torch

class ReLUScratch:
    def __init__(self):
        """Initialise la couche d'activation ReLU."""
        self.x = None

    def forward(self, x):
        """
        Calcule la passe avant de la fonction ReLU : max(0, x).
        """
        self.x = x
        return np.maximum(0, x)

    def backward(self, dout):
        """
        Calcule la rétropropagation de la fonction ReLU.
        Le gradient vaut dout là où x > 0, et 0 ailleurs.
        """
        return dout * (self.x > 0)


class MaxOverTimePoolingScratch:
    def __init__(self):
        """Initialise la couche de Max-over-time Pooling."""
        self.x_masked = None
        self.argmax_indices = None
        self.input_shape = None

    def forward(self, x, mask=None):
        """
        Passe avant du Max-over-time pooling.
        
        Args:
            x (np.ndarray): Tenseur d'entrée issu de ReLU de forme (L_out, K).
            mask (np.ndarray): Masque binaire de forme (L_out, 1) où 1 indique 
                               une vraie position et 0 une position de remplissage.
                               
        Returns:
            np.ndarray: Vecteur condensé de la phrase de taille (K,).
        """
        self.input_shape = x.shape
        L_out, K = x.shape
        
        # Copie locale pour appliquer le masquage sans modifier l'entrée
        x_proc = x.copy()
        
        if mask is not None:
            # Remplacement des valeurs de rembourrage par une valeur très basse (-10^9)
            # pour éviter qu'elles ne soient élues comme maximum
            x_proc[mask.squeeze() == 0, :] = -1e9
            
        self.x_masked = x_proc
        
        # Recherche des indices maximaux sur l'axe temporel (axe 0)
        self.argmax_indices = np.argmax(x_proc, axis=0)
        
        # Extraction des valeurs maximales
        out = x_proc[self.argmax_indices, np.arange(K)]
        return out

    def backward(self, dout):
        """
        Passe arrière du Max-over-time pooling.
        Le gradient amont se déverse uniquement aux positions des argmax détectés.
        
        Args:
            dout (np.ndarray): Gradient amont de forme (K,).
            
        Returns:
            np.ndarray: Gradient par rapport à l'entrée de forme (L_out, K).
        """
        dx = np.zeros(self.input_shape)
        K = self.input_shape[1]
        
        # Accumulation du gradient uniquement aux indices optimaux
        dx[self.argmax_indices, np.arange(K)] = dout
        return dx


# --- SCRIPT DE VÉRIFICATION ET VALIDATION STRICT ---
if __name__ == "__main__":
    np.random.seed(42)
    
    # 1. Génération des données de test (Longueur=6, Filtres=3)
    L_out, K = 6, 3
    x_init = np.random.randn(L_out, K)
    
    # Masque simulé : les 2 dernières positions temporelles correspondent à du padding (remplissage)
    mask_test = np.array([[1], [1], [1], [1], [0], [0]])
    
    # Forcer artificiellement de grosses valeurs dans la zone de padding pour vérifier le masque
    x_init[4, :] = 50.0 
    x_init[5, :] = 50.0
    
    # Instanciation de nos composants
    relu_layer = ReLUScratch()
    pool_layer = MaxOverTimePoolingScratch()
    
    # Évaluation de la passe avant
    x_relu = relu_layer.forward(x_init)
    v_k = pool_layer.forward(x_relu, mask=mask_test)
    
    # Évaluation de la passe arrière avec un gradient amont unitaire
    dout_test = np.ones(K)
    dpool = pool_layer.backward(dout_test)
    drelu = relu_layer.backward(dpool)
    
    # --- ANALYSE DE LA CONFORMITÉ DES CRITÈRES ---
    print("=== RAPPORT DE VÉRIFICATION TECHNIQUE T16 ===")
    
    # Critère 2 : Vérification du masquage
    positions_remplissage_choisies = any(idx >= 4 for idx in pool_layer.argmax_indices)
    print(f"Indices argmax retenus par filtre : {pool_layer.argmax_indices}")
    print(f"Critère Remplissage (Ignorer positions 4 et 5) : {'REUSSI' if not positions_remplissage_choisies else 'ECHEC'}")
    
    # Critère 3 : Conservation du gradient
    somme_entree_gradient = np.sum(dout_test)
    somme_sortie_gradient = np.sum(drelu)
    print(f"Conservation de la somme des gradients : {'REUSSI' if np.isclose(somme_entree_gradient, somme_sortie_gradient) else 'ECHEC'}")
    
    # Critère 1 : Validation face à PyTorch (Sur la zone valide non-masquée)
    x_valid = x_init[:4, :] # On tronque la zone padding pour comparer fidèlement avec PyTorch classique
    
    x_torch = torch.tensor(x_valid, dtype=torch.float32, requires_grad=True)
    out_torch_relu = torch.relu(x_torch)
    out_torch_pool, _ = torch.max(out_torch_relu, dim=0)
    
    out_torch_pool.backward(torch.tensor(dout_test, dtype=torch.float32))
    
    # Comparaison de notre version (sans la zone masquée) face à PyTorch
    v_k_no_pad = pool_layer.forward(relu_layer.forward(x_valid))
    diff_forward = np.max(np.abs(v_k_no_pad - out_torch_pool.detach().numpy()))
    diff_backward = np.max(np.abs(relu_layer.backward(pool_layer.backward(dout_test))[:4, :] - x_torch.grad.numpy()))
    
    print(f"Écart Forward face à PyTorch : {diff_forward:.2e} (Tolérance 1e-6)")
    print(f"Écart Backward face à PyTorch : {diff_backward:.2e} (Tolérance 1e-6)")
    print(f"Validation PyTorch globale : {'REUSSI' if (diff_forward < 1e-6 and diff_backward < 1e-6) else 'ECHEC'}")
