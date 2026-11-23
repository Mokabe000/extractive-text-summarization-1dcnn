# T15 : Convolution 1D (Avant et Arrière) - From Scratch

## Équations Mathématiques du Module

### 1. Passe Avant (Forward)
Pour une séquence d'entrée $X$ de dimensions $(L, C_{in})$ et un filtre $W$ de dimensions $(w, C_{in}, K)$, la convolution pour chaque pas de temps $t$ et chaque filtre $k$ est définie par :
$$\text{out}_{t, k} = b_k + \sum_{i=0}^{w-1} \sum_{c=0}^{C_{in}-1} W_{i, c, k} \cdot X_{t+i, c}$$

### 2. Passe Arrière (Backward)
À partir du gradient amont $\frac{\partial L}{\partial \text{out}}$ (noté `dout`), les gradients par rapport aux paramètres et à l'entrée sont calculés comme suit :

- **Gradient du biais ($db$)** :
  $$db_k = \sum_{t=0}^{L_{out}-1} \text{dout}_{t, k}$$

- **Gradient des poids ($dW$)** :
  $$dW_{i, c, k} = \sum_{t=0}^{L_{out}-1} \text{windows}_{t, i, c} \cdot \text{dout}_{t, k}$$

- **Gradient de l'entrée ($dx$)** : Accorché par accumulation sur chaque fenêtre temporelle :
  $$dx_{t+i, c} += \sum_{k=0}^{K-1} W_{i, c, k} \cdot \text{dout}_{t, k}$$

## Résultats des Tests de Validation
L'implémentation vectorisée (utilisant `np.lib.stride_tricks.sliding_window_view`) a été comparée à la couche de référence `torch.nn.Conv1d` :
- **Gradient de l'entrée (dx)** : Erreur maximale de $3.40 \times 10^{-7}$ -> **Validé**
- **Gradient des filtres (dW)** : Erreur maximale de $3.67 \times 10^{-7}$ -> **Validé**
- **Gradient du biais (db)** : Erreur maximale de $1.17 \times 10^{-7}$ -> **Validé**
