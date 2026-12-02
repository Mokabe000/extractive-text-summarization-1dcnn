# T19 : Contexte du document — Convolution 1D sur les phrases

## 1. Formulation Mathématique
Soit $X \in \mathbb{R}^{S \times D}$ la séquence des vecteurs de phrases d'un document (avec $D = 300$) et $m \in \{0, 1\}^S$ le masque des phrases réelles.

### Encodage de position normalisé
Pour les $N_{\text{réelles}} = \sum_{s=0}^{S-1} m_s$ premières phrases réelles (d'indice $r \in \{0, \dots, N_{\text{réelles}}-1\}$) :
$$p_r = \begin{cases} \dfrac{r}{N_{\text{réelles}} - 1} & \text{si } N_{\text{réelles}} > 1 \\ 0 & \text{sinon} \end{cases}$$
Ainsi, $p_0 = 0$ pour la première phrase et $p_{N_{\text{réelles}}-1} = 1$ pour la dernière phrase réelle.

### Convolution 1D centrée sur les phrases ($w = 3$)
Après masquage $X_{\text{clean}} = X \odot m$ et remplissage symétrique d'une ligne à gauche et à droite ($X_{\text{pad}}$) :
$$Z_t = b + \sum_{i=0}^{2} X_{\text{pad}}[t + i] \, W[i], \qquad C_t = m_t \cdot \max(0, Z_t)$$

### Vecteur de sortie enrichi
$$\text{out}_t = \big[ X_{\text{clean}, t} \; ; \; C_t \; ; \; p_t \big] \in \mathbb{R}^{D + K + 1}$$

## 2. Validation (Critères Trello)
- **Dimensions & positions** : Sortie $(S, D+K+1)$ vérifiée avec $p=0$ au début et $p=1$ à la fin des vraies phrases.
- **Isolation du remplissage** : Les phrases de padding sont annulées avant la convolution et n'ont aucun impact sur les scores des vraies phrases.
- **Bibliothèque de référence & Gradient numérique** : Écart inférieur à $10^{-6}$ face à `torch.nn.Conv1d` et erreur relative du gradient numérique $< 10^{-5}$.
