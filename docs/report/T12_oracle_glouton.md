# T12 : Étiquettes extractives - Oracle Glouton

## Description du livrable
Ce module implémente une méthode de sélection gloutonne (From Scratch) pour fabriquer des étiquettes binaires de phrases (1 = à garder, 0 = sinon). En l'absence d'étiquettes de phrases dans le jeu de données d'origine, cet Oracle sert de superviseur ("professeur") pour l'entraînement du réseau CNN 1D.

## Algorithme et Choix Techniques
- **Calcul ROUGE** : Utilisation de la bibliothèque `rouge-score` pour extraire les métriques ROUGE-1 et ROUGE-2. La fonction prend la moyenne arithmétique de la F-mesure de ces deux scores.
- **Sélection Gloutonne** : À chaque itération, l'algorithme évalue toutes les phrases candidates restantes et sélectionne celle qui maximise le score global combiné.
- **Contraintes Trello respectées** : 
  - Limite stricte de **3 phrases maximum** par résumé.
  - Arrêt précoce dès qu'aucune phrase candidate n'améliore le score ROUGE global.
  - Garantie de sécurité d'obtenir au moins **1 phrase positive** par document.

## Résultats de la Validation (Simulation)
- **ROUGE Moyen Oracle** : 0.5180
- **ROUGE Moyen Lead-3** : 0.3751
- **Vérification (Oracle >= Lead-3)** : Conforme (Gain net de +0.1429).
- **Proportion de phrases positives** : 50.0% sur le jeu de simulation.
- **Paramètre `pos_weight` suggéré pour la T10** : 1.0 (Calculé via $\frac{\text{phrases négatives}}{\text{phrases positives}}$).

## Fichiers inclus
- `t12_oracle_glouton.py` : Script principal documenté avec docstrings au format Google Style.
- `t12_output_labels.json` : Fichier structuré contenant les étiquettes binaires générées.
