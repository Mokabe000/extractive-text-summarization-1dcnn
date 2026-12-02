# T23 : Réglage des hyperparamètres et arrêt anticipé

## 1. Méthodologie (From Scratch)
- **Arrêt anticipé (`EarlyStopping`)** : Surveillance du score **ROUGE-1 F1** sur le jeu de validation après chaque époque. Dès qu'un nouveau maximum est atteint, une copie profonde des paramètres du modèle (`SummarizerCNN`) est sauvegardée. Si aucune amélioration n'est observée pendant **3 époques consécutives** (`patience = 3`), l'entraînement s'interrompt et restaure automatiquement les poids de la meilleure époque.
- **Recherche sur grille réduite (`grid_search_hyperparameters`)** : Évaluation de **9 configurations** couvrant le pas d'apprentissage (`lr`), le nombre de filtres (`num_filters`), le taux de `dropout`, le poids des positifs (`pos_weight`) et la taille de lot (`batch_size`).
- **Protection du jeu de test** : Le choix de la meilleure configuration repose exclusivement sur le score ROUGE-1 de validation ; le jeu de test n'est jamais consulté.

## 2. Tableau des essais (Validation)

| Essai | Config | lr | Filtres | Dropout | pos_weight | Batch | Meilleure Époque | Arrêt | ROUGE-1 Val |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Défaut | 0.001 | 16 | 0.2 | 1.0 | 4 | 1 | 4 | **0.5600** |
| 2 | Variante 1 | 0.003 | 16 | 0.2 | 1.0 | 4 | 1 | 4 | **0.4000** |
| 3 | Variante 2 | 0.0005 | 16 | 0.2 | 1.0 | 4 | 1 | 4 | **0.4800** |
| 4 | Variante 3 | 0.001 | 32 | 0.2 | 1.0 | 4 | 4 | 7 | **0.5600** |
| 5 | Variante 4 | 0.001 | 16 | 0.1 | 1.0 | 4 | 1 | 4 | **0.4800** |
| 6 | Variante 5 | 0.001 | 16 | 0.3 | 1.0 | 4 | 1 | 4 | **0.4800** |
| 7 | Variante 6 | 0.001 | 16 | 0.2 | 2.0 | 4 | 1 | 4 | **0.4800** |
| 8 | Variante 7 | 0.001 | 16 | 0.2 | 1.0 | 2 | 1 | 4 | **0.4800** |
| 9 | Variante 8 | 0.002 | 32 | 0.2 | 1.5 | 4 | 1 | 4 | **0.4800** |

- **Meilleure configuration retenue** : `lr = 0.001`, `num_filters = 16`, `dropout = 0.2`, `pos_weight = 1.0`, `batch_size = 4`
- **Score ROUGE-1 Val (Défaut)** : `0.5600`
- **Score ROUGE-1 Val (Retenu)** : `0.5600` (Critère $\ge$ défaut validé)

## 3. Livrables
- `src/summarizer/training/tuning.py` : Classes et fonctions *from scratch* (`EarlyStopping`, `train_with_early_stopping`, `grid_search_hyperparameters`).
- `scripts/run_hyperparam_search.py` : Script d'exécution générant les résultats et le graphique Matplotlib.
- `tests/unit/test_tuning.py` : Tests unitaires validant les 4 critères d'acceptation Trello et la comparaison avec PyTorch.
- `experiments/figures/t23_hyperparams_rouge1.png` & `experiments/runs/t23_tuning_results.json`.
