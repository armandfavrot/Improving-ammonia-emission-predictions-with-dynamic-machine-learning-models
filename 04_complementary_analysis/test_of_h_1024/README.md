# Taille de la couche cachée des RNN — extension à h = 1024

Le [notebook de sélection](../../02_scripts/04_rnn/04_hidden_size_choice.ipynb) couvre déjà les tailles 16, 64, 128, 256 et 512. Le script Python ajoute **30 entraînements** à 1 024 unités, soit les deux architectures de référence sur les 15 partitions initiales. Le script R reconstitue la figure A1 avec les six tailles.

## Lancer les entraînements sur GPU

Depuis ce dossier, avec pandas et une version de PyTorch compatible CUDA installés sur le poste GPU, exécuter :

```bash
python3 01_train_h_1024.py --device cuda
```

Pour commencer par une seule partition de `rnn 7`, lancer la commande suivante. Cette partition suit le protocole complet de 2 000 époques.

```bash
python3 01_train_h_1024.py --device cuda --model 7 --sample 0
```

Le script affiche la meilleure MAE toutes les 100 époques, puis la durée du calcul en minutes. L’option `--sample` accepte plusieurs numéros de 0 à 14. L’option `--model` accepte 7 ou 8. En relançant la commande générale, chaque couple modèle–partition dont le CSV est déjà présent dans `results/` est ignoré. Une partition interrompue en cours d’apprentissage repart à la première époque.

Si le poste GPU utilise une copie partielle du projet, conserver les chemins suivants depuis la racine :

- `04_complementary_analysis/test_of_h_1024/01_train_h_1024.py`
- `02_scripts/04_rnn/functions/functions.py` et `rnn_module.py`
- `02_scripts/00_data_preparation/processed_data/` avec `data_rnn_1.csv`, `data_rnn_2.csv`, `list_train_pmids.json` et `list_eval_pmids.json`

Pour chaque entraînement, `checkpoints/` reçoit les meilleurs poids de validation (`.pth`) et les MAE d’apprentissage et de validation par époque (`.csv`). Pour créer la figure sur un autre ordinateur, rapatrier uniquement les 30 petits CSV du dossier `results/` dans le même dossier de l’autre ordinateur.

## Protocole

Les deux réseaux sont unidirectionnels à une couche récurrente avec activation ReLU, sans couche dense intermédiaire. Ils prédisent les émissions cumulées aux temps observés, sur les données d’origine. La correspondance suit le [tableau des architectures](../../02_scripts/04_rnn/results/rnn_models.csv).

| Modèle de l’article | Embeddings | Fichier | Indice dans la grille à 1 024 |
| --- | --- | --- | ---: |
| rnn 7 | Avec | `data_rnn_2.csv` | 11 |
| rnn 8 | Sans | `data_rnn_1.csv` | 12 |

Comme dans le notebook, on utilise Adam, un taux d’apprentissage de 0,0001, des lots de 32 essais et une graine de 1 pour PyTorch et le mélange des séquences. La perte d’apprentissage est la MSE sur les temps d’observation du lot. À chaque époque, on calcule la MAE sur tous les temps observés du jeu de validation. On retient son minimum sur les 2 000 époques pour chaque partition. Les jeux de test restent réservés à l’évaluation finale de l’article.

## Générer la figure A1 et les tableaux

Dans ce dossier, sur le poste contenant les [résultats initiaux](../../02_scripts/04_rnn/results/04_hidden_size_choice/df_res), lancer la commande suivante avec R, dplyr ≥ 1.1.0 et ggplot2.

```bash
Rscript 02_results.R
```

Le script vérifie que chaque combinaison de taille, d’architecture et de partition apparaît exactement une fois. Il dépose les sorties dans `results/` :

- `figure_choice_of_h.pdf` et `figure_choice_of_h.png` (300 dpi) donnent la figure A1 révisée.
- `all_hidden_sizes.csv` rassemble les 150 résultats existants et les 30 nouveaux.
- `summary.csv` donne la moyenne et la médiane des 15 MAE minimales, ainsi que le temps moyen d’entraînement en minutes. Les durées dépendent du matériel utilisé.
- `paired_differences.csv` compare 512 et 1 024 sur chaque partition. Une différence négative favorise 1 024.
- `comparison_512_1024.csv` donne l’écart moyen par architecture et le nombre de partitions sur lesquelles 1 024 obtient une MAE plus faible.

Le critère de sélection est la moyenne des 15 MAE minimales, calculée séparément pour chaque architecture. L’analyse étend la grille des deux réseaux de référence et conserve les prédictions historiques de la comparaison principale.

**Proposition de légende pour la figure A1**

Effect of hidden size on the validation performance of two unidirectional RNNs predicting cumulative ammonia emissions, with embeddings (rnn 7) and without embeddings (rnn 8). For each hidden size and validation set, we retained the lowest mean absolute error (MAE) across 2,000 training epochs. Each boxplot summarizes the 15 validation minima. Horizontal lines indicate medians and black diamonds indicate the means used for hidden-size selection.
