# Validation en laissant un institut de côté

Les quatre scripts utilisent les données déjà préparées dans `02_scripts/00_data_preparation/processed_data`, avec l’imputation du pH d’origine. La validation porte sur les quatre modèles retenus pour la réponse au commentaire général 9 du relecteur 2.

## Aperçu rapide (15 minutes maximum)

Depuis ce dossier, avec les mêmes dépendances que pour la validation complète, lancer une seule commande.

```bash
python run_test.py
```

Le script prépare les partitions et lance les quatre modèles institut par institut, en commençant par les plus petits jeux de test. Il utilise 10 époques pour le réseau statique, 2 pour le RNN et 20 arbres par forêt. Pour les réseaux, il tire 64 essais d’apprentissage et 12 essais de validation dans les groupes prévus. Tous les essais de l’institut testé sont conservés.

Le dossier de chaque lancement est affiché dans le terminal. La figure `test/AAAAMMJJ_HHMMSS/results/mae_by_institute.pdf` est mise à jour après chaque institut terminé par les quatre modèles. Le délai de 15 minutes couvre toute la commande, y compris les forêts et les figures. Si le temps expire, la dernière figure complète reste disponible dès qu’un institut a été traité.

Ce mode sert à vérifier le déroulement du calcul et la mise en page. Les erreurs dépendent de l’entraînement abrégé et des instituts déjà traités. Le tableau de test omet la comparaison avec les 15 partitions de l’étude initiale. La procédure complète ci-dessous utilise ses propres dossiers de résultats et de checkpoints.

## Lancement

Exécuter les commandes depuis ce dossier. Les dépendances sont indiquées dans [dependencies.txt](../../dependencies.txt). Sur le poste GPU, utiliser une installation de PyTorch compatible avec CUDA. Le script affiche le périphérique choisi au démarrage. Il utilise le premier GPU disponible ou le CPU.

```bash
python 01_prepare_samples.py
Rscript 02_random_forests.R
python 03_neural_networks.py
Rscript 04_results.R
```

Le premier script crée `samples.csv` et affiche les effectifs par institut et par groupe. Les scripts 02 et 03 peuvent ensuite tourner sur deux machines avec le même `samples.csv`. Rassembler leurs fichiers dans le même dossier `results/` avant de lancer le script 04. Ce dernier lit aussi les prédictions des 15 partitions initiales dans les dossiers de résultats de `02_scripts`.

Pour répartir les entraînements, on peut préciser les codes des instituts et le réseau à entraîner. Par exemple, pour l’institut 214 :

```bash
Rscript 02_random_forests.R 214
python 03_neural_networks.py --model static_nn_12 --inst 214
python 03_neural_networks.py --model rnn_9_data_a --inst 214
```

Le script Python saute les couples modèle–institut dont le CSV de prédictions existe déjà. Un entraînement interrompu reprend au début du tour en cours. Les meilleurs poids et l’historique de validation par époque sont enregistrés dans `checkpoints/`. Le script R recalcule les deux forêts pour les instituts demandés.

## Protocole

Chaque institut fournit à son tour tous les essais de test. Parmi les essais des 12 autres instituts, 15 % sont tirés au hasard pour la validation des réseaux, avec une répartition proportionnelle aux effectifs par institut. Le tirage porte sur les essais (`pmid`), avant augmentation. Les deux réseaux utilisent le même tirage et le checkpoint de MAE minimale sur la validation.

| Modèle | Apprentissage et sélection |
| --- | --- |
| static nn 12 | 12 000 époques. MAE du cumul final en validation. |
| rnn 9 - data a. | 2 000 époques. MAE des émissions par intervalle sur les séquences originales et augmentées en validation. En test, on cumule les prédictions sur les séquences d’origine. |
| static rf | 500 arbres, `mtry = 15`, `nodesize = 4`, tirage sans remise. |
| dynamic rf - 2 | 500 arbres, `mtry = 3`, `nodesize = 5`. Prédiction récursive à 2 h et interpolation aux temps observés. |

Les forêts utilisent tous les essais des 12 instituts restants. Pour la forêt dynamique, le [notebook de sélection](../../02_scripts/02_random_forest/random_forest.ipynb) retient `mtry = 3` pour le pas de 2 h. Le tableau A3 du manuscrit indique 2.

Les hyperparamètres sont ceux retenus dans l’étude initiale. La préparation conserve l’imputation du pH par institut et par origine du lisier, y compris pour l’institut testé. Cette analyse évalue ainsi le transfert des modèles avec les covariables déjà préparées.

## Résultats

Le script 04 compare les quatre modèles au dernier temps observé de chaque essai. Les MAE sont exprimées en kg N/ha.

- `results/final_predictions.csv` contient une ligne par essai et par modèle, avec le cumul observé, le cumul prédit et l’erreur absolue.
- `results/mae_by_institute.csv` donne les MAE par institut, avec les effectifs. La figure est disponible en [PDF](results/mae_by_institute.pdf) et en [PNG à 300 dpi](results/mae_by_institute.png). Pour la régénérer à partir des prédictions enregistrées, lancer `Rscript 04_results.R` depuis ce dossier.
- Les boxplots ([PDF](results/mae_boxplots.pdf) et [PNG à 300 dpi](results/mae_boxplots.png)) présentent la distribution des 13 MAE par modèle. Chaque point correspond à un institut, quel que soit son nombre d’essais. La ligne centrale indique la médiane et la boîte couvre les deux quartiles centraux. Les moustaches vont jusqu’aux valeurs observées les plus éloignées situées à moins de 1,5 fois l’écart interquartile des bords de la boîte.
- `results/summary.csv` compare la moyenne des MAE des 15 jeux de test initiaux, la MAE donnant le même poids à chacun des 699 essais et la moyenne donnant le même poids à chacun des 13 instituts.
