# Model evaluation at ~72 h

Pour chaque essai, on retient la dernière observation à **t ≤ 78 h** dans les données déjà préparées, après la réduction à 50 points. On conserve les essais courts. Les 15 jeux de test sont ceux du manuscrit. La comparaison porte sur les mêmes essais aux deux échéances.

## Exécution

Depuis ce dossier, avec les dépendances du [projet](../../dependencies.txt) et dplyr ≥ 1.1.1, lancer les commandes suivantes.

```bash
Rscript 01_prepare_data.R
Rscript 02_static_rf.R
python3 03_static_nn.py
Rscript 04_results.R
Rscript 05_figure.R
```

Le script 01 prépare les fichiers `data_static_rf.Rdata` et `data_static_nn.csv`. Il recalcule la durée, la réponse et les 18 moyennes météo à partir des seules observations conservées. Il reprend les six fenêtres de l’article et la convention d’interpolation horaire du [notebook de préparation](../../02_scripts/00_data_preparation/data_preparation_2.ipynb).

Les scripts 02 et 03 peuvent ensuite tourner indépendamment. La forêt utilise tous les essais hors test, avec les hyperparamètres sélectionnés dans l’article. Le réseau utilise les partitions d’apprentissage, de validation et de test d’origine.

## Temps de calcul et lancement sur une autre machine

Les 15 temps `running_time` du modèle 12 dans [les résultats initiaux](../../02_scripts/03_static_nn/results/02_model_comparison/df_res) donnent 86 minutes au total, de 5,6 à 6,0 minutes par partition sur le CPU utilisé dans le notebook. Les 699 essais et les 12 000 époques sont conservés. Réserver environ 1 h 30 à 2 h sur un CPU comparable. Les petits lots de 32 essais limitent le gain possible sur GPU.

Pour chronométrer la première partition puis poursuivre, lancer successivement les deux commandes suivantes. Le script affiche le temps en minutes et saute les partitions déjà terminées.

```bash
python3 03_static_nn.py --sample 1
python3 03_static_nn.py
```

Pour exécuter uniquement le réseau sur le poste GPU, conserver la même arborescence du projet, avec le module `02_scripts/03_static_nn/functions/static_nn_module.py`, les trois fichiers `list_*_pmids.json` de `processed_data`, le script 03 et le fichier `data_static_nn.csv` produit à l’étape 01. Utiliser une installation de PyTorch compatible CUDA. On peut imposer le GPU avec la commande suivante.

```bash
python3 03_static_nn.py --device cuda
```

Les partitions vont de 1 à 15. L’option `--sample 2 3 4` permet d’en choisir plusieurs. Rapatrier les fichiers `results/static_nn_12_1.csv` à `results/static_nn_12_15.csv` sur la machine qui contient les prédictions historiques avant de lancer le script 04. Un tour interrompu redémarre à la première époque. Pour refaire un tour déjà terminé, déplacer son CSV hors de `results/`.

## Figure pour l’annexe

Une fois les CSV disponibles, `Rscript 05_figure.R` suffit pour recréer [le PDF](results/mae_comparison.pdf) et [le PNG à 300 dpi](results/mae_comparison.png). Le script vérifie les moyennes du tableau récapitulatif à partir des 15 jeux de test.

**Légende proposée** — Mean absolute error (MAE) of cumulative ammonia emissions at the last observation up to 78 h after application (~72 h) and at the original trial endpoint. Each point shows the mean MAE across 15 test sets. Within each test set, both endpoints were evaluated on the same 74 trials.

## Interprétation

- Les cinq modèles dynamiques utilisent les trajectoires de test enregistrées sur toute la durée initiale. Les RNN bidirectionnels peuvent donc utiliser de la météo postérieure au point évalué. Pour `rnn 9 - 2`, on interpole le cumul prédit au temps observé comme dans [results.ipynb](../../results.ipynb).
- Le [notebook de comparaison des réseaux statiques](../../02_scripts/03_static_nn/02_model_comparison.ipynb) sauvegarde les meilleurs poids de validation et évalue la dernière époque. Pour une comparaison à protocole constant, le script 04 utilise la prédiction de la dernière époque (`prediction_ecum`). Chaque CSV du réseau contient également la prédiction obtenue avec les meilleurs poids de validation (`prediction_best`) et l’époque correspondante.
- Pour les deux modèles statiques, l’écart de MAE tient à la fois au changement d’échéance et au réentraînement. Les cumuls originaux et tronqués sont identiques lorsque l’essai s’achève avant ou à 78 h.

Le script 04 écrit dans `results/` les prédictions appariées (`predictions.csv`), les indicateurs par partition (`metrics_by_sample.csv`) et leur moyenne sur les 15 jeux de test (`summary.csv`). Le tableau reprend les indicateurs du tableau A8 pour l’échéance courte. La colonne `difference` donne la MAE à ~72 h moins la MAE à l’échéance initiale, en kg N/ha. Une valeur négative indique une diminution de l’erreur.
