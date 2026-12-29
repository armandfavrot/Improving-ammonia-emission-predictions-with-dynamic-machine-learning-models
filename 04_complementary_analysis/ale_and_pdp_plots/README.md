# Effet des covariables sur les émissions cumulées de NH₃

Cette analyse répond au deuxième commentaire général du premier relecteur. Elle compare les réponses de **dynamic rf - 2** et **rnn 9 - data a.** sur les 699 essais de l’étude. Pour chaque essai, on explique le cumul prédit à la dernière observation, en kg N/ha. La durée varie donc d’un essai à l’autre. Chaque essai compte une fois dans les moyennes.

- Les [courbes ALE](results/ale.pdf) montrent comment le cumul prédit varie avec une variable continue. L’axe vertical représente un effet centré sur zéro.
- Les [graphiques de dépendance partielle (PDP)](results/pdp.pdf) donnent le cumul moyen prédit pour chaque pratique d’épandage et chaque origine du lisier.

## Relancer l’analyse

Depuis la racine du projet, dans un environnement Python avec `numpy`, `pandas`, `torch` et `matplotlib`, exécuter la commande suivante. Le script appelle `Rscript`, qui doit être accessible dans le terminal, avec le paquet R `randomForest` installé. Les versions utilisées dans le projet figurent dans [dependencies.txt](../../dependencies.txt).

```bash
python 04_complementary_analysis/ale_and_pdp_plots/ale_and_pdp.py
```

Le script recharge les deux modèles entraînés pour l’analyse des scénarios du manuscrit. Chaque exécution régénère les CSV et les PDF du dossier [results](results).

**Après un clonage**, vérifier la présence de `02_scripts/02_random_forest/results/dynamic_random_forest_model.rds`. Git ignore ce fichier. Pour le recréer, exécuter la cellule d’entraînement de la section « Predictions on scenarios » de la forêt dynamique dans [random_forest.ipynb](../../02_scripts/02_random_forest/random_forest.ipynb). Elle sélectionne les données à 2 h, ajuste la forêt avec `mtry = 3` et l’enregistre avec `saveRDS`.

## Calcul du cumul final

[ale_and_pdp.py](ale_and_pdp.py) identifie chaque essai par son `pmid` et prend le dernier temps observé (`end_time`) comme échéance commune aux deux modèles. Il prépare les modifications à appliquer à chaque essai et transmet les entrées à R par un fichier CSV temporaire.

- [predict_rf.R](predict_rf.R) utilise les profils interpolés à 2 h de [data_random_forest_dynamique.Rdata](../../02_scripts/00_data_preparation/processed_data/data_random_forest_dynamique.Rdata). Le cumul initial vaut zéro. À chaque pas, la forêt reçoit le cumul prédit au pas précédent. Lorsque l’essai se termine entre deux pas, on interpole linéairement les deux cumuls prédits qui encadrent la dernière observation.
- [predict_rnn.py](predict_rnn.py) charge les [poids du RNN](../../02_scripts/04_rnn/results/06_predictions_on_scenarios/final_model.pth) et utilise les séquences d’origine de [data_rnn_3.csv](../../02_scripts/00_data_preparation/processed_data/data_rnn_3.csv) (`interpolation == 'no'`). On somme les émissions prédites sur tous les intervalles de l’essai.

## ALE des variables continues

On étudie le pH, la teneur en matière sèche, la dose de TAN, la dose de lisier, la température de l’air, la vitesse du vent et l’intensité de la pluie.

1. On répartit les essais en 10 intervalles de quantiles communs aux deux modèles. Le paramètre `n_intervals` dans [ale_and_pdp.py](ale_and_pdp.py) règle ce nombre. Le script fusionne les bornes identiques.
2. Pour chaque essai, on prédit le cumul final en fixant la variable à la borne basse puis à la borne haute de son intervalle. Les autres covariables gardent leurs valeurs observées.
3. On calcule la différence entre les deux prédictions (borne haute moins borne basse), puis on moyenne ces différences dans chaque intervalle.
4. On cumule les différences moyennes. Pour centrer la courbe, on l’interpole aux valeurs observées de chaque essai et on soustrait la moyenne obtenue. Sous chaque courbe, la hauteur des barres vertes indique le nombre d’essais par intervalle. Leur largeur dépend des bornes des quantiles.

### Profils météorologiques

Pour chaque essai, on calcule la moyenne `W` sur la séquence d’origine en pondérant chaque valeur par la durée de son intervalle. Les quantiles portent sur ces moyennes. Pour atteindre une borne `b`, on modifie toutes les valeurs du profil.

| Variable | Transformation de chaque valeur | Essais retenus |
| --- | --- | ---: |
| Température | Ajouter `b - W` | 699 |
| Vent | Multiplier par `b / W` | 699 |
| Pluie | Multiplier par `b / W` | 277 |

Pour la pluie, seuls les essais avec une moyenne strictement positive participent au calcul des quantiles, des différences et du centrage. La courbe décrit donc la variation d’intensité des épisodes existants, à dates et durées fixes.

On applique le même décalage ou facteur aux deux modèles. La moyenne du profil interpolé de la forêt peut alors différer légèrement de la cible. Certaines transformations produisent aussi des pics supérieurs aux maxima observés. Il faut en tenir compte pour interpréter les extrémités des courbes.

## PDP des variables catégorielles

Chaque barre représente le cumul moyen prédit en imposant la modalité aux 699 essais. L’effectif entre parenthèses indique combien d’essais présentent cette modalité dans les données d’origine. Pour les deux modalités avec incorporation, on compte uniquement les essais avec incorporation immédiate après épandage en plein. On réalise deux comparaisons distinctes.

- **Pratique d’épandage** — On modifie ensemble la méthode, le type d’incorporation et son délai. Les sept pratiques sont l’épandage en plein seul, l’épandage en plein avec incorporation superficielle ou profonde, les pendillards, les sabots traînants et l’injection à fente ouverte ou fermée. L’incorporation est immédiate (`t.incorp = 0`). Le code `1000` indique l’absence d’incorporation.
- **Origine du lisier** — On impose successivement une origine bovine et porcine en conservant la pratique d’épandage de chaque essai.

## Retrouver les valeurs des figures

[plots.py](plots.py) produit les deux figures à partir des tableaux calculés par le script principal.

| Fichier | Contenu |
| --- | --- |
| [ale.csv](results/ale.csv) | Pour chaque variable et modèle, borne (`value`), effet centré (`ale`) et nombre d’essais dans l’intervalle qui se termine à cette borne (`n_interval`). La première borne a un effectif de zéro. |
| [pdp.csv](results/pdp.csv) | Cumul moyen prédit par modèle et par modalité. |
| [predictions.csv](results/predictions.csv) | Une ligne par essai et par configuration, avec les deux prédictions. Filtrer `variable == 'observed'` pour retrouver les prédictions sur les profils d’origine. Pour les ALE, `side` et `target` indiquent la borne utilisée. Pour les PDP, `category` indique la modalité imposée. |
