# Prédiction du churn client (Churn Modelling)

Projet de classification binaire : prédire quels clients d'une banque vont quitter l'établissement (fermer leur compte), afin de pouvoir agir avant leur départ.

## Contexte

Une banque veut repérer à l'avance les clients à risque de départ. Le modèle estime, pour chaque client, une probabilité de départ ; un seuil de décision transforme cette probabilité en alerte « va partir » / « va rester ».

## Jeu de données

- **Source** : [Churn Modelling sur Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (publié par Shruti_Iyyer ; la page remercie superdatascience.com/pages/deep-learning).
- **Licence** : non précisée sur la page Kaggle (« Unknown »). Les données ne sont donc **pas** incluses dans ce dépôt.
- **Contenu** : 10 000 clients, 14 colonnes (identifiants, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`) et la cible `Exited` (1 = parti, 0 = resté).
- **Où le placer** : télécharger le fichier, puis mettre `Churn_Modelling.csv` dans le dossier `data/`.
- Aucune valeur manquante ni ligne en double.

## Démarche

1. **Exploration** : 20,37 % de clients partis (2 037 sur 10 000), classes déséquilibrées. Taux de départ plus élevé chez les 40-60 ans, en Allemagne et chez les membres inactifs (observations descriptives, pas des causes).
2. **Nettoyage et encodage** : suppression des identifiants (`RowNumber`, `CustomerId`, `Surname`) ; encodage one-hot de `Geography` et `Gender`.
3. **Séparation train/test** : 80 % / 20 % avec stratification (8 000 / 2 000 clients), **avant** tout rééquilibrage, pour éviter la fuite de données.
4. **Comparaison de 3 modèles** par validation croisée stratifiée à 5 plis : régression logistique, Random Forest, XGBoost. Pipeline : `StandardScaler` → `SMOTE` → modèle, ajusté à l'intérieur de chaque pli.
5. **Choix du modèle et du seuil** en validation croisée sur le train, avec un critère métier : perdre un client coûte plus cher qu'un appel de relance inutile, donc on privilégie le recall.
6. **Évaluation finale, une seule fois, sur le test**.

## Résultats

Validation croisée (5 plis, seuil 0,5, moyenne) :

| Modèle | accuracy | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Régression logistique | 0,709 | 0,380 | 0,679 | 0,487 | 0,766 |
| Random Forest | 0,834 | 0,592 | 0,591 | 0,591 | 0,848 |
| XGBoost | 0,848 | 0,654 | 0,541 | 0,592 | 0,846 |

**Modèle retenu : Random Forest, seuil de décision 0,3.** Résultats sur le jeu de test (2 000 clients, évalué une seule fois) :

| accuracy | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0,755 | 0,443 | 0,786 | 0,567 | 0,849 |

Matrice de confusion (test) : 1 191 vrais négatifs, 402 faux positifs, 87 faux négatifs, 320 vrais positifs. Le modèle repère donc 320 des 407 clients réellement partis, mais 402 alertes sur 722 sont de fausses alertes.

![Matrice de confusion](reports/matrice_confusion.png)
![Importance des variables](reports/importance_variables.png)

**À propos de l'accuracy** : 0,755 est inférieure à celle d'un modèle qui prédirait « personne ne part » (79,6 %). C'est un choix assumé : le seuil de 0,3 accepte davantage de fausses alertes pour rater moins de départs. L'accuracy seule est trompeuse sur des classes déséquilibrées ; on juge ici le modèle sur le recall et la precision.

**Variables les plus utilisées par le modèle** : `Age` (0,270), `NumOfProducts` (0,169), `Balance` (0,126).

## Limites

- **Precision de 44 %** : plus de la moitié des alertes sont de fausses alertes. Le seuil de 0,3 n'est pertinent que si un contact de relance coûte peu face à la perte d'un client. Ce rapport de coûts est une hypothèse, non mesurée ici.
- **Importance des variables ≠ causalité** : elle montre ce que le modèle utilise, pas pourquoi les clients partent, ni le sens de l'effet.
- **Jeu de données** : très utilisé pour l'apprentissage, vraisemblablement synthétique ou anonymisé ; licence inconnue. Les résultats ne sont pas transposables tels quels à une vraie banque.
- **Un seul découpage train/test** et peu d'optimisation des hyperparamètres : les écarts entre Random Forest et XGBoost sont trop faibles pour conclure.
- **Biais possibles** : le modèle utilise `Gender` et `Geography`. Dans un usage réel, cela demanderait une analyse d'équité.
- **Pistes** : graphiques de l'effet de chaque variable, réglage des hyperparamètres, choix du seuil à partir de coûts réels.

## Relancer le projet

```bash
git clone https://github.com/Victorgomis0810/churn-prediction_vic.git
cd churn-prediction_vic
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Mac** : XGBoost a besoin d'OpenMP, à installer avec `brew install libomp`.
- Télécharger le jeu de données (lien ci-dessus) et le placer dans `data/Churn_Modelling.csv`.
- Ouvrir `notebooks/01_churn_prediction.ipynb` avec le noyau `.venv` et exécuter toutes les cellules.

Environnement utilisé : Python 3.15.2, pandas 3.1.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1.

## Licence

Code sous licence MIT (voir `LICENSE`). Les données ne sont pas couvertes par cette licence.

## Auteur

Victor D. Gomis