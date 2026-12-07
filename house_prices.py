# -------------------------
# 1. IMPORTATION
# -------------------------

import os
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Masque les avertissements non bloquants et fixe un style graphique sobre.
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# Dossier dans lequel seront enregistres les resultats.
DOSSIER_RESULTATS = "resultats_house_prices"
os.makedirs(DOSSIER_RESULTATS, exist_ok=True)


def enregistrer_figure(nom):
    chemin = os.path.join(DOSSIER_RESULTATS, nom)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close()


# -------------------------
# 2. CHARGEMENT DES DONNEES
# -------------------------

FICHIER = "train.csv"
# Verifie la presence du dataset avant de lancer l'analyse.
if not os.path.exists(FICHIER):
    raise FileNotFoundError(
        "Le fichier train.csv est introuvable. "
        "Telecharge le fichier train.csv de Kaggle et place-le "
        "dans le meme dossier que house_prices.py."
    )

df = pd.read_csv(FICHIER)

print("\n" + "=" * 65)
print("2. CHARGEMENT DU DATASET")
print("=" * 65)

print("Les premieres lignes :")
print(df.head())

print("\nDimensions du dataset :")
print("Nombre de lignes :", df.shape[0])
print("Nombre de colonnes :", df.shape[1])

print(
    "\nInterpretation : chaque ligne represente un logement vendu. "
    "Chaque colonne decrit une caracteristique du logement ou son prix de vente."
)


# -------------------------
# 3. EXPLORATION GENERALE
# -------------------------

# Inspection de la structure : noms de colonnes, types, doublons et resume statistique.
print("\n" + "=" * 65)
print("3. EXPLORATION GENERALE")
print("=" * 65)

print("\nNoms des colonnes :")
print(df.columns.tolist())

print("\nTypes des variables :")
print(df.dtypes)

print("\nInformations generales :")
df.info()

print("\nNombre de valeurs manquantes par colonne :")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)

print("\nPourcentage de valeurs manquantes :")
missing_percent = (df.isnull().mean() * 100).sort_values(ascending=False)
print(missing_percent[missing_percent > 0].round(2))

print("\nNombre de lignes dupliquees :", df.duplicated().sum())

print("\nStatistiques descriptives des variables numeriques :")
print(df.describe().T)

print("\nStatistiques descriptives des variables categorielles :")
print(df.describe(include="object").T)

# Enregistrement du tableau des valeurs manquantes.
missing_table = pd.DataFrame({
    "Valeurs_manquantes": df.isnull().sum(),
    "Pourcentage": (df.isnull().mean() * 100).round(2)
})
missing_table = missing_table.sort_values(
    by="Pourcentage", ascending=False
)
missing_table.to_csv(
    os.path.join(DOSSIER_RESULTATS, "valeurs_manquantes.csv"),
    encoding="utf-8-sig"
)

print(
    "\nInterpretation : les valeurs manquantes ne signifient pas toutes "
    "la meme chose. Dans House Prices, certaines colonnes comme PoolQC, "
    "Alley ou Fence peuvent etre vides parce que le logement ne possede "
    "pas cet equipement. Pour d'autres colonnes, une valeur manquante "
    "peut simplement signifier que l'information n'a pas ete renseignee."
)


# -------------------------
# 4. ANALYSE DE LA VARIABLE CIBLE
# -------------------------

print("\n" + "=" * 65)
print("4. ANALYSE DU PRIX DE VENTE")
print("=" * 65)

if "SalePrice" not in df.columns:
    raise ValueError(
        "La colonne SalePrice est absente. "
        "Utilise le fichier train.csv de la competition House Prices."
    )
# Etudie la repartition et l'asymetrie de SalePrice (logements tres chers a droite).
print("\nStatistiques du prix de vente :")
print(df["SalePrice"].describe())

print("\nAsymetrie (skewness) du prix :", round(df["SalePrice"].skew(), 3))

plt.figure(figsize=(9, 5))
sns.histplot(df["SalePrice"], bins=40, kde=True)
plt.title("Distribution des prix de vente")
plt.xlabel("Prix de vente")
plt.ylabel("Nombre de logements")
enregistrer_figure("01_distribution_saleprice.png")

plt.figure(figsize=(8, 4))
sns.boxplot(x=df["SalePrice"])
plt.title("Boite a moustaches du prix de vente")
plt.xlabel("Prix de vente")
enregistrer_figure("02_boxplot_saleprice.png")

print(
    "\nInterpretation : l'histogramme montre comment les prix sont repartis. "
    "Une distribution asymetrique vers la droite signifie que quelques "
    "logements tres chers tirent la distribution vers les grandes valeurs. "
    "La boite a moustaches aide a reperer les prix extremes, mais un prix "
    "extreme n'est pas automatiquement une erreur."
)


# -------------------------
# 5. ANALYSE DES VARIABLES NUMERIQUES
# -------------------------

print("\n" + "=" * 65)
print("5. ANALYSE DES VARIABLES NUMERIQUES")
print("=" * 65)
# Liste des variables numeriques explicatives (on exclut la cible SalePrice).
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
numeric_columns = [col for col in numeric_columns if col != "SalePrice"]

print("\nVariables numeriques :")
print(numeric_columns)

# Histogrammes des principales variables numeriques.
variables_hist = [
    col for col in [
        "LotArea", "OverallQual", "OverallCond", "YearBuilt",
        "GrLivArea", "TotalBsmtSF", "GarageArea", "1stFlrSF"
    ]
    if col in df.columns
]

df[variables_hist].hist(figsize=(14, 10), bins=25)
plt.suptitle("Distribution de quelques variables numeriques")
enregistrer_figure("03_histogrammes_variables_numeriques.png")

# Classe les variables numeriques selon leur correlation lineaire avec SalePrice.
correlations = (
    df[numeric_columns + ["SalePrice"]]
    .corr(numeric_only=True)["SalePrice"]
    .drop("SalePrice")
    .sort_values(ascending=False)
)

print("\nVariables numeriques les plus correlees avec SalePrice :")
print(correlations.head(15))

print("\nVariables numeriques les moins correlees avec SalePrice :")
print(correlations.tail(10))

correlations.to_csv(
    os.path.join(DOSSIER_RESULTATS, "correlations_avec_saleprice.csv"),
    header=["Correlation"]
)

plt.figure(figsize=(10, 8))
sns.barplot(
    x=correlations.head(15).values,
    y=correlations.head(15).index
)
plt.title("15 variables numeriques les plus correlees au prix")
plt.xlabel("Correlation avec SalePrice")
plt.ylabel("Variable")
enregistrer_figure("04_correlations_saleprice.png")

# Heatmap des variables les plus correlees avec le prix.
top_corr_columns = correlations.abs().sort_values(
    ascending=False
).head(10).index.tolist()

heatmap_columns = top_corr_columns + ["SalePrice"]

plt.figure(figsize=(12, 9))
sns.heatmap(
    df[heatmap_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)
plt.title("Matrice de correlation des variables principales")
enregistrer_figure("05_heatmap_correlations.png")

print(
    "\nInterpretation : une correlation positive signifie que deux variables "
    "ont tendance a augmenter ensemble. Une correlation negative signifie "
    "que lorsque l'une augmente, l'autre a tendance a diminuer. Une "
    "correlation proche de zero indique une relation lineaire faible. "
    "La correlation ne prouve pas une relation de cause a effet."
)


# -------------------------
# 6. ANALYSE DETAILLEE DE RELATIONS
# -------------------------

print("\n" + "=" * 65)
print("6. ANALYSE DES RELATIONS ENTRE VARIABLES")
print("=" * 65)

# Relation 1 : surface habitable et prix.
if "GrLivArea" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="GrLivArea",
        y="SalePrice",
        alpha=0.6
    )
    plt.title("Relation entre surface habitable et prix")
    plt.xlabel("Surface habitable (GrLivArea)")
    plt.ylabel("Prix de vente")
    enregistrer_figure("06_surface_habitable_vs_prix.png")

    print(
        "\nSurface habitable : on observe si les logements ayant une "
        "surface habitable plus importante ont generalement un prix "
        "plus eleve. La dispersion des points montre que la surface "
        "n'explique pas a elle seule le prix."
    )

# Relation 2 : qualite generale et prix.
if "OverallQual" in df.columns:
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="OverallQual", y="SalePrice")
    plt.title("Prix selon la qualite generale du logement")
    plt.xlabel("Qualite generale (OverallQual)")
    plt.ylabel("Prix de vente")
    enregistrer_figure("07_qualite_vs_prix.png")

    print(
        "\nQualite generale : les boites permettent de comparer la "
        "distribution des prix selon la note de qualite. Si les medianes "
        "augmentent avec la note, une meilleure qualite est associee "
        "a des prix plus eleves."
    )

# Relation 3 : annee de construction et prix.
if "YearBuilt" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="YearBuilt",
        y="SalePrice",
        alpha=0.6
    )
    plt.title("Relation entre annee de construction et prix")
    plt.xlabel("Annee de construction")
    plt.ylabel("Prix de vente")
    enregistrer_figure("08_annee_construction_vs_prix.png")

    print(
        "\nAnnee de construction : ce graphique permet d'examiner si "
        "les logements plus recents ont tendance a etre vendus plus cher. "
        "Il faut aussi tenir compte de la qualite, de la surface et de "
        "l'emplacement."
    )

# Relation 4 : surface du terrain et prix.
if "LotArea" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="LotArea",
        y="SalePrice",
        alpha=0.6
    )
    plt.title("Relation entre surface du terrain et prix")
    plt.xlabel("Surface du terrain (LotArea)")
    plt.ylabel("Prix de vente")
    enregistrer_figure("09_surface_terrain_vs_prix.png")

# Relations entre variables categorielles et prix.
categorical_to_plot = [
    col for col in [
        "Neighborhood", "HouseStyle", "BldgType",
        "KitchenQual", "ExterQual", "GarageType"
    ]
    if col in df.columns
]

for column in categorical_to_plot:
    # On garde les 10 categories les plus frequentes pour garder un graphique lisible.
    top_categories = df[column].value_counts().head(10).index
    plot_data = df[df[column].isin(top_categories)]

    plt.figure(figsize=(11, 5))
    sns.boxplot(
        data=plot_data,
        x=column,
        y="SalePrice",
        order=top_categories
    )
    plt.title(f"Prix de vente selon {column}")
    plt.xlabel(column)
    plt.ylabel("Prix de vente")
    plt.xticks(rotation=35)
    enregistrer_figure(f"relation_{column}.png")

print(
    "\nInterpretation des variables categorielles : les boxplots "
    "comparent les prix selon les categories. Par exemple, Neighborhood "
    "permet de comparer les quartiers. Une difference entre les medianes "
    "suggere que le prix varie selon la categorie."
)


# -------------------------
# 7. DETECTION DES VALEURS EXTREMES
# -------------------------

print("\n" + "=" * 65)
print("7. DETECTION DES VALEURS EXTREMES")
print("=" * 65)

# Methode IQR : detection, sans suppression automatique.
outlier_results = []

for column in numeric_columns:
    values = df[column].dropna()

    if len(values) == 0:
        continue
    #la méthode IQR repère les valeurs éloignées du centre (grandes surfaces, prix élevés)
    #délimitent la moitié centrale des logements
    q1 = values.quantile(0.25) #calcule le 1er quartile (25 %)
    q3 = values.quantile(0.75) #calcule le 3e quartile (75 %)
    iqr = q3 - q1 #calcule l'écart interquartile

    #définit les bornes inférieure et supérieure
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((values < lower) | (values > upper)).sum()

    outlier_results.append({
        "Variable": column,
        "Nombre_valeurs_extremes": int(count),
        "Borne_inferieure": lower,
        "Borne_superieure": upper
    })

outlier_df = pd.DataFrame(outlier_results)
outlier_df = outlier_df.sort_values(
    by="Nombre_valeurs_extremes",
    ascending=False
)

print(outlier_df.head(15))

outlier_df.to_csv(
    os.path.join(DOSSIER_RESULTATS, "analyse_valeurs_extremes.csv"),
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nInterpretation : la methode IQR signale des valeurs eloignees "
    "du centre de la distribution. Dans l'immobilier, une grande surface "
    "ou un prix eleve peut etre reel. On ne supprime donc pas ces lignes "
    "uniquement parce qu'elles sont detectees comme extremes. On examine "
    "leur coherence avec les autres variables."
)


# -------------------------
# 8. NETTOYAGE ET CREATION DE VARIABLES
# -------------------------

print("\n" + "=" * 65)
print("8. NETTOYAGE ET CREATION DE VARIABLES")
print("=" * 65)

# Copie pour conserver le dataset original pour les analyses.
data = df.copy()

# Suppression des lignes totalement dupliquees.
nombre_doublons = data.duplicated().sum()
data = data.drop_duplicates()
print("Doublons supprimes :", nombre_doublons)

# Id est un identifiant, pas une caracteristique utile du logement.
if "Id" in data.columns:
    data = data.drop(columns=["Id"])

# Creation de variables simples a partir de colonnes existantes.
# Ces variables sont calculees ligne par ligne et n'utilisent pas SalePrice.
if all(col in data.columns for col in ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]):
    data["TotalSF"] = (
        data["TotalBsmtSF"] +
        data["1stFlrSF"] +
        data["2ndFlrSF"]
    )

if all(col in data.columns for col in ["YearBuilt", "YrSold"]):
    data["HouseAgeAtSale"] = data["YrSold"] - data["YearBuilt"]

if all(col in data.columns for col in ["YearRemodAdd", "YrSold"]):
    data["YearsSinceRemodel"] = data["YrSold"] - data["YearRemodAdd"]

print("Dimensions apres nettoyage :", data.shape)
print(
    "\nVariables creees : TotalSF, HouseAgeAtSale et YearsSinceRemodel "
    "lorsque les colonnes necessaires sont presentes."
)


# -------------------------
# 9. SEPARATION X ET y
# -------------------------

print("\n" + "=" * 65)
print("9. PREPARATION DE LA CIBLE")
print("=" * 65)

X = data.drop(columns=["SalePrice"])
y = data["SalePrice"]

print("Nombre de variables explicatives :", X.shape[1])
print("Nombre de logements :", X.shape[0])

# Separation avant imputation, encodage et normalisation.
# Cela evite d'utiliser les informations du jeu de test pendant le traitement.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTaille de X_train :", X_train.shape)
print("Taille de X_test :", X_test.shape)

print(
    "\nInterpretation : 80 % des logements servent a entrainer les modeles. "
    "Les 20 % restants sont gardes de cote pour evaluer les predictions "
    "sur des logements que les modeles n'ont pas vus pendant l'entrainement."
)


# -------------------------
# 10. PRETRAITEMENT
# -------------------------

print("\n" + "=" * 65)
print("10. PRETRAITEMENT DES VARIABLES")
print("=" * 65)

# Identifie les colonnes numeriques et categorielles a partir de X_train.
numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

print("Variables numeriques :", len(numeric_features))
print("Variables categorielles :", len(categorical_features))

# Variables numeriques :
# - remplacer les valeurs manquantes par la mediane ;
# - standardiser les variables pour mettre les echelles numeriques
#   sur une base comparable.
numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Variables categorielles :
# - remplacer les valeurs manquantes par la categorie la plus frequente ;
# - transformer les categories en colonnes numeriques.
categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Traitement adapte a chaque type de variable.
preprocessor = ColumnTransformer([
    ("numerique", numeric_preprocessor, numeric_features),
    ("categorielle", categorical_preprocessor, categorical_features)
])

print(
    "\nInterpretation : les valeurs numeriques manquantes sont remplacees "
    "par leur mediane. Les valeurs categorielles manquantes sont remplacees "
    "par la categorie la plus frequente. OneHotEncoder transforme les "
    "categories en variables numeriques. StandardScaler normalise les "
    "variables numeriques. Le traitement est integre aux pipelines pour "
    "etre appris uniquement sur les donnees d'entrainement."
)

print(
    "\nDesequilibre : ce projet est une regression, pas une classification. "
    "Les notions de classes majoritaires/minoritaires et les techniques "
    "comme SMOTE ne s'appliquent donc pas a SalePrice."
)


# -------------------------
# 11. MODELISATION
# -------------------------

print("\n" + "=" * 65)
print("11. MODELISATION")
print("=" * 65)

# Baseline : predit toujours le prix median de l'ensemble d'entrainement.
# Elle sert de reference minimale.
models = {
    "Baseline (mediane)": DummyRegressor(strategy="median"),

    # Modele lineaire : relation lineaire entre les caracteristiques et le prix.
    "Regression lineaire": LinearRegression(),

    # Random Forest : combine plusieurs arbres de decision.
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    )
}

trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    trained_models[name] = pipeline

    print(name, ": entrainement termine")

print(
    "\nInterpretation des modeles : la baseline fournit une reference simple. "
    "La regression lineaire cherche une relation lineaire entre les variables "
    "et le prix. Random Forest construit plusieurs arbres et combine leurs "
    "predictions pour capturer des relations plus complexes."
)


# -------------------------
# 12. VALIDATION CROISEE
# -------------------------

print("\n" + "=" * 65)
print("12. VALIDATION CROISEE A 5 FOLDS")
print("=" * 65)

# La validation croisee est realisee uniquement sur X_train et y_train.
# Le RMSE est utilise pour comparer les erreurs de prediction.
cv_results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2"
        },
        n_jobs=-1
    )

    cv_results.append({
        "Modele": name,
        "MAE_CV": -scores["test_mae"].mean(),
        "RMSE_CV": -scores["test_rmse"].mean(),
        "R2_CV": scores["test_r2"].mean()
    })

cv_df = pd.DataFrame(cv_results).sort_values(
    by="RMSE_CV",
    ascending=True
)

print(cv_df.round(2))

cv_df.to_csv(
    os.path.join(DOSSIER_RESULTATS, "resultats_validation_croisee.csv"),
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nInterpretation : la validation croisee divise les donnees "
    "d'entrainement en 5 parties. Chaque modele est entraine et evalue "
    "plusieurs fois. Un RMSE moyen plus faible indique des erreurs "
    "de prediction plus petites. Le R2 est d'autant meilleur qu'il "
    "est proche de 1."
)


# -------------------------
# 13. EVALUATION FINALE SUR LE TEST
# -------------------------

print("\n" + "=" * 65)
print("13. EVALUATION FINALE")
print("=" * 65)

test_results = []
predictions_by_model = {}

for name, model in trained_models.items():

    predictions = model.predict(X_test)
    predictions_by_model[name] = predictions

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    test_results.append({
        "Modele": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

results_df = pd.DataFrame(test_results).sort_values(
    by="RMSE",
    ascending=True
)

print(results_df.round(2))

results_df.to_csv(
    os.path.join(DOSSIER_RESULTATS, "comparaison_modeles_test.csv"),
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nInterpretation des metriques : MAE mesure l'erreur absolue moyenne "
    "dans la monnaie du prix. RMSE penalise davantage les grandes erreurs. "
    "R2 mesure la part de variation des prix expliquee par le modele. "
    "Pour MAE et RMSE, plus la valeur est faible, mieux c'est. "
    "Pour R2, une valeur plus proche de 1 est preferable."
)


# -------------------------
# 14. GRAPHIQUE DE COMPARAISON
# -------------------------

plt.figure(figsize=(10, 5))
sns.barplot(
    data=results_df,
    x="Modele",
    y="RMSE"
)
plt.title("Comparaison des modeles selon le RMSE (jeu de test)")
plt.xlabel("Modele")
plt.ylabel("RMSE - plus bas est meilleur")
plt.xticks(rotation=20)
enregistrer_figure("10_comparaison_rmse.png")

plt.figure(figsize=(10, 5))
sns.barplot(
    data=results_df,
    x="Modele",
    y="R2"
)
plt.title("Comparaison des modeles selon R2 (jeu de test)")
plt.xlabel("Modele")
plt.ylabel("R2 - plus haut est meilleur")
plt.xticks(rotation=20)
enregistrer_figure("11_comparaison_r2.png")


# -------------------------
# 15. ANALYSE DU MEILLEUR MODELE
# -------------------------

print("\n" + "=" * 65)
print("15. ANALYSE DU MEILLEUR MODELE")
print("=" * 65)

best_model_name = results_df.iloc[0]["Modele"]
best_model = trained_models[best_model_name]
best_predictions = predictions_by_model[best_model_name]

# Sauvegarde des artefacts attendus par l'interface Streamlit.
reference_row = X_train.iloc[0].copy()
artifacts = {
    "model": best_model,
    "reference_row": reference_row,
    "best_model_name": best_model_name,
}
joblib.dump(artifacts, "meilleur_modele.joblib")
print("Artefacts sauvegardes dans : meilleur_modele.joblib")

print("Meilleur modele selon le RMSE :", best_model_name)

# Comparaison des prix reels et predits.
plt.figure(figsize=(7, 7))
sns.scatterplot(
    x=y_test,
    y=best_predictions,
    alpha=0.6
)

minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(f"Prix reels vs prix predits - {best_model_name}")
plt.xlabel("Prix reels")
plt.ylabel("Prix predits")
enregistrer_figure("12_prix_reels_vs_predits.png")

# Analyse des erreurs de prediction.
residuals = y_test - best_predictions

plt.figure(figsize=(8, 5))
sns.histplot(residuals, bins=30, kde=True)
plt.title("Distribution des erreurs du meilleur modele")
plt.xlabel("Erreur = prix reel - prix predit")
plt.ylabel("Nombre de logements")
enregistrer_figure("13_distribution_erreurs.png")

print(
    "\nInterpretation : sur le graphique prix reels/prix predits, "
    "les points proches de la diagonale correspondent aux predictions "
    "les plus precises. Les points eloignes indiquent des erreurs plus "
    "importantes. Le graphique des residus permet de voir si les erreurs "
    "sont globalement centrees autour de zero et si certaines erreurs "
    "sont particulierement importantes."
)


# -------------------------
# 16. IMPORTANCE DES VARIABLES - RANDOM FOREST
# -------------------------

print("\n" + "=" * 65)
print("16. IMPORTANCE DES VARIABLES")
print("=" * 65)

rf_pipeline = trained_models["Random Forest"]

feature_names = rf_pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

feature_importances = rf_pipeline.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Variable": feature_names,
    "Importance": feature_importances
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nLes 15 variables les plus importantes :")
print(importance_df.head(15))

importance_df.to_csv(
    os.path.join(DOSSIER_RESULTATS, "importance_variables_random_forest.csv"),
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Variable"
)
plt.title("15 variables les plus importantes - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Variable")
enregistrer_figure("14_importance_variables.png")

print(
    "\nInterpretation : l'importance indique quelles variables contribuent "
    "le plus aux decisions de Random Forest. Elle ne donne pas le sens "
    "de la relation et ne prouve pas une causalite. Pour comprendre le "
    "sens d'une relation, il faut revenir aux graphiques d'analyse "
    "exploratoire."
)


# -------------------------
# 17. CONCLUSION AUTOMATIQUE
# -------------------------

print("\n" + "=" * 65)
print("17. CONCLUSION")
print("=" * 65)

best_row = results_df.iloc[0]

print(
    f"Le meilleur modele selon le RMSE est : {best_row['Modele']}."
)
print(f"MAE : {best_row['MAE']:.2f}")
print(f"RMSE : {best_row['RMSE']:.2f}")
print(f"R2 : {best_row['R2']:.4f}")

print(
    "\nConclusion a rediger : le projet a permis d'explorer les "
    "caracteristiques des logements, d'etudier leurs relations avec "
    "le prix de vente, de nettoyer et preparer les donnees, puis de "
    "comparer une baseline, une regression lineaire et une Random Forest. "
    "Le modele a retenir est celui qui presente les meilleures erreurs "
    "sur le jeu de test, tout en ayant des resultats coherents en "
    "validation croisee."
)

print(
    "\nLimites : les resultats dependent du dataset Kaggle et de ses "
    "logements. Certaines variables peuvent etre manquantes ou propres "
    "a cette periode et a cette zone geographique. L'importance des "
    "variables ne prouve pas une relation de cause a effet."
)

print(
    "\nPistes d'amelioration : tester d'autres modeles, regler les "
    "hyperparametres, etudier une transformation logarithmique de SalePrice, "
    "et utiliser des donnees immobilières plus recentes."
)

print("\nTous les resultats sont enregistres dans :", DOSSIER_RESULTATS)
print("Fin de l'analyse.")