import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Configuration de la page
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

DOSSIER_RESULTATS = "resultats_house_prices"
FICHIER_MODELE = "meilleur_modele.joblib"
FICHIER_DONNEES = "train.csv"
FICHIER_CV = os.path.join(DOSSIER_RESULTATS, "resultats_validation_croisee.csv")
FICHIER_TEST = os.path.join(DOSSIER_RESULTATS, "comparaison_modeles_test.csv")


def afficher_graphiques(liste_figures, titre_section="Visualisations enregistrées"):
    """Affiche les graphiques PNG générés par house_prices.py dans l'interface Streamlit."""
    figures_existantes = [
        (fichier, legende)
        for fichier, legende in liste_figures
        if os.path.exists(os.path.join(DOSSIER_RESULTATS, fichier))
    ]

    if not figures_existantes:
        return

    st.divider()
    st.subheader(titre_section)

    for i in range(0, len(figures_existantes), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(figures_existantes):
                fichier, legende = figures_existantes[i + j]
                chemin = os.path.join(DOSSIER_RESULTATS, fichier)
                with col:
                    st.image(chemin, caption=legende, use_container_width=True)


def obtenir_marge_erreur(nom_modele):
    """Récupère l'erreur RMSE de référence (validation croisée ou test) pour le modèle actif."""
    if nom_modele and os.path.exists(FICHIER_CV):
        try:
            cv_df = pd.read_csv(FICHIER_CV)
            ligne = cv_df[cv_df["Modele"] == nom_modele]
            if not ligne.empty and "RMSE_CV" in ligne.columns:
                return float(ligne.iloc[0]["RMSE_CV"]), "RMSE validation croisée (5 folds)"
        except Exception:
            pass

    if nom_modele and os.path.exists(FICHIER_TEST):
        try:
            test_df = pd.read_csv(FICHIER_TEST)
            ligne = test_df[test_df["Modele"] == nom_modele]
            if not ligne.empty and "RMSE" in ligne.columns:
                return float(ligne.iloc[0]["RMSE"]), "RMSE jeu de test"
        except Exception:
            pass

    # Valeur issue de la validation croisée 5 folds pour Random Forest
    return 29587.19, "RMSE validation croisée (5 folds)"


def preparer_logement(
    ref_row,
    surface_hab,
    surface_garage,
    surface_terrain,
    qualite_gen,
    annee_constr,
    quartier_nom
):
    """Construit une ligne cohérente à partir de reference_row et recalcule les variables dérivées."""
    logement = ref_row.copy()

    logement["GrLivArea"] = surface_hab
    logement["GarageArea"] = surface_garage
    logement["LotArea"] = surface_terrain
    logement["OverallQual"] = qualite_gen
    logement["YearBuilt"] = annee_constr
    logement["Neighborhood"] = quartier_nom

    # Répartition cohérente entre 1er et 2e étage selon la surface habitable saisie
    if "1stFlrSF" in logement.index and "2ndFlrSF" in logement.index:
        if pd.notna(logement["2ndFlrSF"]) and logement["2ndFlrSF"] > 0:
            if pd.notna(logement["1stFlrSF"]) and logement["1stFlrSF"] > 0:
                ratio_1er = logement["1stFlrSF"] / max(
                    1.0, float(logement["1stFlrSF"]) + float(logement["2ndFlrSF"])
                )
                logement["1stFlrSF"] = round(surface_hab * ratio_1er)
                logement["2ndFlrSF"] = max(0, round(surface_hab - logement["1stFlrSF"]))
            else:
                logement["1stFlrSF"] = surface_hab
                logement["2ndFlrSF"] = 0
        else:
            logement["1stFlrSF"] = surface_hab
            logement["2ndFlrSF"] = 0
    elif "1stFlrSF" in logement.index:
        logement["1stFlrSF"] = surface_hab

    # Surface totale (sous-sol + 1er étage + 2e étage)
    if all(col in logement.index for col in ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]):
        bsmt = 0.0 if pd.isna(logement["TotalBsmtSF"]) else float(logement["TotalBsmtSF"])
        f1 = 0.0 if pd.isna(logement["1stFlrSF"]) else float(logement["1stFlrSF"])
        f2 = 0.0 if pd.isna(logement["2ndFlrSF"]) else float(logement["2ndFlrSF"])
        logement["TotalSF"] = bsmt + f1 + f2

    # Âge du bien à la vente et ancienneté de la rénovation
    if "YrSold" in logement.index and pd.notna(logement["YrSold"]):
        annee_vente = float(logement["YrSold"])
        if "HouseAgeAtSale" in logement.index:
            logement["HouseAgeAtSale"] = max(0.0, annee_vente - float(annee_constr))
        if "YearsSinceRemodel" in logement.index and "YearRemodAdd" in logement.index:
            remod = float(logement["YearRemodAdd"]) if pd.notna(logement["YearRemodAdd"]) else float(annee_constr)
            remod_effectif = max(remod, float(annee_constr))
            logement["YearsSinceRemodel"] = max(0.0, annee_vente - remod_effectif)

    return logement


# Chargement du dataset
if not os.path.exists(FICHIER_DONNEES):
    st.error("Le fichier train.csv est introuvable dans le dossier du projet.")
    st.stop()

df = pd.read_csv(FICHIER_DONNEES)

# Chargement du modèle et des artefacts associés
if os.path.exists(FICHIER_MODELE):
    artifacts = joblib.load(FICHIER_MODELE)
    if isinstance(artifacts, dict):
        model = artifacts.get("model")
        reference_row = artifacts.get("reference_row")
        model_name = artifacts.get("best_model_name", "Modèle ML")
    else:
        model = artifacts
        reference_row = df.drop(columns=["SalePrice"], errors="ignore").iloc[0].copy()
        model_name = "Modèle ML"
else:
    model = None
    reference_row = None
    model_name = None


# -------------------------
# MENU
# -------------------------

st.sidebar.title("🏠 House Price Predictor")

page = st.sidebar.selectbox(
    "Navigation",
    ["Accueil", "Analyse des données", "Prédiction"]
)


# -------------------------
# PAGE 1 : ACCUEIL
# -------------------------

if page == "Accueil":

    st.title("🏠 House Price Predictor")

    st.subheader("Estimation intelligente du prix des logements")

    st.write(
        """
        Cette application utilise le Machine Learning pour estimer
        le prix de vente d'un logement à partir de ses caractéristiques.

        Le projet utilise le dataset House Prices de Kaggle (1 460 logements, 81 colonnes initiales).
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Nombre de logements", len(df))
    col2.metric("Nombre de colonnes", len(df.columns))
    col3.metric("Variable cible", "SalePrice")

    st.subheader("Objectifs du projet")

    st.write("""
- Explorer les caractéristiques des logements et leurs corrélations avec le prix.
- Étudier les valeurs manquantes et les valeurs extrêmes sans suppression abusive.
- Préparer les données via un pipeline scikit-learn (80 % entraînement / 20 % test) et créer `TotalSF`, `HouseAgeAtSale` et `YearsSinceRemodel`.
- Comparer Baseline (médiane), Régression linéaire et Random Forest par validation croisée à 5 folds puis sur le jeu de test.
- Estimer le prix d'un logement avec une fourchette d'incertitude cohérente avec l'erreur du modèle.
    """)

    st.subheader("Modèles évalués")

    st.write("""
- **Baseline (médiane)** : prédit toujours la médiane d'entraînement (~163 000 $).
- **Régression linéaire** : modèle linéaire sensible aux corrélations entre variables explicatives (ex. `GarageCars`/`GarageArea`, `GrLivArea`/`TotRmsAbvGrd`, `TotalBsmtSF`/`1stFlrSF`).
- **Random Forest** : ensemble de 200 arbres (`min_samples_leaf=2`) capturant les relations non linéaires.
    """)


# -------------------------
# PAGE 2 : ANALYSE DES DONNEES
# -------------------------

elif page == "Analyse des données":

    st.title("📊 Analyse des données")

    st.subheader("Aperçu du dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Distribution des prix (tri numérique des intervalles)")

    # Tri strictement numérique via les intervalles pd.cut (sans tri alphabétique)
    bins_counts = pd.cut(df["SalePrice"], bins=20).value_counts().sort_index()
    dist_prix = pd.DataFrame(
        {
            "Tranche de prix": [
                f"{round(interval.left / 1000)}k – {round(interval.right / 1000)}k $"
                for interval in bins_counts.index
            ],
            "Nombre de logements": bins_counts.values,
        }
    ).set_index("Tranche de prix")

    st.bar_chart(dist_prix)
    st.caption(
        "Les tranches sont ordonnées de la plus basse à la plus haute. "
        "La distribution est asymétrique à droite (asymétrie ≈ 1,88) : médiane à 163 000 $, moyenne à ~180 921 $."
    )

    st.subheader("Relation entre surface habitable et prix")
    st.scatter_chart(df, x="GrLivArea", y="SalePrice")
    st.caption(
        "Une surface habitable plus grande s'accompagne généralement d'un prix plus élevé, "
        "avec quelques biens à grande surface vendus à prix modéré."
    )

    st.subheader("Prix moyen selon la qualité générale")

    qualite_moy = df.groupby("OverallQual")["SalePrice"].mean().sort_index()

    fig_qual, ax_qual = plt.subplots(figsize=(8, 4))
    ax_qual.bar(qualite_moy.index.astype(str), qualite_moy.values, color="#2b6cb0")
    ax_qual.set_title("Prix moyen de vente selon la qualité générale (OverallQual)")
    ax_qual.set_xlabel("Qualité générale (1 à 10)")
    ax_qual.set_ylabel("Prix moyen ($)")
    ax_qual.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig_qual, use_container_width=True)
    plt.close(fig_qual)

    st.subheader("Valeurs manquantes")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    st.dataframe(
        missing.rename("Nombre de valeurs manquantes"),
        use_container_width=True
    )

    # Afficher les résultats de validation croisée et de test si disponibles
    if os.path.exists(FICHIER_CV):
        st.subheader("Validation croisée à 5 folds (sur X_train)")
        cv_results = pd.read_csv(FICHIER_CV)
        st.dataframe(cv_results.round(2), use_container_width=True)

    if os.path.exists(FICHIER_TEST):
        st.subheader("Comparaison des modèles sur le jeu de test (20 %)")
        test_results = pd.read_csv(FICHIER_TEST)
        st.dataframe(test_results.round(2), use_container_width=True)

    afficher_graphiques(
        [
            ("01_distribution_saleprice.png", "Distribution des prix de vente (PNG)"),
            ("05_heatmap_correlations.png", "Matrice de corrélation des variables principales"),
            ("06_surface_habitable_vs_prix.png", "Surface habitable vs prix de vente"),
            ("07_qualite_vs_prix.png", "Distribution des prix selon la qualité générale"),
        ],
        titre_section="Graphiques d'exploration enregistrés"
    )


# -------------------------
# PAGE 3 : PREDICTION
# -------------------------

elif page == "Prédiction":

    st.title("🏡 Estimation du prix d'un logement")

    st.write(
        "Saisissez les caractéristiques principales du logement pour obtenir une estimation arrondie et sa fourchette d'erreur."
    )

    if model is None or reference_row is None:

        st.error(
            "Le modèle n'est pas disponible. "
            "Exécutez d'abord house_prices.py dans le dossier du projet."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            surface = st.number_input(
                "Surface habitable (pieds carrés)",
                min_value=100,
                max_value=10000,
                value=1500
            )

            garage = st.number_input(
                "Surface du garage (pieds carrés)",
                min_value=0,
                max_value=2000,
                value=400
            )

            terrain = st.number_input(
                "Surface du terrain (pieds carrés)",
                min_value=500,
                max_value=100000,
                value=8000
            )

        with col2:

            qualite = st.slider(
                "Qualité générale",
                min_value=1,
                max_value=10,
                value=7
            )

            annee = st.number_input(
                "Année de construction",
                min_value=1800,
                max_value=2026,
                value=2000
            )

            quartier = st.selectbox(
                "Quartier",
                sorted(df["Neighborhood"].dropna().unique())
            )

        logement_courant = preparer_logement(
            reference_row,
            surface,
            garage,
            terrain,
            qualite,
            annee,
            quartier
        )

        if st.button("Estimer le prix"):

            input_data = pd.DataFrame([logement_courant])
            prediction = float(model.predict(input_data)[0])

            marge_rmse, source_marge = obtenir_marge_erreur(model_name)
            prix_arrondi = round(prediction / 1000) * 1000
            marge_arrondie = round(marge_rmse / 1000) * 1000
            borne_basse = max(0, prix_arrondi - marge_arrondie)
            borne_haute = prix_arrondi + marge_arrondie

            st.success("Estimation terminée.")

            st.subheader("Prix estimé (valeur arrondie et fourchette)")

            c1, c2 = st.columns(2)
            c1.metric(
                label="Estimation centrale",
                value=f"≈ {prix_arrondi:,.0f} $"
            )
            c2.metric(
                label="Fourchette indicative (± erreur type)",
                value=f"{borne_basse:,.0f} $ – {borne_haute:,.0f} $",
                delta=f"± {marge_arrondie:,.0f} $"
            )

            st.caption(
                f"Modèle actif : {model_name} | Marge de référence : ± {marge_rmse:,.0f} $ ({source_marge})."
            )

            st.info(
                "Cette estimation repose sur 6 variables saisies complétées par un profil de référence "
                "et des variables dérivées recalculées. Les combinaisons atypiques ou rares dans l'historique "
                "(ex. qualité faible sur une construction récente) peuvent entraîner une extrapolation."
            )

        with st.expander("Test de sensibilité : faire varier la qualité générale (1 à 10)"):
            st.caption(
                "Maintient les autres paramètres fixes sur la saisie actuelle pour observer l'effet de OverallQual."
            )
            lignes_sensibilite = []
            for q in range(1, 11):
                ligne_q = preparer_logement(
                    reference_row,
                    surface,
                    garage,
                    terrain,
                    q,
                    annee,
                    quartier
                )
                pred_q = float(model.predict(pd.DataFrame([ligne_q]))[0])
                lignes_sensibilite.append(
                    {
                        "Qualité générale": q,
                        "Prix estimé arrondi ($)": round(pred_q / 1000) * 1000,
                    }
                )
            df_sensibilite = pd.DataFrame(lignes_sensibilite).set_index("Qualité générale")
            st.line_chart(df_sensibilite)

    # Affichage des figures enregistrées directement sous la section Prédiction
    afficher_graphiques(
        [
            ("10_comparaison_rmse.png", "Comparaison des modèles selon le RMSE"),
            ("11_comparaison_r2.png", "Comparaison des modèles selon le R²"),
            ("12_prix_reels_vs_predits.png", "Prix réels vs prix prédits"),
            ("13_distribution_erreurs.png", "Distribution des erreurs"),
            ("14_importance_variables.png", "Importance des variables (Random Forest)"),
        ],
        titre_section="Graphiques d'évaluation du modèle"
    )