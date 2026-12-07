PROJET HOUSE PRICES - INTERFACE STREAMLIT

CONTENU DU DOSSIER
- house_prices.py : analyse, pretraitement, entrainement et evaluation des modeles.
- app.py : interface Streamlit.
- requirements.txt : bibliotheques necessaires.
- train.csv : a telecharger depuis Kaggle et a placer ici.

INSTALLATION (terminal VS CODE)
1. Ouvrir le dossier house_prices_interface dans VS Code.
2. Creer un environnement virtuel :
   python -m venv .venv
3. Activer l'environnement sous Windows :
   .venv\Scripts\activate
4. Installer les bibliotheques :
   pip install -r requirements.txt
5. Placer train.csv dans ce dossier.

ENTRAINER LE MODELE
Executer :
   python house_prices.py

Le script genere le dossier resultats_house_prices contenant les graphiques et les resultats CSV.

LANCER L'INTERFACE
Executer :
   streamlit run app.py

IMPORTANT
L'interface utilise le pipeline complet sauvegarde par house_prices.py.
Le formulaire permet de modifier quelques caracteristiques principales.
. Les prix sont exprimes en USD, comme dans le dataset Kaggle.
