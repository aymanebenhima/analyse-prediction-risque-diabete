# Prédiction du Risque de Diabète 🩸

Ce projet consiste à concevoir, entraîner et déployer un modèle d'Intelligence Artificielle capable de regrouper (clustering) des patients et de prédire leur risque de diabète. Le projet utilise un dataset clinique, applique des techniques de clustering non supervisé (K-Means) pour identifier les profils à risque, entraîne des modèles supervisés, et se termine par le déploiement d'une application interactive avec Streamlit.

## 📁 Structure du Projet

- `dataset-diabete.csv` : Le jeu de données brut contenant les historiques médicaux des patients.
- `train.py` : Script principal pour l'EDA, le prétraitement des données, le clustering K-Means, et l'entraînement/évaluation des modèles de classification (Random Forest, SVM, Regression Logistique, etc.).
- `app.py` : L'application Streamlit permettant aux utilisateurs d'évaluer leur propre risque en temps réel.
- `model.pkl` : Le modèle de classification final sauvegardé (généré par `train.py`).
- `scaler.pkl` : L'objet StandardScaler utilisé pour normaliser les données (généré par `train.py`).
- `pyproject.toml` : Fichier de configuration des dépendances du projet géré par `uv`.
- `.gitignore` : Règles d'exclusion pour Git.

## ⚙️ Installation et Configuration avec `uv`

Ce projet utilise [uv](https://github.com/astral-sh/uv), un gestionnaire de packages Python ultra-rapide.

1. **Installer uv** (si ce n'est pas déjà fait) :
   Sous Windows (PowerShell) :
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Sous macOS/Linux :
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Installer les dépendances du projet** :
   Le projet est déjà initialisé avec `uv`. Pour synchroniser l'environnement et installer toutes les dépendances (Pandas, Scikit-Learn, Streamlit, etc.), exécutez simplement :
   ```bash
   uv sync
   ```
   *Note : `uv` créera automatiquement un environnement virtuel `.venv` et y installera les packages nécessaires.*

## 🚀 Comment exécuter le projet

### 1. Entraîner le Modèle (Optionnel)
Si vous souhaitez ré-entraîner le modèle sur le dataset ou visualiser les résultats du clustering et les métriques d'évaluation, exécutez le script d'entraînement via `uv` :
```bash
uv run python train.py
```
Cela générera de nouveaux fichiers `model.pkl` et `scaler.pkl` dans le répertoire.

### 2. Lancer l'Application Streamlit
Pour démarrer l'application interactive et tester des prédictions en temps réel, lancez :
```bash
uv run streamlit run app.py --server.port 8502
```
L'application s'ouvrira automatiquement dans votre navigateur par défaut sur le port spécifié (ici http://localhost:8502). Vous pourrez y saisir des informations médicales telles que le taux de glucose, l'IMC ou l'âge, et obtenir la probabilité associée au risque de diabète.

## 📝 Explication des Instructions du Projet
- **Exploration et Prétraitement** : Les zéros aberrants (ex: épaisseur du pli cutané, insuline) sont traités et les données sont normalisées (`StandardScaler`).
- **Clustering (K-Means)** : Utilisé pour identifier naturellement les profils à risque dans la population. Le cluster regroupant les taux élevés de Glucose et d'IMC est étiqueté comme "Haut Risque".
- **Classification Supervisée** : Utilisation d'algorithmes (comme la Régression Logistique ou le SVM) sur les étiquettes générées pour apprendre à classifier les nouveaux patients. La gestion du déséquilibre de classe est traitée via `RandomOverSampler`.
