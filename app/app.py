import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Configuration de la page
st.set_page_config(page_title="Prédiction du Risque de Diabète", page_icon="🩸", layout="centered")

# Chargement du modèle et du scaler
@st.cache_resource
def load_assets():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_assets()

# Interface Utilisateur
st.title("🩸 Application de Prédiction du Risque de Diabète")
st.markdown("""
Cette application évalue votre risque de développer le diabète en fonction de vos paramètres de santé.
Veuillez remplir le formulaire ci-dessous avec vos données personnelles.
""")

st.header("Vos Données Personnelles")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Nombre de grossesses", min_value=0, max_value=20, value=0, step=1)
    glucose = st.number_input("Taux de Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=100.0, step=1.0)
    blood_pressure = st.number_input("Pression artérielle diastolique (mm Hg)", min_value=0.0, max_value=150.0, value=70.0, step=1.0)
    skin_thickness = st.number_input("Épaisseur du pli cutané (mm)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)

with col2:
    insulin = st.number_input("Insuline sérique de 2 heures (mu U/ml)", min_value=0.0, max_value=1000.0, value=79.0, step=1.0)
    bmi = st.number_input("Indice de masse corporelle (IMC)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    dpf = st.number_input("Fonction de pedigree du diabète", min_value=0.000, max_value=3.000, value=0.500, step=0.010, format="%.3f")
    age = st.number_input("Âge (années)", min_value=1, max_value=120, value=30, step=1)

# Créer un dataframe avec les entrées de l'utilisateur
input_data = pd.DataFrame({
    'Pregnancies': [pregnancies],
    'Glucose': [glucose if glucose > 0 else np.nan],
    'BloodPressure': [blood_pressure if blood_pressure > 0 else np.nan],
    'SkinThickness': [skin_thickness if skin_thickness > 0 else np.nan],
    'Insulin': [insulin if insulin > 0 else np.nan],
    'BMI': [bmi if bmi > 0 else np.nan],
    'DiabetesPedigreeFunction': [dpf],
    'Age': [age]
})

# Remplir les NaN par les valeurs médianes globales par défaut (pour être robuste si l'utilisateur met 0)
# Idéalement, nous utiliserions les médianes d'entraînement, mais un remplissage simple évite les plantages
input_data = input_data.fillna({
    'Glucose': 117.0,
    'BloodPressure': 72.0,
    'SkinThickness': 29.0,
    'Insulin': 125.0,
    'BMI': 32.3
})

# Bouton de prédiction
if st.button("Évaluer mon risque", type="primary"):
    with st.spinner('Analyse en cours...'):
        # Normalisation
        input_scaled = scaler.transform(input_data)
        
        # Prédiction
        prediction = model.predict(input_scaled)
        try:
            probabilities = model.predict_proba(input_scaled)
            risk_prob = probabilities[0][1] * 100
        except:
            # Si le modèle ne supporte pas predict_proba (ex: certains SVM sans probability=True)
            risk_prob = 100.0 if prediction[0] == 1 else 0.0
            
        # Affichage des résultats
        st.markdown("---")
        st.header("Résultat de l'analyse")
        
        if prediction[0] == 1:
            st.error(f"⚠️ **Risque Élevé** identifié (Probabilité: {risk_prob:.1f}%)")
            st.markdown("""
            Votre profil correspond à un cluster à haut risque de diabète. 
            Il est fortement recommandé de consulter un professionnel de la santé pour un bilan médical complet.
            """)
        else:
            st.success(f"✅ **Risque Faible** identifié (Probabilité: {100 - risk_prob:.1f}%)")
            st.markdown("""
            Votre profil correspond à un cluster à faible risque. 
            Continuez à maintenir un mode de vie sain avec une alimentation équilibrée et une activité physique régulière.
            """)
            
st.markdown("---")
st.caption("Cette application est développée à des fins éducatives dans le cadre d'un projet de Data Science. Elle ne remplace en aucun cas un avis médical professionnel.")
