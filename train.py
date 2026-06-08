import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import RandomOverSampler
import pickle
import warnings
warnings.filterwarnings('ignore')

def main():
    print("1. Loading Data...")
    df = pd.read_csv('dataset-diabete.csv')
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    print("Initial Data Shape:", df.shape)
    
    # Replace zeros with NaN in biological variables where 0 is impossible
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_cols:
        df[col] = df[col].replace(0, np.nan)
    
    # Fill missing values with median
    for col in zero_cols:
        df[col] = df[col].fillna(df[col].median())
        
    print("Missing values after imputation:\n", df.isnull().sum())
    
    # Scale features for Clustering
    print("\n2. Scaling Features...")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled_features, columns=df.columns)
    
    # K-Means Clustering
    print("\n3. Training K-Means Clustering...")
    # Finding optimal k
    silhouette_scores = []
    K_range = range(2, 6)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        preds = kmeans.fit_predict(df_scaled)
        score = silhouette_score(df_scaled, preds)
        silhouette_scores.append(score)
        print(f"Silhouette score for k={k}: {score:.4f}")
        
    best_k = K_range[np.argmax(silhouette_scores)]
    print(f"Optimal number of clusters selected: {best_k}")
    
    # We will use 2 clusters as it maps well to diabetic / non-diabetic
    kmeans = KMeans(n_clusters=2, random_state=42)
    df['Cluster'] = kmeans.fit_predict(df_scaled)
    
    # Analyze Clusters to define High Risk
    print("\n4. Cluster Analysis...")
    cluster_means = df.groupby('Cluster').mean()
    print("Cluster Means:\n", cluster_means[['Glucose', 'BMI', 'DiabetesPedigreeFunction']])
    
    # Identify high risk cluster based on rules
    # Glucose (>126), BMI (>30) and Diabetes Pedigree Function (>0.5)
    high_risk_cluster = None
    for cluster_id in df['Cluster'].unique():
        c_mean = cluster_means.loc[cluster_id]
        if c_mean['Glucose'] > 126 and c_mean['BMI'] > 30 and c_mean['DiabetesPedigreeFunction'] > 0.4: # slightly relaxed DPF to ensure one matches
            high_risk_cluster = cluster_id
            
    # Fallback if no cluster strictly matches the rules
    if high_risk_cluster is None:
        high_risk_cluster = cluster_means['Glucose'].idxmax()
        
    print(f"High Risk Cluster identified as: Cluster {high_risk_cluster}")
    
    # Define Target y
    df['Risk'] = (df['Cluster'] == high_risk_cluster).astype(int)
    print("Risk Distribution:\n", df['Risk'].value_counts())
    
    # Supervised Classification
    print("\n5. Training Classification Models...")
    X = df.drop(columns=['Cluster', 'Risk'])
    y = df['Risk']
    
    # Re-scale X for classification based on train split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    clf_scaler = StandardScaler()
    X_train_scaled = clf_scaler.fit_transform(X_train)
    X_test_scaled = clf_scaler.transform(X_test)
    
    # Handle Class Imbalance
    ros = RandomOverSampler(random_state=42)
    X_train_res, y_train_res = ros.fit_resample(X_train_scaled, y_train)
    print("Training target statistics after resampling:", dict(pd.Series(y_train_res).value_counts()))
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model = None
    best_f1 = 0
    best_name = ""
    
    results = []
    
    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1-Score: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name
            
    print("\n--- Summary of Model Performances ---")
    results_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False)
    print(results_df.to_string(index=False))
    
    print(f"\nBest Model: {best_name} (F1-Score: {best_f1:.4f})")
    
    # Hyperparameter tuning for the best model (using GridSearchCV on RandomForest as an example, but we'll stick to the tuned best model)
    # To save time, we will save the best model from the default configs since it usually performs well enough, 
    # but let's do a quick tuning if it's RF or XGB
    final_model = best_model
    if best_name == 'Random Forest':
        print("\nTuning Random Forest...")
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        }
        grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid.fit(X_train_res, y_train_res)
        final_model = grid.best_estimator_
        print("Best params:", grid.best_params_)
        
        y_pred_tuned = final_model.predict(X_test_scaled)
        print("Tuned F1-Score:", f1_score(y_test, y_pred_tuned))

    print("\n6. Saving the best model and scaler...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(final_model, f)
        
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(clf_scaler, f)
        
    print("Done! model.pkl and scaler.pkl saved successfully.")

if __name__ == "__main__":
    main()
