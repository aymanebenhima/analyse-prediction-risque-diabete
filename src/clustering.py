import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def perform_clustering(df):
    print("\n2. Scaling Features for Clustering...")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled_features, columns=df.columns)
    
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
    
    print("\n4. Cluster Analysis...")
    cluster_means = df.groupby('Cluster').mean()
    print("Cluster Means:\n", cluster_means[['Glucose', 'BMI', 'DiabetesPedigreeFunction']])
    
    # Identify high risk cluster based on rules
    high_risk_cluster = None
    for cluster_id in df['Cluster'].unique():
        c_mean = cluster_means.loc[cluster_id]
        if c_mean['Glucose'] > 126 and c_mean['BMI'] > 30 and c_mean['DiabetesPedigreeFunction'] > 0.4:
            high_risk_cluster = cluster_id
            
    # Fallback
    if high_risk_cluster is None:
        high_risk_cluster = cluster_means['Glucose'].idxmax()
        
    print(f"High Risk Cluster identified as: Cluster {high_risk_cluster}")
    
    # Define Target y
    df['Risk'] = (df['Cluster'] == high_risk_cluster).astype(int)
    print("Risk Distribution:\n", df['Risk'].value_counts())
    
    return df
