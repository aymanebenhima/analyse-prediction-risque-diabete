import pickle
import warnings
from src.data_preprocessing import load_and_clean_data
from src.clustering import perform_clustering
from src.model_training import train_evaluate_models

warnings.filterwarnings('ignore')

def main():
    # 1. Load and clean data
    df = load_and_clean_data('data/dataset-diabete.csv')
    
    # 2. Cluster data
    df_clustered = perform_clustering(df)
    
    # 3. Train models
    best_model, scaler = train_evaluate_models(df_clustered)
    
    # 4. Save models
    print("\n6. Saving the best model and scaler...")
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
        
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("Done! model.pkl and scaler.pkl saved successfully in the 'models' directory.")

if __name__ == "__main__":
    main()
