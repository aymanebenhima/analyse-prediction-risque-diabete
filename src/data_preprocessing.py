import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath='data/dataset-diabete.csv'):
    print("1. Loading Data...")
    df = pd.read_csv(filepath)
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
    
    return df
