import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

# 1. Fetch Dataset (ID 572: Taiwanese Bankruptcy Prediction)
csv_path = 'taiwanese_bankruptcy.csv'
if os.path.exists(csv_path):
    print("Loading dataset from local cache...")
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
else:
    print("Downloading dataset from UCI repository...")
    dataset = fetch_ucirepo(id=572)
    X = dataset.data.features
    y = dataset.data.targets.iloc[:, 0]
    
    # Save to a single CSV file for future runs
    df = pd.concat([X, y], axis=1)
    df.to_csv(csv_path, index=False)

# 2. Stratified Train-Test Split (80/20)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=23
)

# --- Dataset 1: Random Forest (Raw) ---
X_train_rf = X_train_raw.copy()
X_test_rf = X_test_raw.copy()

# --- Dataset 2: LASSO, SVM, Neural Network (Scaled & Log-Transformed) ---
X_train_processed = X_train_raw.copy()
X_test_processed = X_test_raw.copy()

# Log transform right-skewed features (skew > 1)
skewness = X_train_raw.skew()
skewed_features = skewness[skewness > 1].index
c = 1e-6 # small constant to handle zeros

for feat in skewed_features:
    X_train_processed[feat] = np.log(X_train_raw[feat] + c)
    X_test_processed[feat] = np.log(X_test_raw[feat] + c)

# Standard Scaling
scaler = StandardScaler()
X_train_processed = pd.DataFrame(
    scaler.fit_transform(X_train_processed), 
    columns=X_train_processed.columns,
    index=X_train_processed.index
)
X_test_processed = pd.DataFrame(
    scaler.transform(X_test_processed),
    columns=X_test_processed.columns,
    index=X_test_processed.index
)

# Note: Two distinct datasets are ready for model fitting:
# 1. (X_train_rf, X_test_rf) -> Random Forest
# 2. (X_train_processed, X_test_processed) -> LASSO, SVM, Neural Network
