import pandas as pd
import numpy as np
import sys
import os

# Add all_features directory to path to import CustomBaggingClassifier
sys.path.append(os.path.join(os.path.dirname(__file__), 'all_features'))

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from all_features.custom_bagging import CustomBaggingClassifier
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

try:
    df = pd.read_csv("all_features/turning_pd_features.csv")
except FileNotFoundError:
    print("Dataset not found. Please ensure 'all_features/turning_pd_features.csv' exists.")
    exit(1)

X = df.drop(["label", "filename"], axis=1, errors="ignore")
y = df["label"]

print(f"Loaded dataset with {len(X)} samples and {X.shape[1]} original features.")

# Base Estimator identical to train_model.py
base_tree = DecisionTreeClassifier(
    min_samples_leaf=4,
    max_depth=8,
    random_state=42
)

# ── Model 1: All Features ──
model_all = CustomBaggingClassifier(
    base_estimator=base_tree,
    n_estimators=150, # Scaled down from 1000 for faster cross-validation
    max_samples=0.75,
    max_features=0.75,
    random_state=42
)

# ── Model 2: PCA (4 components) ──
model_pca_ensemble = CustomBaggingClassifier(
    base_estimator=base_tree,
    n_estimators=150, 
    max_samples=0.75,
    max_features=0.75, 
    random_state=42
)

# ── Cross Validation Evaluation ──
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\nRunning 5-Fold Cross Validation... (This may take a moment)")
metrics_all = {'acc': [], 'f1': []}
metrics_pca = {'acc': [], 'f1': []}

for train_idx, test_idx in cv.split(X, y):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    # Train & Eval: All Features
    model_all.fit(X_train.values, y_train.values)
    preds_all = model_all.predict(X_test.values)
    metrics_all['acc'].append(accuracy_score(y_test, preds_all))
    metrics_all['f1'].append(f1_score(y_test, preds_all))
    
    # Train & Eval: PCA
    scaler = StandardScaler()
    pca = PCA(n_components=4)
    X_train_pca = pca.fit_transform(scaler.fit_transform(X_train))
    X_test_pca = pca.transform(scaler.transform(X_test))

    model_pca_ensemble.fit(X_train_pca, y_train.values)
    preds_pca = model_pca_ensemble.predict(X_test_pca)
    metrics_pca['acc'].append(accuracy_score(y_test, preds_pca))
    metrics_pca['f1'].append(f1_score(y_test, preds_pca))

print("\n" + "="*55)
print("              PERFORMANCE COMPARISON")
print("="*55)
print(f"Method 1: Native Features ({X.shape[1]} original raw features)")
print(f"  Mean Accuracy: {np.mean(metrics_all['acc']):.4f} ± {np.std(metrics_all['acc']):.4f}")
print(f"  Mean F1 Score: {np.mean(metrics_all['f1']):.4f} ± {np.std(metrics_all['f1']):.4f}")
print("-" * 55)
print("Method 2: PCA Transformed (Top 4 Principal Components)")
print(f"  Mean Accuracy: {np.mean(metrics_pca['acc']):.4f} ± {np.std(metrics_pca['acc']):.4f}")
print(f"  Mean F1 Score: {np.mean(metrics_pca['f1']):.4f} ± {np.std(metrics_pca['f1']):.4f}")
print("="*55)
