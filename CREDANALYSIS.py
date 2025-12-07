import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
from imblearn.over_sampling import SMOTE

plt.style.use('ggplot')

# --- Data Acquisition ---
if not os.path.exists('german-credit-card.zip'):
    !pip install -q imbalanced-learn
    !kaggle datasets download -d arunjangir245/german-credit-card --force
    !unzip -o german-credit-card.zip -d .

csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("Dataset not found.")

df = pd.read_csv(csv_files[0])

if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# --- Preprocessing ---
target_col = 'Risk'
df[target_col] = df[target_col].map({'Good': 0, 'Bad': 1})

X = df.drop(target_col, axis=1)
y = df[target_col]

X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

# --- Modeling ---
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_resampled, y_train_resampled)
y_prob = rf_model.predict_proba(X_test_scaled)[:, 1]

# --- Threshold Tuning ---
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
fscore = (2 * precision * recall) / (precision + recall)
ix = np.argmax(fscore)
optimal_threshold = thresholds[ix]

y_pred_optimized = (y_prob >= optimal_threshold).astype(int)

# --- Evaluation & Visualization ---
print(f"Optimal Threshold: {optimal_threshold:.4f}")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred_optimized))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

cm = confusion_matrix(y_test, y_pred_optimized)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax[0])
ax[0].set_title('Confusion Matrix')
ax[0].set_xlabel('Predicted')
ax[0].set_ylabel('Actual')

fpr, tpr, _ = roc_curve(y_test, y_prob)
ax[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc_score(y_test, y_prob):.2f}')
ax[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax[1].set_title('ROC Curve')
ax[1].set_xlabel('FPR')
ax[1].set_ylabel('TPR')
ax[1].legend()

importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:10]
sns.barplot(x=importances[indices], y=X_encoded.columns[indices], palette="viridis", ax=ax[2])
ax[2].set_title('Top 10 Feature Importances')

plt.tight_layout()
plt.show()
