# stunting_xgboost.py
# ============================================
# DETEKSI STUNTING BALITA - XGBOOST CLASSIFIER
# ============================================

import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score

# -------- Paths --------
DATA_PATH = "data_balita.csv"         # pastikan file ini ada
OUT_DIR = "model_artifacts"           # folder output
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_PATH = os.path.join(OUT_DIR, "xgb_stunting_model.joblib")
LABEL_MAP_PATH = os.path.join(OUT_DIR, "label_mapping.json")
EXPECTED_COLS_PATH = os.path.join(OUT_DIR, "expected_columns.json")
EVAL_REPORT = os.path.join(OUT_DIR, "evaluation_report.txt")

# ============================================
# 1. LOAD DATA
# ============================================
print("Membaca:", DATA_PATH)
df = pd.read_csv(DATA_PATH)
print("Ukuran dataset:", df.shape)
print(df.head())

# === Normalize gender strings (keep original column 'Jenis Kelamin' as categorical) ===
if 'Jenis Kelamin' in df.columns:
    df['Jenis Kelamin'] = df['Jenis Kelamin'].astype(str).str.strip().str.lower()

# ============================================
# 2. CEK INFO & MISSING VALUES
# ============================================
print("\nInfo dataset:")
print(df.info())
print("\nDescriptive stats:")
print(df.describe(include=[np.number]))
print("\nMissing values per column:")
print(df.isna().sum())

# ============================================
# 3. TENTUKAN KOLOM TARGET (auto-detect)
# ============================================
preferred_names = ["Status Gizi", "status gizi", "status_gizi", "stunting", "Stunting"]

def detect_target_column(df):
    for n in preferred_names:
        if n in df.columns:
            return n
    for c in df.columns:
        low = c.lower()
        if 'status' in low or 'gizi' in low or 'stunt' in low:
            return c
    keywords = ['stunt', 'stunted', 'severely', 'normal', 'tinggi', 'pendek', 'stunting']
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith('category'):
            vals = df[c].astype(str).str.lower().unique()
            for v in vals:
                if any(k in v for k in keywords):
                    return c
    return None

TARGET_NAME = detect_target_column(df)
if TARGET_NAME is None:
    raise ValueError(f"Tidak dapat menemukan kolom target otomatis. Kolom tersedia: {list(df.columns)}")
print(f"\nMenggunakan kolom target: {TARGET_NAME}")

y_raw = df[TARGET_NAME].astype(str).str.strip()
X = df.drop(columns=[TARGET_NAME]).copy()

# Convert target to categorical codes and save category ordering
y_cat = y_raw.astype('category')
label_categories = y_cat.cat.categories.tolist()  # ordered categories (string)
y = y_cat.cat.codes  # numeric labels 0..K-1

print("\nLabel categories (saved):", label_categories)
print("\nDistribusi target (proporsi):")
print(y.value_counts(normalize=True))

# ============================================
# 4. PREPROCESSING PIPELINE
# ============================================
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

print("\nFitur numerik:", numeric_cols)
print("Fitur kategorikal:", categorical_cols)

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Save expected raw input columns (X columns before pipeline) for API to construct input properly
expected_input_columns = X.columns.tolist()
with open(EXPECTED_COLS_PATH, 'w', encoding='utf-8') as f:
    json.dump(expected_input_columns, f, ensure_ascii=False, indent=2)
print(f"Expected input columns saved to: {EXPECTED_COLS_PATH}")

# ============================================
# 5. SPLIT DATA
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# ============================================
# 6. MODEL XGBOOST
# ============================================
try:
    import xgboost as xgb
except ImportError:
    print("xgboost belum terpasang, menginstall...")
    os.system(f"{sys.executable} -m pip install xgboost -q")
    import xgboost as xgb

from xgboost import XGBClassifier

xgb_clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', xgb_clf)
])

param_grid = {
    'classifier__n_estimators': [50, 100],
    'classifier__max_depth': [3, 6],
    'classifier__learning_rate': [0.1, 0.01]
}

gs = GridSearchCV(pipe, param_grid, cv=3,
                  scoring='roc_auc' if len(y.unique()) == 2 else 'accuracy',
                  n_jobs=-1, verbose=2)

print("\nMulai training dan GridSearchCV ...")
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
print("Best CV score:", gs.best_score_)

# ============================================
# 7. EVALUASI
# ============================================
best = gs.best_estimator_
y_pred = best.predict(X_test)

acc = accuracy_score(y_test, y_pred)
clf_report = classification_report(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)

report = f"""
=== HASIL EVALUASI MODEL XGBOOST ===

Best Params: {gs.best_params_}
Accuracy: {acc}

Classification Report:
{clf_report}

Confusion Matrix:
{conf_mat}
"""

print(report)
with open(EVAL_REPORT, "w", encoding='utf-8') as f:
    f.write(report)
print("Laporan evaluasi tersimpan di:", EVAL_REPORT)

# ROC Curve (jika binary)
if len(np.unique(y_test)) == 2 and hasattr(best.named_steps['classifier'], "predict_proba"):
    try:
        y_proba = best.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
        print(f"\nROC AUC: {auc:.4f}")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1], '--')
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.show()
    except Exception as e:
        print("Gagal plot ROC:", e)

# ============================================
# 8. FEATURE IMPORTANCE (optional)
# ============================================
try:
    cat_trans = best.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    ohe_cols = cat_trans.get_feature_names_out(categorical_cols).tolist()
except Exception:
    ohe_cols = []

feature_names = numeric_cols + ohe_cols
try:
    importances = best.named_steps['classifier'].feature_importances_
    if len(importances) == len(feature_names):
        imp_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        print("\nFeature Importance:")
        print(imp_df.head(20))
        imp_df.head(20).plot(kind='barh', x='feature', y='importance', figsize=(8, 6))
        plt.gca().invert_yaxis()
        plt.show()
except Exception as e:
    print("Could not compute feature importances:", e)

# ============================================
# 9. SIMPAN MODEL + LABEL MAPPING
# ============================================
joblib.dump(best, MODEL_PATH)
print("\nModel pipeline tersimpan di:", MODEL_PATH)

# Save label categories so API can map numeric -> original string consistently
with open(LABEL_MAP_PATH, 'w', encoding='utf-8') as f:
    json.dump(label_categories, f, ensure_ascii=False, indent=2)
print("Label mapping (categories) tersimpan di:", LABEL_MAP_PATH)

# Contoh prediksi kecil (optional)
print("\nContoh prediksi pada 5 data pertama dari test set:")
sample_X = X_test.iloc[:5]
print(sample_X)
print("Prediksi numeric:", best.predict(sample_X))
# Map pred numeric -> label string
print("Prediksi label:", [label_categories[int(p)] for p in best.predict(sample_X)])
