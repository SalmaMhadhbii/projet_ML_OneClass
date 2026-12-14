
import os
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_no"
)

OUTPUT_DIR = os.path.join(DATA_DIR, "preprocessed")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

X_train_normal = pd.read_csv(
    os.path.join(DATA_DIR, "X_train_no.csv")
)

X_test_mixed = pd.read_csv(
    os.path.join(DATA_DIR, "X_test.csv")
)

print("Dimensions initiales :")
print("Train NO :", X_train_normal.shape)
print("Test     :", X_test_mixed.shape)


# ==================================================
# 3. IDENTIFICATION DES VARIABLES
# ==================================================

numeric_columns = X_train_normal.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X_train_normal.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nVariables numériques :", len(numeric_columns))
print("Variables catégorielles :", len(categorical_columns))


# ==================================================
# 4. PREPROCESSING NUMERIQUE
# ==================================================

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==================================================
# 5. PREPROCESSING CATEGORIEL
# ==================================================

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==================================================
# 6. TRANSFORMATION COMPLETE
# ==================================================

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Apprentissage uniquement sur les clients NO
X_train_transformed = preprocessor.fit_transform(
    X_train_normal
)

# Application des mêmes transformations sur le test
X_test_transformed = preprocessor.transform(
    X_test_mixed
)



# ==================================================
# 7. VERIFICATION
# ==================================================

import numpy as np
from scipy import sparse

print("\nDimensions après preprocessing :")
print("Train :", X_train_transformed.shape)
print("Test  :", X_test_transformed.shape)

# Vérification des valeurs numériques
if sparse.issparse(X_train_transformed):
    train_values_valid = np.isfinite(
        X_train_transformed.data
    ).all()
else:
    train_values_valid = np.isfinite(
        X_train_transformed
    ).all()

if sparse.issparse(X_test_transformed):
    test_values_valid = np.isfinite(
        X_test_transformed.data
    ).all()
else:
    test_values_valid = np.isfinite(
        X_test_transformed
    ).all()

print("\nVérification des valeurs :")
print("Train valide :", train_values_valid)
print("Test valide  :", test_values_valid)


# ==================================================
# 8. SAUVEGARDE
# ==================================================

joblib.dump(
    preprocessor,
    os.path.join(OUTPUT_DIR, "preprocessor_no.joblib")
)

joblib.dump(
    X_train_transformed,
    os.path.join(OUTPUT_DIR, "X_train_normal.joblib")
)

joblib.dump(
    X_test_transformed,
    os.path.join(OUTPUT_DIR, "X_test_mixed.joblib")
)

print("\nPreprocessing terminé avec succès !")
