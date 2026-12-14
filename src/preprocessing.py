
import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from scipy import sparse

# 1. Charger les données
X_train = pd.read_csv("data/processed/X_train_yes.csv", sep=",")
X_test = pd.read_csv("data/processed/X_test.csv", sep=",")

# 2. Identifier les variables
numeric_features = X_train.select_dtypes(include="number").columns
categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns

print("Variables numériques :", len(numeric_features))
print("Variables catégorielles :", len(categorical_features))

# 3. Prétraitement numérique
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 4. Prétraitement catégoriel
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 5. Combiner les traitements
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 6. Apprendre sur les données YES d'entraînement
X_train_processed = preprocessor.fit_transform(X_train)

# 7. Transformer les données de test
X_test_processed = preprocessor.transform(X_test)

# 8. Vérifier les dimensions
print("\nDimensions après preprocessing :")
print("X_train :", X_train_processed.shape)
print("X_test :", X_test_processed.shape)

# 9. Vérifier les valeurs
if sparse.issparse(X_train_processed):
    valid = np.isfinite(X_train_processed.data).all()
else:
    valid = np.isfinite(X_train_processed).all()

print("Valeurs valides :", valid)

# 10. Sauvegarder
joblib.dump(preprocessor, "data/processed/preprocessor.joblib")
joblib.dump(X_train_processed, "data/processed/X_train_processed.joblib")
joblib.dump(X_test_processed, "data/processed/X_test_processed.joblib")

print("\nPreprocessing terminé avec succès !")
