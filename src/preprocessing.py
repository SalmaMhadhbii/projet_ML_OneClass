
# Importation des bibliothèques
import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from scipy import sparse

import os

os.chdir(r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass")

print("Nouveau répertoire :", os.getcwd())
print("Contenu :", os.listdir())

# 1. Charger les données préparées
X_train = pd.read_csv("data/processed/X_train_yes.csv", sep=";")
X_test = pd.read_csv("data/processed/X_test.csv", sep=";")

# 2. Identifier les variables numériques et catégorielles
numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X_train.select_dtypes(include=["object"]).columns

# 3. Prétraitement des variables numériques
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 4. Prétraitement des variables catégorielles
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 5. Combiner les deux prétraitements
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 6. Apprendre le prétraitement sur les données d'entraînement
X_train_processed = preprocessor.fit_transform(X_train)

# 7. Appliquer le même prétraitement aux données de test
X_test_processed = preprocessor.transform(X_test)

# 8. Vérifier les résultats
print("Dimensions après preprocessing :")
print("X_train :", X_train_processed.shape)
print("X_test :", X_test_processed.shape)

# Vérifier l'absence de valeurs infinies ou NaN
if sparse.issparse(X_train_processed):
    print("Valeurs valides :", np.isfinite(X_train_processed.data).all())
else:
    print("Valeurs valides :", np.isfinite(X_train_processed).all())

# 9. Sauvegarder le prétraitement et les données transformées
joblib.dump(preprocessor, "data/processed/preprocessor.joblib")
joblib.dump(X_train_processed, "data/processed/X_train_processed.joblib")
joblib.dump(X_test_processed, "data/processed/X_test_processed.joblib")

print("\nPreprocessing terminé avec succès !")
