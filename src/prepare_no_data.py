
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

# ==================================================
# 1. CONFIGURATION DES CHEMINS
# ==================================================

BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/projet_ML_OneClass"

DATA_PATH = os.path.join(
    BASE_DIR, "data", "bank_marketing_clean.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)


# ==================================================
# 2. CHARGEMENT ET NETTOYAGE
# ==================================================

data = pd.read_csv(DATA_PATH, sep=";")

print("Dataset initial :", data.shape)

# Suppression des doublons
data = data.drop_duplicates()

# Suppression des variables non retenues
data = data.drop(columns=["duration", "campaign"])

# Création de la variable previously_contacted
data["previously_contacted"] = (
    data["pdays"] != 999
).astype(int)

# Remplacement de 999 par NaN
data["pdays"] = data["pdays"].replace(999, np.nan)

print("Dataset après nettoyage :", data.shape)


# ==================================================
# 3. SEPARATION DES CLASSES
# ==================================================

X = data.drop(columns=["y"])

# Encodage de la cible
y = data["y"].map({
    "no": 0,
    "yes": 1
})

# Extraction des clients NO et YES
X_no = X[y == 0].copy()
X_yes = X[y == 1].copy()

print("\nDistribution des classes :")
print("NO :", len(X_no))
print("YES :", len(X_yes))


# ==================================================
# 4. DIVISION DES CLIENTS NO
# ==================================================

X_train_no, X_test_no = train_test_split(
    X_no,
    test_size=0.33,
    random_state=0
)


# ==================================================
# 5. CONSTRUCTION DU JEU DE TEST
# ==================================================

# Le test contient :
# - Les clients NO non utilisés pour l'entraînement
# - Tous les clients YES

X_test = pd.concat(
    [X_test_no, X_yes],
    ignore_index=True
)

y_test = pd.Series(
    [0] * len(X_test_no) + [1] * len(X_yes),
    name="target"
)

# Mélange des observations du jeu de test
random_indices = X_test.sample(
    frac=1,
    random_state=0
).index

X_test = X_test.loc[random_indices].reset_index(drop=True)
y_test = y_test.loc[random_indices].reset_index(drop=True)


# ==================================================
# 6. SAUVEGARDE DES FICHIERS
# ==================================================

# Dossier dédié à l'expérience : entraînement sur NO
NO_EXPERIMENT_DIR = os.path.join(
    PROCESSED_DIR, "train_on_no"
)

os.makedirs(NO_EXPERIMENT_DIR, exist_ok=True)

X_train_no.to_csv(
    os.path.join(NO_EXPERIMENT_DIR, "X_train_no.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(NO_EXPERIMENT_DIR, "X_test.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(NO_EXPERIMENT_DIR, "y_test.csv"),
    index=False
)

print("\nFichiers sauvegardés dans :", NO_EXPERIMENT_DIR)


# ==================================================
# 7. VERIFICATION
# ==================================================

print("\n========== RESULTATS ==========")

print("X_train_no :", X_train_no.shape)
print("X_test     :", X_test.shape)
print("y_test     :", y_test.shape)

print("\nDistribution du jeu de test :")
print(y_test.value_counts().rename(index={
    0: "NO",
    1: "YES"
}))

print("\nPréparation terminée avec succès !")
