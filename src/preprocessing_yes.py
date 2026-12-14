import os
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "train_on_yes")
OUTPUT_DIR = os.path.join(DATA_DIR, "preprocessed")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

X_train_yes = pd.read_csv(
    os.path.join(DATA_DIR, "X_train_yes.csv")
)

X_test_mixed = pd.read_csv(
    os.path.join(DATA_DIR, "X_test.csv")
)

print("Training YES:", X_train_yes.shape)
print("Mixed test:", X_test_mixed.shape)

# ==================================================
# 3. IDENTIFY FEATURE TYPES
# ==================================================

numeric_columns = X_train_yes.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X_train_yes.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNumerical features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))

# ==================================================
# 4. CREATE PREPROCESSING PIPELINES
# ==================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# ==================================================
# 5. FIT ON YES TRAINING DATA ONLY
# ==================================================

X_train_processed = preprocessor.fit_transform(X_train_yes)

# Transform test data without fitting
X_test_processed = preprocessor.transform(X_test_mixed)

# ==================================================
# 6. CHECK RESULTS
# ==================================================

def check_values(matrix):
    if hasattr(matrix, "data"):
        values = matrix.data
    else:
        values = matrix

    return np.isfinite(values).all()

print("\nTraining data valid:", check_values(X_train_processed))
print("Test data valid:", check_values(X_test_processed))

print("\nProcessed training:", X_train_processed.shape)
print("Processed test:", X_test_processed.shape)

# ==================================================
# 7. SAVE PREPROCESSOR AND PROCESSED DATA
# ==================================================

joblib.dump(
    preprocessor,
    os.path.join(OUTPUT_DIR, "preprocessor_yes.joblib")
)

joblib.dump(
    X_train_processed,
    os.path.join(OUTPUT_DIR, "X_train_yes.joblib")
)

joblib.dump(
    X_test_processed,
    os.path.join(OUTPUT_DIR, "X_test_mixed.joblib")
)

print("\nPreprocessing completed successfully!")