
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/projet_ML_OneClass"

DATA_PATH = os.path.join(
    BASE_DIR, "data", "bank_marketing_clean.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)


# =====================================================
# 2. LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 50)
print("INITIAL DATASET")
print("=" * 50)

print("Shape:", df.shape)


# =====================================================
# 3. CREATE PREVIOUS CONTACT INDICATOR
# =====================================================

df["previously_contacted"] = (
    df["pdays"] != 999
).astype(int)

# 999 means the client was not previously contacted
df["pdays"] = df["pdays"].replace(999, float("nan"))

print("\nPrevious contact distribution:")
print(df["previously_contacted"].value_counts())


# =====================================================
# 4. REMOVE UNAVAILABLE / LEAKAGE FEATURES
# =====================================================

columns_to_drop = ["duration", "campaign"]

df = df.drop(columns=columns_to_drop)

print("\nRemoved columns:", columns_to_drop)


# =====================================================
# 5. SEPARATE FEATURES AND TARGET
# =====================================================

X = df.drop(columns=["y"])

y = df["y"].map({
    "no": 0,
    "yes": 1
})

print("\nOriginal target distribution:")
print(y.value_counts())


# =====================================================
# 6. SEPARATE THE TWO CLASSES
# =====================================================

# YES class
X_yes = X[y == 1]
y_yes = y[y == 1]

# NO class
X_no = X[y == 0]
y_no = y[y == 0]

print("\nYES observations:", len(X_yes))
print("NO observations:", len(X_no))


# =====================================================
# 7. SPLIT ONLY THE YES CLASS
# =====================================================

X_train_yes, X_test_yes, y_train_yes, y_test_yes = train_test_split(
    X_yes,
    y_yes,
    test_size=0.33,
    random_state=0
)

print("\nTraining YES data:", X_train_yes.shape)
print("Testing YES data:", X_test_yes.shape)


# =====================================================
# 8. BUILD THE FINAL TEST SET
# =====================================================

# Combine remaining YES observations with all NO observations
X_test = pd.concat([X_test_yes, X_no], axis=0)
y_test = pd.concat([y_test_yes, y_no], axis=0)

# Shuffle test observations
test_data = X_test.copy()
test_data["y"] = y_test

test_data = test_data.sample(
    frac=1,
    random_state=0
)

X_test = test_data.drop(columns=["y"])
y_test = test_data["y"]


# =====================================================
# 9. SAVE PREPARED DATA
# =====================================================

# Remove old prepared CSV files to avoid confusion
files_to_remove = [
    "X_train.csv",
    "X_train_yes.csv",
    "X_test.csv",
    "y_train.csv",
    "y_test.csv",
    "X_test_yes.csv",
    "y_test_yes.csv"
]

for filename in files_to_remove:
    file_path = os.path.join(PROCESSED_DIR, filename)

    if os.path.exists(file_path):
        os.remove(file_path)


X_train_yes.to_csv(
    os.path.join(PROCESSED_DIR, "X_train_yes.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(PROCESSED_DIR, "X_test.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(PROCESSED_DIR, "y_test.csv"),
    index=False
)


# =====================================================
# 10. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 50)
print("ONE-CLASS DATA PREPARATION COMPLETED")
print("=" * 50)

print("\nX_train_yes:", X_train_yes.shape)
print("X_test:", X_test.shape)

print("\nTraining target distribution:")
print(y_train_yes.value_counts())

print("\nTest target distribution:")
print(y_test.value_counts())

print("\nTest target percentages:")
print(y_test.value_counts(normalize=True) * 100)

print("\nMissing values in X_train_yes:")
print(X_train_yes.isnull().sum())

print("\nMissing values in X_test:")
print(X_test.isnull().sum())

print("\nFiles saved in:", PROCESSED_DIR)
