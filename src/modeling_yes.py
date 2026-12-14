
import os
import joblib

from sklearn.svm import OneClassSVM

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

PREPROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_yes", "preprocessed"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_yes")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==================================================
# 2. LOAD PREPROCESSED DATA
# ==================================================

X_train_yes = joblib.load(
    os.path.join(PREPROCESSED_DIR, "X_train_yes.joblib")
)

print("YES training data:", X_train_yes.shape)

# ==================================================
# 3. CREATE AND TRAIN MODEL
# ==================================================

model_yes = OneClassSVM(
    kernel="rbf",
    nu=0.05,
    gamma="scale"
)

model_yes.fit(X_train_yes)

print("\nModel trained successfully!")

# ==================================================
# 4. SAVE MODEL
# ==================================================

MODEL_PATH = os.path.join(
    RESULTS_DIR, "oneclass_rbf_yes.joblib"
)

joblib.dump(model_yes, MODEL_PATH)

print("\nModel saved successfully!")
print("Model path:", MODEL_PATH)

# ==================================================
# 5. DISPLAY MODEL CONFIGURATION
# ==================================================

print("\n========== MODEL CONFIGURATION ==========")
print("Algorithm:", "One-Class SVM")
print("Kernel:", "RBF")
print("Nu:", 0.05)
print("Gamma:", "scale")
