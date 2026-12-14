
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_yes"
)

PREPROCESSED_DIR = os.path.join(DATA_DIR, "preprocessed")

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_yes")
EVALUATION_DIR = os.path.join(RESULTS_DIR, "evaluation")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(EVALUATION_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ==================================================
# 2. LOAD MODEL AND TEST DATA
# ==================================================

model = joblib.load(
    os.path.join(RESULTS_DIR, "oneclass_rbf_yes.joblib")
)

X_test = joblib.load(
    os.path.join(PREPROCESSED_DIR, "X_test_mixed.joblib")
)

y_test = pd.read_csv(
    os.path.join(DATA_DIR, "y_test.csv")
)["target"].to_numpy()

print("Test data:", X_test.shape)
print("Target data:", y_test.shape)

# ==================================================
# 3. MAKE PREDICTIONS
# ==================================================

predictions_raw = model.predict(X_test)

# +1 = normal YES
# -1 = anomaly NO
y_pred = (predictions_raw == 1).astype(int)

# Decision scores: higher values indicate more YES-like observations
y_scores = model.decision_function(X_test)

# ==================================================
# 4. CALCULATE EVALUATION METRICS
# ==================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
balanced_acc = balanced_accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_scores)

print("\n========== FINAL RESULTS ==========")
print(f"Accuracy          : {accuracy:.4f}")
print(f"Precision         : {precision:.4f}")
print(f"Recall            : {recall:.4f}")
print(f"F1-score          : {f1:.4f}")
print(f"Balanced Accuracy : {balanced_acc:.4f}")
print(f"ROC-AUC           : {auc:.4f}")

# ==================================================
# 5. CLASSIFICATION REPORT
# ==================================================

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["NO", "YES"],
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open(
    os.path.join(EVALUATION_DIR, "classification_report_yes.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# ==================================================
# 6. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n========== CONFUSION MATRIX ==========")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NO", "YES"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - One-Class SVM (YES)")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "confusion_matrix_yes.png"),
    dpi=300
)

plt.show()
plt.close()

# ==================================================
# 7. ROC CURVE
# ==================================================

fpr, tpr, thresholds = roc_curve(y_test, y_scores)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - One-Class SVM (YES)")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "roc_curve_yes.png"),
    dpi=300
)

plt.show()
plt.close()

# ==================================================
# 8. SAVE FINAL METRICS
# ==================================================

results = pd.DataFrame([{
    "Model": "One-Class SVM RBF",
    "Training_Class": "YES",
    "Nu": 0.05,
    "Gamma": "scale",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Balanced_Accuracy": balanced_acc,
    "ROC_AUC": auc
}])

results.to_csv(
    os.path.join(EVALUATION_DIR, "final_results_yes.csv"),
    index=False
)

print("\nEvaluation completed successfully!")
print("Results saved in:", EVALUATION_DIR)
print("Figures saved in:", FIGURES_DIR)
