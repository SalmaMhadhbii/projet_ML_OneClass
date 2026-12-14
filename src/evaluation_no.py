
import os
import joblib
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
# 1. CONFIGURATION DES CHEMINS
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "train_on_no")
PREPROCESSING_DIR = os.path.join(DATA_DIR, "preprocessed")

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_no")
EVALUATION_DIR = os.path.join(RESULTS_DIR, "evaluation")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(EVALUATION_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ==================================================
# 2. CHARGEMENT DES DONNEES ET DU MODELE
# ==================================================

X_test = joblib.load(
    os.path.join(PREPROCESSING_DIR, "X_test_mixed.joblib")
)

y_test = pd.read_csv(
    os.path.join(DATA_DIR, "y_test.csv"
    )
).squeeze()

best_model = joblib.load(
    os.path.join(RESULTS_DIR, "oneclass_rbf_best_no.joblib")
)

print("Données de test :", X_test.shape)
print("Modèle chargé avec succès.")

# ==================================================
# 3. PREDICTIONS
# ==================================================

# Le modèle retourne :
# +1 : comportement normal (NO)
# -1 : comportement anormal (YES)

predictions = best_model.predict(X_test)

y_pred = (predictions == -1).astype(int)

# ==================================================
# 4. CALCUL DES METRIQUES
# ==================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

print("\n========== RESULTATS FINAUX ==========")

print(f"Accuracy          : {accuracy:.4f}")
print(f"Precision         : {precision:.4f}")
print(f"Recall            : {recall:.4f}")
print(f"F1-score          : {f1:.4f}")
print(f"Balanced Accuracy : {balanced_accuracy:.4f}")

# ==================================================
# 5. RAPPORT DE CLASSIFICATION
# ==================================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    target_names=["NO", "YES"]
)

print(report)

with open(
    os.path.join(EVALUATION_DIR, "classification_report.txt"),
    "w"
) as file:
    file.write(report)

# ==================================================
# 6. MATRICE DE CONFUSION
# ==================================================

cm = confusion_matrix(y_test, y_pred)

print("\n========== MATRICE DE CONFUSION ==========")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NO", "YES"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - One-Class SVM (RBF)")
plt.savefig(
    os.path.join(FIGURES_DIR, "confusion_matrix_rbf.png")
)
plt.show()

# ==================================================
# 7. COURBE ROC ET AUC
# ==================================================

# Un score élevé indique une observation plus anormale.
anomaly_scores = -best_model.decision_function(X_test)

fpr, tpr, thresholds = roc_curve(y_test, anomaly_scores)
auc = roc_auc_score(y_test, anomaly_scores)

print(f"\nAUC : {auc:.4f}")

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"RBF (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - One-Class SVM (RBF)")
plt.legend()
plt.grid()
plt.savefig(
    os.path.join(FIGURES_DIR, "roc_curve_rbf.png")
)
plt.show()

# ==================================================
# 8. SAUVEGARDE DES RESULTATS
# ==================================================

results = pd.DataFrame([{
    "Kernel": "RBF",
    "Nu": 0.21,
    "Gamma": "scale",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Balanced Accuracy": balanced_accuracy,
    "AUC": auc
}])

results.to_csv(
    os.path.join(EVALUATION_DIR, "final_results_rbf.csv"),
    index=False
)

print("\nEvaluation terminée avec succès !")






import os
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_no")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

# ==================================================
# 2. CHARGEMENT DES RESULTATS
# ==================================================

results = pd.read_csv(
    os.path.join(RESULTS_DIR, "kernel_comparison_no.csv")
)

print("\n========== COMPARAISON DES KERNELS ==========")
print(results.to_string(index=False))

# ==================================================
# 3. COMPARAISON DES F1-SCORES
# ==================================================

plt.figure(figsize=(8, 5))

plt.bar(results["Kernel"], results["F1"])

plt.title("F1-score Comparison Between Kernels")
plt.xlabel("Kernel")
plt.ylabel("F1-score")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "kernel_f1_comparison.png")
)

plt.show()

# ==================================================
# 4. COMPARAISON DES BALANCED ACCURACY
# ==================================================

plt.figure(figsize=(8, 5))

plt.bar(results["Kernel"], results["Balanced Accuracy"])

plt.title("Balanced Accuracy Comparison Between Kernels")
plt.xlabel("Kernel")
plt.ylabel("Balanced Accuracy")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "kernel_balanced_accuracy.png")
)

plt.show()

print("\nComparaison terminée avec succès !")





import os
import pandas as pd

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_no")

# Best results obtained during kernel comparison
kernel_results = pd.DataFrame([
    {
        "Kernel": "Linear",
        "Nu": 0.05,
        "Precision": 0.3382,
        "Recall": 0.0701,
        "F1-score": 0.1161,
        "Balanced Accuracy": 0.5087
    },
    {
        "Kernel": "RBF",
        "Nu": 0.21,
        "Precision": 0.5112,
        "Recall": 0.5762,
        "F1-score": 0.5418,
        "Balanced Accuracy": 0.6821
    },
    {
        "Kernel": "Polynomial",
        "Nu": 0.30,
        "Precision": 0.1910,
        "Recall": 0.1856,
        "F1-score": 0.1882,
        "Balanced Accuracy": 0.4415
    },
    {
        "Kernel": "Sigmoid",
        "Nu": 0.30,
        "Precision": 0.3822,
        "Recall": 0.4790,
        "F1-score": 0.4252,
        "Balanced Accuracy": 0.5906
    }
])

kernel_results.to_csv(
    os.path.join(RESULTS_DIR, "kernel_comparison_no.csv"),
    index=False
)

print(kernel_results.to_string(index=False))
print("\nComparison file saved successfully!")


import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

RESULTS_DIR = os.path.join(BASE_DIR, "results", "train_on_no")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

results = pd.read_csv(
    os.path.join(RESULTS_DIR, "kernel_comparison_no.csv")
)

# F1-score comparison
plt.figure(figsize=(8, 5))

plt.bar(results["Kernel"], results["F1-score"])

plt.title("F1-score Comparison Between Kernels")
plt.xlabel("Kernel")
plt.ylabel("F1-score")
plt.ylim(0, 0.7)
plt.grid(axis="y", alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "kernel_f1_comparison.png"),
    bbox_inches="tight"
)

plt.show()

# Balanced Accuracy comparison
plt.figure(figsize=(8, 5))

plt.bar(results["Kernel"], results["Balanced Accuracy"])

plt.title("Balanced Accuracy Comparison Between Kernels")
plt.xlabel("Kernel")
plt.ylabel("Balanced Accuracy")
plt.ylim(0, 0.8)
plt.grid(axis="y", alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "kernel_balanced_accuracy.png"),
    bbox_inches="tight"
)

plt.show()

print("Comparison graphs saved successfully!")

