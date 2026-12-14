
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_no"
)

PREPROCESSING_DIR = os.path.join(
    DATA_DIR, "preprocessed"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results", "train_on_no"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

X_normal = joblib.load(
    os.path.join(
        PREPROCESSING_DIR, "X_train_normal.joblib"
    )
)

X_evaluation = joblib.load(
    os.path.join(
        PREPROCESSING_DIR, "X_test_mixed.joblib"
    )
)

y_evaluation = pd.read_csv(
    os.path.join(DATA_DIR, "y_test.csv")
)["target"].to_numpy()

print("Dimensions :")
print("Entraînement :", X_normal.shape)
print("Test :", X_evaluation.shape)


# ==================================================
# 3. ECHANTILLONNAGE POUR LE PREMIER TEST
# ==================================================

# On sélectionne 8 000 clients NO
# pour limiter le temps de calcul.

rng = np.random.RandomState(0)

sample_size = min(8000, X_normal.shape[0])

selected_indices = rng.choice(
    X_normal.shape[0],
    size=sample_size,
    replace=False
)

X_normal_sample = X_normal[selected_indices]

print("\nTaille de l'échantillon :", X_normal_sample.shape)


# ==================================================
# 4. ENTRAINEMENT ONE-CLASS SVM
# ==================================================

print("\nEntraînement du modèle...")

normality_detector = OneClassSVM(
    kernel="linear",
    nu=0.05,
    cache_size=1000
)

normality_detector.fit(X_normal_sample)

print("Entraînement terminé !")


# ==================================================
# 5. PREDICTION
# ==================================================

# +1 : observation normale (NO)
# -1 : observation anormale (YES)

raw_predictions = normality_detector.predict(
    X_evaluation
)

predicted_classes = np.where(
    raw_predictions == 1,
    0,
    1
)


# ==================================================
# 6. EVALUATION
# ==================================================

print("\n========== RESULTATS ==========")

accuracy = accuracy_score(
    y_evaluation, predicted_classes
)

balanced_accuracy = balanced_accuracy_score(
    y_evaluation, predicted_classes
)

precision = precision_score(
    y_evaluation, predicted_classes, zero_division=0
)

recall = recall_score(
    y_evaluation, predicted_classes, zero_division=0
)

f1 = f1_score(
    y_evaluation, predicted_classes, zero_division=0
)

print("Accuracy :", round(accuracy, 4))
print("Balanced Accuracy :", round(balanced_accuracy, 4))
print("Precision YES :", round(precision, 4))
print("Recall YES :", round(recall, 4))
print("F1-score YES :", round(f1, 4))

print("\nClassification Report :")
print(
    classification_report(
        y_evaluation,
        predicted_classes,
        target_names=["NO", "YES"],
        zero_division=0
    )
)

print("\nConfusion Matrix :")
print(
    confusion_matrix(
        y_evaluation,
        predicted_classes
    )
)


# ==================================================
# 7. SAUVEGARDE DU MODELE
# ==================================================

joblib.dump(
    normality_detector,
    os.path.join(RESULTS_DIR, "oneclass_linear_no.joblib")
)

print("\nModèle sauvegardé avec succès !")











import os
import joblib
import numpy as np
import pandas as pd

from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_no"
)

PREPROCESSING_DIR = os.path.join(DATA_DIR, "preprocessed")

RESULTS_DIR = os.path.join(
    BASE_DIR, "results", "train_on_no"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================================================
# 2. CHARGEMENT
# ==================================================

X_normal = joblib.load(
    os.path.join(PREPROCESSING_DIR, "X_train_normal.joblib")
)

X_evaluation = joblib.load(
    os.path.join(PREPROCESSING_DIR, "X_test_mixed.joblib")
)

y_evaluation = pd.read_csv(
    os.path.join(DATA_DIR, "y_test.csv")
)["target"].to_numpy()


# ==================================================
# 3. ECHANTILLON D'ENTRAINEMENT
# ==================================================

rng = np.random.RandomState(0)

selected_indices = rng.choice(
    X_normal.shape[0],
    size=8000,
    replace=False
)

X_normal_sample = X_normal[selected_indices]


# ==================================================
# 4. COMPARAISON DES MODELES RBF
# ==================================================

nu_values = [0.01, 0.05, 0.1]

results = []

for nu_value in nu_values:

    print("\nTest RBF avec nu =", nu_value)

    model = OneClassSVM(
        kernel="rbf",
        nu=nu_value,
        gamma="scale",
        cache_size=1000
    )

    model.fit(X_normal_sample)

    raw_predictions = model.predict(X_evaluation)

    predictions = np.where(
        raw_predictions == 1, 0, 1
    )

    precision = precision_score(
        y_evaluation, predictions, zero_division=0
    )

    recall = recall_score(
        y_evaluation, predictions, zero_division=0
    )

    f1 = f1_score(
        y_evaluation, predictions, zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_evaluation, predictions
    )

    results.append({
        "Kernel": "RBF",
        "Nu": nu_value,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Balanced Accuracy": balanced_accuracy
    })

    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("Balanced Accuracy :", round(balanced_accuracy, 4))


# ==================================================
# 5. TABLEAU COMPARATIF
# ==================================================

results_df = pd.DataFrame(results)

print("\n========== COMPARAISON RBF ==========")
print(
    results_df.sort_values(
        by="F1-score",
        ascending=False
    ).to_string(index=False)
)

results_df.to_csv(
    os.path.join(RESULTS_DIR, "rbf_comparison_no.csv"),
    index=False
)

print("\nRésultats sauvegardés !")







import os
import joblib
import numpy as np
import pandas as pd

from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = r"C:\Users\Toma\Desktop\tekupIng4\ML\projet_ML_OneClass"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "train_on_no"
)

PREPROCESSING_DIR = os.path.join(
    DATA_DIR, "preprocessed"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results", "train_on_no"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

X_normal = joblib.load(
    os.path.join(PREPROCESSING_DIR, "X_train_normal.joblib")
)

X_evaluation = joblib.load(
    os.path.join(PREPROCESSING_DIR, "X_test_mixed.joblib")
)

y_evaluation = pd.read_csv(
    os.path.join(DATA_DIR, "y_test.csv")
)["target"].to_numpy()


# ==================================================
# 3. ECHANTILLON D'ENTRAINEMENT
# ==================================================

rng = np.random.RandomState(0)

selected_indices = rng.choice(
    X_normal.shape[0],
    size=8000,
    replace=False
)

X_normal_sample = X_normal[selected_indices]


# ==================================================
# 4. CONFIGURATIONS A TESTER
# ==================================================

nu_values = [0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
gamma_values = ["scale", "auto"]

results = []

# ==================================================
# 5. ENTRAINEMENT ET EVALUATION
# ==================================================

for gamma_value in gamma_values:

    for nu_value in nu_values:

        print("\n================================")
        print("Gamma :", gamma_value)
        print("Nu :", nu_value)
        print("================================")

        model = OneClassSVM(
            kernel="rbf",
            nu=nu_value,
            gamma=gamma_value,
            cache_size=1000
        )

        model.fit(X_normal_sample)

        raw_predictions = model.predict(X_evaluation)

        predicted_classes = np.where(
            raw_predictions == 1, 0, 1
        )

        precision = precision_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        recall = recall_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        f1 = f1_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        balanced_accuracy = balanced_accuracy_score(
            y_evaluation,
            predicted_classes
        )

        results.append({
            "Kernel": "RBF",
            "Nu": nu_value,
            "Gamma": gamma_value,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Balanced Accuracy": balanced_accuracy
        })

        print("Precision :", round(precision, 4))
        print("Recall :", round(recall, 4))
        print("F1-score :", round(f1, 4))
        print("Balanced Accuracy :", round(balanced_accuracy, 4))


# ==================================================
# 6. COMPARAISON FINALE
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-score",
    ascending=False
)

print("\n========== CLASSEMENT DES MODELES ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(RESULTS_DIR, "rbf_tuning_results.csv"),
    index=False
)

print("\nRésultats sauvegardés avec succès !")








# ==================================================
# 8. TEST DU KERNEL POLYNOMIAL
# ==================================================

nu_values = [0.10, 0.20, 0.30]
gamma_values = ["scale", "auto"]
degree_values = [2, 3]

polynomial_results = []

for degree_value in degree_values:

    for gamma_value in gamma_values:

        for nu_value in nu_values:

            print("\n================================")
            print("Kernel : Polynomial")
            print("Degree :", degree_value)
            print("Gamma :", gamma_value)
            print("Nu :", nu_value)
            print("================================")

            model = OneClassSVM(
                kernel="poly",
                degree=degree_value,
                gamma=gamma_value,
                nu=nu_value,
                cache_size=1000
            )

            model.fit(X_normal_sample)

            raw_predictions = model.predict(X_evaluation)

            predicted_classes = np.where(
                raw_predictions == 1, 0, 1
            )

            precision = precision_score(
                y_evaluation,
                predicted_classes,
                zero_division=0
            )

            recall = recall_score(
                y_evaluation,
                predicted_classes,
                zero_division=0
            )

            f1 = f1_score(
                y_evaluation,
                predicted_classes,
                zero_division=0
            )

            balanced_accuracy = balanced_accuracy_score(
                y_evaluation,
                predicted_classes
            )

            polynomial_results.append({
                "Kernel": "Polynomial",
                "Degree": degree_value,
                "Gamma": gamma_value,
                "Nu": nu_value,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "Balanced Accuracy": balanced_accuracy
            })

            print("Precision :", round(precision, 4))
            print("Recall :", round(recall, 4))
            print("F1-score :", round(f1, 4))
            print("Balanced Accuracy :", round(balanced_accuracy, 4))


# ==================================================
# 9. CLASSEMENT DES MODELES POLYNOMIAL
# ==================================================

polynomial_df = pd.DataFrame(polynomial_results)

polynomial_df = polynomial_df.sort_values(
    by="F1-score",
    ascending=False
)

print("\n========== CLASSEMENT POLYNOMIAL ==========")
print(polynomial_df.to_string(index=False))

polynomial_df.to_csv(
    os.path.join(RESULTS_DIR, "polynomial_tuning_results.csv"),
    index=False
)

print("\nRésultats Polynomial sauvegardés !")






# ==================================================
# 10. TEST DU KERNEL SIGMOID
# ==================================================

nu_values = [0.10, 0.20, 0.30]
gamma_values = ["scale", "auto"]

sigmoid_results = []

for gamma_value in gamma_values:

    for nu_value in nu_values:

        print("\n================================")
        print("Kernel : Sigmoid")
        print("Gamma :", gamma_value)
        print("Nu :", nu_value)
        print("================================")

        model = OneClassSVM(
            kernel="sigmoid",
            nu=nu_value,
            gamma=gamma_value,
            cache_size=1000
        )

        model.fit(X_normal_sample)

        raw_predictions = model.predict(X_evaluation)

        predicted_classes = np.where(
            raw_predictions == 1, 0, 1
        )

        precision = precision_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        recall = recall_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        f1 = f1_score(
            y_evaluation,
            predicted_classes,
            zero_division=0
        )

        balanced_accuracy = balanced_accuracy_score(
            y_evaluation,
            predicted_classes
        )

        sigmoid_results.append({
            "Kernel": "Sigmoid",
            "Gamma": gamma_value,
            "Nu": nu_value,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Balanced Accuracy": balanced_accuracy
        })

        print("Precision :", round(precision, 4))
        print("Recall :", round(recall, 4))
        print("F1-score :", round(f1, 4))
        print("Balanced Accuracy :", round(balanced_accuracy, 4))


# ==================================================
# 11. CLASSEMENT SIGMOID
# ==================================================

sigmoid_df = pd.DataFrame(sigmoid_results)

sigmoid_df = sigmoid_df.sort_values(
    by="F1-score",
    ascending=False
)

print("\n========== CLASSEMENT SIGMOID ==========")
print(sigmoid_df.to_string(index=False))

sigmoid_df.to_csv(
    os.path.join(RESULTS_DIR, "sigmoid_tuning_results.csv"),
    index=False
)

print("\nRésultats Sigmoid sauvegardés !")







