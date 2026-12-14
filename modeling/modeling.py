
# Importation des bibliothèques
import joblib
import numpy as np

from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 1. Charger les données prétraitées
X_train = joblib.load("data/processed/X_train_processed.joblib")
X_test = joblib.load("data/processed/X_test_processed.joblib")

# 2. Charger les vraies classes du test
y_test = np.array(
    __import__("pandas").read_csv(
        "data/processed/y_test.csv", sep=";"
    )
).ravel()

# 3. Créer le modèle One-Class SVM
model = svm.OneClassSVM(
    kernel="linear",
    nu=0.5
)

# 4. Entraîner le modèle uniquement sur les clients YES
model.fit(X_train)

# 5. Faire les prédictions
pred = model.predict(X_test)

# 6. Convertir les prédictions
# +1 = YES (normal)
# -1 = NO (anomalie)
pred = np.where(pred == 1, 1, 0)

# 7. Évaluer le modèle
print("Accuracy :", accuracy_score(y_test, pred))

print("\nClassification Report :")
print(classification_report(y_test, pred, target_names=["NO", "YES"]))

print("\nConfusion Matrix :")
print(confusion_matrix(y_test, pred))
