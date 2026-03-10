from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Charger les données
data = load_breast_cancer()
X = data.data
y = data.target

# 2. Séparer train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Créer la pipeline (prétraitement + modèle)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

# 4. Entraîner le modèle
pipeline.fit(X_train, y_train)

# 5. Prédictions
y_pred = pipeline.predict(X_test)

# 6. Évaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# 7. Analyse d’erreurs
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)