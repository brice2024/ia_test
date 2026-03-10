import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

def train_cancer_model():
    print("--- Entraînement du Modèle de Détection de Cancer ---")
    
    # 1. Chargement des données réelles (Breast Cancer Wisconsin)
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    print(f"Jeu de données chargé : {X.shape[0]} échantillons, {X.shape[1]} caractéristiques.")
    print(f"Classes : {data.target_names[0]} (0), {data.target_names[1]} (1)")

    # 2. Division des données (Train/Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Normalisation des données
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Création et entraînement du modèle (Random Forest)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 5. Évaluation
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nRésultats de l'évaluation :")
    print(f"Précision (Accuracy) : {accuracy:.4f}")
    print("\nMatrice de Confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de Classification :")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # 6. Sauvegarde du modèle et du scaler
    joblib.dump(model, 'cancer_model.pkl')
    joblib.dump(scaler, 'cancer_scaler.pkl')
    print("\nModèle et scaler sauvegardés sous 'cancer_model.pkl' et 'cancer_scaler.pkl'")

    return model, scaler

if __name__ == "__main__":
    train_cancer_model()
