import pandas as pd  # Manipulation de données
import numpy as np  # Calculs mathématiques
import matplotlib.pyplot as plt  # Affichage de graphiques
from sklearn.feature_extraction.text import CountVectorizer  # Transformer le texte en nombres
from sklearn.model_selection import train_test_split  # Séparer les données
from sklearn.naive_bayes import MultinomialNB  # Modèle d'apprentissage
from sklearn.metrics import accuracy_score  # Vérifier la performance du modèle

# Importer les bibliothèques nécessaires
import pandas as pd

# Charger le fichier depuis Google Colab
df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])

# Afficher les 5 premières lignes du dataset
df.head()

# Convertir les étiquettes en valeurs numériques
# Convertir les labels en 0 (ham) et 1 (spam)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Afficher les 5 premières lignes
df.head()

from sklearn.feature_extraction.text import CountVectorizer

# Convertir les messages en nombres
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['message'])

# Labels (0 ou 1)
y = df['label']

# Afficher la taille des données
X.shape, y.shape

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Séparer les données en entraînement (80%) et test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Créer et entraîner le modèle
model = MultinomialNB()
model.fit(X_train, y_train)

# Prédire sur les données de test
y_pred = model.predict(X_test)

# Évaluer la précision du modèle
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle : {accuracy * 100:.2f}%")

def predict_spam(message):
    message_transformed = vectorizer.transform([message])
    prediction = model.predict(message_transformed)
    return "SPAM ❌" if prediction[0] == 1 else "HAM ✅"

# Tester avec un message
print(predict_spam("Hey, you have winning cup. Give your account bank detail to keep your prize !"))
print(predict_spam("Hey, well ? Ready for competition ?"))