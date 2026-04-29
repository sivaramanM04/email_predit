import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("email.csv")

# Convert labels to numbers
df['label'] = df['label'].map({
    'work': 0,
    'personal': 1,
    'promotion': 2
})

# Split input/output
X = df['text']
y = df['label']

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
preds = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, preds))

# Save model + vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Test custom input
test = ["Get free discount now"]
test_vec = vectorizer.transform(test)
print("Prediction:", model.predict(test_vec))