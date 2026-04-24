import json
from sklearn.feature_extraction.text import TfidfVectorizer

# load data
with open("FINAL_READY.json", "r") as f:
    data = json.load(f)

documents = []

for scheme in data:
    text = (
        scheme.get("Scheme Name", "") + " " +
        scheme.get("Benefits", "") + " " +
        scheme.get("Eligibility", "") + " " +
        scheme.get("Application", "")
    )
    documents.append(text)

# train model
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(documents)

print("✅ MODEL TRAINED SUCCESSFULLY")