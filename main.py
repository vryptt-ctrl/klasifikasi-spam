import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

dataset = pd.read_csv("dataset/spam.csv")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(dataset["message"])

print("kosakataa:")
print(vectorizer.get_feature_names_out())

print("tf-idf metrik:")
print(X.toarray())

print("bentuk metrik:")
print(X.shape)