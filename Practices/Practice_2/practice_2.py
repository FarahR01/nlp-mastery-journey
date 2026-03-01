# A mini sentiment classifier

# DataSet : 
texts = [
    "I love this product",
    "This is amazing",
    "I hate this",
    "This is terrible"
]

labels = ["positive", "positive", "negative", "negative"]

# TF-IDF : Term Frequency - Inverse Document Frequency
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer() 
x = vectorizer.fit_transform(texts)
print(vectorizer.get_feature_names_out()) 
print(x.toarray()) 

# Train Naive Bayes Classifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Train the model using a pipeline that combines TF-IDF vectorization and Multinomial Naive Bayes classification
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(texts, labels)
# Predict sentiment for:
new_text = "I love this amazing product"
print(model.predict([new_text]))