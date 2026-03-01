# First Real Classifier: Naive Bayes
# Use Statistics to classify words

# Task : Data is Spam OR Not Spam ==> Classify Emails as Spam or Not Spam

# Naive Bayes assume that the features are independent of each other (Naive) 
# Example : "I love NLP" -> "I", "love", "NLP" are independent 
# !!!! This assumption is often not true in real-world data BUT Effective in many cases

from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer

texts = [
    "Win money now",
    "Limited time offer",
    "Meeting tomorrow at office",
    "Project deadline discussion"
]

labels = ["spam", "spam", "not spam", "not spam"] # labels are the target variable we want to predict

model = make_pipeline(CountVectorizer(), MultinomialNB()) # Output : Pipeline
model.fit(texts, labels) # Fit the model to the data

print(model.predict(["Win a free trip"])) # Predict the label for a new email