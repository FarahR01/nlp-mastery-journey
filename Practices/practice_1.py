# Sentence 1 : "AI is transforming the world of engineering!" 
# NLP : Convert sentence 1 (Human Language) to a format that machines can understand (Machine Language)


# MODULE 1 — Text Preprocessing & Representation

text = "AI is transforming the world of engineering!"

# Step 1 : Lowercasing
text_low = text.lower()
print(text_low) # ai is transforming the world of engineering!

# Step 2 : Removing Punctuation (RegEx)
import re # re :Python's built-in library for regular expressions (sub : substitute -> function to replace patterns in a string)
clean_text = re.sub(r"[^\w\s]","", text_low) 
print(clean_text) # ai is transforming the world of engineering

# Step 3 : Tokenization (Split the text into individual words)
import nltk # Natural Language Toolkit (NLP library)
from nltk.tokenize import word_tokenize

nltk.download('punkt') # Download the necessary resources for tokenization

for pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)
tokens = word_tokenize(clean_text) # Tokenize the cleaned text into individual words
print(tokens) # ['ai', 'is', 'transforming', 'the', 'world', 'of', 'engineering']

# Step 4 : Removing Stop Words (Common words that do not add much meaning)
from nltk.corpus import stopwords
nltk.download('stopwords') # Download the necessary resources for stop words
stop_words = set(stopwords.words('english')) # Get the list of stop words in English
filtered_tokens = [word for word in tokens if word not in stop_words]
print(filtered_tokens) # ['ai', 'transforming', 'world', 'engineering']

# Step 5 : Representation -> One-Hot Encoding (Convert words into numerical format)

from sklearn.preprocessing import OneHotEncoder # OneHotEncoder : A class from the scikit-learn library used for converting categorical variables into a format that can be provided to machine learning algorithms to do a better job in prediction.
import numpy as np # NumPy : A library for numerical computing in Python

words = np.array(filtered_tokens).reshape(-1, 1) # Reshape the data to fit the OneHotEncoder

encoder = OneHotEncoder(sparse_output=False) # Create an instance of the OneHotEncoder

encoded = encoder.fit_transform(words) # Fit the encoder to the data and transform it into one-hot encoded format

print(encoded)
# ['ai', 'transforming', 'world', 'engineering'] ==> 4 unique words ==> 4 binary vectors in the one-hot encoding
# "ai" : [1, 0, 0, 0]
# "transforming" : [0, 1, 0, 0]
# "world" : [0, 0, 1, 0]
# "engineering" : [0, 0, 0, 1]
# OUTPUT : [[1. 0. 0. 0.]
#           [0. 1. 0. 0.]   
#           [0. 0. 1. 0.]
#           [0. 0. 0. 1.]]
