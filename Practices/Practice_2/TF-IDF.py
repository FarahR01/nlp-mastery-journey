# New Era Of NLP : 1/ TF -IDF (Term Frequency - Inverse Document Frequency)

from sklearn.feature_extraction.text import TfidfVectorizer
corpus = ["I love NLP", "NLP is amazing", "I enjoy learning NLP"] # 3 Documents in the corpus
# TF : I love NLP -> "love" : 1, "NLP" : 1, "I" : 1
# IDF : log(N/DF) = log(number of documents / number of documents containing the word) -> "love" : log(3/1) = 1.0986, "NLP" : log(3/3) = 0, "I" : log(3/2) = 0.4055     

vectorizer = TfidfVectorizer() # Instance of the TfidfVectorizer
x = vectorizer.fit_transform(corpus)
# x : [[0.70710678 0.         0.70710678 0.         0.         0.        ]
#      [0.         0.70710678 0.         0.70710678 0.         0.        ]
#      [0.70710678 0.         0.         0.         0.70710678 0.        ]]

# Vocabulary : {'enjoy': 0, 'is': 1, 'love': 2, 'amazing': 3, 'nlp': 4, 'learning': 5} : TF * IDF = TF * log(N/DF) -> N : Total number of documents, DF : Number of documents containing the word
print(vectorizer.get_feature_names_out()) 
print(x.toarray()) # Convert the sparse matrix to a dense array and print it