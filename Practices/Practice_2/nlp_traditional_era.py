# Statistical Era of NLP
# Count words -> Frequency / Probabilities | NO ORDER 
# "I love NLP" -> "NLP love I" (ORDER DESTROYED)

# EXP : Count Vectorization (Count the frequency of each word in the text)

from sklearn.feature_extraction.text import CountVectorizer

corpus = ["I love NLP", "NLP is amazing", "I enjoy learning NLP"]

vectorizer = CountVectorizer() # Instance of the CountVectorizer
x= vectorizer.fit_transform(corpus)

# x : [[1 0 1 0 1 0]
#      [0 1 1 1 0 0]
#      [1 0 1 0 0 1]]
# Vocabulary : {'enjoy': 0, 'is': 1, 'love': 2, 'amazing': 3, 'nlp': 4, 'learning': 5}
print(vectorizer.get_feature_names_out()) # Get the feature names (unique words in the corpus)
print(x.toarray()) # Convert the sparse matrix to a dense array and print it

# OUTPUT : ['enjoy' 'is' 'love' 'amazing' 'nlp' 'learning']
# [[1 0 1 0 1 0] # Rw = document, Col = word Val = frequency of the word in the document
#  [0 1 0 1 1 0]
#  [1 0 0 0 1 1]]

### Logic = Word appears 100 times in the corpus -> High frequency -> Important word ###