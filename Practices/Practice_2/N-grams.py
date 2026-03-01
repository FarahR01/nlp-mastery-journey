# New Era Of NLP : 2/ N-grams 
# Bag of words => Destroy order -> N-grams fix that SLIGHTLY 

from sklearn.feature_extraction.text import CountVectorizer

# Sentence : "I love NLP"
# Unigrams : "I", "love", "NLP" (1 word at a time)
# Bigrams : "I love", "love NLP" (2 words at a time)
# Trigrams : "I love NLP" (3 words at a time)

vectorizer = CountVectorizer(ngram_range=(1,2)) # Instance of the CountVectorizer with n-gram range (1,2) for unigrams and bigrams
corpus = ["I love NLP", "NLP is amazing", "I enjoy learning NLP"] 
x = vectorizer.fit_transform(corpus)
# x : [[1 0 1 0 1 0 1 0 0 0]
#      [0 1 0 1 0 0 0 1
#      [1 0 0 0 0 1 0 0 1 0]]
# Vocabulary : {'enjoy': 0, 'is': 1, 'love': 2, 'amazing': 3, 'nlp': 4, 'learning': 5, 'i love': 6, 'love nlp': 7, 'nlp is': 8, 'is amazing': 9}
print(vectorizer.get_feature_names_out()) # Get the feature names (unique words and n-grams in the corpus)
print(x.toarray()) 

# TF-IDF returns the importance of a word in a document relative to the entire corpus.
# N-grams capture the context and order of words, providing more meaningful features for NLP tasks.