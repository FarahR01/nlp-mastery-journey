from gensim.models import Word2Vec # gensim is a popular library for word embedding and topic modeling
from nltk.tokenize import word_tokenize 

sentences = [
    word_tokenize("AI is transforming engineering"),
    word_tokenize("Machine learning powers AI"),
    word_tokenize("Engineering drives innovation")
]

# OU 
# sentences = [
#     ["AI", "is", "transforming", "engineering"],
#     ["Machine", "learning", "powers", "AI"],
#     ["Engineering", "drives", "innovation"]
# ]
# for sentence in sentences:
#     print(sentence)
# tokenized_sentences = [word_tokenize(sentence) for sentence in sentences]
# print(tokenized_sentences)
model = Word2Vec(sentences, vector_size=50, window=2, min_count=1) # Low dimentional space : 50 dimensions 
print(model.wv["AI"]) # Get the word vector (wv) for "AI"
print(model.wv.most_similar("AI")) # Get the most similar words to "AI" based on cosine similarity of their word vectors    

# OUTPUT:
# [-0.01234567  0.02345678 ...] # Example word vector for "AI"
# [('Machine', 0.95), ('learning', 0.93), ('transforming', 0.90), ...] # Example similar words to "AI" with similarity scores