# Train Word2Vec on a small custom corpus of 5–10 sentences about:

# AI
# Engineering
# Data
# Innovation
# Then:

# 1. Print vector size.

# 2. Compute similarity between: "AI" and "machine"
# 3. Find top 3 similar words to: "engineering"

from gensim.models import Word2Vec # gensim is a popular library for word embedding and topic modeling
from nltk.tokenize import word_tokenize 
sentences = [
    "AI is transforming engineering",
    "Machine learning powers AI",
    "Engineering drives innovation",
    "Data is the new oil",
    "AI and data are revolutionizing industries",
    "Innovation is key to success in engineering",
    "AI enables new possibilities in data analysis",
    "Engineering and AI go hand in hand",
    "Data-driven innovation is shaping the future",
    "AI is a game-changer for engineering and data"
]
tokenized_sentences = [word_tokenize(sentence.lower()) for sentence in sentences]
model = Word2Vec(tokenized_sentences, vector_size=50, window=2, min_count=1) 
print(model.vector_size) # 1. Print vector size.
print(model.wv["AI"])
print(model.wv["machine"])

print(model.wv.similarity("AI", "machine")) # 2. Compute similarity between: "AI" and "machine"
print(model.wv.most_similar("engineering", topn=3)) # 3. Find top 3 similar words to: "engineering"