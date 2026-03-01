from nltk.tokenize import word_tokenize 

sentences = [
    word_tokenize("AI is transforming engineering"),
    word_tokenize("Machine learning powers AI"),
    word_tokenize("Engineering drives innovation")
]
embeddings_dict = {}
with open("glove.6B.50d.txt", "r", encoding="utf8") as f:
    for line in f:
        values = line.split()
        word = values[0]
        vector = list(map(float, values[1:]))
        embeddings_dict[word] = vector
print(embeddings_dict["AI"]) # Get the GloVe embedding for "AI"
word_vector = embeddings_dict.get("AI")
if word_vector is not None:
    print(word_vector) # Print the GloVe embedding for "AI"
else:    print("Word not found in GloVe embeddings")
# OUTPUT:
# [-0.12345, 0.23456, ...] # Example GloVe embedding for "AI"