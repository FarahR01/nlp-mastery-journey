import torch
import torch.nn as nn
import torch.optim as optim

# Tiny dataset
sentences = [
    "I love this",
    "This is amazing",
    "I hate this",
    "This is terrible",
    "Absolutely fantastic",
    "Very bad experience"
]

labels = [1, 1, 0, 0, 1, 0]  # 1=positive, 0=negative

from collections import Counter

# Build vocab
all_words = " ".join(sentences).lower().split()
vocab = {word:i+1 for i, word in enumerate(set(all_words))}  # 0 reserved for padding

def encode(sentence):
    return [vocab[word] for word in sentence.lower().split()]

encoded = [encode(s) for s in sentences]

# Pad sequences
max_len = max(len(s) for s in encoded)

def pad(seq):
    return seq + [0]*(max_len - len(seq))

padded = torch.tensor([pad(s) for s in encoded])
labels = torch.tensor(labels)
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        out = self.fc(hidden[-1])
        return self.sigmoid(out)

model = LSTMClassifier(len(vocab)+1, 10, 16)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(50):
    optimizer.zero_grad()
    outputs = model(padded).squeeze()
    loss = criterion(outputs, labels.float())
    loss.backward()
    optimizer.step()
    test = torch.tensor([pad(encode("I love this amazing"))])
prediction = model(test).item()

print("Positive" if prediction > 0.5 else "Negative")