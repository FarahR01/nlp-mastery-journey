import torch # # PyTorch is an Open-Source ML Library for Python
import torch.nn as nn # nn sublibary of torch --> To build Neural Networks

# Define the RNN model 
# 10 : size of input vector, 
# 20 : size of hidden state, 
# 1 : number of layers, 
# batch_first=True : input and output tensors are provided as (batch, seq, feature))
rnn = nn.RNN(input_size=1000, hidden_size=2000, num_layers=100, batch_first=True) 

# Example input: batch_size=1, sequence_length=5, feature_size=10
x = torch.randn(10, 50, 100) 

output, hidden = rnn(x) # Gradient calculation for the RNN layer -> Gradients shrink exponentially.

print("Output shape:", output.shape) 
print("Hidden state shape:", hidden.shape)

# RQ : RNNs struggle with long sequences