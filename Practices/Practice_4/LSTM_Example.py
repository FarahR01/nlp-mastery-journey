import torch
import torch.nn as nn

input_size = 100
hidden_size = 200
num_layers = 2

lstm = nn.LSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# x shape: (batch, seq_len, input_size)
x = torch.randn(10, 50, input_size)

output, (hidden, cell) = lstm(x)

print("Output shape:", output.shape)        # [10, 50, 200]
print("Hidden state shape:", hidden.shape)  # [2, 10, 200]
print("Cell state shape:", cell.shape)      # [2, 10, 200]