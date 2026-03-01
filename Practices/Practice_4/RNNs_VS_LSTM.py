import time
import gc
import torch
import torch.nn as nn

try:
    import psutil # pustil : Library--> infos on running processes and system utilization (CPU, memory, disks, network, sensors) in Python.
except ImportError:
    psutil = None

# Fair comparison settings
batch_size = 10
seq_len = 50
input_size = 100
hidden_size = 200
num_layers = 2
runs = 50  # average timing runs

x = torch.randn(batch_size, seq_len, input_size)
process = psutil.Process() if psutil else None


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_rss_mb():
    if process is None:
        return float("nan")
    return process.memory_info().rss / (1024 * 1024)


def benchmark(model, x, is_lstm=False, runs=50):
    model.eval()
    gc.collect()

    mem_before = get_rss_mb()

    # Warm-up
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            out = model(x)
    t1 = time.perf_counter()

    mem_after = get_rss_mb()

    avg_ms = ((t1 - t0) / runs) * 1000.0
    mem_delta = mem_after - mem_before if mem_before == mem_before else float("nan")

    if is_lstm:
        output, (hidden, cell) = out
        return avg_ms, mem_delta, output.shape, hidden.shape, cell.shape
    else:
        output, hidden = out
        return avg_ms, mem_delta, output.shape, hidden.shape


# Models
rnn = nn.RNN(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

lstm = nn.LSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# Benchmark
rnn_ms, rnn_mem, rnn_out_shape, rnn_h_shape = benchmark(rnn, x, is_lstm=False, runs=runs)
lstm_ms, lstm_mem, lstm_out_shape, lstm_h_shape, lstm_c_shape = benchmark(lstm, x, is_lstm=True, runs=runs)

# Results
print("=== RNN ===")
print("Output shape:", rnn_out_shape)
print("Hidden shape:", rnn_h_shape)
print("Params:", count_params(rnn))
print(f"Avg forward time: {rnn_ms:.3f} ms")
print(f"RSS memory delta: {rnn_mem:.3f} MB" if rnn_mem == rnn_mem else "RSS memory delta: psutil not installed")

print("\n=== LSTM ===")
print("Output shape:", lstm_out_shape)
print("Hidden shape:", lstm_h_shape)
print("Cell shape:", lstm_c_shape)
print("Params:", count_params(lstm))
print(f"Avg forward time: {lstm_ms:.3f} ms")
print(f"RSS memory delta: {lstm_mem:.3f} MB" if lstm_mem == lstm_mem else "RSS memory delta: psutil not installed")


# NOTE: 
# RNN params: 140,800
# LSTM params: 563,200 (~4x more) ==> LSTM is heavier in model size

# Memory:

# RNN: 5.473 MB
# LSTM: 5.898 MB ==> higher, expected due to extra gates + cell state