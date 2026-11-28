"""Trains the small MLP used by the GPU inference engine and exports its
weights to the binary format read by include/mge/model_io.hpp.

By default trains on a synthetic classification task so the whole project is
self-contained and fast to iterate on (no dataset download, CPU-trainable in
seconds). Pass --mnist to train on real MNIST instead, if torchvision is
installed.

Usage:
    cd python
    python train_reference_model.py                  # synthetic data
    python train_reference_model.py --mnist           # real MNIST
    python train_reference_model.py --out ../data/model_weights.bin
"""
import argparse
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model_def import MLP, INPUT_DIM

# Must match kMagic in include/mge/model_io.hpp (src/cpu/model_io.cpp).
MAGIC = 0x3147454D


def make_synthetic_dataset(num_samples: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    # A random linear projection + noise gives the MLP a non-trivial (but
    # learnable) classification task without needing a real dataset.
    w_true = rng.normal(size=(INPUT_DIM, 10)).astype(np.float32)
    x = rng.normal(size=(num_samples, INPUT_DIM)).astype(np.float32)
    logits = x @ w_true + rng.normal(scale=0.5, size=(num_samples, 10)).astype(np.float32)
    y = logits.argmax(axis=1)
    return torch.from_numpy(x), torch.from_numpy(y).long()


def load_mnist():
    import torchvision
    import torchvision.transforms as T

    transform = T.Compose([T.ToTensor(), T.Lambda(lambda t: t.view(-1))])
    train_set = torchvision.datasets.MNIST(root="data/mnist", train=True, download=True, transform=transform)
    x = torch.stack([train_set[i][0] for i in range(len(train_set))])
    y = torch.tensor([train_set[i][1] for i in range(len(train_set))])
    return x, y


def export_weights(model: nn.Module, path: str):
    layers = [model.fc1, model.fc2, model.fc3]
    with open(path, "wb") as f:
        f.write(struct.pack("<i", MAGIC))
        f.write(struct.pack("<i", len(layers)))
        for layer in layers:
            # nn.Linear.weight is [out_dim, in_dim]; the engine's matmul
            # kernels expect [in_dim, out_dim] so it can compute X @ W
            # directly without an extra transpose on the device.
            w = layer.weight.detach().cpu().numpy().T.copy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            in_dim, out_dim = w.shape
            f.write(struct.pack("<ii", in_dim, out_dim))
            f.write(w.tobytes(order="C"))
            f.write(b.tobytes(order="C"))
    print(f"Wrote model weights to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", action="store_true", help="train on real MNIST instead of synthetic data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", type=str, default="../data/model_weights.bin")
    args = parser.parse_args()

    x, y = load_mnist() if args.mnist else make_synthetic_dataset(20000)

    model = MLP()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.NLLLoss()

    batch_size = 128
    num_samples = x.shape[0]

    for epoch in range(args.epochs):
        perm = torch.randperm(num_samples)
        total_loss = 0.0
        for i in range(0, num_samples, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            opt.zero_grad()
            probs = model(xb)
            log_probs = torch.log(probs.clamp_min(1e-9))
            loss = loss_fn(log_probs, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.shape[0]
        print(f"epoch {epoch}: loss={total_loss / num_samples:.4f}")

    model.eval()
    export_weights(model, args.out)


if __name__ == "__main__":
    main()
