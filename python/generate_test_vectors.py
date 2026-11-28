"""Generates a random input batch plus the matching PyTorch reference output,
for validating the C++/CUDA engine's numerics against ground truth.

The PyTorch model used here is reconstructed directly from the exported
weight file (not retrained), so the comparison is purely about whether the
engine's CUDA math matches PyTorch's -- it is not re-deriving the weights.

Usage:
    cd python
    python generate_test_vectors.py
    ../build/bin/run_inference ../data/model_weights.bin 32 \\
        ../data/test_vectors_actual.bin ../data/test_vectors_input.bin
    python compare_correctness.py --expected ../data/test_vectors_expected.npy \\
        --actual ../data/test_vectors_actual.bin
"""
import argparse
import struct

import numpy as np
import torch

from model_def import MLP, INPUT_DIM
from train_reference_model import MAGIC


def load_model_from_export(path: str) -> MLP:
    model = MLP()
    with open(path, "rb") as f:
        magic, = struct.unpack("<i", f.read(4))
        assert magic == MAGIC, "bad model file magic -- did you run train_reference_model.py?"
        num_layers, = struct.unpack("<i", f.read(4))
        layers = [model.fc1, model.fc2, model.fc3]
        assert num_layers == len(layers), f"expected {len(layers)} layers, file has {num_layers}"
        for layer in layers:
            in_dim, out_dim = struct.unpack("<ii", f.read(8))
            w = np.frombuffer(f.read(in_dim * out_dim * 4), dtype=np.float32).reshape(in_dim, out_dim)
            b = np.frombuffer(f.read(out_dim * 4), dtype=np.float32).copy()
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w.T.copy()))
                layer.bias.copy_(torch.from_numpy(b))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="../data/model_weights.bin")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-prefix", type=str, default="../data/test_vectors")
    args = parser.parse_args()

    model = load_model_from_export(args.model)

    rng = np.random.default_rng(args.seed)
    x = rng.normal(size=(args.batch, INPUT_DIM)).astype(np.float32)

    with torch.no_grad():
        probs = model(torch.from_numpy(x)).numpy().astype(np.float32)

    np.save(f"{args.out_prefix}_expected.npy", probs)
    x.tofile(f"{args.out_prefix}_input.bin")

    print(f"Wrote {args.batch} test vectors: {args.out_prefix}_input.bin, {args.out_prefix}_expected.npy")


if __name__ == "__main__":
    main()
