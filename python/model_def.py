"""Shared PyTorch model definition.

Both train_reference_model.py (trains + exports weights for the C++/CUDA
engine) and generate_test_vectors.py (reloads those exported weights to
produce a PyTorch reference output) import this module, so the architecture
can never drift between "what we trained" and "what we compare against".
"""
import torch.nn as nn
import torch.nn.functional as F

INPUT_DIM = 784
HIDDEN1_DIM = 256
HIDDEN2_DIM = 128
OUTPUT_DIM = 10


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, HIDDEN1_DIM)
        self.fc2 = nn.Linear(HIDDEN1_DIM, HIDDEN2_DIM)
        self.fc3 = nn.Linear(HIDDEN2_DIM, OUTPUT_DIM)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.softmax(x, dim=-1)
