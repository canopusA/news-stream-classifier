import numpy as np
import torch
from torch import nn
from .preprocessing import tokenize

class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 4))

    def forward(self, x):
        return self.layers(x)

def embed_texts(texts, vectors):
    result = np.zeros((len(texts), vectors.vector_size), dtype=np.float32)
    for i, text in enumerate(texts):
        found = [vectors[t] for t in tokenize(text) if t in vectors]
        if found:
            result[i] = np.mean(found, axis=0)
    return result
