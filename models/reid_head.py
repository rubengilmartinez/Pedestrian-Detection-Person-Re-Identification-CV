"""
models/reid_head.py

Re-ID embedding head.

Takes the 1024-d output of Faster R-CNN's TwoMLPHead and projects it to a
compact, L2-normalised embedding vector suitable for cosine-similarity
retrieval.

Architecture:
    Linear(1024, reid_dim, bias=False)
        ↓
    BatchNorm1d(reid_dim)
        ↓
    L2-normalise  →  (N, reid_dim)  unit-sphere embeddings

Design rationale:
  - No non-linearity between Linear and BN: the BN already provides
    centering + scaling; adding ReLU would destroy the sign information
    that cosine similarity relies on.

  - bias=False in the Linear: BN has its own learnable bias (beta), so a
    separate linear bias would be redundant and waste capacity.

  - L2-normalisation at the output: required for cosine similarity to be
    meaningful. OIM loss also assumes unit-norm inputs.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ReIDHead(nn.Module):
    """
    Lightweight projection from RoI features to Re-ID embeddings.

    Args:
        in_channels (int): dimensionality of the input feature vector.
        reid_dim    (int): output embedding dimension (default 256).
    """

    def __init__(self, in_channels: int = 1024, reid_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(in_channels, reid_dim, bias=False)
        self.bn   = nn.BatchNorm1d(reid_dim)
        self._init_weights()

    def _init_weights(self):
        # Small Gaussian init for the projection — avoids saturating BN
        # at the start of training
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.constant_(self.bn.weight, 1.0)
        nn.init.constant_(self.bn.bias,   0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels) pooled RoI feature vectors. (128, 1024)
        Returns:
            (N, reid_dim) L2-normalised embedding vectors. (128, 256)
        """
        x = self.proj(x)           # (N, reid_dim)
        x = self.bn(x)             # centre + scale
        x = F.normalize(x, dim=1)  # project onto unit hypersphere
        return x
