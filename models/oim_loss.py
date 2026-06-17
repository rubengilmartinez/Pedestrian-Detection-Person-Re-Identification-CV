"""
models/oim_loss.py

Online Instance Matching (OIM) Loss.

Reference:
    Xiao et al., "Joint Detection and Identification Feature Learning for
    Person Search", CVPR 2017. https://arxiv.org/abs/1604.01850

    

The fundamental goal
─────────
At test time we rank gallery detections by cosine similarity to a query embedding. For this to work correctly, the model must learn an embedding space where:

    - Two embeddings of the same person are close together (high cosine similarity)
    - Two embeddings of different people are far apart (low cosine similarity)

The loss function must directly optimise for this property during training.


Core idea
─────────
Standard cross-entropy over identity classes does not scale to person
search because the number of identities is large and most gallery images
contain *unlabelled* pedestrians (pid == -2) that cannot be assigned to
any class.


OIM addresses these problems with two memory structures:

  1) Lookup Table (LUT)  — shape (num_pids, D)

      One L2-normalised prototype vector per labelled training identity.
      Updated after every forward pass via exponential moving average (EMA):
          v_c  ←  momentum * v_c  +  (1 - momentum) * f
      where f is the mean of all labelled features for class c in the batch
      and v_c is the value of the actual vector.

      
  2) Circular Queue (CQ)  — shape (queue_size(depend on dataset size), D)

      A FIFO buffer of recent *unlabelled* feature vectors.
      Acts as additional negative examples in the softmax denominator.
      Updated by enqueueing new unlabelled features and overwriting the
      oldest slot (pointer wraps around).


      

Loss computation (for a single labelled feature f with identity y):
    s_j  = scalar * (f · v_j)    for all j in LUT
    s_k  = scalar * (f · u_k)    for all k in CQ
    logits = cat(s_j, s_k)       shape: (num_pids + queue_size,)
    L_oim = CrossEntropy(logits, y)


What the loss actually teaches the model
The cross-entropy formulation means:

    - Numerator: the similarity between fif_i
    fi​ and its own prototype vyiv_{y_i}
    vyi​​ must be maximised — push the embedding toward its class prototype.

    - Denominator: the similarity between fif_i
    fi​ and all other 481 LUT entries plus all 5000 queue entries must be minimised — push the embedding away from everyone else.

The queue entries act as free hard negatives — real pedestrian appearances that the model must learn to distinguish the query identity from. Without the queue, only 481 other identities serve as negatives. With it, 5481 distractors apply pressure simultaneously.


The LUT and CQ are registered as non-trainable buffers so they are:
  - automatically moved to the correct device with .to(device)
  - saved and restored with state_dict() / load_state_dict()
  - excluded from the optimiser parameter groups
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OIMLoss(nn.Module):
    """
    OIM loss with Lookup Table + Circular Queue.

    Args:
        num_pids   (int):   number of labelled training identities
        reid_dim   (int):   embedding dimension (256)
        queue_size (int):   number of unlabelled feature slots in the queue
        momentum   (float): EMA momentum for LUT update
        scalar     (float): temperature scale applied to prevent vanishing gradients from small raw similarities
    """

    def __init__(
        self,
        num_pids:   int,
        reid_dim:   int   = 256,
        queue_size: int   = 5000,
        momentum:   float = 0.5,
        scalar:     float = 30.0,
    ):
        super().__init__()
        self.num_pids   = num_pids
        self.reid_dim   = reid_dim
        self.queue_size = queue_size
        self.momentum   = momentum
        self.scalar     = scalar

        # ── Persistent memory structures (non-trainable buffers) ──────────
        # LUT: one prototype per labelled identity, initialised to zeros.
        # Entries are populated by EMA as the model sees each identity.
        self.register_buffer("lut",       torch.zeros(num_pids, reid_dim))

        # CQ: FIFO circular buffer for unlabelled features.
        self.register_buffer("queue",     torch.zeros(queue_size, reid_dim))

        # Pointer to the oldest slot in the queue (next write position).
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))



    # ── Forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        features: torch.Tensor,
        pids:     torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute OIM loss for a batch of labelled features.

        Args:
            features: (N, D) L2-normalised embeddings for labelled proposals.
                      Only proposals with pid >= 0 (in LUT index space) should
                      be passed here.
            pids:     (N,) LUT index for each feature, in [0, num_pids).
                      These are the remapped 0-indexed training IDs, NOT the
                      raw PRW pids (which are 1-indexed in [1, 932]).

        Returns:
            Scalar OIM loss.
        """
        # Safety: ensure features are unit-normalised
        features = F.normalize(features, dim=1)

        # Cosine similarities against LUT and CQ
        # sim_lut  : (N, num_pids)
        # sim_queue: (N, queue_size)
        sim_lut   = self.scalar * features.mm(self.lut.detach().clone().t())
        sim_queue = self.scalar * features.mm(self.queue.t())

        logits = torch.cat([sim_lut, sim_queue], dim=1)   # (N, num_pids + Q)

        loss = F.cross_entropy(logits, pids)

        # ── Update LUT via EMA (no gradient, in-place) ────────────────────
        # Compute the mean feature for each identity seen in this batch,
        # then blend with the existing prototype.
        with torch.no_grad():
            for pid in pids.unique():
                mask    = pids == pid
                mean_f  = features[mask].mean(dim=0)
                mean_f  = F.normalize(mean_f, dim=0)
                self.lut[pid] = (
                    self.momentum * self.lut[pid]
                    + (1.0 - self.momentum) * mean_f
                )
                # Keep LUT entries on the unit hypersphere
                self.lut[pid] = F.normalize(self.lut[pid], dim=0)

        return loss

    # ── Queue management ─────────────────────────────────────────────────────

    @torch.no_grad()
    def enqueue(self, features: torch.Tensor) -> None:
        """
        Add unlabelled features to the circular queue.

        Call this after each training step with the embeddings of all
        proposals that were matched to unlabelled GT boxes (pid == -2),
        as well as background proposals.

        Args:
            features: (M, D) L2-normalised unlabelled feature vectors.
                      Silently ignored if M == 0.
        """
        if features.numel() == 0:
            return

        features = F.normalize(features.detach(), dim=1)
        m   = features.shape[0]
        ptr = int(self.queue_ptr)

        # Handle circular wrap-around by writing in at most two slices
        if ptr + m <= self.queue_size:
            self.queue[ptr: ptr + m] = features
        else:
            first = self.queue_size - ptr
            self.queue[ptr:]   = features[:first]
            self.queue[:m - first] = features[first:]

        self.queue_ptr[0] = (ptr + m) % self.queue_size
