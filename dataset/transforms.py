"""
dataset/transforms.py

Transform pipeline for PRW Person Search.

Responsibility
──────────────
Bridge the gap between what PRWGalleryDataset / PRWQueryDataset produce
and what our forward train pass and forward inference pass expect.  

What the dataset produces
    image       PIL.Image (RGB)
    annotation  dict with numpy arrays:
                    boxes   np.float32  (N, 4)
                    pids    np.int32    (N,)     raw PRW pids, 1-indexed
                    cam_id  int
                    ...

What the model expects
    image       torch.FloatTensor  (C, H, W)  in [0, 1]  ← no normalisation yet
    target      dict with torch tensors:
                    boxes   FloatTensor  (N, 4)
                    labels  LongTensor   (N,)   all ones (class = pedestrian)
                    pids    LongTensor   (N,)   remapped (out-of-set → -2)

NOTE: normalisation and resize are handled INSIDE the model by torchvision's GeneralizedRCNNTransform.
We must avoid duplicate these operations.

Transforms defined
──────────────────
  ToTensor          PIL Image → float32 tensor in [0, 1]
  RandomHorizontalFlip   flip image + adjust box x-coords (training only)
  PrepareTarget     numpy arrays → torch tensors, add labels field,
                    remap out-of-set pids to -2

  build_train_transform()   → Compose([ToTensor, RandomHorizontalFlip, PrepareTarget])
  build_test_transform()    → Compose([ToTensor, PrepareTarget])
  build_query_transform()   → Compose([ToTensor])   no target manipulation needed


"""

import os.path as osp
import random
from typing import Callable, List, Optional, Set, Tuple
 
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.io import loadmat
 
 
# ── Path constant (same pattern as prw_dataset.py) ───────────────────────────
_ARCHIVE = osp.join(osp.dirname(osp.abspath(__file__)), "archive_data")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Load valid training pids from ID_train.mat
# ─────────────────────────────────────────────────────────────────────────────
 
def load_train_pids() -> Set[int]:
    """
    Load the set of officially designated training person IDs from
    ID_train.mat.
 
    Returns:
        Set of integer pids that are valid training identities (483 pids
        for PRW). Only these pids will be passed to the OIM loss.
        Any other positive pid found in train frame annotations (test
        identities that appear in training cameras) will be treated as
        unlabelled (-2).
    """
    mat_path = osp.join(_ARCHIVE, "ID_train.mat")
    mat      = loadmat(mat_path, squeeze_me=True)
    key      = [k for k in mat.keys() if not k.startswith("__")][0]
    ids      = mat[key].astype(np.int32)
    return set(ids.tolist())
 
 
def load_pid_to_lut_index() -> dict:
    """
    Build a mapping from raw PRW pid -> 0-indexed OIM LUT position.
 
    PRW training pids are 483 values drawn from the full range [1, 932].
    They are NOT guaranteed to be contiguous.
    We sort them and assign LUT indices in ascending order so
    that the mapping is stable and deterministic across runs.
 
    Returns:
        dict mapping int pid -> int lut_index  )
    """
    valid_pids = load_train_pids()
    sorted_pids = sorted(valid_pids)
    return {pid: idx for idx, pid in enumerate(sorted_pids)}
 
 


### TRANFORM COMPONENT 1: ToTensor ───────────────────────────────────────────── 
class ToTensor:
    """
    Convert a PIL Image to a float32 tensor in [0, 1].
 
    This is the only image-level conversion we do externally.
    Normalisation (ImageNet mean/std) and resize are handled by the
    model's internal GeneralizedRCNNTransform.
 
    The annotation dict is passed through unchanged.
    """
 
    def __call__(
        self,
        image:  Image.Image,
        target: Optional[dict],
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        image = TF.to_tensor(image)   # (C, H, W) float32 in [0, 1]
        # Shallow-copy the target dict so downstream transforms do not
        # accidentally mutate the original annotation stored in the dataset.
        if target is not None:
            target = dict(target)
        return image, target
 



 ### TRANFORM COMPONENT 2: RandomHorizontalFlip ─────────────────────────────────────────────
class RandomHorizontalFlip:
    """
    Randomly flip the image left-right with probability p.
 
    When the image is flipped the bounding box x-coordinates must be
    adjusted consistently:
        new_x1 = image_width - old_x2
        new_x2 = image_width - old_x1
 
    Y coordinates and box heights are unchanged.
 
    Only applied during training. Silently skipped if target is None
    (query images) or if target has no boxes.
 
    Args:
        p (float): flip probability. Default 0.5.
    """
 
    def __init__(self, p: float = 0.5):
        self.p = p
 
    def __call__(
        self,
        image:  torch.Tensor,
        target: Optional[dict],
    ) -> Tuple[torch.Tensor, Optional[dict]]:
 
        if random.random() >= self.p:
            return image, target   # no flip this time
 
        # Flip image tensor: last dimension is width
        image = TF.hflip(image)
 
        if target is None or "boxes" not in target:
            return image, target
 
        boxes = target["boxes"]   # may still be np.ndarray at this point
        if isinstance(boxes, np.ndarray):
            boxes = boxes.copy()
        else:
            boxes = boxes.clone()
 
        # image is (C, H, W) after ToTensor
        W = image.shape[-1]
 
        # Swap and mirror x coordinates
        old_x1 = boxes[:, 0].copy() if isinstance(boxes, np.ndarray) else boxes[:, 0].clone()
        old_x2 = boxes[:, 2].copy() if isinstance(boxes, np.ndarray) else boxes[:, 2].clone()
        boxes[:, 0] = W - old_x2   # new x1
        boxes[:, 2] = W - old_x1   # new x2
 
        target["boxes"] = boxes
        return image, target
 


 
 ### TRANFORM COMPONENT 3: PrepareTarget ─────────────────────────────────────────────
class PrepareTarget:
    """
    Convert the annotation dict from numpy arrays to torch tensors,
    add the required 'labels' field (for the Pedestrian Head), and remap out-of-training-set pids.
 
    Specifically:
        boxes  np.float32 (N,4)  →  FloatTensor (N,4)
        pids   np.int32   (N,)   →  LongTensor  (N,)   after remapping
        labels (absent)          →  LongTensor  (N,)   all ones (person class)
 
    Pid remapping:
        pid > 0 and pid in valid_train_pids  →  kept as-is
        pid > 0 and pid NOT in valid_train_pids →  remapped to -2
        pid == -2                             →  kept as -2
 
    Args:
        valid_train_pids (set[int]): set of 483 official training IDs
                                     loaded from ID_train.mat.
                                     Pass None to skip remapping (useful
                                     for quick tests without real data).
    """
 
    def __init__(self, valid_train_pids: Optional[Set[int]] = None):
        self.valid_train_pids = valid_train_pids
 
    def __call__(
        self,
        image:  torch.Tensor,
        target: Optional[dict],
    ) -> Tuple[torch.Tensor, Optional[dict]]:
 
        # Query images pass target=None — nothing to prepare
        if target is None:
            return image, target
 
        boxes = target["boxes"]
        pids  = target["pids"]
 
        if isinstance(boxes, np.ndarray):
            boxes = torch.from_numpy(boxes).float()
        if isinstance(pids, np.ndarray):
            pids = torch.from_numpy(pids).long()
        else:
            pids = pids.long()
 
        # ── Pid remapping (in case of apearance) ─────────────────────────────────────────────────
        if self.valid_train_pids is not None and len(pids) > 0:
            for i in range(len(pids)):
                pid = pids[i].item()
                if pid > 0 and pid not in self.valid_train_pids:
                    pids[i] = -2
 
        # ── Add labels field (all ones = pedestrian class) ────────────────
        labels = torch.ones(len(boxes), dtype=torch.int64)
 
        target["boxes"]  = boxes
        target["pids"]   = pids
        target["labels"] = labels
 
        return image, target
 
 








# ─────────────────────────────────────────────────────────────────────────────
# Compose
# ─────────────────────────────────────────────────────────────────────────────
 
class Compose:
    """
    Chain a list of transforms, each with signature:
        transform(image, target) -> (image, target)
    """
 
    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms
 
    def __call__(
        self,
        image:  object,
        target: Optional[dict],
    ) -> Tuple[object, Optional[dict]]:
        for t in self.transforms:
            image, target = t(image, target)
        return image, target
 
    def __repr__(self) -> str:
        lines = [f"  {t.__class__.__name__}" for t in self.transforms]
        return "Compose(\n" + "\n".join(lines) + "\n)"
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Pipeline factories
# ─────────────────────────────────────────────────────────────────────────────
 
def build_train_transform(
    valid_train_pids: Optional[Set[int]] = None,
    flip_prob: float = 0.5,
) -> Compose:
    """
    Transform pipeline for training (gallery train split).
 
    Steps:
        1. ToTensor               PIL → float32 tensor [0, 1]
        2. RandomHorizontalFlip   p=0.5, adjusts box coords
        3. PrepareTarget          numpy → tensor, add labels, remap pids
 
    Args:
        valid_train_pids: set of official training IDs from ID_train.mat.
                          Pass None only for unit tests without real data.
        flip_prob:        horizontal flip probability (default 0.5).
    """
    return Compose([
        ToTensor(),
        RandomHorizontalFlip(p=flip_prob),
        PrepareTarget(valid_train_pids=valid_train_pids),
    ])
 
 
def build_test_transform(
    valid_train_pids: Optional[Set[int]] = None,
) -> Compose:
    """
    Transform pipeline for gallery evaluation (test split).
 
    Steps:
        1. ToTensor               PIL → float32 tensor [0, 1]
        2. PrepareTarget          numpy → tensor, add labels
                                  (no pid remapping needed at test time,
                                   but kept for interface consistency)
 
    No augmentation — deterministic.
    """
    return Compose([
        ToTensor(),
        PrepareTarget(valid_train_pids=valid_train_pids),
    ])
 
 
def build_query_transform() -> Compose:
    """
    Transform pipeline for query images.
 
    Steps:
        1. ToTensor only — query crops need no target manipulation.
 
    The annotation dict is passed through unchanged. 
    """
    return Compose([
        ToTensor(),
    ])