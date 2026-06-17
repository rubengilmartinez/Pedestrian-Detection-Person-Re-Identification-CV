"""
dataset/prw_dataset.py

Dataset structure:
    dataset/
        archive_data/
            annotations/       .mat file per frame
            frames/            scene images
            query_box/         pre-cropped query images
            frame_train.mat    list of frame names for training split
            frame_test.mat     list of frame names for test split
            ID_train.mat       person ID labels for training split
            ID_test.mat        person ID labels for test split
            query_info.txt     text file with query box coordinates and source frame names 


Two classes are defined:

  PRWGalleryDataset
      Loads full scene images (frames/ + annotations/).
      Used for training (train split) and gallery evaluation (test split).

  PRWQueryDataset
      Loads pre-cropped query images (query_box/ + query_info.txt).
      Used for evaluation only — never seen during training.

Both expose a `.annotations` attribute whose fields match exactly what
eval_search_prw() (evaluation/eval_function.py) expects:

  Gallery annotation dict
  ────────────────────────────────────────────────────────────
  img_name  str            frame identifier, e.g. "c1s1_000151"
                           (no extension, no directory prefix)
  img_path  str            absolute path to the image
  boxes     np.ndarray     shape (N, 4)  float32  x1 y1 x2 y2
  pids      np.ndarray     shape (N,)    int32    
  cam_id    int            camera index parsed from filename (1-6)

  


  Query annotation dict
  ────────────────────────────────────────────────────────────
  img_name  str            source frame name (e.g. "c1s3_016471")
                           IMPORTANT: this is the GALLERY frame name, not
                           the query file name. Must match gallery
                           img_name convention so eval can find GT boxes.
  img_path  str            absolute path to the pre-cropped query
  boxes     np.ndarray     shape (1, 4)  float32  original box in source frame
  pids      int            scalar person ID (always positive for queries)
  cam_id    int            camera index of the source frame

References
──────────────────────────────────────────────────────────────
  SeqNet loader: https://github.com/serend1p1ty/SeqNet/blob/master/datasets/prw.py
"""

import os
import re
import os.path as osp
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset


# ── Path constant ─────────────────────────────────────────────────────────────
# archive_data/ always sits next to this file inside dataset/
_ARCHIVE = osp.join(osp.dirname(osp.abspath(__file__)), "archive_data")




# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_cam_id(frame_name: str) -> int:
    """
    Extract camera index from a PRW frame or query filename.

    The camera index is the digit(s) immediately after the first 'c':
        "c1s1_000151"  ->  1
        "c6s3_084631"  ->  6

    Args:
        frame_name: frame identifier string (extension optional).
    Returns:
        Integer camera index in [1, 6].
    Raises:
        ValueError if the pattern is not found.
    """
    match = re.search(r"c(\d+)", frame_name)
    if match is None:
        raise ValueError(
            f"Cannot parse camera id from frame name: '{frame_name}'"
        )
    return int(match.group(1))


def _load_frame_list(mat_path: str) -> List[str]:
    """
    Load the ordered list of frame names for training or test split.

    Args:
        mat_path: absolute path to the .mat file.
    Returns:
        List of frame name strings (no extension).
    """
    mat = loadmat(mat_path, squeeze_me=True)
    key = [k for k in mat.keys() if not k.startswith("__")][0]
    entries = mat[key]
    return [str(e).strip() for e in entries]


def _load_frame_annotation(
    annot_dir: str,
    frame_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pedestrian boxes and person IDs for a single frame.

    The annotation .mat file stores a matrix. We probe for known keys
    in priority order:
        'box_new'   -> columns: [pid, x, y, w, h]   (5 cols, pid first)
        'anno_file' -> columns: [pid, x, y, w, h]   (same layout)

    We convert [x, y, w, h] -> [x1, y1, x2, y2].

    If neither key is found we fall back to the first non-metadata key
    that is a 2-D numeric array and warn to stderr so the user knows
    the exact key that was found.

    Args:
        annot_dir:  path to the annotations/ directory.
        frame_name: frame identifier string (no extension).
    Returns:
        boxes  np.ndarray  (N, 4)  float32   
        pids   np.ndarray  (N,)    int32
    """
    _EMPTY = (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,),   dtype=np.int32),
    )

    # PRW annotation files use a double extension: "c1s1_000151.jpg.mat"
    mat_path = osp.join(annot_dir, frame_name + ".jpg.mat")
    if not osp.exists(mat_path):
        return _EMPTY

    mat = loadmat(mat_path, squeeze_me=True) # Squeeze to remove singleton dimensions

    # ── Find the key that holds the box matrix ────────────────────────────
    if "box_new" in mat:
        key = "box_new"
    elif "anno_file" in mat:
        key = "anno_file"
    else:
        # Fallback: use first non-metadata ndarray key
        candidates = [
            k for k in mat.keys()
            if not k.startswith("__") and isinstance(mat[k], np.ndarray)
        ]
        if not candidates:
            print(
                f"[WARN] {frame_name}.mat has no usable array key. "
                f"Keys found: {list(mat.keys())}"
            )
            return _EMPTY
        key = candidates[0]

    data = mat[key]

    # squeeze_me=True collapses a single-row (1,5) matrix to shape (5,).
    # We must restore 2D before column-indexing.
    data = np.atleast_2d(data).astype(np.float32)

    if data.shape[0] == 0:
        return _EMPTY

    if data.shape[1] < 5:
        print(
            f"[WARN] {frame_name}.mat key='{key}' has unexpected shape "
            f"{data.shape} (need at least 5 columns)."
        )
        return _EMPTY

    pids  = data[:, 0].astype(np.int32)    # column 0: person ID
    boxes = data[:, 1:5].copy()             # columns 1-4: x, y, w, h
    boxes[:, 2] = boxes[:, 0] + boxes[:, 2]    # x2 = x + w
    boxes[:, 3] = boxes[:, 1] + boxes[:, 3]    # y2 = y + h

    # BOXES ARE NOW [x1, y1, x2, y2]
    return boxes, pids


# ─────────────────────────────────────────────────────────────────────────────
# PRWGalleryDataset
# ─────────────────────────────────────────────────────────────────────────────

class PRWGalleryDataset(Dataset):
    """
    Full scene images for training and gallery evaluation.

    Each __getitem__ yields:
        image       PIL.Image   RGB scene image
        annotation  dict        see module docstring for exact fields

    The .annotations list is pre-built at construction time and held in
    memory. The eval function iterates over it directly (without __getitem__),
    so it must be available without image I/O.

    Args:
        split      "train" | "test"
        transform  optional callable(image, annotation) -> (image, annotation)
    """

    _SPLIT_TO_MAT = {
        "train": "frame_train.mat",
        "test":  "frame_test.mat",
    }

    def __init__(
        self,
        split: str,
        transform: Optional[Callable] = None,
    ):
        assert split in self._SPLIT_TO_MAT, (
            f"split must be one of {list(self._SPLIT_TO_MAT.keys())}, "
            f"got '{split}'"
        )

        self.split     = split
        self.transform = transform

        # img_prefix is read by eval_search_prw to locate images
        self.img_prefix = osp.join(_ARCHIVE, "frames")

        frame_mat   = osp.join(_ARCHIVE, self._SPLIT_TO_MAT[split])
        annot_dir   = osp.join(_ARCHIVE, "annotations")
        frame_names = _load_frame_list(frame_mat)

        # Build annotation list — one dict per frame, all in memory
        self.annotations: List[Dict] = []
        for frame_name in frame_names:
            boxes, pids = _load_frame_annotation(annot_dir, frame_name)
            self.annotations.append({
                "img_name": frame_name,
                "img_path": osp.join(self.img_prefix, frame_name + ".jpg"),
                "boxes":    boxes,
                "pids":     pids,
                "cam_id":   _parse_cam_id(frame_name),
            })

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int):
        anno  = self.annotations[idx]
        image = Image.open(anno["img_path"]).convert("RGB")

        if self.transform is not None:
            image, anno = self.transform(image, anno)

        return image, anno

    # ── Convenience ──────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        n_lab = sum(int((a["pids"] > 0).sum())   for a in self.annotations)
        n_unl = sum(int((a["pids"] == -2).sum()) for a in self.annotations)
        return (
            f"PRWGalleryDataset("
            f"split='{self.split}', "
            f"frames={len(self)}, "
            f"labelled_peds={n_lab}, "
            f"unlabelled_peds={n_unl})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# PRWQueryDataset
# ─────────────────────────────────────────────────────────────────────────────

class PRWQueryDataset(Dataset):
    """
    Pre-cropped query images from query_box/.

    Query filenames encode pid and associated frame name:
        "{pid}_{associated_frame_name}.jpg"   e.g.  "479_c1s3_016471.jpg"

    The bounding box of the query inside its source frame is obtained from
    query_info.txt whose REAL format (from the actual PRW distribution) is:

        pid   x   y   w   h   frame_name
        (5 numeric fields, then one STRING field)

    cam_id is derived by parsing frame_name with _parse_cam_id().
    The lookup key is (pid, frame_name) because the same pid can appear
    in multiple cameras, each with a different frame_name.

    Each __getitem__ yields:
        image       PIL.Image   pre-cropped query person (RGB)
        annotation  dict        see module docstring for exact fields

    Args:
        transform  optional callable(image, annotation) -> (image, annotation)
    """

    def __init__(self, transform: Optional[Callable] = None):
        self.transform = transform
        self.query_dir = osp.join(_ARCHIVE, "query_box")
        self.annotations: List[Dict] = self._load_annotations()

    # ── Annotation loading ───────────────────────────────────────────────────

    def _load_annotations(self) -> List[Dict]:
        """
        Parse query_info.txt and cross-reference with query_box/ filenames.

        query_info.txt real format (one row per query):
            pid   x   y   w   h   frame_name

        We read line-by-line (not with np.loadtxt) because the last column
        is a string, making the file mixed-type.
        """

        # ── Step 1: parse query_info.txt line by line ─────────────────────
        info_path = osp.join(_ARCHIVE, "query_info.txt")

        # Key: (pid, frame_name) -> np.array([x, y, w, h], float32)
        info_lookup: Dict[Tuple[int, str], np.ndarray] = {}

        with open(info_path, "r") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                # Expect at least 6 tokens: pid x y w h frame_name
                if len(parts) < 6:
                    continue
                pid        = int(float(parts[0]))
                x, y, w, h = float(parts[1]), float(parts[2]), \
                              float(parts[3]), float(parts[4])
                frame_name = parts[5]           
                info_lookup[(pid, frame_name)] = np.array(
                    [x, y, w, h], dtype=np.float32
                )

        # ── Step 2: enumerate query_box/ and build annotation dicts ───────
        query_files = sorted(
            f for f in os.listdir(self.query_dir) if f.endswith(".jpg")
        )

        annotations = []
        skipped     = 0

        for fname in query_files:
            base       = fname.replace(".jpg", "")
            first_sep  = base.index("_")
            pid        = int(base[:first_sep])
            frame_name = base[first_sep + 1:] 
            cam_id     = _parse_cam_id(frame_name)

            key = (pid, frame_name)
            if key not in info_lookup:
                skipped += 1
                continue

            xywh = info_lookup[key]
            x1   = float(xywh[0])
            y1   = float(xywh[1])
            x2   = float(xywh[0] + xywh[2])   # x + w = x2
            y2   = float(xywh[1] + xywh[3])   # y + h = y2
            box  = np.array([[x1, y1, x2, y2]], dtype=np.float32)  

            annotations.append({
                "img_name": frame_name, # The source frame name is the img_name for eval matching, not the query filename
                "img_path": osp.join(self.query_dir, fname),
                "boxes":    box, # (1, 4)
                "pids":     pid,    # scalar pid
                "cam_id":   cam_id, # same cam_id as the source frame
            })

        if skipped:
            print(
                f"[PRWQueryDataset] Warning: {skipped} query files had no "
                f"matching entry in query_info.txt and were skipped."
            )

        return annotations

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int):
        anno  = self.annotations[idx]
        image = Image.open(anno["img_path"]).convert("RGB")

        if self.transform is not None:
            image, anno = self.transform(image, anno)

        return image, anno

    # ── Convenience ──────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        unique_pids = len({a["pids"] for a in self.annotations})
        return (
            f"PRWQueryDataset("
            f"queries={len(self)}, "
            f"unique_pids={unique_pids})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(batch):
    """
    Custom collate for variable-size detection batches (The variable size is handled internally).

    Faster R-CNN (GeneralizedRCNN) requires images as a Python list of
    tensors — NOT stacked — because each scene image can have a different
    spatial size after multi-scale resizing.

    Returns:
        images  list[Tensor]   one tensor per image in the batch (not an entire batch tensor)
        annots  list[dict]     one annotation dict per image

    IMPORTANT: We DO NOT attempt to stack images into a single tensor. Each tensor keeps its own shape idependently
    """
    images = [item[0] for item in batch]
    annots = [item[1] for item in batch]
    return images, annots
