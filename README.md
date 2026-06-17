# Person Search on PRW — Pedestrian Detection + Re-Identification


## Project overview

This project implements an end-to-end Person Search system that jointly
performs pedestrian detection and person re-identification on the PRW
(Person Re-identification in the Wild) dataset. The architecture is based
on Faster R-CNN with a shared backbone feeding two parallel heads: a
detection head (box classification + regression) and a 256-d Re-ID head
trained with the OIM (Online Instance Matching) loss.

Two architectural variants are compared as an ablation study:

| Variant | Backbone | mAP | Top-1 |
|---|---|---|---|
| **A** | ResNet-50 + FPN | 33.83% | 70.10% |
| **B** | ResNet-101 + FPN | 36.35% | 71.51% |

---

## Architecture overview

![alt text](image.png)

The model is a joint pedestrian detection and re-identification network
built on Faster R-CNN. The full pipeline processes a PRW frame
(1920×1080 RGB) end-to-end in a single forward pass:

**Input pipeline.** `GeneralizedRCNNTransform` normalises the image with
ImageNet statistics, applies horizontal flip augmentation during training,
and resizes the shorter side to ~800px while preserving aspect ratio.

**Backbone + FPN.** ResNet-50 (Variant A) or ResNet-101 (Variant B) extracts
hierarchical features. The first two stages (stem and layer1) are frozen;
layer2-4 are trainable. A Feature Pyramid Network produces five levels
(P2-P6) with 256 channels each at strides 4 to 64, giving multi-scale
features that handle both small distant pedestrians (P2) and large nearby
ones (P5-P6).

**Region Proposal Network.** The RPN scans anchors across all FPN levels,
applies NMS, and outputs ~2000 candidate boxes per image, supervised by
`loss_objectness` and `loss_rpn_box_reg`.

**RoI Heads (custom).** The custom `PersonSearchRoIHeads` matches proposals
to ground-truth boxes, assigns identity labels (pids), and extracts a 7×7
RoI Aligned feature per proposal. A two-layer MLP head projects each
12544-d RoI vector into a 1024-d representation that is shared between
the detection and Re-ID branches — this shared representation is the
core architectural decision that enables joint optimisation.

**Pedestrian Detection branch.** The `FastRCNNPredictor` produces a 2-class
classification (background / pedestrian) and 4-d box regression per
proposal. After NMS this yields the final per-image detections, supervised
by `loss_classifier` and `loss_box_reg`.

**Re-ID branch.** The `ReIDHead` projects the shared 1024-d feature to
a 256-d L2-normalised embedding through a linear layer followed by
BatchNorm and unit-norm projection. This embedding is the per-detection
identity descriptor used at retrieval time.

**OIM loss.** Proposals are routed by their assigned pid: labelled
proposals (483 training identities) update a lookup table (LUT) of EMA
prototype vectors via in-place momentum update (`v ← 0.5·v + 0.5·f`),
while unlabelled and background proposals are enqueued into a 5000-slot
circular FIFO queue of hard negatives. The OIM loss computes the softmax
over `[LUT, queue]` with temperature scalar T=30, producing a single
scalar `loss_reid` that pulls same-identity embeddings together and
pushes different identities apart.

**Joint optimisation.** All five losses are summed and backpropagated
in a single step, jointly tuning the backbone, FPN, RPN, RoI heads,
and Re-ID head. The LUT is updated after `backward()` to preserve the
autograd graph.

At inference time the detection branch produces boxes and the Re-ID
branch produces embeddings for those boxes, which are ranked by cosine
similarity against the query embedding to perform Person Search.


## How to run this project

The project was developed and is intended to be run **locally** on a
machine with a CUDA-capable GPU (training was performed on RunPod
RTX 6000 Ada, evaluation can be performed on any CUDA GPU with ≥ 6GB VRAM).

The notebook `code/main.ipynb` is runnable end-to-end: the training code
is referenced but disabled by default, and the notebook automatically
loads the pretrained weights from `models/best_weights/` to run inference
and evaluation directly.

---

## Setup instructions

### Step 1 — Install dependencies

Create a Python 3.10+ environment and install the required packages:

```bash
pip install -r requirements.txt
```

The `requirements.txt` contains:

```
numpy==2.4.6
Pillow==12.2.0
scikit_learn==1.9.0
scipy==1.17.1
torch==2.8.0+cu128
torchvision==0.23.0+cu128
tqdm
matplotlib
pandas
kaggle
```

The CUDA 12.8 build of PyTorch may need to be installed from the official
PyTorch index:
```bash
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

### Step 2 — Download the PRW dataset

The PRW dataset (~2.7 GB) is not included in this submission. It must be
downloaded from Kaggle using the Kaggle API.

**2a. Obtain Kaggle API credentials:**
   ```json
   {"username": "your_kaggle_username", "key": "your_api_key"}
   ```

**2b. Configure credentials:**

Linux / macOS:
```bash
mkdir -p ~/.kaggle
mv /path/to/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Windows (PowerShell):
```powershell
mkdir $env:USERPROFILE\.kaggle
move $env:USERPROFILE\Downloads\kaggle.json $env:USERPROFILE\.kaggle\
```

**2c. Download and extract the dataset:**

From the project root directory:
```bash
cd dataset
kaggle datasets download -d edoardomerli/prw-person-re-identification-in-the-wild
unzip prw-person-re-identification-in-the-wild.zip -d archive_data
rm prw-person-re-identification-in-the-wild.zip
```

**2d. Verify the dataset was extracted correctly:**

```bash
ls dataset/archive_data/
du -sh dataset/archive_data/
```

Expected output:
```
annotations  frames  query_box  frame_test.mat  frame_train.mat
ID_test.mat  ID_train.mat  query_info.txt  readme.txt
2.7G    dataset/archive_data/
```

### Step 3 — Run the notebook

Open `code/main.ipynb` in Jupyter, VS Code, or any compatible interface
and execute the cells in order. The notebook will:

1. Verify the environment and load the trained weights
2. Reproduce the training visualisations from the saved CSV logs
3. Run gallery inference and query embedding (cached after first run)
4. Compute mAP and Top-1 metrics on the PRW test set
5. Display qualitative retrieval results (success and failure cases)

The first run takes ~10 minutes for gallery inference; subsequent runs
load from cache in seconds.

---

## Project structure

```
project_root/
├── code/
│   ├── main.ipynb                          ← main notebook (run this)
│   └── train_model.py                      ← training script (disabled in notebook)
│
├── dataset/
│   ├── prw_dataset.py                      ← PyTorch Dataset classes for PRW
│   ├── transforms.py                       ← data augmentation + normalisation
│   └── archive_data/                       ← DOWNLOAD PRW HERE (see Step 2)
│
├── evaluation/
│   └── eval_function.py                    ← official PRW mAP / Top-1 evaluator
│
├── models/
│   ├── backbone.py                         ← ResNet-50 / ResNet-101 + FPN
│   ├── reid_head.py                        ← 1024 → 256 + BN + L2-norm
│   ├── oim_loss.py                         ← OIM loss with LUT + circular queue
│   ├── roi_heads.py                        ← custom Faster R-CNN RoI heads
│   ├── person_search.py                    ← full model assembly
│   │
│   ├── best_weights/                       ← TRAINED MODEL WEIGHTS (loaded by notebook)
│   │   ├── best_model_resnet50.pth
│   │   └── best_model_resnet101.pth
│   │
│   ├── checkpoints/                        ← training checkpoints (full state)
│   │   ├── varA_r50_oim_retrain/
│   │   └── varB_r101_oim_retrain/
│   │
│   ├── eval_cache/                         ← cached embeddings (regenerated automatically)
│   │   ├── varA_r50_oim_retrain_gallery.npz
│   │   ├── varA_r50_oim_retrain_query_feats.npy
│   │   ├── varB_r101_oim_retrain_gallery.npz
│   │   └── varB_r101_oim_retrain_query_feats.npy
│   │
│   └── logs/                               ← training CSV logs
│       ├── varA_r50_oim_retrain_losses.csv
│       └── varB_r101_oim_retrain_losses.csv
│
├── images/                                 ← figures used in the notebook
├── requirements.txt                        ← Python dependencies
└── README.md                               ← this file
```

---

## Model weights

The trained weights are provided in `models/best_weights/`:

- `best_model_resnet50.pth` — Variant A, best epoch by training loss
- `best_model_resnet101.pth` — Variant B, best epoch by training loss



To load the weights manually in code:

```python
from models.person_search import build_model
from dataset.transforms import load_pid_to_lut_index

pid_to_lut = load_pid_to_lut_index()
model = build_model({
    'backbone_name': 'resnet50',   # or 'resnet101'
    'pid_to_lut':    pid_to_lut,
    'num_pids':      483,
})
model.load_state_dict(torch.load('models/best_weights/best_model_resnet50.pth'))
model.to('cuda').eval()
```

---

## Hardware requirements

**Minimum for inference and evaluation only:**
- CUDA-capable GPU with ≥ 6 GB VRAM
- 16 GB RAM
- 5 GB free disk space (dataset + weights + cache)

**For retraining from scratch:**
- CUDA-capable GPU with ≥ 24 GB VRAM (training was performed with batch_size=16)
- 32 GB RAM
- 50 GB free disk space

Training the models from scratch is **not required** to evaluate this
submission — the trained weights are provided and loaded automatically.

---

## Submission notes

Due to the Virtuale platform limits (maximum 20 files of 20 MB each),
the project is entirely submitted in the institutional OneDrive.


### Available via institutional OneDrive

The complete project folder, including source code, trained model weights,
training checkpoints, evaluation caches, and CSV training logs is hosted
on my institutional OneDrive at the link below. This folder contains
everything needed to reproduce the results in `main.ipynb`:

**OneDrive public link to the full project:**
https://liveunibo-my.sharepoint.com/:f:/g/personal/ruben_gilmartinez_studio_unibo_it/IgCZXLjg1zYkQr_DoAkVjiBcAQYBmwP8EqxaojuMA11I0rQ?e=OnmVIs 

Note: I send the project in this way because even the main.ipynb weights more than 20 MB.

To reproduce the project locally:

1. Download the full project folder from the OneDrive link above
2. Follow the **Setup instructions** section (install dependencies, download
   the PRW dataset from Kaggle)
3. Open `code/main.ipynb` and run the cells in order

The notebook is configured to load the pretrained weights from
`models/best_weights/` automatically, so no training is required to
reproduce the final mAP and Top-1 results.

---



## Author

**Rubén Gil Martínez**

Student ID: 1900142486

Email: ruben.gilmartinez@studio.unibo.it

