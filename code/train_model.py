"""
code/train.py

Training loop for Person Search on PRW:

  1. Builds the dataset and DataLoader for the train split.
  2. Instantiates the model.
  3. Runs the training loop for MAX_EPOCHS epochs.
  4. Saves a checkpoint every CKPT_FREQ epochs and a final checkpoint
     at the end of training.
  5. Logs all five losses to the console and to a CSV file to
     plot them in the notebook.

Optimiser and schedule
──────────────────────
  SGD  lr=0.003  momentum=0.9  weight_decay=1e-4

  Warmup: linear from lr/1000 to lr over the first WARMUP_ITERS iterations.
          Prevents the randomly-initialised Re-ID head from producing huge
          gradients that destabilise the pretrained backbone early on.

  Multi-step decay: lr ×0.1 at epochs 16 and 22 (out of 24 total).
          Standard schedule used in SeqNet on PRW, it allows the model to properly converge.

  Gradient clipping: max_norm=10.
          Guards against occasional gradient explosions during early OIM
          training when the LUT prototypes are still near zero.

Ablation variants
─────────────────
    Variant A: backbone_name="resnet50"   (default)
    Variant B: backbone_name="resnet101"
"""

import os
import sys
import csv
import time
import os.path as osp

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ── Project root on path ─────────────────────────────────────────────────────
PROJECT_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset.prw_dataset import PRWGalleryDataset, collate_fn
from dataset.transforms  import build_train_transform, load_train_pids, load_pid_to_lut_index
from models.person_search import build_model


CONFIG = {
    # Model
    "backbone_name":       "resnet101",   
    "pretrained_backbone": True,
    "num_pids":            483,          
    "reid_dim":            256,
    "queue_size":          5000,
    "oim_momentum":        0.5,
    "oim_scalar":          30.0,
    "trainable_layers":    3,

    # Training
    "batch_size":          16,
    "num_workers":         8,
    "max_epochs":          30,
    "lr":                  0.003,
    "momentum":            0.9,
    "weight_decay":        1e-4,
    "warmup_iters":        500,
    "lr_decay_epochs":     [16, 22],
    "lr_decay_gamma":      0.1,
    "grad_clip_norm":      10.0,

    # Checkpointing and logging
    "ckpt_dir":            osp.join(PROJECT_ROOT, "models", "checkpoints"),
    "log_dir":             osp.join(PROJECT_ROOT, "models", "logs"),
    "ckpt_freq":           2  ,            # save checkpoint every epoch
    "print_freq":          20,           # print loss every 20 iterations
    "exp_name":            "varB_r101_oim_retrain",

    # Resume: set to a .pth path to continue from a checkpoint, None to start fresh
    "resume": None,
}




# ─────────────────────────────────────────────────────────────────────────────
# Warmup + multi-step LR scheduler
# ─────────────────────────────────────────────────────────────────────────────

class WarmupMultiStepLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Linear warmup for the first warmup_iters iterations, then standard
    multi-step decay at the specified epoch milestones.

    Milestones are given in epochs and converted to iterations internally
    so the scheduler can be stepped once per iteration.

    Args:
        optimizer:      the optimiser to schedule.
        milestones:     list of epoch numbers at which to decay lr.
        gamma:          multiplicative decay factor (default 0.1).
        warmup_iters:   number of iterations for linear warmup.
        iters_per_epoch: number of iterations in one epoch (len(train_loader)).
    """

    def __init__(
        self,
        optimizer,
        milestones:      list,
        gamma:           float = 0.1,
        warmup_iters:    int   = 1000,
        iters_per_epoch: int   = 1,
        last_epoch:      int   = -1,
    ):
        self.milestones_iters = [m * iters_per_epoch for m in milestones]
        self.gamma            = gamma
        self.warmup_iters     = warmup_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        it = self.last_epoch   # current iteration count

        # ── Linear warmup ────────────────────────────────────────────────
        if it < self.warmup_iters:
            alpha  = it / self.warmup_iters          # 0 → 1
            factor = (1.0 / 1000) * (1.0 - alpha) + alpha
            return [base_lr * factor for base_lr in self.base_lrs]

        # ── Multi-step decay ─────────────────────────────────────────────
        decay = self.gamma ** sum(
            1 for m in self.milestones_iters if it >= m
        )
        return [base_lr * decay for base_lr in self.base_lrs]





# ─────────────────────────────────────────────────────────────────────────────
# Logging helpers
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks the running mean of a scalar value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def build_csv_logger(log_path: str):
    """
    Open a CSV file for loss logging and return a write function.
    Columns: epoch, iteration, lr, loss_objectness, loss_rpn_box_reg,
             loss_classifier, loss_box_reg, loss_reid, loss_total
    """
    os.makedirs(osp.dirname(log_path), exist_ok=True)
    f      = open(log_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow([
        "epoch", "iteration", "lr",
        "loss_objectness", "loss_rpn_box_reg",
        "loss_classifier", "loss_box_reg",
        "loss_reid", "loss_total",
    ])
    return writer, f





# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: dict):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    
    ckpt_dir = osp.join(cfg["ckpt_dir"], cfg["exp_name"])
    log_dir  = cfg["log_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir,  exist_ok=True)

    print(f"\nDevice      : {device}")
    print(f"Experiment  : {cfg['exp_name']}")
    print(f"Backbone    : {cfg['backbone_name']}")
    print(f"Epochs      : {cfg['max_epochs']}")
    print(f"Batch size  : {cfg['batch_size']}")
    print(f"Checkpoints : {ckpt_dir}")
    print(f"Loss log    : {osp.join(log_dir, cfg['exp_name'] + '_losses.csv')}")
    print()



    # ── Dataset ───────────────────────────────────────────────────────────────
    valid_train_pids = load_train_pids()
    pid_to_lut       = load_pid_to_lut_index()   # raw pid -> 0-indexed LUT position
    num_pids_actual  = len(pid_to_lut)            # derived from ID_train.mat, not hardcoded
    print(f"Training IDs in ID_train.mat: {num_pids_actual}")

    
    train_dataset    = PRWGalleryDataset(
        split="train",
        transform=build_train_transform(valid_train_pids, flip_prob=0.5),
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )


    iters_per_epoch = len(train_loader)
    print(f"Train frames  : {len(train_dataset)}")
    print(f"Iters / epoch : {iters_per_epoch}")
    print()

    # ── Model ─────────────────────────────────────────────────────────────────
    # Inject the pid->LUT mapping so the model never uses pid-1 as LUT index
    cfg = dict(cfg)                   
    cfg["pid_to_lut"] = pid_to_lut
    cfg["num_pids"]   = num_pids_actual    
    model = build_model(cfg)
    model.to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total     / 1e6:.1f}M")
    print(f"Trainable params : {trainable / 1e6:.1f}M")
    print()

    # ── Optimiser ─────────────────────────────────────────────────────────────
    # Only pass parameters that require gradients.
    # OIM buffers (LUT, queue) are not parameters so they are excluded
    # automatically.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )

    # ── LR Scheduler ──────────────────────────────────────────────────────────
    scheduler = WarmupMultiStepLR(
        optimizer,
        milestones=cfg["lr_decay_epochs"],
        gamma=cfg["lr_decay_gamma"],
        warmup_iters=cfg["warmup_iters"],
        iters_per_epoch=iters_per_epoch,
    )

    # ── Resume from checkpoint ───────────────────────────────────────────────
    start_epoch = 1
    global_iter = 0

    if cfg.get("resume"):
        ckpt_path = cfg["resume"]
        print(f"Resuming from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        global_iter = ckpt["global_iter"]
        print(f"  Resumed from epoch {ckpt['epoch']}  "
              f"(global_iter={global_iter})")
        print(f"  Continuing from epoch {start_epoch} → {cfg['max_epochs']}")
        print()

    # ── Checkpoint and log dirs ───────────────────────────────────────────────
    # When resuming, append to the existing CSV rather than overwriting it
    log_path = osp.join(log_dir, cfg["exp_name"] + "_losses.csv")
    if cfg.get("resume") and osp.exists(log_path):
        # Append mode: keep existing rows, add new ones after
        log_file   = open(log_path, "a", newline="")
        import csv as _csv
        csv_writer = _csv.writer(log_file)
        print(f"Appending losses to existing CSV: {log_path}")
    else:
        csv_writer, log_file = build_csv_logger(log_path)
    print()

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg["max_epochs"] + 1):

        model.train()
        epoch_start = time.time()

        # One AverageMeter per loss for epoch-level summary
        meters = {
            "loss_objectness":   AverageMeter(),
            "loss_rpn_box_reg":  AverageMeter(),
            "loss_classifier":   AverageMeter(),
            "loss_box_reg":      AverageMeter(),
            "loss_reid":         AverageMeter(),
            "loss_total":        AverageMeter(),
        }

        for it, (images, targets) in enumerate(train_loader):

            # ── Move to device ────────────────────────────────────────────
            images  = [img.to(device) for img in images]
            targets = [
                {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in t.items()}
                for t in targets
            ]

            # ── Forward ───────────────────────────────────────────────────
            loss_dict  = model(images, targets)
            total_loss = sum(loss_dict.values())

            # ── Backward ──────────────────────────────────────────────────
            optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping: prevents explosions when OIM LUT is cold (Most of LUT prototypes are near zero at start)
            nn.utils.clip_grad_norm_(params, max_norm=cfg["grad_clip_norm"])

            optimizer.step()

            # ── Enqueue unlabelled embeddings (must be AFTER step) ────────
            model.oim_loss.enqueue(model._unlabelled_embs)

            # ── Scheduler step (once per iteration) ───────────────────────
            scheduler.step()

            # ── Update meters ─────────────────────────────────────────────
            for k, v in loss_dict.items():
                meters[k].update(v.item())
            meters["loss_total"].update(total_loss.item())

            # ── Console logging ───────────────────────────────────────────
            if (it + 1) % cfg["print_freq"] == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch:2d}/{cfg['max_epochs']}]  "
                    f"Iter [{it+1:4d}/{iters_per_epoch}]  "
                    f"lr={lr_now:.6f}  "
                    f"obj={loss_dict['loss_objectness'].item():.3f}  "
                    f"rpn={loss_dict['loss_rpn_box_reg'].item():.3f}  "
                    f"cls={loss_dict['loss_classifier'].item():.3f}  "
                    f"box={loss_dict['loss_box_reg'].item():.3f}  "
                    f"reid={loss_dict['loss_reid'].item():.3f}  "
                    f"total={total_loss.item():.3f}"
                )

            # ── CSV logging ───────────────────────────────────────────────
            csv_writer.writerow([
                epoch,
                global_iter,
                optimizer.param_groups[0]["lr"],
                loss_dict["loss_objectness"].item(),
                loss_dict["loss_rpn_box_reg"].item(),
                loss_dict["loss_classifier"].item(),
                loss_dict["loss_box_reg"].item(),
                loss_dict["loss_reid"].item(),
                total_loss.item(),
            ])

            global_iter += 1

        # ── End of epoch summary ──────────────────────────────────────────
        epoch_time = time.time() - epoch_start
        lr_now     = optimizer.param_groups[0]["lr"]
        print(
            f"\nEpoch [{epoch:2d}/{cfg['max_epochs']}] done  "
            f"time={epoch_time:.0f}s  lr={lr_now:.6f}"
        )
        print(
            f"  avg losses →  "
            f"obj={meters['loss_objectness'].avg:.3f}  "
            f"rpn={meters['loss_rpn_box_reg'].avg:.3f}  "
            f"cls={meters['loss_classifier'].avg:.3f}  "
            f"box={meters['loss_box_reg'].avg:.3f}  "
            f"reid={meters['loss_reid'].avg:.3f}  "
            f"total={meters['loss_total'].avg:.3f}\n"
        )

        # ── Checkpoint ────────────────────────────────────────────────────
        if epoch % cfg["ckpt_freq"] == 0 or epoch == cfg["max_epochs"]:
            ckpt_path = osp.join(ckpt_dir, f"epoch_{epoch:03d}.pth")
            torch.save(
                {
                    "epoch":      epoch,
                    "global_iter": global_iter,
                    "model":      model.state_dict(),
                    "optimizer":  optimizer.state_dict(),
                    "scheduler":  scheduler.state_dict(),
                    "config":     cfg,
                },
                ckpt_path,
            )
            print(f"  Checkpoint saved → {ckpt_path}\n")

    log_file.close()
    print("Training complete.")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train(CONFIG)