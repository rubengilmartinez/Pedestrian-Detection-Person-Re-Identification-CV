"""
models/roi_heads.py

PersonSearchRoIHeads — a minimal subclass of torchvision's RoIHeads that
exposes two additional outputs needed for Re-ID training:

    box_features_for_reid:  The 1024-d TwoMLPHead outputs for every sampled
                            proposal (both fg and bg).

    proposal_pids:          The GT person ID matched to each sampled proposal.

                            Foreground proposals carry the pid of the GT box
                            they were matched to (or -2 if the GT was unlabelled).
                            Background proposals carry pid = -3 

Why subclass instead of using a hook?
──────────────────────────────────────
A forward hook can capture box_features but cannot access the internal
`matched_idxs` and `labels` tensors that tell us WHICH GT box each proposal
was matched to. 

Subclassing lets us read those variables directly from `select_training_samples`, which is the method
that does IoU matching with respect to the GT boxes with those proposals whose objectness score is the highest.
As we know, we get ~2000 proposals with the highest objectness scores per image, and we assign them a label of fg vs bg based on whether they were matched to a GT box with IoU >= 0.5 or not.


More specifically, these are the roles that we can assign to each proposal based on the outputs of `select_training_samples`:
- A foreground proposal is one that was matched to any GT box with IoU >= 0.5. We assign it the label=1 and the pid of the GT box it matched to (pid or -2).
- A background proposal is one that was not matched to all GT box (IoU < 0.5). We assign it a sentinel pid of -3.

The rest of the forward method is left exactly as in the parent class.

How the pid assignment works
──────────────────────────────
After `select_training_samples`, for each image we have:

    proposals[i]      (K, 4)   sampled proposal boxes
    matched_idxs[i]   (K,)     index into targets[i]["boxes"] for each proposal
                                (-1 for bg, -2 for low-quality matches)
    labels[i]         (K,)     1 = fg, 0 = bg

For a foreground proposal (labels[i][j] == 1):
    gt_idx = matched_idxs[i][j]        ← which GT box it matched
    pid    = targets[i]["pids"][gt_idx] ← GT pid for that box

For a background proposal (labels[i][j] == 0):
    pid = -3  (sentinel — we enqueue its features in the Circular Queue but never
               pass it to OIM loss)
"""


from typing import Dict, List, Optional, Tuple

import torch
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.roi_heads import fastrcnn_loss

class PersonSearchRoIHeads(RoIHeads):
    """
    RoIHeads subclass for Person Search.
    During training it stores:

        self.box_features_for_reid  — Tensor (total_proposals, 1024)
        self.proposal_pids          — Tensor (total_proposals,)
                                      dtype int64
                                      value -3 for background proposals

    These are written on every training forward pass and read by
    PersonSearchModel to compute the Re-ID loss.
    At inference time they are left as None.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Populated during training forward; None at inference
        self.box_features_for_reid: Optional[torch.Tensor] = None
        self.proposal_pids:         Optional[torch.Tensor] = None


    def forward(
        self,
        features:     Dict[str, torch.Tensor],
        proposals:    List[torch.Tensor],
        image_shapes: List[Tuple[int, int]],
        targets:      Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        """
        Identical to RoIHeads.forward except that during training we also:
          1. Record box_features_for_reid (the TwoMLPHead outputs).
          2. Assign a pid to every sampled proposal and store proposal_pids (the GT person IDs)
             (For training the Re-ID head).
        """

        # ── Training path ─────────────────────────────────────────────────
        if self.training:
            proposals, matched_idxs, labels, regression_targets = \
                self.select_training_samples(proposals, targets) # From the ~2000 proposals, sample exactly 128 per image
                                                                 # targeting 50% foreground (64) and 50% background (64)

            # features — the full feature pyramid from the backbone. 
            # Not just one level — all five levels (P2, P3, P4, P5, P6) as a dict. 
            # RoI Align will later select the appropriate level for each proposal based on its size.

            # ── RoI Align Pooling ────────────────────────────────────
            box_features = self.box_roi_pool(features, proposals, image_shapes) # (total_K, 256, 7, 7) 
            # Selects the right FPN level based on the proposal size and crops and resizes the feature map at that FPN level to a fixed 7×7 spatial grid

            # ── TwoMLPHead ────────────────────────────────────
            box_features = self.box_head(box_features)     # (total_K, 1024)
            # Two fully connected layers with ReLU in between, applied to the flattened RoI features.
            # The output is a 1024-d feature vector for each proposal, which will be 
            # used for both the Pedestrian Detection head and the Re-ID head.

            # ── Store features for Pedestrian Detection and Re-ID head ─────────────────────────────
            self.box_features_for_reid = box_features

            # ── Assign pid to each sampled proposal ───────────────────────
            all_pids = []
            for img_idx in range(len(proposals)):
                img_labels    = labels[img_idx]          # (K,) 0=bg, 1=fg
                img_matches   = matched_idxs[img_idx]    # (K,) GT index or -1/-2
                gt_pids_img   = targets[img_idx]["pids"] # (G,) GT pids for image

                img_pids = torch.full(
                    (img_labels.shape[0],),
                    fill_value=-3,                       # default: background
                    dtype=torch.int64,
                    device=img_labels.device,
                )

                # Foreground proposals: 
                fg_mask = img_labels > 0
                if fg_mask.any():
                    fg_gt_idxs = img_matches[fg_mask]        # GT index per fg prop
                    fg_pids    = gt_pids_img[fg_gt_idxs]     # GT pids (int32)
                    img_pids[fg_mask] = fg_pids.long()

                all_pids.append(img_pids)

            self.proposal_pids = torch.cat(all_pids, dim=0)  # (total_K,)


            # COMPUTATION OF DETECTION LOSSES 

            # ── Detection losses (identical to parent) ────────────────────
            class_logits, box_regression = self.box_predictor(box_features)

            loss_classifier, loss_box_reg = fastrcnn_loss(class_logits, box_regression, labels, regression_targets)
            losses = {
                "loss_classifier": loss_classifier, 
                "loss_box_reg":    loss_box_reg, #
            }
            result: List[Dict[str, torch.Tensor]] = []






        # ── Inference path (unchanged from parent) ────────────────────────
        else:
            self.box_features_for_reid = None
            self.proposal_pids         = None

            labels             = None
            regression_targets = None
            matched_idxs       = None

            box_features = self.box_roi_pool(features, proposals, image_shapes)
            box_features = self.box_head(box_features)

            # Store inference features so PersonSearchModel can embed them
            self.box_features_for_reid = box_features

            class_logits, box_regression = self.box_predictor(box_features)

            boxes, scores, labels = self.postprocess_detections(
                class_logits, box_regression, proposals, image_shapes
            )
            result = [
                {"boxes": b, "scores": s, "labels": l}
                for b, s, l in zip(boxes, scores, labels)
            ]
            losses = {}

        return result, losses
