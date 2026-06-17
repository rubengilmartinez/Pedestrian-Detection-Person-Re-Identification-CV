"""
models/person_search.py

PersonSearchModel — end-to-end joint Feature Extractor + Proposal Network + (Pedestrian Detection + Re-ID model).

Architecture
────────────
    Input scene image
         │
         ▼
    ResNet-50/101 + FPN  (backbone)
         │  feature pyramid P2-P6
         ▼
    RPN  →  proposals (~2000 per image ---> 128 sampled for training: 64 fg + 64 bg)
         │
         ▼
    PersonSearchRoIHeads
         ├── RoI Align → TwoMLPHead → 1024-d features
         ├── Box Predictor → detection losses
         └── exposes: box_features_for_reid, proposal_pids
                          │
                          ▼
                    ReIDHead  (Linear 1024→256, BN, L2-norm)
                          │
               ┌──────────┴──────────┐
               │ labelled proposals  │ unlabelled + bg proposals
               ▼                     ▼
           OIM Loss               enqueue into CQ

           
Training losses returned:
1) RPN losses:
    loss_rpn_box_reg
    loss_rpn_objectness

2) Pedestrian and Re-ID losses from heads:
    loss_classifier
    loss_box_reg
    loss_reid

Inference outputs (per gallery image):
    boxes       (K, 4)  detected pedestrian boxes
    scores      (K,)    detection confidence scores
    embeddings  (K, D)  Re-ID embedding per detection

Query embedding:
    embed_query(crop_tensor) → (1, D)  unit-norm embedding
    The query crop is embedded by running the backbone + a full-image
    RoI Align (treating the whole crop as a single proposal box), then
    passing through the ReIDHead. No detection is run.

Ablation variants
─────────────────
    Variant A: backbone="resnet50"
    Variant B: backbone="resnet101"

"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models.detection import FasterRCNN
from models.backbone import build_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

from models.roi_heads import PersonSearchRoIHeads
from models.reid_head import ReIDHead
from models.oim_loss  import OIMLoss









class PersonSearchModel(nn.Module):
    """
    Joint pedestrian detection + person re-identification model.

    Args:
        backbone_name       (str):   "resnet50" or "resnet101"
        num_pids            (int):   number of labelled training IDs 
        reid_dim            (int):   Re-ID embedding dimension (256)
        queue_size          (int):   OIM circular queue size (5000)
        oim_momentum        (float): EMA momentum for LUT update (0.5)
        oim_scalar          (float): temperature in OIM softmax (30.0)
        trainable_layers    (int):   how many FPN stages to unfreeze (3)
        pretrained_backbone (bool):  use ImageNet-pretrained weights

    The model exposes:
        forward(images, targets) → loss_dict   during training
        forward(images)          → detections  during inference
        embed_query(tensor)      → embedding   for a query crop
    """

    # We subtract this offset to obtain 0-indexed LUT positions.
    _PID_OFFSET = 1

    def __init__(
        self,
        backbone_name:       str   = "resnet50",
        num_pids:            int   = 482,
        reid_dim:            int   = 256,
        queue_size:          int   = 5000,
        oim_momentum:        float = 0.5,
        oim_scalar:          float = 30.0,
        trainable_layers:    int   = 3,
        pretrained_backbone: bool  = True,
        pid_to_lut:          dict  = None,
    ):
        super().__init__()
        self.reid_dim = reid_dim
        # Mapping from raw PRW pid -> 0-indexed OIM LUT position.
        # PRW training pids are non-contiguous values in [1, 932],
        # so pid-1 is NOT a valid LUT index. This dict is built from
        # ID_train.mat and passed in at construction time.
        self._pid_to_lut = pid_to_lut

        # ── 1. Backbone + FPN ─────────────────────────────────────────────
        backbone = build_backbone(
            backbone_name=backbone_name,
            pretrained=pretrained_backbone,
            trainable_layers=trainable_layers,
        )

        # ── 2. Base Faster R-CNN (2 classes: background + pedestrian) ─────
        # We build the full model first, then swap the RoI head.
        detector = FasterRCNN(
            backbone=backbone,
            num_classes=2,

            # Firstly, the RPN runs on all anchors simultaneously with a single forward 
            # pass over the entire feature pyramid.    :

            # 1) Objectness score: (nº of pyramid levels x 2 x nº of anchors x H x W)
            # 2) Box regression: (nº of pyramid levels x 4 x nº of anchors x H x W)

            # --- RPN settings ---
            # 
            rpn_pre_nms_top_n_train=2000, # Computational shortcut (from ~200.000 to 2000)
            rpn_post_nms_top_n_train=2000,
            rpn_pre_nms_top_n_test=1000,
            rpn_post_nms_top_n_test=300,

            rpn_nms_thresh=0.7,
            rpn_fg_iou_thresh=0.7,
            rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256,
            rpn_positive_fraction=0.5,

            # --- RoI head settings ---
            box_score_thresh=0.5,
            box_nms_thresh=0.4,
            box_detections_per_img=300,
            box_fg_iou_thresh=0.5,
            box_bg_iou_thresh=0.5,
            box_batch_size_per_image=128,
            box_positive_fraction=0.5,
        )

        # ── 3. Expose sub-modules we need directly ────────────────────────
        self.backbone  = detector.backbone
        self.transform = detector.transform     # Image normalisation + resize 
        self.rpn       = detector.rpn


        # ── 4. Swap standard RoIHeads → PersonSearchRoIHeads ─────────────
        # Copy every attribute from the original roi_heads, then rebuild
        # as PersonSearchRoIHeads so our subclass is used.
        orig = detector.roi_heads
        self.roi_heads = PersonSearchRoIHeads(
            box_roi_pool        = orig.box_roi_pool,
            box_head            = orig.box_head,
            box_predictor       = orig.box_predictor,
            fg_iou_thresh       = orig.proposal_matcher.high_threshold,
            bg_iou_thresh       = orig.proposal_matcher.low_threshold,
            batch_size_per_image= orig.fg_bg_sampler.batch_size_per_image,
            positive_fraction   = orig.fg_bg_sampler.positive_fraction,
            bbox_reg_weights    = None,
            score_thresh        = orig.score_thresh,
            nms_thresh          = orig.nms_thresh,
            detections_per_img  = orig.detections_per_img,
        )

        # ── 5. Re-ID head ─────────────────────────────────────────────────
        # TwoMLPHead outputs 1024-d features
        roi_out_dim = orig.box_head.fc7.out_features   

        self.reid_head = ReIDHead(
            in_channels=roi_out_dim, # 1024-d input from TwoMLPHead
            reid_dim=reid_dim, # 256-d output embedding dimension
        )

        # ── 6. OIM Loss ───────────────────────────────────────────────────
        self.oim_loss = OIMLoss(
            num_pids=num_pids,
            reid_dim=reid_dim,
            queue_size=queue_size,
            momentum=oim_momentum,
            scalar=oim_scalar,
        )

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, images: List[torch.Tensor], targets=None):
        if self.training:
            assert targets is not None, "targets required during training"
            return self._forward_train(images, targets)
        else:
            return self._forward_inference(images)



    # ── Training forward ──────────────────────────────────────────────────────

    def _forward_train(
        self,
        images:  List[torch.Tensor],
        targets: List[Dict],
    ) -> Dict[str, torch.Tensor]:
        """
        Full training forward pass.

        targets[i] must contain:
            boxes  (FloatTensor N×4)  GT boxes in x1y1x2y2 pixel coords
            labels (LongTensor  N)    all ones (class = pedestrian)
            pids   (LongTensor  N)    raw PRW pid or -2 for unlabelled

        Returns dict of scalar losses.
        """

        # ── Image normalisation + multi-scale resize (torchvision transform)
        images_t, targets_t = self.transform(images, targets)

        # ── Backbone + FPN ────────────────────────────────────────────────
        features = self.backbone(images_t.tensors)

        # ── RPN ───────────────────────────────────────────────────────────
        proposals, rpn_losses = self.rpn(
            images_t, features, targets_t
        )

        # ── RoI Heads ────────────────────
        _, roi_losses = self.roi_heads(
            features, proposals, images_t.image_sizes, targets_t
        )

        # ── Re-ID head ────────────────────────────────────────────────────
        # box_features_for_reid: (total_K, 1024) for ALL sampled proposals
        # proposal_pids:         (total_K,)       assigned pid per proposal

        box_features = self.roi_heads.box_features_for_reid   # (total_K, 1024)
        prop_pids    = self.roi_heads.proposal_pids            # (total_K,)

        embeddings = self.reid_head(box_features)              # (total_K, 256)

        reid_loss, unlabelled_embs = self._compute_reid_loss(embeddings, prop_pids)

        # ── Combine all losses ────────────────────────────────────────────
        losses = {}
        losses.update(rpn_losses)    # loss_rpn_objectness, loss_rpn_box_reg
        losses.update(roi_losses)    # loss_classifier, loss_box_reg
        losses["loss_reid"] = reid_loss

        # Store unlabelled embeddings so the training loop can enqueue them
        # AFTER calling loss.backward(), that's why it can crash out the computation graph.
        self._unlabelled_embs = unlabelled_embs

        return losses



    def _compute_reid_loss(
        self,
        embeddings: torch.Tensor,
        prop_pids:  torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Route proposals to OIM loss based on pid.

        Returns:
            reid_loss        scalar Tensor (differentiable)
            unlabelled_embs  Tensor (M, D) detached -- enqueue AFTER backward

        IMPORTANT: enqueue() must NOT be called here because self.queue is
        read inside oim_loss.forward() via mm(). Writing to it in-place
        before backward() would corrupt the autograd graph.
        The training loop must call oim_loss.enqueue(unlabelled_embs)
        only after loss.backward() completes.
        """
        zero = torch.zeros(1, device=embeddings.device).squeeze()

        labelled_mask   = prop_pids > 0
        unlabelled_mask = ~labelled_mask

        # Collect unlabelled embeddings (-2 unlabelled pedestrian and -3 bg proposal) 
        unlabelled_embs = embeddings[unlabelled_mask].detach() # detach() to avoid backprop through these embeddings, as they are only used for the OIM queue update, not for loss computation.

        if labelled_mask.sum() == 0:
            return zero, unlabelled_embs

        labelled_embs = embeddings[labelled_mask]
        raw_pids      = prop_pids[labelled_mask]

        # Convert raw PRW pids -> 0-indexed LUT positions using the
        # explicit mapping built from ID_train.mat.
        # We cannot use pid-1 because PRW training pids are non-contiguous
        # (e.g. pid=931 is a valid training identity -> lut_index=481,
        # not 930 which would be out of bounds for LUT[0..481]).
        if self._pid_to_lut is not None:
            lut_indices = torch.tensor(
                [self._pid_to_lut[p.item()] for p in raw_pids],
                dtype=torch.long,
                device=embeddings.device,
            )
        else:
            # Fallback: only safe for contiguous 1..num_pids datasets
            lut_indices = raw_pids - self._PID_OFFSET

        reid_loss = self.oim_loss(labelled_embs, lut_indices)

        return reid_loss, unlabelled_embs







    # ── Inference forward ─────────────────────────────────────────────────────
    @torch.no_grad()
    def _forward_inference(
        self,
        images: List[torch.Tensor],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Inference forward pass over gallery images.

        Returns one dict per image:
            boxes       (K, 4)  detected boxes (x1y1x2y2, original coords)
            scores      (K,)    detection confidence
            embeddings  (K, D)  L2-normalised Re-ID embeddings
        """
        # Record original image sizes BEFORE the transform resizes them.
        # These are needed to rescale predicted boxes back to original coords.
        original_sizes = [(img.shape[-2], img.shape[-1]) for img in images]

        images_t, _ = self.transform(images, None)
        features    = self.backbone(images_t.tensors)

        proposals, _ = self.rpn(images_t, features, None)

        detections, _ = self.roi_heads(
            features, proposals, images_t.image_sizes, None
        )

        # detections[i]["boxes"] are still in resized-image coordinate space here,
        # which matches the feature maps. Run a dedicated RoI Align pass on the
        # post-NMS detected boxes so embeddings are exactly aligned with detections.
        # We cannot use roi_heads.box_features_for_reid: that buffer holds features
        # for ALL RPN proposals (~300/image), but postprocess_detections returns only
        # the surviving K_i boxes. Slicing by K_i into a buffer sized by P_i gives
        # completely wrong embeddings.
        detected_boxes = [det["boxes"] for det in detections]
        total_dets = sum(b.shape[0] for b in detected_boxes)
        if total_dets > 0:
            roi_feats = self.roi_heads.box_roi_pool(
                features, detected_boxes, images_t.image_sizes
            )
            roi_feats      = self.roi_heads.box_head(roi_feats)
            all_embeddings = self.reid_head(roi_feats)
        else:
            all_embeddings = torch.zeros(
                (0, self.reid_dim), device=images[0].device
            )

        # Rescale predicted boxes from resized-image coords back to
        # original image coords. Done AFTER the embedding pass because
        # box_roi_pool requires boxes in the resized feature-map space.
        detections = self.transform.postprocess(
            detections, images_t.image_sizes, original_sizes
        )

        # Split back to per-image (detections[i]["boxes"].shape[0] boxes each)
        results = []
        offset  = 0
        for det in detections:
            n = det["boxes"].shape[0]
            results.append({
                "boxes":      det["boxes"],
                "scores":     det["scores"],
                "embeddings": all_embeddings[offset: offset + n],
            })
            offset += n

        return results






    # ── Query embedding ───────────────────────────────────────────────────────

    @torch.no_grad()
    def embed_query(self, crop: torch.Tensor) -> torch.Tensor:
        """
        Produce a Re-ID embedding for a pre-cropped query image by running
        the FULL inference pipeline on the crop (backbone, RPN, RoI heads
        with second RoI Align pass on detected boxes). This guarantees that
        query embeddings are produced by exactly the same code path as
        gallery embeddings, so cosine similarities at retrieval time are
        well-calibrated.

        If the detector finds a person inside the crop we return the
        highest-confidence detection's embedding. If no detection survives,
        we fall back to RoI Align on the full crop box.

        Args:
            crop: (1, C, H, W) or (C, H, W) tensor in [0, 1] range.

        Returns:
            (1, reid_dim) L2-normalised embedding.
        """
        self.eval()

        if crop.dim() == 3:
            crop = crop.unsqueeze(0)

        device = next(self.parameters()).device
        crop   = crop.to(device)

        # Run the SAME pipeline used for gallery inference
        results = self._forward_inference([crop.squeeze(0)])

        detections = results[0]
        embeddings = detections["embeddings"]   # (K, D)

        if embeddings.shape[0] > 0:
            # Pick the highest-confidence detection inside the crop
            scores  = detections["scores"]
            best    = int(scores.argmax().item())
            return embeddings[best : best + 1]   # (1, D)

        # ── Fallback: no detection — run RoI Align on the full crop ─────────
        # The crop already contains the person, so we simply embed the whole
        # area following the same RoI-Align → TwoMLPHead → ReIDHead path used
        # by _forward_inference.
        images_t, _   = self.transform([crop.squeeze(0)], None)
        features      = self.backbone(images_t.tensors)
        _, _, H, W    = images_t.tensors.shape
        full_box      = torch.tensor(
            [[0.0, 0.0, float(W), float(H)]], device=device
        )
        roi_features  = self.roi_heads.box_roi_pool(
            features, [full_box], images_t.image_sizes
        )
        flat_features = self.roi_heads.box_head(roi_features)
        embedding     = self.reid_head(flat_features)
        return embedding


# ─────────────────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────────────────

def build_model(config: dict) -> PersonSearchModel:
    """
    Build a PersonSearchModel from a flat configuration dictionary.

    Expected keys (all optional, defaults shown):
        backbone_name       str   "resnet50"
        num_pids            int   482
        reid_dim            int   256
        queue_size          int   5000
        oim_momentum        float 0.5
        oim_scalar          float 30.0
        trainable_layers    int   3
        pretrained_backbone bool  True

    Usage:
        # Variant A — standard backbone
        model = build_model({"backbone_name": "resnet50"})

        # Variant B — stronger backbone (improvement)
        model = build_model({"backbone_name": "resnet101"})
    """
    return PersonSearchModel(
        backbone_name       = config.get("backbone_name",       "resnet50"),
        num_pids            = config.get("num_pids",            482),
        reid_dim            = config.get("reid_dim",            256),
        queue_size          = config.get("queue_size",          5000),
        oim_momentum        = config.get("oim_momentum",        0.5),
        oim_scalar          = config.get("oim_scalar",          30.0),
        trainable_layers    = config.get("trainable_layers",    3),
        pretrained_backbone = config.get("pretrained_backbone", True),
        pid_to_lut          = config.get("pid_to_lut",          None),
    )
