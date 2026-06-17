"""
models/backbone.py

Backbone builder for Person Search.

Returns a pretrained ResNet Feature Extractor + FPN for Multi-scale feature extraction, ready to be plugged into Faster R-CNN.
Supports ResNet-50 (Variant A) and ResNet-101 (Variant B).

What this file is responsible for
──────────────────────────────────
  1. Building the correct ResNet variant with ImageNet-pretrained weights.
  2. Deciding which ResNet stages to freeze and which to fine-tune.
  3. Attaching the Feature Pyramid Network (FPN) neck.
  4. Documenting exactly what the backbone produces (shapes, channels).

ResNet stage layout
───────────────────
ResNet is divided into 5 stages:

 Input image size is variable .
 The ResNet+FPN produces feature maps at fixed channel count (256) 
 but variable spatial sizes that depend on the input.

  Stage       Layers              Stride    Output size (800x1333 input) 
  ──────────  ──────────────────  ──────    ────────────────────────────
  stem        conv1 + bn + pool   ×4        200 × 334
  layer1      3  blocks (R50)     ×1        200 × 334   (C2)
  layer2      4  blocks (R50)     ×2        100 × 167   (C3)
  layer3      6  blocks (R50)     ×2         50 ×  84   (C4)
  layer4      3  blocks (R50)     ×2         25 ×  42   (C5)

  (R101 has 23 blocks in layer3 instead of 6 — deeper, same spatial sizes)
  (scale in depth and not in width, so all stages have the same number of channels as R50)

FPN neck
────────
The FPN takes the last feature map of each stage (C2–C5), applies lateral connections with
1×1 convolutions to match the number of channels (it is not necessary in this case because they are already the same), 
then adds them top-down to fuse multi-scale context. All output levels (P2–P6) share the same channel count (256) and  
the previous levels have, now, high-level semantic features with a high spatial resolution.

Output pyramid (torchvision key names):

  Key    Paper name  Stride  Spatial size (800×1333 input)  Used for
  ─────  ──────────  ──────  ─────────────────────────────  ─────────────
  '0'    P2          4       200 × 334                      small objects
  '1'    P3          8       100 × 167
  '2'    P4          16       50 ×  84
  '3'    P5          32       25 ×  42
  'pool' P6          64       13 ×  21                      large objects

  
Freezing strategy
─────────────────
We use trainable_layers=3, which means:
  Frozen  : stem (conv1+bn) + layer1  — very low-level edge/colour filters
            that transfer well from ImageNet without fine-tuning (it's much more efficient to maintain the pretrained weights).

  Trained : layer2, layer3, layer4      — higher-level semantic features
            that need to adapt to the pedestrian detection domain.
            The FPN lateral/output convolutions are always trained.

"""

import torch.nn as nn
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

_SUPPORTED_BACKBONES = {
    "resnet50": resnet_fpn_backbone,
    "resnet101": resnet_fpn_backbone,

}

#This number of channels for the output of the levels of the FPN.
FPN_OUT_CHANNELS = 256

def build_backbone(
    backbone_name:       str  = "resnet50",
    pretrained:          bool = True,
    trainable_layers:    int  = 3,
) -> nn.Module:
    """
    Build a ResNet + FPN backbone.

    Args:
        backbone_name:    "resnet50" or "resnet101".
        pretrained:       If True, load ImageNet-pretrained weights.
        trainable_layers: Number of ResNet stages 
                          whose parameters will receive gradients.
                          Range [0, 5].
                          0 = freeze entire ResNet (only FPN neck trained)
                          3 = freeze stem+layer1, train layer2/3/4 + FPN (default)
                          5 = train everything including stem and layer1

    Returns:
        backbone (nn.Module): ResNet + FPN backbone with attribute
    """
    if backbone_name not in _SUPPORTED_BACKBONES:
        raise ValueError(
            f"backbone_name must be one of {list(_SUPPORTED_BACKBONES.keys())}, "
            f"got '{backbone_name}'"
        )

    if not (0 <= trainable_layers <= 5):
        raise ValueError(
            f"trainable_layers must be in [0, 5], got {trainable_layers}"
        )

    weights = "DEFAULT" if pretrained else None

    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=weights,
        trainable_layers=trainable_layers,
    )

    # FPN output channels must match what RPN and RoI Align expect that is 256.
    assert backbone.out_channels == FPN_OUT_CHANNELS, (
        f"Expected FPN out_channels={FPN_OUT_CHANNELS}, "
        f"got {backbone.out_channels}"
    )

    return backbone




def describe_backbone(backbone_name: str = "resnet50", trainable_layers: int = 3):
    """
    Print a human-readable summary of the backbone configuration.
    Useful for verifying the setup before a training run.

    Args:
        backbone_name:    backbone variant to describe.
        trainable_layers: freezing configuration to describe.
    """
    bb = build_backbone(
        backbone_name=backbone_name,
        pretrained=False,        
        trainable_layers=trainable_layers,
    )

    total     = sum(p.numel() for p in bb.parameters())
    trainable = sum(p.numel() for p in bb.parameters() if p.requires_grad)
    frozen    = total - trainable

    # Identify which named top-level modules are trainable
    trainable_mods = set()
    frozen_mods    = set()
    for name, p in bb.named_parameters():
        parts = name.split(".")
        mod   = parts[1] if len(parts) > 1 else parts[0]
        if p.requires_grad:
            trainable_mods.add(mod)
        else:
            frozen_mods.add(mod)

    print(f"Backbone: {backbone_name} + FPN")
    print(f"  trainable_layers : {trainable_layers}")
    print(f"  total params     : {total     / 1e6:.1f}M")
    print(f"  trainable params : {trainable / 1e6:.1f}M")
    print(f"  frozen params    : {frozen    / 1e6:.1f}M")
    print(f"  trained modules  : {sorted(trainable_mods)}")
    print(f"  frozen modules   : {sorted(frozen_mods)  }")
    print(f"  FPN out_channels : {bb.out_channels}")
