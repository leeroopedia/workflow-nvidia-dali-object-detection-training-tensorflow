"""
Anchor box generation for multi-scale object detection.

Generates anchor boxes across feature pyramid levels for use with
fn.box_encoder during DALI pipeline construction.
"""

import itertools
import math
from typing import Dict, List

import numpy as np


class Anchors:
    """Generate multi-scale anchor boxes for object detection.

    Creates anchor boxes at multiple feature pyramid levels with configurable
    scales and aspect ratios, matching the anchor specification used by
    EfficientDet and similar detection architectures.

    Args:
        min_level: Minimum feature pyramid level (e.g., 3 for P3).
        max_level: Maximum feature pyramid level (e.g., 7 for P7).
        num_scales: Number of intermediate scales per level.
        aspect_ratios: List of aspect ratios for each anchor.
        anchor_scale: Base anchor scale multiplier.
        image_size: Target image dimensions as [height, width].

    Example:
        >>> anchors = Anchors(3, 7, 3, [1.0, 2.0, 0.5], 4.0, [512, 512])
        >>> anchors.boxes.shape
        (49104, 4)
    """

    def __init__(
        self,
        min_level: int,
        max_level: int,
        num_scales: int,
        aspect_ratios: List[float],
        anchor_scale: float,
        image_size: List[int],
    ):
        self.min_level = min_level
        self.max_level = max_level
        self.num_scales = num_scales
        self.aspect_ratios = aspect_ratios
        self.anchor_scale = anchor_scale
        self.image_size = image_size

        self.feat_sizes = self._compute_feature_sizes()
        self.boxes = self._generate_boxes()

    def get_anchors_per_location(self) -> int:
        """Return the number of anchors at each spatial location."""
        return self.num_scales * len(self.aspect_ratios)

    def _compute_feature_sizes(self) -> Dict[int, Dict[str, int]]:
        """Compute feature map dimensions for each pyramid level."""
        feat_sizes = {}
        for level in range(self.min_level, self.max_level + 1):
            feat_sizes[level] = {
                "height": int(math.ceil(self.image_size[0] / (2 ** level))),
                "width": int(math.ceil(self.image_size[1] / (2 ** level))),
            }
        return feat_sizes

    def _generate_boxes(self) -> np.ndarray:
        """Generate all anchor boxes across all levels.

        Returns:
            Array of shape [num_anchors, 4] with (top, left, bottom, right)
            coordinates in pixel space.
        """
        all_boxes = []
        for level in range(self.min_level, self.max_level + 1):
            stride = 2 ** level
            feat_h = self.feat_sizes[level]["height"]
            feat_w = self.feat_sizes[level]["width"]

            for scale_idx, aspect_ratio in itertools.product(
                range(self.num_scales), self.aspect_ratios
            ):
                scale = 2 ** (scale_idx / self.num_scales)
                base_size = self.anchor_scale * stride * scale

                anchor_h = base_size * math.sqrt(aspect_ratio)
                anchor_w = base_size / math.sqrt(aspect_ratio)

                for y, x in itertools.product(range(feat_h), range(feat_w)):
                    cy = (y + 0.5) * stride
                    cx = (x + 0.5) * stride

                    top = cy - anchor_h / 2
                    left = cx - anchor_w / 2
                    bottom = cy + anchor_h / 2
                    right = cx + anchor_w / 2

                    all_boxes.append([top, left, bottom, right])

        return np.array(all_boxes, dtype=np.float32)
