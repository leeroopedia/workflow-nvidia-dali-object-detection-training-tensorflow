"""Tests for anchor box generation."""

import numpy as np
import pytest

from src.pipeline.anchors import Anchors


def test_anchor_generation_shape():
    """Anchors should produce the expected number of boxes."""
    anchors = Anchors(
        min_level=3,
        max_level=7,
        num_scales=3,
        aspect_ratios=[1.0, 2.0, 0.5],
        anchor_scale=4.0,
        image_size=[512, 512],
    )

    # Each level has feat_h * feat_w * anchors_per_location anchors
    expected_total = 0
    for level in range(3, 8):
        feat_h = int(np.ceil(512 / (2 ** level)))
        feat_w = int(np.ceil(512 / (2 ** level)))
        expected_total += feat_h * feat_w * 9  # 3 scales * 3 ratios

    assert anchors.boxes.shape == (expected_total, 4)
    assert anchors.boxes.dtype == np.float32


def test_anchors_per_location():
    """Anchors per location should be num_scales * len(aspect_ratios)."""
    anchors = Anchors(3, 7, 3, [1.0, 2.0, 0.5], 4.0, [512, 512])
    assert anchors.get_anchors_per_location() == 9


def test_feature_sizes():
    """Feature sizes should decrease by factor 2 at each level."""
    anchors = Anchors(3, 7, 3, [1.0, 2.0, 0.5], 4.0, [512, 512])

    assert anchors.feat_sizes[3]["height"] == 64
    assert anchors.feat_sizes[3]["width"] == 64
    assert anchors.feat_sizes[7]["height"] == 4
    assert anchors.feat_sizes[7]["width"] == 4


def test_anchor_coordinates_are_valid():
    """Anchor coordinates should have top < bottom and left < right."""
    anchors = Anchors(3, 7, 3, [1.0], 4.0, [256, 256])

    # top < bottom
    assert np.all(anchors.boxes[:, 0] < anchors.boxes[:, 2])
    # left < right
    assert np.all(anchors.boxes[:, 1] < anchors.boxes[:, 3])


def test_non_square_image():
    """Anchors should handle non-square image sizes."""
    anchors = Anchors(3, 5, 2, [1.0], 4.0, [640, 480])

    assert anchors.feat_sizes[3]["height"] == 80
    assert anchors.feat_sizes[3]["width"] == 60
    assert anchors.boxes.shape[1] == 4
