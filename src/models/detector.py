"""
Simple object detection model for demonstration.

Provides a basic detection model that can be replaced with EfficientDet,
YOLOv4, or any other architecture. The model accepts images and produces
class and bounding box predictions.
"""

import logging
from typing import Any, Dict, List

import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def build_detection_model(config: Dict[str, Any]) -> keras.Model:
    """Build a simple object detection model.

    This constructs a basic feature-pyramid detection head on top of a
    pretrained backbone. For production use, replace with a full EfficientDet
    or similar architecture.

    Args:
        config: Configuration dictionary containing model parameters.

    Returns:
        A compiled Keras model ready for training.
    """
    model_cfg = config.get("model", {})
    image_size = model_cfg.get("image_size", [512, 512])
    num_classes = model_cfg.get("num_classes", 90)

    # Input
    inputs = keras.Input(
        shape=(image_size[0], image_size[1], 3),
        name="images",
    )

    # Backbone (EfficientNet-B0 as default)
    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )

    # Extract multi-scale features
    # EfficientNet feature maps at different strides
    feature_layers = [
        backbone.get_layer("block3b_add").output,   # stride 8
        backbone.get_layer("block5c_add").output,   # stride 16
        backbone.get_layer("top_activation").output, # stride 32
    ]

    # Simple FPN-like neck
    fpn_features = []
    for feat in feature_layers:
        x = keras.layers.Conv2D(256, 1, padding="same")(feat)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        fpn_features.append(x)

    # Classification and regression heads (simplified)
    cls_outputs = []
    box_outputs = []

    anchors_per_location = (
        model_cfg.get("anchor_num_scales", 3)
        * len(model_cfg.get("anchor_aspect_ratios", [1.0, 2.0, 0.5]))
    )

    for feat in fpn_features:
        cls_head = keras.layers.Conv2D(
            anchors_per_location * num_classes, 3, padding="same",
            name=f"cls_{feat.name.split('/')[0]}",
        )(feat)
        box_head = keras.layers.Conv2D(
            anchors_per_location * 4, 3, padding="same",
            name=f"box_{feat.name.split('/')[0]}",
        )(feat)
        cls_outputs.append(keras.layers.Flatten()(cls_head))
        box_outputs.append(keras.layers.Flatten()(box_head))

    cls_output = keras.layers.Concatenate(name="class_predictions")(cls_outputs)
    box_output = keras.layers.Concatenate(name="box_predictions")(box_outputs)

    model = keras.Model(inputs=inputs, outputs=[cls_output, box_output])

    logger.info(
        "Detection model built: %d parameters, image_size=%s, num_classes=%d",
        model.count_params(), image_size, num_classes,
    )

    return model
