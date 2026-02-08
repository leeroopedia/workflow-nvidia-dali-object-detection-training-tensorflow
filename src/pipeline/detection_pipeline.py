"""
DALI-based object detection pipeline for TensorFlow.

Assembles the full data processing graph: reading, decoding, augmenting,
encoding anchor targets, and exposing the result as a tf.data.Dataset.
"""

import logging
from glob import glob
from typing import Any, Dict, List, Optional

import nvidia.dali as dali
import nvidia.dali.fn as fn
import nvidia.dali.plugin.tf as dali_tf
import nvidia.dali.types as types
import tensorflow as tf

from nvidia.dali import pipeline_def

from src.data.readers import read_tfrecord, read_coco
from src.data.augmentations import (
    normalize_and_flip,
    gridmask,
    random_crop_resize,
    bbox_to_detection_format,
)
from src.pipeline.anchors import Anchors

logger = logging.getLogger(__name__)


class DetectionPipeline:
    """End-to-end DALI pipeline for object detection training.

    Manages the complete data processing flow from reading raw images and
    annotations through to producing a tf.data.Dataset compatible with
    model.fit(). Supports both TFRecord and COCO input formats.

    The pipeline performs:
    1. Data reading (TFRecord or COCO)
    2. Image decoding (GPU-accelerated via mixed backend)
    3. GridMask augmentation (optional, training only)
    4. Normalization and horizontal flip
    5. Random scale, crop, and resize
    6. Anchor box encoding across feature pyramid levels
    7. Output as tf.data.Dataset

    Args:
        config: Configuration dictionary with model, data, and training params.
        batch_size: Number of samples per batch.
        is_training: Whether this pipeline is for training or evaluation.
        num_shards: Number of data-parallel workers for distributed training.
        device_id: GPU device index.
        cpu_only: If True, run all operations on CPU.

    Example:
        >>> pipeline = DetectionPipeline(config, batch_size=8, is_training=True)
        >>> dataset = pipeline.get_dataset()
        >>> model.fit(dataset, epochs=300, steps_per_epoch=2000)
    """

    def __init__(
        self,
        config: Dict[str, Any],
        batch_size: int,
        is_training: bool = True,
        num_shards: int = 1,
        device_id: int = 0,
        cpu_only: bool = False,
    ):
        self._batch_size = batch_size
        self._is_training = is_training

        # Model configuration
        model_cfg = config.get("model", {})
        self._image_size = model_cfg.get("image_size", [512, 512])
        self._num_classes = model_cfg.get("num_classes", 90)

        # Data configuration
        data_cfg = config.get("data", {})
        self._input_format = data_cfg.get("input_format", "coco")
        self._max_instances_per_image = data_cfg.get("max_instances_per_image", 100)

        if self._input_format == "tfrecord":
            pattern = data_cfg.get("train_file_pattern", "") if is_training else (
                data_cfg.get("eval_file_pattern", "") or data_cfg.get("train_file_pattern", "")
            )
            self._tfrecord_files = sorted(glob(pattern))
            self._tfrecord_idxs = [f + "_idx" for f in self._tfrecord_files]
            if not self._tfrecord_files:
                logger.warning("No TFRecord files matched pattern: %s", pattern)
        else:
            if is_training:
                self._images_path = data_cfg.get("images_path", "")
                self._annotations_path = data_cfg.get("annotations_path", "")
            else:
                self._images_path = data_cfg.get(
                    "eval_images_path", data_cfg.get("images_path", "")
                )
                self._annotations_path = data_cfg.get(
                    "eval_annotations_path", data_cfg.get("annotations_path", "")
                )

        # Augmentation configuration
        aug_cfg = config.get("augmentation", {})
        self._grid_mask = aug_cfg.get("grid_mask", True) if is_training else False
        self._flip_prob = aug_cfg.get("horizontal_flip_prob", 0.5) if is_training else 0.0
        self._scaling = aug_cfg.get("random_scale_range", [0.1, 2.0]) if is_training else None

        # Hardware configuration
        self._num_shards = num_shards
        self._shard_id = None if cpu_only else device_id
        self._device = "cpu" if cpu_only else "gpu"

        # Anchor generation
        self._anchors = Anchors(
            min_level=model_cfg.get("anchor_min_level", 3),
            max_level=model_cfg.get("anchor_max_level", 7),
            num_scales=model_cfg.get("anchor_num_scales", 3),
            aspect_ratios=model_cfg.get("anchor_aspect_ratios", [1.0, 2.0, 0.5]),
            anchor_scale=model_cfg.get("anchor_scale", 4.0),
            image_size=self._image_size,
        )
        self._flat_anchors = self._flatten_anchors()

        # Build the pipeline
        seed = config.get("training", {}).get("seed", -1) or -1
        self._pipe = self._define_pipeline(
            batch_size=self._batch_size,
            num_threads=max(num_shards, 1),
            device_id=device_id,
            seed=seed,
        )

        logger.info(
            "DetectionPipeline created: format=%s, image_size=%s, training=%s, device=%s",
            self._input_format, self._image_size, is_training, self._device,
        )

    def _flatten_anchors(self) -> List[float]:
        """Convert anchor boxes to flat list for fn.box_encoder.

        Normalizes pixel-coordinate anchors to [0, 1] range and rearranges
        from (top, left, bottom, right) to (left, top, right, bottom) format.

        Returns:
            Flat list of anchor coordinates.
        """
        boxes_t = self._anchors.boxes[:, 0] / self._image_size[0]
        boxes_l = self._anchors.boxes[:, 1] / self._image_size[1]
        boxes_b = self._anchors.boxes[:, 2] / self._image_size[0]
        boxes_r = self._anchors.boxes[:, 3] / self._image_size[1]

        import numpy as np
        boxes = np.stack([boxes_l, boxes_t, boxes_r, boxes_b], axis=1)
        return boxes.flatten().tolist()

    @pipeline_def
    def _define_pipeline(self):
        """Define the complete DALI processing graph.

        Returns:
            Tuple of DALI DataNodes: (images, num_positives, bboxes, classes,
            *encoded_layers) where encoded_layers alternates between class
            targets and bbox regression targets for each feature pyramid level.
        """
        # Step 1-2: Read images and annotations
        if self._input_format == "tfrecord":
            images, bboxes, classes, widths, heights = read_tfrecord(
                self._tfrecord_files,
                self._tfrecord_idxs,
                device=self._device,
                shard_id=self._shard_id,
                num_shards=self._num_shards,
                random_shuffle=self._is_training,
            )
        else:
            images, bboxes, classes, widths, heights = read_coco(
                self._images_path,
                self._annotations_path,
                device=self._device,
                shard_id=self._shard_id,
                num_shards=self._num_shards,
                random_shuffle=self._is_training,
            )

        # Step 4: Detection-specific augmentations (GridMask)
        if self._is_training and self._grid_mask:
            images = gridmask(images, widths, heights)

        # Step 3: Normalization and horizontal flip
        images, bboxes = normalize_and_flip(images, bboxes, self._flip_prob)

        # Step 3 continued: Random crop and resize
        images, bboxes, classes = random_crop_resize(
            images, bboxes, classes, widths, heights,
            self._image_size, self._scaling,
        )

        # Move to GPU for anchor encoding if needed
        if self._device == "gpu":
            bboxes = bboxes.gpu()
            classes = classes.gpu()

        # Step 5: Encode anchor boxes
        enc_bboxes, enc_classes = fn.box_encoder(
            bboxes, classes, anchors=self._flat_anchors, offset=True,
        )
        num_positives = fn.reductions.sum(
            fn.cast(enc_classes != 0, dtype=types.FLOAT),
        )
        enc_classes -= 1

        # Convert to top-left-bottom-right ordering
        enc_bboxes = fn.coord_transform(
            enc_bboxes,
            M=[
                0, 1, 0, 0,
                1, 0, 0, 0,
                0, 0, 0, 1,
                0, 0, 1, 0,
            ],
        )

        # Split encoded targets by feature pyramid level
        enc_bboxes_layers, enc_classes_layers = self._unpack_by_level(
            enc_bboxes, enc_classes,
        )

        # Interleave class and bbox targets per level
        enc_layers = [
            item
            for pair in zip(enc_classes_layers, enc_bboxes_layers)
            for item in pair
        ]

        # Pad raw bboxes/classes for variable-length batching
        bboxes = bbox_to_detection_format(bboxes, self._image_size)
        bboxes = fn.pad(
            bboxes, fill_value=-1,
            shape=(self._max_instances_per_image, 4),
        )
        classes = fn.pad(
            classes, fill_value=-1,
            shape=(self._max_instances_per_image,),
        )

        return images, num_positives, bboxes, classes, *enc_layers

    def _unpack_by_level(self, enc_bboxes, enc_classes):
        """Split encoded targets across feature pyramid levels.

        Reshapes flat encoded bbox/class targets into per-level tensors
        with spatial dimensions matching each feature map.

        Args:
            enc_bboxes: Flat encoded bounding box targets.
            enc_classes: Flat encoded class targets.

        Returns:
            Tuple of (bbox_layers, class_layers), each a list of DataNodes.
        """
        if self._device == "gpu":
            enc_bboxes = enc_bboxes.gpu()
            enc_classes = enc_classes.gpu()

        enc_bboxes_layers = []
        enc_classes_layers = []
        count = 0

        for level in range(self._anchors.min_level, self._anchors.max_level + 1):
            feat_size = self._anchors.feat_sizes[level]
            steps = (
                feat_size["height"]
                * feat_size["width"]
                * self._anchors.get_anchors_per_location()
            )

            enc_bboxes_layers.append(
                fn.reshape(
                    enc_bboxes[count:count + steps, 0:4],
                    shape=[feat_size["height"], feat_size["width"], -1],
                )
            )
            enc_classes_layers.append(
                fn.reshape(
                    enc_classes[count:count + steps],
                    shape=[feat_size["height"], feat_size["width"], -1],
                )
            )
            count += steps

        return enc_bboxes_layers, enc_classes_layers

    def get_dataset(self) -> tf.data.Dataset:
        """Create a tf.data.Dataset from the DALI pipeline.

        Wraps the DALI pipeline output with DALIDataset, specifying the
        expected output shapes and dtypes for each tensor.

        Returns:
            tf.data.Dataset yielding batches of (images, num_positives,
            bboxes, classes, *encoded_layers_per_level).
        """
        output_shapes = [
            (self._batch_size, self._image_size[0], self._image_size[1], 3),
            (self._batch_size,),
            (self._batch_size, None, 4),
            (self._batch_size, None),
        ]
        output_dtypes = [tf.float32, tf.float32, tf.float32, tf.int32]

        for level in range(self._anchors.min_level, self._anchors.max_level + 1):
            feat_size = self._anchors.feat_sizes[level]
            anchors_per_loc = self._anchors.get_anchors_per_location()

            # Class targets
            output_shapes.append((
                self._batch_size,
                feat_size["height"],
                feat_size["width"],
                anchors_per_loc,
            ))
            output_dtypes.append(tf.int32)

            # Bbox regression targets
            output_shapes.append((
                self._batch_size,
                feat_size["height"],
                feat_size["width"],
                anchors_per_loc * 4,
            ))
            output_dtypes.append(tf.float32)

        dataset = dali_tf.DALIDataset(
            pipeline=self._pipe,
            batch_size=self._batch_size,
            output_shapes=tuple(output_shapes),
            output_dtypes=tuple(output_dtypes),
        )

        logger.info("DALIDataset created with %d output tensors", len(output_shapes))
        return dataset

    def build(self):
        """Build the underlying DALI pipeline."""
        self._pipe.build()

    def run(self):
        """Run one iteration of the pipeline (for debugging)."""
        return self._pipe.run()
