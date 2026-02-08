#!/usr/bin/env python3
"""
Inspect the DALI pipeline outputs for debugging.

Builds the detection pipeline and runs a single iteration, printing
shapes and statistics of all output tensors. Useful for verifying
pipeline configuration before starting a full training run.

Usage:
    python scripts/inspect_pipeline.py --config config/default.yaml
    python scripts/inspect_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.config import load_config, merge_config
from src.pipeline.detection_pipeline import DetectionPipeline
from src.pipeline.anchors import Anchors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2,
        help="Batch size for inspection (default: 2)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Print anchor information
    model_cfg = config.get("model", {})
    anchors = Anchors(
        min_level=model_cfg.get("anchor_min_level", 3),
        max_level=model_cfg.get("anchor_max_level", 7),
        num_scales=model_cfg.get("anchor_num_scales", 3),
        aspect_ratios=model_cfg.get("anchor_aspect_ratios", [1.0, 2.0, 0.5]),
        anchor_scale=model_cfg.get("anchor_scale", 4.0),
        image_size=model_cfg.get("image_size", [512, 512]),
    )

    print("\n=== Anchor Configuration ===")
    print(f"  Levels: P{anchors.min_level} - P{anchors.max_level}")
    print(f"  Anchors per location: {anchors.get_anchors_per_location()}")
    print(f"  Total anchors: {anchors.boxes.shape[0]}")
    print(f"  Feature sizes:")
    for level, size in anchors.feat_sizes.items():
        print(f"    P{level}: {size['height']}x{size['width']}")

    # Build and run pipeline
    print("\n=== Building Pipeline ===")
    overrides = {"training": {"batch_size": args.batch_size}}
    config = merge_config(config, overrides)

    pipeline = DetectionPipeline(
        config=config,
        batch_size=args.batch_size,
        is_training=True,
    )

    pipeline.build()
    outputs = pipeline.run()

    print(f"\n=== Pipeline Outputs ({len(outputs)} tensors) ===")
    names = ["images", "num_positives", "bboxes", "classes"]
    for level in range(anchors.min_level, anchors.max_level + 1):
        names.append(f"enc_classes_P{level}")
        names.append(f"enc_bboxes_P{level}")

    for i, (name, output) in enumerate(zip(names, outputs)):
        tensor = output.as_cpu() if hasattr(output, "as_cpu") else output
        arr = tensor.as_array() if hasattr(tensor, "as_array") else tensor
        print(f"  [{i}] {name}: shape={arr.shape}, dtype={arr.dtype}")

    print("\nPipeline inspection completed successfully.")


if __name__ == "__main__":
    main()
