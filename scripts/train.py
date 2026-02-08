#!/usr/bin/env python3
"""
Train an object detection model using NVIDIA DALI data pipeline with TensorFlow.

This is the main entry point for training. It loads configuration, builds the
DALI-accelerated data pipeline, constructs the detection model, and runs the
training loop with optional evaluation.

Usage:
    # Train with COCO dataset
    python scripts/train.py --config config/default.yaml \\
        --images-path /data/coco/train2017 \\
        --annotations-path /data/coco/annotations/instances_train2017.json

    # Train with TFRecord dataset
    python scripts/train.py --config config/default.yaml \\
        --input-format tfrecord \\
        --train-file-pattern "/data/coco/train*.tfrecord"

    # Train with custom parameters
    python scripts/train.py --config config/default.yaml \\
        --batch-size 16 --epochs 100 --learning-rate 0.0001

    # Show all options
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.config import load_config, merge_config
from src.models.detector import build_detection_model
from src.training.trainer import run_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Data overrides
    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--input-format", type=str, choices=["coco", "tfrecord"],
        help="Input data format",
    )
    data_group.add_argument(
        "--images-path", type=str,
        help="Path to COCO images directory",
    )
    data_group.add_argument(
        "--annotations-path", type=str,
        help="Path to COCO annotations JSON file",
    )
    data_group.add_argument(
        "--train-file-pattern", type=str,
        help="Glob pattern for TFRecord training files",
    )

    # Training overrides
    train_group = parser.add_argument_group("training")
    train_group.add_argument(
        "--batch-size", type=int,
        help="Training batch size",
    )
    train_group.add_argument(
        "--epochs", type=int,
        help="Number of training epochs",
    )
    train_group.add_argument(
        "--learning-rate", type=float,
        help="Initial learning rate",
    )
    train_group.add_argument(
        "--train-steps", type=int,
        help="Steps (iterations) per epoch",
    )
    train_group.add_argument(
        "--seed", type=int,
        help="Random seed for reproducibility",
    )

    # Model overrides
    model_group = parser.add_argument_group("model")
    model_group.add_argument(
        "--image-size", type=int, nargs=2, metavar=("H", "W"),
        help="Input image size [height width]",
    )

    # Augmentation overrides
    aug_group = parser.add_argument_group("augmentation")
    aug_group.add_argument(
        "--no-grid-mask", action="store_true",
        help="Disable GridMask augmentation",
    )

    # Evaluation overrides
    eval_group = parser.add_argument_group("evaluation")
    eval_group.add_argument(
        "--eval-during-training", action="store_true",
        help="Run evaluation during training",
    )
    eval_group.add_argument(
        "--eval-after-training", action="store_true",
        help="Run evaluation after training completes",
    )

    # Output overrides
    out_group = parser.add_argument_group("output")
    out_group.add_argument(
        "--checkpoint-dir", type=str,
        help="Directory for saving model checkpoints",
    )
    out_group.add_argument(
        "--log-dir", type=str,
        help="Directory for TensorBoard logs",
    )
    out_group.add_argument(
        "--output-weights", type=str,
        help="Path for final model weights file",
    )

    # Hardware overrides
    hw_group = parser.add_argument_group("hardware")
    hw_group.add_argument(
        "--device-id", type=int,
        help="GPU device ID",
    )
    hw_group.add_argument(
        "--cpu-only", action="store_true",
        help="Run pipeline on CPU only",
    )

    return parser.parse_args()


def args_to_overrides(args: argparse.Namespace) -> dict:
    """Convert parsed CLI arguments into a nested config override dictionary."""
    overrides = {
        "data": {},
        "model": {},
        "training": {},
        "augmentation": {},
        "evaluation": {},
        "output": {},
        "hardware": {},
    }

    if args.input_format:
        overrides["data"]["input_format"] = args.input_format
    if args.images_path:
        overrides["data"]["images_path"] = args.images_path
    if args.annotations_path:
        overrides["data"]["annotations_path"] = args.annotations_path
    if args.train_file_pattern:
        overrides["data"]["train_file_pattern"] = args.train_file_pattern

    if args.image_size:
        overrides["model"]["image_size"] = args.image_size
    if args.batch_size:
        overrides["training"]["batch_size"] = args.batch_size
    if args.epochs:
        overrides["training"]["epochs"] = args.epochs
    if args.learning_rate:
        overrides["training"]["learning_rate"] = args.learning_rate
    if args.train_steps:
        overrides["training"]["train_steps"] = args.train_steps
    if args.seed is not None:
        overrides["training"]["seed"] = args.seed

    if args.no_grid_mask:
        overrides["augmentation"]["grid_mask"] = False

    if args.eval_during_training:
        overrides["evaluation"]["eval_during_training"] = True
    if args.eval_after_training:
        overrides["evaluation"]["eval_after_training"] = True

    if args.checkpoint_dir:
        overrides["output"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir:
        overrides["output"]["log_dir"] = args.log_dir
    if args.output_weights:
        overrides["output"]["output_weights"] = args.output_weights

    if args.device_id is not None:
        overrides["hardware"]["device_id"] = args.device_id
    if args.cpu_only:
        overrides["hardware"]["cpu_only"] = True

    # Remove empty sections
    return {k: v for k, v in overrides.items() if v}


def main():
    args = parse_args()

    # Load and merge configuration
    config = load_config(args.config)
    overrides = args_to_overrides(args)
    if overrides:
        config = merge_config(config, overrides)

    logger.info("Training configuration loaded")
    logger.info("  Input format: %s", config["data"]["input_format"])
    logger.info("  Image size: %s", config["model"]["image_size"])
    logger.info("  Batch size: %d", config["training"]["batch_size"])
    logger.info("  Epochs: %d", config["training"]["epochs"])

    # Build model
    model = build_detection_model(config)

    # Run training
    run_training(config, model)

    logger.info("Training completed successfully")


if __name__ == "__main__":
    main()
