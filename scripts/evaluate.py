#!/usr/bin/env python3
"""
Evaluate a trained object detection model using DALI data pipeline.

Loads a trained model and runs evaluation on a validation dataset,
reporting detection metrics.

Usage:
    python scripts/evaluate.py --config config/default.yaml \\
        --weights checkpoints/model.050.h5

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.config import load_config, merge_config
from src.models.detector import build_detection_model
from src.pipeline.detection_pipeline import DetectionPipeline
from src.training.trainer import setup_environment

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
        "--weights", type=str, required=True,
        help="Path to saved model weights (.h5 file)",
    )
    parser.add_argument(
        "--eval-steps", type=int, default=None,
        help="Number of evaluation steps (default: from config)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Evaluation batch size (default: from config)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_environment(config)

    # Build model and load weights
    model = build_detection_model(config)

    # Trigger model build by running a dummy prediction
    import numpy as np
    image_size = config["model"]["image_size"]
    model.predict(np.zeros((1, image_size[0], image_size[1], 3)), verbose=0)
    model.load_weights(args.weights)
    logger.info("Loaded weights from %s", args.weights)

    # Create evaluation pipeline
    hw_cfg = config.get("hardware", {})
    eval_pipeline = DetectionPipeline(
        config=config,
        batch_size=args.batch_size or hw_cfg.get("num_gpus", 1),
        is_training=False,
        device_id=hw_cfg.get("device_id", 0),
        cpu_only=hw_cfg.get("cpu_only", False),
    )
    eval_dataset = eval_pipeline.get_dataset()

    # Run evaluation
    eval_steps = args.eval_steps or config.get("evaluation", {}).get("eval_steps", 5000)
    logger.info("Running evaluation for %d steps", eval_steps)

    results = model.evaluate(eval_dataset, steps=eval_steps)
    logger.info("Evaluation results: %s", results)
    logger.info("Evaluation completed")


if __name__ == "__main__":
    main()
