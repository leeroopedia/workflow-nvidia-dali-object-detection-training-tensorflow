"""
Training orchestration for object detection.

Manages the full training lifecycle: GPU setup, dataset creation,
model compilation, training loop execution, and evaluation.
"""

import logging
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf

from src.pipeline.detection_pipeline import DetectionPipeline

logger = logging.getLogger(__name__)


def setup_environment(config: Dict[str, Any]) -> None:
    """Configure GPU memory growth and random seeds.

    Args:
        config: Configuration dictionary with training and hardware settings.
    """
    seed = config.get("training", {}).get("seed")
    if seed is not None:
        os.environ["PYTHONHASHSEED"] = str(seed)
        tf.random.set_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        logger.info("Random seed set to %d", seed)

    # Enable GPU memory growth to avoid allocating all memory upfront
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            logger.warning("Could not set memory growth for %s", gpu)


def create_datasets(
    config: Dict[str, Any],
    strategy: Optional[tf.distribute.Strategy] = None,
) -> Dict[str, tf.data.Dataset]:
    """Create training and optional evaluation datasets.

    Args:
        config: Full configuration dictionary.
        strategy: Optional distribution strategy for multi-GPU sharding.

    Returns:
        Dictionary with "train" and optionally "eval" tf.data.Dataset entries.
    """
    hw_cfg = config.get("hardware", {})
    training_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    batch_size = training_cfg.get("batch_size", 8)
    num_gpus = hw_cfg.get("num_gpus", 1)
    device_id = hw_cfg.get("device_id", 0)
    cpu_only = hw_cfg.get("cpu_only", False)

    datasets = {}

    # Training dataset
    train_pipeline = DetectionPipeline(
        config=config,
        batch_size=batch_size * num_gpus,
        is_training=True,
        num_shards=num_gpus,
        device_id=device_id,
        cpu_only=cpu_only,
    )
    datasets["train"] = train_pipeline.get_dataset()
    logger.info("Training dataset created with batch_size=%d", batch_size * num_gpus)

    # Evaluation dataset (if configured)
    if eval_cfg.get("eval_during_training") or eval_cfg.get("eval_after_training"):
        eval_pipeline = DetectionPipeline(
            config=config,
            batch_size=num_gpus,
            is_training=False,
            num_shards=num_gpus,
            device_id=device_id,
            cpu_only=cpu_only,
        )
        eval_dataset = eval_pipeline.get_dataset()

        if strategy and num_gpus > 1:
            options = tf.data.Options()
            options.experimental_distribute.auto_shard_policy = (
                tf.data.experimental.AutoShardPolicy.DATA
            )
            eval_dataset = eval_dataset.with_options(options)

        datasets["eval"] = eval_dataset
        logger.info("Evaluation dataset created")

    return datasets


def build_callbacks(config: Dict[str, Any]) -> list:
    """Build Keras training callbacks from configuration.

    Args:
        config: Configuration dictionary with output settings.

    Returns:
        List of Keras callback instances.
    """
    output_cfg = config.get("output", {})
    callbacks = []

    ckpt_dir = output_cfg.get("checkpoint_dir")
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(ckpt_dir, "model.{epoch:03d}.h5"),
                save_weights_only=True,
            )
        )
        logger.info("Checkpointing to %s", ckpt_dir)

    log_dir = output_cfg.get("log_dir")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.TensorBoard(log_dir=log_dir, update_freq="epoch")
        )
        logger.info("TensorBoard logs to %s", log_dir)

    return callbacks


def run_training(config: Dict[str, Any], model: tf.keras.Model) -> None:
    """Execute the training loop.

    Orchestrates the full training process: environment setup, dataset
    creation, model compilation, training, and optional evaluation.

    Args:
        config: Full configuration dictionary.
        model: Compiled Keras model to train.
    """
    training_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})
    output_cfg = config.get("output", {})
    hw_cfg = config.get("hardware", {})

    setup_environment(config)

    # Distribution strategy
    num_gpus = hw_cfg.get("num_gpus", 1)
    if num_gpus > 1:
        strategy = tf.distribute.MirroredStrategy()
        logger.info("Using MirroredStrategy with %d GPUs", num_gpus)
    else:
        strategy = tf.distribute.get_strategy()

    # Create datasets
    datasets = create_datasets(config, strategy)

    # Build callbacks
    callbacks = build_callbacks(config)

    # Compile model
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=training_cfg.get("learning_rate", 0.001)
    )
    model.compile(optimizer=optimizer)

    # Train
    epochs = training_cfg.get("epochs", 300)
    train_steps = training_cfg.get("train_steps", 2000)

    logger.info("Starting training for %d epochs, %d steps/epoch", epochs, train_steps)

    fit_kwargs = {
        "epochs": epochs,
        "steps_per_epoch": train_steps,
        "callbacks": callbacks,
    }

    if eval_cfg.get("eval_during_training") and "eval" in datasets:
        fit_kwargs["validation_data"] = datasets["eval"]
        fit_kwargs["validation_steps"] = eval_cfg.get("eval_steps", 5000)
        fit_kwargs["validation_freq"] = eval_cfg.get("eval_freq", 1)

    model.fit(datasets["train"], **fit_kwargs)

    # Post-training evaluation
    if eval_cfg.get("eval_after_training") and "eval" in datasets:
        logger.info("Running post-training evaluation")
        model.evaluate(
            datasets["eval"],
            steps=eval_cfg.get("eval_steps", 5000),
        )

    # Save final weights
    output_path = output_cfg.get("output_weights", "output.h5")
    model.save_weights(output_path)
    logger.info("Model weights saved to %s", output_path)
