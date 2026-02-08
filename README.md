# NVIDIA DALI Object Detection Training (TensorFlow)

> GPU-accelerated data loading and preprocessing pipeline for training object detection models with TensorFlow/Keras, powered by NVIDIA DALI.

## Overview

### What is this?

A ready-to-use data pipeline that moves image decoding, augmentation, and bounding box processing from the CPU onto the GPU using NVIDIA DALI. It feeds preprocessed batches directly into a TensorFlow/Keras training loop, so the GPU spends less time waiting for data and more time training.

### Why use this?

Object detection training requires heavy preprocessing: decoding images, applying spatial augmentations that must simultaneously transform bounding box coordinates, encoding ground-truth boxes against an anchor grid, and batching variable-length annotations. When this work runs on the CPU, it often becomes the bottleneck — the GPU sits idle waiting for the next batch.

This workflow replaces the native `tf.data` pipeline with DALI operators that run on the GPU, overlapping data preparation with model computation. The result is higher GPU utilization and faster training throughput.

### When to use this?

Use this workflow when:
- You are training an object detection model (EfficientDet, YOLO, SSD, etc.) with TensorFlow
- Your data pipeline is a bottleneck (GPU utilization is low during training)
- Your dataset is in COCO JSON or TFRecord format with bounding box annotations
- You have access to an NVIDIA GPU with DALI support (Volta or newer)

**Example use cases:**
- Training EfficientDet on COCO with GPU-accelerated preprocessing
- Fine-tuning a detection model on a custom dataset in TFRecord format
- Running multi-GPU distributed detection training with DALI sharding

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with compute capability 7.0+ (Volta, Turing, Ampere, Hopper)
- CUDA 12.0+
- TensorFlow 2.12+
- NVIDIA DALI (matching your CUDA version)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-dali-object-detection-training-tensorflow.git
cd workflow-nvidia-dali-object-detection-training-tensorflow
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with COCO dataset
python scripts/train.py --config config/default.yaml \
    --images-path /data/coco/train2017 \
    --annotations-path /data/coco/annotations/instances_train2017.json

# Train with TFRecord dataset
python scripts/train.py --config config/default.yaml \
    --input-format tfrecord \
    --train-file-pattern "/data/coco/train*.tfrecord"
```

---

## Project Structure

```
workflow-nvidia-dali-object-detection-training-tensorflow/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default hyperparameters and paths
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── readers.py             # TFRecord and COCO data readers
│   │   └── augmentations.py       # Spatial and detection-specific augmentations
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── anchors.py             # Multi-scale anchor box generation
│   │   └── detection_pipeline.py  # Full DALI pipeline assembly
│   ├── models/
│   │   ├── __init__.py
│   │   └── detector.py            # Detection model construction
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py             # Training loop orchestration
│   └── utils/
│       ├── __init__.py
│       └── config.py              # YAML config loading and merging
├── scripts/
│   ├── train.py                   # Main training entry point
│   ├── evaluate.py                # Model evaluation script
│   └── inspect_pipeline.py        # Pipeline output inspection/debugging
└── tests/
    ├── __init__.py
    ├── test_anchors.py            # Anchor generation tests
    └── test_config.py             # Configuration tests
```

**Why this structure?** The repository follows standard ML training project conventions:
- `src/data/` isolates data I/O from pipeline logic, making it easy to add new data formats
- `src/pipeline/` contains the DALI graph construction, separate from augmentation primitives
- `src/models/` and `src/training/` separate model definition from training orchestration
- `scripts/` provides clear entry points with `--help` documentation
- `config/` centralizes hyperparameters in YAML files, keeping code free of magic numbers

---

## Configuration

All parameters live in `config/default.yaml` and can be overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.input_format` | Dataset format: `"coco"` or `"tfrecord"` | `coco` |
| `data.images_path` | Path to image directory (COCO) | `data/coco/train2017` |
| `data.annotations_path` | Path to annotations JSON (COCO) | `data/coco/annotations/instances_train2017.json` |
| `model.image_size` | Input resolution `[height, width]` | `[512, 512]` |
| `model.num_classes` | Number of object categories | `90` |
| `training.batch_size` | Samples per batch | `8` |
| `training.epochs` | Total training epochs | `300` |
| `training.learning_rate` | Initial learning rate | `0.001` |
| `augmentation.grid_mask` | Enable GridMask augmentation | `true` |
| `augmentation.random_scale_range` | Random scale factor range | `[0.1, 2.0]` |
| `hardware.cpu_only` | Run pipeline on CPU only | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes these steps in order:

1. **Define DALI Pipeline** — Construct the processing graph with `@pipeline_def`
2. **Read Images and Annotations** — Load from TFRecord (`fn.readers.tfrecord`) or COCO (`fn.readers.coco`)
3. **Decode and Spatial Augmentations** — GPU decode (`fn.decoders.image`), horizontal flip with box coordinate mirroring (`fn.bb_flip`), random crop and resize with box adjustment (`fn.random_bbox_crop`)
4. **Detection-Specific Augmentations** — GridMask regularization (`fn.grid_mask`), ImageNet normalization
5. **Encode Anchor Boxes** — Map ground-truth boxes to multi-scale anchor grid (`fn.box_encoder`), split targets by feature pyramid level
6. **Expose as TensorFlow Dataset** — Wrap pipeline with `DALIDataset` for `tf.data.Dataset` compatibility
7. **Train with TensorFlow Keras** — Feed into `model.fit()` with checkpointing and TensorBoard logging

### Inspecting Pipeline Output

Before running a full training, verify that the pipeline produces correct shapes:

```bash
python scripts/inspect_pipeline.py --config config/default.yaml --batch-size 2
```

This prints shapes and dtypes for all output tensors (images, encoded anchors, padded boxes, etc.).

### Training with Custom Parameters

```bash
python scripts/train.py --config config/default.yaml \
    --batch-size 16 \
    --epochs 100 \
    --learning-rate 0.0001 \
    --image-size 640 640 \
    --checkpoint-dir checkpoints/ \
    --log-dir logs/ \
    --eval-during-training
```

### Evaluation

```bash
python scripts/evaluate.py --config config/default.yaml \
    --weights checkpoints/model.050.h5 \
    --eval-steps 5000
```

### Multi-GPU Training

The pipeline supports distributed training via TensorFlow's `MirroredStrategy`. Set `hardware.num_gpus` in config or configure visible devices:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py --config config/default.yaml
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions include docstrings with Args/Returns sections.

---

## References

- [NVIDIA DALI Documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html)
- [DALI TensorFlow Plugin](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/plugins/tensorflow_tutorials.html)
- [NVIDIA DALI GitHub Repository](https://github.com/NVIDIA/DALI)
- [EfficientDet: Scalable and Efficient Object Detection](https://arxiv.org/abs/1911.09070)
- Source implementation: `docs/examples/use_cases/tensorflow/efficientdet/` in the DALI repository

---

## License

Apache License 2.0 — see the [NVIDIA DALI repository](https://github.com/NVIDIA/DALI) for the original source license.
