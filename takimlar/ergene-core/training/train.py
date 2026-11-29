#!/usr/bin/env python3
"""
Training script for YOLOX-nano-lite on FOD-A dataset.
This script is for reproducibility - actual training done via edgeai-tensorlab.
"""
import argparse
import os
import sys

# This is a reference script showing the training configuration
# Actual training should be done using edgeai-tensorlab (Docker + Devbox + Distrobox)

TRAINING_CONFIG = """
# edgeai-tensorlab YAML configuration for YOLOX-nano-lite on FOD-A
# Save as configs/detection_fod.yaml

common:
    target_module: 'vision'
    task_type: 'detection'
    target_device: 'AM67A'
    run_name: 'fod_yolox_nano_lite'

dataset:
    enable: True
    dataset_name: 'fod_a'
    input_data_path: '/path/to/training/fod_voc/VOC2007'

training:
    enable: True
    model_name: 'yolox_nano_lite'
    training_epochs: 50
    batch_size: 16
    learning_rate: 0.001
    num_gpus: 1

compilation:
    enable: True
    accuracy_level: 1
    calibration_frames: 50
    # mixed_precision_factor: 1.15  # Uncomment for auto mixed precision
"""


def print_training_instructions():
    print("=" * 60)
    print("YOLOX-nano-lite Training on FOD-A for T3 Gemstone O1")
    print("=" * 60)
    print()
    print("Prerequisites:")
    print("  - Ubuntu 22.04 (native or WSL2)")
    print("  - Docker, Devbox installed")
    print("  - NVIDIA GPU with 8GB+ VRAM recommended")
    print()
    print("Setup edgeai-tensorlab:")
    print("  git clone https://github.com/t3gemstone/edgeai-tensorlab.git")
    print("  cd edgeai-tensorlab")
    print("  ./setup.sh")
    print("  devbox shell")
    print("  task box")
    print("  task install")
    print()
    print("Training:")
    print("  1. Copy training/fod_voc to edgeai-tensorlab data directory")
    print("  2. Create config file (see TRAINING_CONFIG above)")
    print("  3. Run training via Edge AI Model Maker")
    print("  4. Export ONNX -> TFLite -> Compile for AM67A")
    print()
    print("Compilation options:")
    print("  - 8-bit PTQ: accuracy_level=1, calibration_frames=50")
    print("  - Mixed precision: accuracy_level=9, activation_clipping=1, mixed_precision_factor=1.15")
    print()
    print("Expected results:")
    print("  - mAP@0.5: ~0.45-0.50")
    print("  - Inference: ~10-15ms on C7x/MMA (TIDL delegate)")
    print("  - Model size: ~2-3 MB (INT8)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training reference script')
    parser.add_argument('--print-config', action='store_true', help='Print training config')
    args = parser.parse_args()

    if args.print_config:
        print(TRAINING_CONFIG)
    else:
        print_training_instructions()