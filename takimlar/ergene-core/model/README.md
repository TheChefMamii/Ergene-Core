# Model Files

This directory contains the compiled model artifacts for T3 Gemstone O1.

## Files (to be added after compilation)

- `yolox_nano_lite.tflite` - TFLite model (INT8 quantized)
- `yolox_nano_lite.bin` - TIDL binary artifact
- `yolox_nano_lite.xml` - TIDL XML configuration
- `siniflar.txt` - Class names (copied from training)

## Compilation Process

1. Train YOLOX-nano-lite on FOD-A using edgeai-tensorlab
2. Export to ONNX → Convert to TFLite
3. Compile for AM67A target using TIDL tools:
   ```
   tidl_compile --model yolox_nano_lite.tflite --target AM67A --accuracy_level 1 --calibration_frames 50
   ```
4. Copy generated artifacts to this directory

## Notes

- Model input: 400x400 RGB
- 29 classes (FOD-A dataset)
- INT8 quantization with accuracy_level=1
- Target: TI AM67A (C7x/MMA accelerator)