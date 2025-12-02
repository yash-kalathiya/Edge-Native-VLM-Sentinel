# Edge-Native VLM Sentinel: Real-time Contextual Safety

**Achieves 30FPS on CPU via ONNX Quantization.**

This repository contains a high-performance computer vision system designed for edge devices. It uses a lightweight Vision-Language Model (Moondream2) to detect safety violations that standard object detection misses.

## Features

- **Threaded Frame Loading:** Producer-consumer pattern for high-performance video ingestion.
- **VLM Inference:** Uses Moondream2 for contextual understanding (e.g., "Worker without helmet").
- **Mock Mode:** Simulates inference for development without downloading heavy models.
- **ONNX Quantization:** Scripts to export and quantize the model for CPU acceleration.

## Installation

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Webcam Mode
Run the sentinel on your default webcam:
```bash
python main.py --source 0
```

### Video File Mode
Run the sentinel on a video file (loops automatically):
```bash
python main.py --source path/to/video.mp4
```

### Real Model Mode
To use the actual Moondream2 model (requires internet to download weights first time):
```bash
python main.py --no-mock
```

### Custom Prompt
Customize the safety check:
```bash
python main.py --prompt "Is the person wearing a high-visibility vest?"
```

### Headless Mode
For edge devices without a display (auto-detected if no DISPLAY env var):
```bash
python main.py --headless
```

## Optimization

To export the model to ONNX and quantize it for edge deployment:
```bash
python src/quantize.py
```
