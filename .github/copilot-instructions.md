# Edge-Native VLM Sentinel - Development Guide

## Project Overview
Real-time safety monitoring system using Vision-Language Models for edge deployment.

## Tech Stack
- **Language**: Python 3.8+
- **VLM**: Moondream2 (vikhyatk/moondream2)
- **Inference**: ONNX Runtime (CPU optimized)
- **Video**: OpenCV (headless mode supported)

## Key Components
- `main.py` - Application entry point with CLI
- `src/stream_loader.py` - Threaded video acquisition (producer-consumer)
- `src/vlm_engine.py` - VLM inference with mock mode
- `src/metrics.py` - Performance monitoring
- `src/alert_manager.py` - Alert handling with cooldown
- `src/overlay.py` - Video annotation rendering
- `src/config.py` - Centralized configuration
- `src/quantize.py` - ONNX export and quantization

## Running the Project
```bash
# Create venv and install deps
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run with webcam (mock mode)
python main.py --source 0

# Run headless
python main.py --headless --source 0
```

## Development Notes
- Mock mode enabled by default (no model download required)
- Headless mode auto-detected when DISPLAY is not set
- Violation frames can be saved with `--save-violations`
- All components use Python logging for debugging
