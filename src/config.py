"""
Configuration settings for Edge-Native VLM Sentinel.
Centralized configuration for easy tuning and deployment.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class ModelConfig:
    """Configuration for the VLM model."""
    model_id: str = "vikhyatk/moondream2"
    device: str = "cpu"
    use_onnx: bool = False
    onnx_path: Optional[str] = None
    quantized: bool = True


@dataclass
class InferenceConfig:
    """Configuration for inference behavior."""
    mock_mode: bool = True
    mock_violation_probability: float = 0.1
    mock_inference_delay: float = 0.03  # seconds
    confidence_threshold: float = 0.7


@dataclass
class StreamConfig:
    """Configuration for video stream handling."""
    source: str = "0"
    buffer_size: int = 2
    target_fps: int = 30
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    loop_video: bool = True


@dataclass
class DisplayConfig:
    """Configuration for display and overlays."""
    headless: bool = False
    window_name: str = "VLM Sentinel Edge"
    show_fps: bool = True
    show_alerts: bool = True
    alert_color: tuple = (0, 0, 255)  # BGR Red
    safe_color: tuple = (0, 255, 0)   # BGR Green
    font_scale: float = 1.0


@dataclass
class AlertConfig:
    """Configuration for alert handling."""
    cooldown_seconds: float = 2.0  # Minimum time between alerts
    log_to_file: bool = True
    log_path: str = "logs/alerts.log"
    save_violation_frames: bool = False
    violation_frames_dir: str = "logs/violations"


@dataclass
class SafetyPrompts:
    """Predefined safety check prompts."""
    prompts: List[str] = field(default_factory=lambda: [
        "Is the worker wearing a hard hat or helmet?",
        "Is the person wearing a high-visibility safety vest?",
        "Is there proper safety equipment being used?",
        "Are there any visible safety hazards in the scene?",
        "Is the worker maintaining safe distance from machinery?",
    ])
    default_prompt: str = "Is there a safety violation in this scene?"


@dataclass
class AppConfig:
    """Main application configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    safety_prompts: SafetyPrompts = field(default_factory=SafetyPrompts)
    
    def __post_init__(self):
        # Auto-detect headless mode
        if os.environ.get("DISPLAY") is None:
            self.display.headless = True
        
        # Create log directories if needed
        if self.alerts.log_to_file:
            os.makedirs(os.path.dirname(self.alerts.log_path), exist_ok=True)
        if self.alerts.save_violation_frames:
            os.makedirs(self.alerts.violation_frames_dir, exist_ok=True)


# Global configuration instance
config = AppConfig()
