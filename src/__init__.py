"""
Edge-Native VLM Sentinel: Real-time Contextual Safety System

A high-performance computer vision system for edge devices that uses
Vision-Language Models to detect safety violations in real-time.

Author: Yash Kalathiya
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Yash Kalathiya"

from .vlm_engine import SafetySentinel
from .stream_loader import StreamLoader
from .config import AppConfig, config
from .metrics import PerformanceMonitor, PerformanceMetrics
from .alert_manager import AlertManager, Alert
from .overlay import OverlayRenderer, BoundingBox

__all__ = [
    "SafetySentinel",
    "StreamLoader",
    "AppConfig",
    "config",
    "PerformanceMonitor",
    "PerformanceMetrics",
    "AlertManager",
    "Alert",
    "OverlayRenderer",
    "BoundingBox",
]
