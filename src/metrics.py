"""
Performance metrics and benchmarking utilities.
Tracks FPS, latency, and system resource usage.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import threading


@dataclass
class PerformanceMetrics:
    """Real-time performance metrics."""
    fps: float = 0.0
    avg_fps: float = 0.0
    min_fps: float = float('inf')
    max_fps: float = 0.0
    inference_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    frame_count: int = 0
    violation_count: int = 0
    uptime_seconds: float = 0.0


class PerformanceMonitor:
    """
    Monitors and tracks performance metrics for the VLM Sentinel.
    Thread-safe implementation for concurrent access.
    """
    
    def __init__(self, window_size: int = 60):
        """
        Initialize the performance monitor.
        
        Args:
            window_size: Number of samples to keep for rolling averages.
        """
        self.window_size = window_size
        self._fps_history = deque(maxlen=window_size)
        self._latency_history = deque(maxlen=window_size)
        self._lock = threading.Lock()
        
        self._start_time = time.time()
        self._last_frame_time = time.time()
        self._frame_count = 0
        self._violation_count = 0
        
        # For FPS calculation
        self._fps_frame_count = 0
        self._fps_start_time = time.time()
        self._current_fps = 0.0

    def record_frame(self, inference_latency_ms: Optional[float] = None):
        """
        Record a processed frame.
        
        Args:
            inference_latency_ms: Time taken for inference in milliseconds.
        """
        with self._lock:
            current_time = time.time()
            self._frame_count += 1
            self._fps_frame_count += 1
            
            # Calculate FPS every second
            elapsed = current_time - self._fps_start_time
            if elapsed >= 1.0:
                self._current_fps = self._fps_frame_count / elapsed
                self._fps_history.append(self._current_fps)
                self._fps_frame_count = 0
                self._fps_start_time = current_time
            
            if inference_latency_ms is not None:
                self._latency_history.append(inference_latency_ms)
            
            self._last_frame_time = current_time

    def record_violation(self):
        """Record a safety violation detection."""
        with self._lock:
            self._violation_count += 1

    def get_metrics(self) -> PerformanceMetrics:
        """Get current performance metrics."""
        with self._lock:
            fps_list = list(self._fps_history)
            latency_list = list(self._latency_history)
            
            return PerformanceMetrics(
                fps=self._current_fps,
                avg_fps=sum(fps_list) / len(fps_list) if fps_list else 0.0,
                min_fps=min(fps_list) if fps_list else 0.0,
                max_fps=max(fps_list) if fps_list else 0.0,
                inference_latency_ms=latency_list[-1] if latency_list else 0.0,
                avg_latency_ms=sum(latency_list) / len(latency_list) if latency_list else 0.0,
                frame_count=self._frame_count,
                violation_count=self._violation_count,
                uptime_seconds=time.time() - self._start_time
            )

    def get_summary(self) -> str:
        """Get a formatted summary of performance metrics."""
        metrics = self.get_metrics()
        return (
            f"Performance Summary\n"
            f"{'=' * 40}\n"
            f"FPS: {metrics.fps:.1f} (avg: {metrics.avg_fps:.1f}, "
            f"min: {metrics.min_fps:.1f}, max: {metrics.max_fps:.1f})\n"
            f"Inference Latency: {metrics.inference_latency_ms:.1f}ms "
            f"(avg: {metrics.avg_latency_ms:.1f}ms)\n"
            f"Frames Processed: {metrics.frame_count}\n"
            f"Violations Detected: {metrics.violation_count}\n"
            f"Uptime: {metrics.uptime_seconds:.1f}s\n"
            f"{'=' * 40}"
        )

    def reset(self):
        """Reset all metrics."""
        with self._lock:
            self._fps_history.clear()
            self._latency_history.clear()
            self._start_time = time.time()
            self._last_frame_time = time.time()
            self._frame_count = 0
            self._violation_count = 0
            self._fps_frame_count = 0
            self._fps_start_time = time.time()
            self._current_fps = 0.0
