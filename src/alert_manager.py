"""
Alert management and logging system.
Handles violation alerts with cooldown, logging, and frame capture.
"""
import os
import time
import logging
from datetime import datetime
from typing import Optional, Callable
from dataclasses import dataclass
import threading
import cv2
import numpy as np


@dataclass
class Alert:
    """Represents a safety violation alert."""
    timestamp: datetime
    message: str
    confidence: float
    frame_path: Optional[str] = None
    
    def __str__(self) -> str:
        return f"[{self.timestamp.isoformat()}] {self.message} (conf: {self.confidence:.2f})"


class AlertManager:
    """
    Manages safety violation alerts with cooldown and logging.
    Prevents alert fatigue with configurable cooldown periods.
    """
    
    def __init__(
        self,
        cooldown_seconds: float = 2.0,
        log_to_file: bool = True,
        log_path: str = "logs/alerts.log",
        save_frames: bool = False,
        frames_dir: str = "logs/violations",
        on_alert: Optional[Callable[[Alert], None]] = None
    ):
        """
        Initialize the alert manager.
        
        Args:
            cooldown_seconds: Minimum time between alerts.
            log_to_file: Whether to log alerts to a file.
            log_path: Path to the log file.
            save_frames: Whether to save violation frames.
            frames_dir: Directory to save violation frames.
            on_alert: Optional callback function when alert is triggered.
        """
        self.cooldown_seconds = cooldown_seconds
        self.save_frames = save_frames
        self.frames_dir = frames_dir
        self.on_alert = on_alert
        
        self._last_alert_time = 0.0
        self._alert_count = 0
        self._lock = threading.Lock()
        self._alerts: list[Alert] = []
        
        # Setup logging
        self._logger = logging.getLogger("AlertManager")
        self._logger.setLevel(logging.INFO)
        
        if log_to_file:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            handler = logging.FileHandler(log_path)
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            ))
            self._logger.addHandler(handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(message)s', datefmt='%H:%M:%S'
        ))
        self._logger.addHandler(console_handler)
        
        if save_frames:
            os.makedirs(frames_dir, exist_ok=True)

    def trigger_alert(
        self,
        message: str,
        frame: Optional[np.ndarray] = None,
        confidence: float = 1.0
    ) -> Optional[Alert]:
        """
        Trigger a safety alert if cooldown has passed.
        
        Args:
            message: Alert message describing the violation.
            frame: Optional frame to save.
            confidence: Confidence score of the detection.
            
        Returns:
            Alert object if triggered, None if in cooldown.
        """
        with self._lock:
            current_time = time.time()
            
            # Check cooldown
            if current_time - self._last_alert_time < self.cooldown_seconds:
                return None
            
            self._last_alert_time = current_time
            self._alert_count += 1
            
            # Create alert
            alert = Alert(
                timestamp=datetime.now(),
                message=message,
                confidence=confidence
            )
            
            # Save frame if enabled
            if self.save_frames and frame is not None:
                frame_filename = f"violation_{self._alert_count:04d}_{int(current_time)}.jpg"
                frame_path = os.path.join(self.frames_dir, frame_filename)
                cv2.imwrite(frame_path, frame)
                alert.frame_path = frame_path
            
            self._alerts.append(alert)
            
            # Log alert
            self._logger.warning(f"SAFETY ALERT: {message}")
            
            # Trigger callback
            if self.on_alert:
                self.on_alert(alert)
            
            return alert

    def get_alert_count(self) -> int:
        """Get total number of alerts triggered."""
        with self._lock:
            return self._alert_count

    def get_recent_alerts(self, count: int = 10) -> list[Alert]:
        """Get the most recent alerts."""
        with self._lock:
            return list(self._alerts[-count:])

    def reset(self):
        """Reset alert manager state."""
        with self._lock:
            self._last_alert_time = 0.0
            self._alert_count = 0
            self._alerts.clear()
