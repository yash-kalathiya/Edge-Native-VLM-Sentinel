"""
Overlay renderer for annotating video frames.
Handles FPS display, alerts, status indicators, and bounding boxes.
"""
import cv2
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class BoundingBox:
    """Represents a detection bounding box."""
    x1: int
    y1: int
    x2: int
    y2: int
    label: str = ""
    confidence: float = 1.0
    color: Tuple[int, int, int] = (0, 0, 255)


class OverlayRenderer:
    """
    Renders overlays on video frames for visualization.
    Optimized for real-time performance.
    """
    
    # Color palette (BGR)
    COLORS = {
        'red': (0, 0, 255),
        'green': (0, 255, 0),
        'blue': (255, 0, 0),
        'yellow': (0, 255, 255),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
        'orange': (0, 165, 255),
    }
    
    def __init__(
        self,
        font: int = cv2.FONT_HERSHEY_SIMPLEX,
        font_scale: float = 1.0,
        thickness: int = 2
    ):
        """
        Initialize the overlay renderer.
        
        Args:
            font: OpenCV font type.
            font_scale: Base font scale factor.
            thickness: Base line thickness.
        """
        self.font = font
        self.font_scale = font_scale
        self.thickness = thickness

    def draw_fps(
        self,
        frame: np.ndarray,
        fps: float,
        position: Tuple[int, int] = (10, 30),
        color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """Draw FPS counter on frame."""
        color = color or self.COLORS['green']
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            position,
            self.font,
            self.font_scale,
            color,
            self.thickness
        )
        return frame

    def draw_alert(
        self,
        frame: np.ndarray,
        message: str,
        is_violation: bool = True
    ) -> np.ndarray:
        """Draw alert banner on frame."""
        h, w = frame.shape[:2]
        
        if is_violation:
            # Red banner at top
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), self.COLORS['red'], -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Alert text
            text = "⚠ ALERT: SAFETY VIOLATION"
            text_size = cv2.getTextSize(text, self.font, 1.2, 2)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(
                frame, text, (text_x, 35),
                self.font, 1.2, self.COLORS['white'], 2
            )
            
            # Message
            msg_size = cv2.getTextSize(message, self.font, 0.7, 1)[0]
            msg_x = (w - msg_size[0]) // 2
            cv2.putText(
                frame, message, (msg_x, 65),
                self.font, 0.7, self.COLORS['yellow'], 1
            )
        else:
            # Green status indicator
            cv2.rectangle(frame, (10, 50), (150, 80), self.COLORS['green'], -1)
            cv2.putText(
                frame, "SAFE", (35, 72),
                self.font, 0.8, self.COLORS['white'], 2
            )
        
        return frame

    def draw_bounding_box(
        self,
        frame: np.ndarray,
        bbox: BoundingBox
    ) -> np.ndarray:
        """Draw a bounding box with label."""
        # Draw box
        cv2.rectangle(
            frame,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            bbox.color,
            3
        )
        
        # Draw label background
        if bbox.label:
            label = f"{bbox.label} ({bbox.confidence:.0%})"
            text_size = cv2.getTextSize(label, self.font, 0.6, 1)[0]
            cv2.rectangle(
                frame,
                (bbox.x1, bbox.y1 - text_size[1] - 10),
                (bbox.x1 + text_size[0] + 10, bbox.y1),
                bbox.color,
                -1
            )
            cv2.putText(
                frame, label,
                (bbox.x1 + 5, bbox.y1 - 5),
                self.font, 0.6, self.COLORS['white'], 1
            )
        
        return frame

    def draw_bounding_boxes(
        self,
        frame: np.ndarray,
        boxes: List[BoundingBox]
    ) -> np.ndarray:
        """Draw multiple bounding boxes."""
        for bbox in boxes:
            frame = self.draw_bounding_box(frame, bbox)
        return frame

    def draw_status_bar(
        self,
        frame: np.ndarray,
        status: str,
        metrics: Optional[dict] = None
    ) -> np.ndarray:
        """Draw status bar at bottom of frame."""
        h, w = frame.shape[:2]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 40), (w, h), self.COLORS['black'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status text
        cv2.putText(
            frame, status, (10, h - 12),
            self.font, 0.6, self.COLORS['white'], 1
        )
        
        # Metrics on the right
        if metrics:
            metrics_text = " | ".join(f"{k}: {v}" for k, v in metrics.items())
            text_size = cv2.getTextSize(metrics_text, self.font, 0.5, 1)[0]
            cv2.putText(
                frame, metrics_text, (w - text_size[0] - 10, h - 12),
                self.font, 0.5, self.COLORS['green'], 1
            )
        
        return frame

    def draw_recording_indicator(
        self,
        frame: np.ndarray,
        is_recording: bool = True
    ) -> np.ndarray:
        """Draw recording indicator (red dot)."""
        if is_recording:
            h, w = frame.shape[:2]
            cv2.circle(frame, (w - 30, 30), 10, self.COLORS['red'], -1)
            cv2.putText(
                frame, "REC", (w - 70, 35),
                self.font, 0.5, self.COLORS['red'], 1
            )
        return frame

    def draw_crosshair(
        self,
        frame: np.ndarray,
        center: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Draw crosshair at center of frame."""
        h, w = frame.shape[:2]
        cx, cy = center or (w // 2, h // 2)
        
        # Crosshair lines
        cv2.line(frame, (cx - 20, cy), (cx + 20, cy), self.COLORS['green'], 1)
        cv2.line(frame, (cx, cy - 20), (cx, cy + 20), self.COLORS['green'], 1)
        
        # Center circle
        cv2.circle(frame, (cx, cy), 5, self.COLORS['green'], 1)
        
        return frame
