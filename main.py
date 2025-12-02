#!/usr/bin/env python3
"""
Edge-Native VLM Sentinel: Real-time Contextual Safety System

Main entry point for the VLM-based safety monitoring application.
Processes video streams and detects safety violations using
Vision-Language Models optimized for edge deployment.

Usage:
    python main.py --source 0                    # Webcam
    python main.py --source video.mp4            # Video file
    python main.py --headless --source 0         # Headless mode
    python main.py --no-mock                     # Use real model

Author: Yash Kalathiya
"""
import cv2
import time
import argparse
import logging
import signal
import sys
import os
from typing import Optional

from src.stream_loader import StreamLoader
from src.vlm_engine import SafetySentinel, DetectionResult
from src.metrics import PerformanceMonitor
from src.alert_manager import AlertManager
from src.overlay import OverlayRenderer, BoundingBox


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("VLMSentinel")


class VLMSentinelApp:
    """
    Main application class for the VLM Sentinel.
    
    Orchestrates video streaming, inference, and visualization
    with proper resource management and graceful shutdown.
    """
    
    def __init__(
        self,
        source: str = "0",
        prompt: str = "Is there a safety violation in this scene?",
        mock_mode: bool = True,
        headless: bool = False,
        save_violations: bool = False
    ):
        """
        Initialize the VLM Sentinel application.
        
        Args:
            source: Video source (camera index or file path).
            prompt: Safety prompt for the VLM.
            mock_mode: Use mock inference for testing.
            headless: Run without display window.
            save_violations: Save frames with violations.
        """
        self.source = int(source) if source.isdigit() else source
        self.prompt = prompt
        self.mock_mode = mock_mode
        self.headless = headless or os.environ.get("DISPLAY") is None
        self.save_violations = save_violations
        
        self._running = False
        self._setup_signal_handlers()
        
        # Initialize components
        self.loader: Optional[StreamLoader] = None
        self.sentinel: Optional[SafetySentinel] = None
        self.metrics = PerformanceMonitor()
        self.alert_manager = AlertManager(
            cooldown_seconds=2.0,
            log_to_file=True,
            save_frames=save_violations
        )
        self.renderer = OverlayRenderer()

    def _setup_signal_handlers(self):
        """Setup graceful shutdown handlers."""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info("Shutdown signal received...")
        self._running = False

    def initialize(self) -> bool:
        """
        Initialize all components.
        
        Returns:
            True if initialization successful, False otherwise.
        """
        try:
            # Initialize stream loader
            logger.info(f"Initializing video stream: {self.source}")
            self.loader = StreamLoader(source=self.source)
            self.loader.start()
            
            # Initialize VLM engine
            logger.info(f"Initializing SafetySentinel (Mock: {self.mock_mode})")
            self.sentinel = SafetySentinel(mock_mode=self.mock_mode)
            
            logger.info("Initialization complete.")
            return True
            
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    def process_frame(self, frame) -> tuple:
        """
        Process a single frame through the pipeline.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            Tuple of (annotated_frame, detection_result).
        """
        # Run inference
        result: DetectionResult = self.sentinel.analyze_frame(frame, self.prompt)
        
        # Record metrics
        self.metrics.record_frame(result.inference_time_ms)
        
        # Handle violation
        if result.violation:
            self.metrics.record_violation()
            self.alert_manager.trigger_alert(
                message=result.message,
                frame=frame,
                confidence=result.confidence
            )
        
        # Annotate frame
        annotated = frame.copy()
        
        # Draw bounding boxes
        for bbox in result.bounding_boxes:
            box = BoundingBox(
                x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3],
                label="Violation" if result.violation else "",
                confidence=result.confidence,
                color=(0, 0, 255) if result.violation else (0, 255, 0)
            )
            annotated = self.renderer.draw_bounding_box(annotated, box)
        
        # Draw overlays
        metrics = self.metrics.get_metrics()
        annotated = self.renderer.draw_fps(annotated, metrics.fps)
        annotated = self.renderer.draw_alert(annotated, result.message, result.violation)
        annotated = self.renderer.draw_status_bar(
            annotated,
            f"Prompt: {self.prompt[:50]}...",
            {"Latency": f"{result.inference_time_ms:.0f}ms", "Violations": str(metrics.violation_count)}
        )
        
        return annotated, result

    def run(self):
        """Main application loop."""
        if not self.initialize():
            return 1
        
        self._running = True
        logger.info("Starting main loop. Press Ctrl+C to exit.")
        
        try:
            while self._running:
                # Get frame
                frame = self.loader.read()
                
                if frame is None:
                    if self.loader.stopped:
                        logger.info("Stream ended.")
                        break
                    time.sleep(0.001)
                    continue
                
                # Process frame
                annotated, result = self.process_frame(frame)
                
                # Display or log
                if not self.headless:
                    cv2.imshow("VLM Sentinel Edge", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    # Headless mode: periodic status updates
                    metrics = self.metrics.get_metrics()
                    if result.violation:
                        logger.warning(f"[ALERT] {result.message} | FPS: {metrics.fps:.1f}")
                    elif int(metrics.frame_count) % 100 == 0:
                        logger.info(f"Processed {metrics.frame_count} frames | FPS: {metrics.fps:.1f}")
                        
        except Exception as e:
            logger.error(f"Runtime error: {e}")
            return 1
        finally:
            self.cleanup()
        
        return 0

    def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up...")
        
        # Print final metrics
        print("\n" + self.metrics.get_summary())
        
        if self.loader:
            self.loader.release()
        
        if not self.headless:
            cv2.destroyAllWindows()
        
        logger.info("Cleanup complete.")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Edge-Native VLM Sentinel: Real-time Contextual Safety",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --source 0                    # Use webcam
  python main.py --source video.mp4            # Use video file
  python main.py --headless --source 0         # Run without display
  python main.py --no-mock --source 0          # Use real VLM model
  python main.py --prompt "Is worker wearing helmet?"
        """
    )
    
    parser.add_argument(
        "--source", type=str, default="0",
        help="Video source: camera index (0, 1, ...) or path to video file"
    )
    parser.add_argument(
        "--prompt", type=str,
        default="Is there a safety violation in this scene?",
        help="Safety prompt for the VLM"
    )
    parser.add_argument(
        "--no-mock", action="store_true",
        help="Use real VLM model instead of mock inference"
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without display window (for edge devices)"
    )
    parser.add_argument(
        "--save-violations", action="store_true",
        help="Save frames with detected violations"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


def main():
    """Entry point."""
    args = parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    app = VLMSentinelApp(
        source=args.source,
        prompt=args.prompt,
        mock_mode=not args.no_mock,
        headless=args.headless,
        save_violations=args.save_violations
    )
    
    sys.exit(app.run())


if __name__ == "__main__":
    main()
