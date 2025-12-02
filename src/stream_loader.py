"""
Threaded video stream loader for high-performance frame acquisition.
Implements producer-consumer pattern for decoupled I/O and processing.
"""
import cv2
import threading
import time
from typing import Optional, Union
import numpy as np


class StreamLoader:
    """
    Threaded video stream loader using producer-consumer pattern.
    
    Decouples frame acquisition from processing to maximize FPS.
    Supports webcams, video files, and RTSP streams.
    
    Attributes:
        source: Video source (camera index, file path, or URL).
        stopped: Flag indicating if the stream has stopped.
        
    Example:
        >>> loader = StreamLoader(source=0).start()
        >>> while True:
        ...     frame = loader.read()
        ...     if frame is None:
        ...         break
        ...     # Process frame
        >>> loader.release()
    """
    
    def __init__(self, source: Union[int, str] = 0, buffer_size: int = 2):
        """
        Initialize the stream loader.
        
        Args:
            source: Video source - camera index (int) or file/URL path (str).
            buffer_size: Not used currently, reserved for future buffering.
            
        Raises:
            ValueError: If the video source cannot be opened.
        """
        self.source = source
        self.buffer_size = buffer_size
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {source}")
        
        # Get stream properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            
        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        
    @property
    def frame_size(self) -> tuple:
        """Get frame dimensions (width, height)."""
        return (self.width, self.height)

    def start(self) -> 'StreamLoader':
        """
        Start the background frame acquisition thread.
        
        Returns:
            Self for method chaining.
        """
        self.thread = threading.Thread(target=self._update, args=(), name="StreamLoader")
        self.thread.daemon = True
        self.thread.start()
        return self

    def _update(self):
        """Background thread: continuously read frames."""
        while not self.stopped:
            grabbed, frame = self.cap.read()
            
            if not grabbed:
                if isinstance(self.source, str):
                    # Loop video file
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    grabbed, frame = self.cap.read()
                    if not grabbed:
                        self.stopped = True
                        return
                else:
                    self.stopped = True
                    return

            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self) -> Optional[np.ndarray]:
        """
        Get the latest frame.
        
        Returns:
            Copy of the latest frame, or None if no frame available.
        """
        with self.lock:
            if self.grabbed and self.frame is not None:
                return self.frame.copy()
            return None

    def stop(self):
        """Signal the background thread to stop."""
        self.stopped = True
    
    def release(self):
        """Release all resources."""
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()
    
    def __enter__(self) -> 'StreamLoader':
        """Context manager entry."""
        return self.start()
    
    def __exit__(self, *args):
        """Context manager exit."""
        self.release()
