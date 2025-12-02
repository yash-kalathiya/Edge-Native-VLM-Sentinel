import cv2
import threading
import time

class StreamLoader:
    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {source}")
            
        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return

            grabbed, frame = self.cap.read()
            
            if not grabbed:
                if isinstance(self.source, str):
                    # Loop video - reset and immediately read to avoid returning stale frame
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    grabbed, frame = self.cap.read()
                    if not grabbed:
                        # Video file is corrupt or empty
                        self.stopped = True
                        return
                else:
                    self.stopped = True
                    return

            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.grabbed and self.frame is not None else None

    def stop(self):
        self.stopped = True
    
    def release(self):
        self.stop()
        # Wait for thread to finish
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()
