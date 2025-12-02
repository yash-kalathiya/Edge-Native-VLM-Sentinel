"""
VLM Engine for safety violation detection.
Uses Moondream2 Vision-Language Model for contextual understanding.
"""
import cv2
import random
import time
import logging
from typing import Tuple, Optional, List
from dataclasses import dataclass
import numpy as np

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from PIL import Image
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


@dataclass
class DetectionResult:
    """Result of a safety analysis."""
    violation: bool
    confidence: float
    message: str
    bounding_boxes: List[Tuple[int, int, int, int]]  # List of (x1, y1, x2, y2)
    inference_time_ms: float


class SafetySentinel:
    """
    Vision-Language Model based safety sentinel.
    
    Analyzes video frames for safety violations using contextual
    understanding from a VLM (Moondream2).
    
    Attributes:
        mock_mode: If True, simulates inference without loading model.
        model_id: HuggingFace model identifier.
    """
    
    # Predefined violation types for mock mode
    VIOLATION_TYPES = [
        "Worker without helmet near machinery",
        "Missing safety vest in hazard zone",
        "Unsafe proximity to moving equipment",
        "PPE compliance violation detected",
        "Blocked emergency exit observed",
    ]
    
    def __init__(
        self,
        model_id: str = "vikhyatk/moondream2",
        mock_mode: bool = True,
        mock_violation_rate: float = 0.1,
        device: str = "cpu"
    ):
        """
        Initialize the SafetySentinel.
        
        Args:
            model_id: HuggingFace model identifier for VLM.
            mock_mode: If True, simulate inference for testing.
            mock_violation_rate: Probability of mock violation (0.0-1.0).
            device: Device to run inference on ('cpu' or 'cuda').
        """
        self.mock_mode = mock_mode
        self.model_id = model_id
        self.mock_violation_rate = mock_violation_rate
        self.device = device
        self.model = None
        self.tokenizer = None
        
        self._logger = logging.getLogger(self.__class__.__name__)
        
        if not self.mock_mode:
            self._load_model()

    def _load_model(self):
        """Load the VLM model."""
        if not TRANSFORMERS_AVAILABLE:
            self._logger.warning("Transformers not installed. Switching to mock mode.")
            self.mock_mode = True
            return
            
        self._logger.info(f"Loading model {self.model_id}...")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                trust_remote_code=True
            )
            if self.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._logger.info("Model loaded successfully.")
        except Exception as e:
            self._logger.error(f"Failed to load model: {e}")
            self._logger.warning("Switching to MOCK_MODE.")
            self.mock_mode = True

    def analyze_frame(
        self,
        frame: np.ndarray,
        prompt: str = "Is there a safety violation in this scene?"
    ) -> DetectionResult:
        """
        Analyze a video frame for safety violations.
        
        Args:
            frame: BGR image as numpy array.
            prompt: Safety-related question for the VLM.
            
        Returns:
            DetectionResult containing violation status and details.
        """
        start_time = time.perf_counter()
        
        if self.mock_mode:
            result = self._mock_inference(frame, prompt)
        else:
            result = self._real_inference(frame, prompt)
        
        result.inference_time_ms = (time.perf_counter() - start_time) * 1000
        return result

    def _mock_inference(self, frame: np.ndarray, prompt: str) -> DetectionResult:
        """Simulate inference for testing."""
        # Simulate variable inference time (20-40ms)
        time.sleep(random.uniform(0.02, 0.04))
        
        violation = random.random() < self.mock_violation_rate
        confidence = random.uniform(0.7, 0.99) if violation else random.uniform(0.85, 0.99)
        bounding_boxes = []
        
        if violation:
            h, w = frame.shape[:2]
            # Generate realistic bounding box
            min_size = min(w, h) // 4
            max_size = min(w, h) // 2
            
            box_w = random.randint(min_size, max_size)
            box_h = random.randint(min_size, max_size)
            x1 = random.randint(0, max(1, w - box_w))
            y1 = random.randint(0, max(1, h - box_h))
            x2 = min(x1 + box_w, w - 1)
            y2 = min(y1 + box_h, h - 1)
            
            bounding_boxes.append((x1, y1, x2, y2))
            
            # Context-aware message
            if "helmet" in prompt.lower():
                message = "Worker without helmet detected"
            elif "vest" in prompt.lower():
                message = "Missing safety vest detected"
            elif "distance" in prompt.lower():
                message = "Unsafe proximity to equipment"
            else:
                message = random.choice(self.VIOLATION_TYPES)
        else:
            message = "No safety violations detected"
        
        return DetectionResult(
            violation=violation,
            confidence=confidence,
            message=message,
            bounding_boxes=bounding_boxes,
            inference_time_ms=0.0  # Will be set by caller
        )

    def _real_inference(self, frame: np.ndarray, prompt: str) -> DetectionResult:
        """Run actual VLM inference."""
        # Convert BGR to RGB PIL Image
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        try:
            enc_image = self.model.encode_image(image)
            answer = self.model.answer_question(enc_image, prompt, self.tokenizer)
            
            # Analyze response for violation indicators
            lower_answer = answer.lower()
            violation_keywords = ["no", "not", "missing", "without", "unsafe", "violation"]
            violation = any(kw in lower_answer for kw in violation_keywords)
            
            # Estimate confidence based on response certainty
            confidence_keywords = ["definitely", "clearly", "obviously", "certainly"]
            confidence = 0.9 if any(kw in lower_answer for kw in confidence_keywords) else 0.75
            
            return DetectionResult(
                violation=violation,
                confidence=confidence,
                message=answer,
                bounding_boxes=[],  # VLM doesn't provide bboxes
                inference_time_ms=0.0
            )
            
        except Exception as e:
            self._logger.error(f"Inference error: {e}")
            return DetectionResult(
                violation=False,
                confidence=0.0,
                message=f"Error: {str(e)}",
                bounding_boxes=[],
                inference_time_ms=0.0
            )
