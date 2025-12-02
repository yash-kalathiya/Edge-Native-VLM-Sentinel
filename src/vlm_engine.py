import cv2
import random
import time
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from PIL import Image
    import torch
except ImportError:
    pass

class SafetySentinel:
    def __init__(self, model_id="vikhyatk/moondream2", mock_mode=True):
        self.mock_mode = mock_mode
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        
        if not self.mock_mode:
            print(f"Loading model {model_id}...")
            try:
                # Assuming CPU usage as per requirements
                self.model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
                self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            except Exception as e:
                print(f"Failed to load model: {e}")
                print("Switching to MOCK_MODE.")
                self.mock_mode = True

    def analyze_frame(self, frame, prompt="Is there a safety violation?"):
        """
        Analyzes the frame for safety violations based on the prompt.
        Returns a tuple: (violation_detected (bool), annotated_frame (numpy array), message (str))
        """
        if self.mock_mode:
            return self._mock_inference(frame, prompt)
        else:
            return self._real_inference(frame, prompt)

    def _mock_inference(self, frame, prompt):
        # Simulate inference time
        time.sleep(0.03) 
        
        # 10% chance of violation to not be too annoying
        violation = random.random() < 0.1 
        annotated_frame = frame.copy()
        message = "SAFE"
        
        if violation:
            h, w = frame.shape[:2]
            # Random bounding box with bounds checking
            min_box_size = 50
            if w > min_box_size * 2 and h > min_box_size * 2:
                x1 = random.randint(0, w // 2 - 1)
                y1 = random.randint(0, h // 2 - 1)
                x2 = random.randint(min(x1 + min_box_size, w - 1), w - 1)
                y2 = random.randint(min(y1 + min_box_size, h - 1), h - 1)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            # Use prompt context in message
            if "helmet" in prompt.lower():
                message = "VIOLATION: Worker without helmet"
            elif "vest" in prompt.lower():
                message = "VIOLATION: Worker without safety vest"
            else:
                message = "VIOLATION: Safety protocol not followed"
            
        return violation, annotated_frame, message

    def _real_inference(self, frame, prompt):
        # Convert CV2 frame (BGR) to PIL Image (RGB)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        try:
            enc_image = self.model.encode_image(image)
            answer = self.model.answer_question(enc_image, prompt, self.tokenizer)
            
            # Simple heuristic: if the answer implies a negative safety condition
            # This logic would need to be tuned to the specific prompt
            # e.g. Prompt: "Is the worker wearing a helmet?" -> "No" is bad.
            
            violation = False
            lower_answer = answer.lower()
            if "no" in lower_answer or "not" in lower_answer or "missing" in lower_answer:
                violation = True

            annotated_frame = frame.copy()
            message = f"Analysis: {answer}"
            
            if violation:
                 # Draw a red border to indicate violation since we don't have specific bboxes from VLM output easily
                 cv2.rectangle(annotated_frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 10)
                 message = f"VIOLATION: {answer}"
            
            return violation, annotated_frame, message
            
        except Exception as e:
            print(f"Inference error: {e}")
            return False, frame, "Error"
