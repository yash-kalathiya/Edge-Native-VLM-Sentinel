import torch
from transformers import AutoModelForCausalLM
import os

def export_to_onnx(model_id="vikhyatk/moondream2", output_dir="onnx_models"):
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading model {model_id}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Moondream consists of a Vision Encoder and a Language Model.
    # We typically export them separately.

    # 1. Export Vision Encoder
    print("Exporting Vision Encoder...")
    try:
        if not hasattr(model, 'vision_encoder'):
            print("Model does not have 'vision_encoder' attribute. Checking for alternatives...")
            # Try common alternative attribute names
            if hasattr(model, 'encoder'):
                vision_encoder = model.encoder
            elif hasattr(model, 'visual'):
                vision_encoder = model.visual
            else:
                raise AttributeError("Could not find vision encoder in model")
        else:
            vision_encoder = model.vision_encoder
        
        # Create dummy input for vision encoder
        # Moondream uses SigLIP, usually expects [batch, 3, 378, 378] or similar
        dummy_image = torch.randn(1, 3, 378, 378)
        
        torch.onnx.export(
            vision_encoder,
            dummy_image,
            f"{output_dir}/vision_encoder.onnx",
            input_names=["pixel_values"],
            output_names=["image_features"],
            dynamic_axes={"pixel_values": {0: "batch_size"}, "image_features": {0: "batch_size"}},
            opset_version=14
        )
        print("Vision Encoder exported.")
    except Exception as e:
        print(f"Failed to export Vision Encoder: {e}")

    # 2. Export Text Decoder (LLM)
    # This is much more complex due to KV caching, but here is the basic idea
    print("Exporting Text Decoder (Placeholder)...")
    # In reality, you would wrap the LLM forward pass to handle inputs/outputs for ONNX
    
    print("Quantizing...")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantize_dynamic(
            model_input=f"{output_dir}/vision_encoder.onnx",
            model_output=f"{output_dir}/vision_encoder_quantized.onnx",
            weight_type=QuantType.QUInt8
        )
        print("Quantization complete.")
    except ImportError:
        print("onnxruntime not installed, skipping quantization.")
    except Exception as e:
        print(f"Quantization failed: {e}")
    
    print("Export and Quantization Process Finished.")

if __name__ == "__main__":
    export_to_onnx()
