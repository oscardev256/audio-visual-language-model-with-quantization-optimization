"""
Example script demonstrating inference with the Audio-Visual Language Model
"""

import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from PIL import Image
import soundfile as sf


def load_model(model_path: str, quantization: str = None):
    """Load the AVLM model with optional quantization"""
    
    if quantization == "int8":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_8bit=True
        )
    elif quantization == "int4":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True
        )
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    
    processor = Qwen2VLProcessor.from_pretrained(model_path)
    return model, processor


def multimodal_inference(model, processor, image_path, audio_path, prompt):
    """Run inference with image and audio inputs"""
    
    # Load inputs
    image = Image.open(image_path)
    audio_data, sample_rate = sf.read(audio_path)
    
    # Process inputs
    inputs = processor(
        text=prompt,
        images=image,
        audio=audio_data,
        sampling_rate=sample_rate,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            top_p=0.95
        )
    
    response = processor.decode(outputs[0], skip_special_tokens=True)
    return response


def main():
    # Example usage
    model_path = "oscardev256/qwen2-vl-7b-audio"  # Replace with actual model path
    
    # Load model with INT8 quantization
    print("Loading model with INT8 quantization...")
    model, processor = load_model(model_path, quantization="int8")
    
    # Example inference
    image_path = "path/to/image.jpg"
    audio_path = "path/to/audio.wav"
    prompt = "Describe what you see in the image and what you hear in the audio."
    
    response = multimodal_inference(model, processor, image_path, audio_path, prompt)
    print(f"Model response: {response}")


if __name__ == "__main__":
    main()