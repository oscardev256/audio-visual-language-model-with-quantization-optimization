"""
Inference with the Audio-Visual Language Model via Hugging Face Transformers.

The model code is not in this repository. It lives on the fork branch below and
must be installed first:

    pip install git+https://github.com/oscardev256/transformers@feature/audio_support

That branch adds `Qwen2VLAudioForConditionalGeneration` (a Whisper-tiny encoder
plus a projection layer feeding the Qwen2-VL decoder at <|audio_pad|> positions)
and extends `Qwen2VLProcessor` with an `audio_inputs` argument. The published
checkpoints declare that architecture in their config.json, so `from_pretrained`
resolves the right class automatically.

For the high-throughput serving path, see vllm_demo.py.
"""

import re

import librosa
import torch
from PIL import Image, ImageDraw
from transformers import Qwen2VLAudioForConditionalGeneration, Qwen2VLProcessor

# Published checkpoints. The quantized variants are drop-in: the decoder is
# compressed, the vision and audio encoders are left at full precision.
VARIANTS = {
    "W16A16": "OscarGD6/qwen2-vl-audio-prompt-coco-merged",
    "W8A8": "OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128",
    "W4A16": "OscarGD6/qwen2-vl-audio-prompt-coco-merged-W4A16-G128",
}

SYSTEM_MSG = (
    "You are a Vision Audio Language Model specialized in recognizing speech "
    "commands for object detection."
)


def load_model(variant: str = "W8A8"):
    """Load an AVLM checkpoint and its processor."""
    model_id = VARIANTS[variant]

    model = Qwen2VLAudioForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = Qwen2VLProcessor.from_pretrained(model_id, use_fast=True)
    return model, processor


def build_detection_conversation(image):
    """Image plus a spoken command; the chat template inserts the pad tokens."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_MSG}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "audio", "audio": None},
            ],
        },
    ]


def multimodal_inference(model, processor, image_path, audio_path, max_new_tokens=32):
    """Run detection from an image and a spoken command."""
    image = Image.open(image_path).convert("RGB")

    # The processor resamples internally, but loading at 16 kHz matches how the
    # audio encoder was trained.
    waveform, sample_rate = librosa.load(audio_path, sr=16000)

    text = processor.apply_chat_template(
        build_detection_conversation(image),
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=[text],
        images=[image],
        audio_inputs=[(waveform, sample_rate)],
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    # Strip the prompt so only the completion is decoded.
    trimmed = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0], image


def draw_box(image, response):
    """Draw the predicted box, if the model emitted one. Coordinates are /1000."""
    match = re.search(r"\((\d+),(\d+)\),\((\d+),(\d+)\)", response)
    if not match:
        return None

    x1, y1, x2, y2 = map(int, match.groups())
    width, height = image.size
    box = (x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height)
    ImageDraw.Draw(image).rectangle(box, outline="green", width=6)
    return image


def main():
    model, processor = load_model("W8A8")

    response, image = multimodal_inference(
        model,
        processor,
        image_path="path/to/image.jpg",
        audio_path="path/to/command.wav",
    )
    print(f"Model response: {response}")

    if draw_box(image, response) is not None:
        image.save("detection.jpg")
        print("Saved annotated image to detection.jpg")


if __name__ == "__main__":
    main()
