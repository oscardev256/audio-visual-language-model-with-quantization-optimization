import gradio as gr
import whisper
import io
import torch
from PIL import Image
from io import BytesIO
import base64
import re
import time

from PIL import ImageDraw
from transformers import Qwen2VLProcessor
from qwen_vl_utils import process_vision_info
from huggingface_hub import snapshot_download

system_msg = "You are a Vision Audio Language Model specialized in recognizing speech commands for object detection."
# data/preprocess_asr.py
def build_detection_conversation(audio, image):
    return [
        {"role": "system", "content": [{"type": "text", "text": system_msg}]},
        {"role": "user", "content": [
            {'type': 'image', 'image': image},          
            {"type": "audio", "audio": audio}
        ]}
    ]

def generate_response2(model, processor, inputs, max_tokens):
    collect = []
    for _ in range(max_tokens):
        with torch.no_grad():
            output = model(**inputs, use_cache=False)
        next_token_id = torch.argmax(output['logits'][0, -1]).item()
        collect.append(next_token_id)
        if next_token_id == processor.tokenizer.eos_token_id:
            break
        inputs['input_ids'] = torch.cat([inputs['input_ids'], torch.tensor([[next_token_id]]).to(inputs['input_ids'].device)], dim=1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    return processor.tokenizer.decode(collect, skip_special_tokens=True)

def generate_response(model, processor, inputs, max_tokens):
  with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=max_tokens)
  return processor.batch_decode(output_ids, skip_special_tokens=True)[0]

# -------------------------
# Common Setup
# -------------------------
model_id = "OscarGD6/qwen2-vl-audio-prompt-coco-merged-W4A16-G128"
processor = Qwen2VLProcessor.from_pretrained(
    model_id,
    use_fast=True,
)

if __name__ == '__main__':
    from vllm import LLM, EngineArgs, SamplingParams
    from vllm.lora.request import LoRARequest

    # vLLM Setup
    # -------------------------
    engine_args = EngineArgs(
        model=model_id ,
        max_model_len=8192,#256,
        max_num_batched_tokens=8192,#256,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 1, "audio": 1},
        mm_processor_kwargs={
            "max_pixels": 1024 * 28 * 28,  # or your target pixel count
        },
        gpu_memory_utilization=0.9,  # ← reduce from 0.9 to 0.7
        quantization="compressed-tensors",
        enforce_eager=True,
        trust_remote_code=True,
    )

    llm = LLM(**engine_args.__dict__)
    sampling_params = SamplingParams(temperature=0.01, top_p=0.001, top_k=1, max_tokens=32, skip_special_tokens=True)

    import librosa
    import soundfile as sf
    def run_inference(image, audio):
        import numpy as np
        import soundfile as sf
        import librosa, io, time
        from PIL import ImageDraw

        # 1) Normalize audio input to a file path
        if audio is None:
            return image, "No audio received. Please record or upload audio."

        audio_path = None
        if isinstance(audio, str):  # filepath
            audio_path = audio
        elif isinstance(audio, dict):  # some Gradio versions return dict
            # try common keys
            audio_path = audio.get("path") or audio.get("name")
            if audio_path is None and "data" in audio and "sample_rate" in audio:
                # waveform form; write it to disk
                sf.write("tmp_input.wav", np.array(audio["data"]), int(audio["sample_rate"]))
                audio_path = "tmp_input.wav"
        elif isinstance(audio, tuple) and len(audio) == 2:
            # (sample_rate, waveform) when type="numpy"
            sr, wav = audio
            sf.write("tmp_input.wav", np.asarray(wav), int(sr))
            audio_path = "tmp_input.wav"

        if not audio_path:
            return image, f"Unsupported audio input format: {type(audio)}"

        # 2) Load and resample to 16k
        y, sr = librosa.load(audio_path, sr=16000)
        sf.write("output.wav", y, 16000)
        audio_path = "output.wav"

        # 3) Read bytes for your conversation payload
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # 4) Build conversation
        conversation = build_detection_conversation(audio_bytes, image)

        # 5) Prepare prompts and run vLLM
        inputs = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False, return_dict=True
        )
        img, _, auds = process_vision_info(conversation)
        prompts = [{"prompt": inputs, "multi_modal_data": {"image": img, "audio": auds}}]

        start_time = time.time()
        outputs = llm.generate(prompts[0], sampling_params)
        duration = time.time() - start_time

        out_text = outputs[0].outputs[0].text

        # 6) Optional bbox drawing
        m = re.search(r"\((\d+),(\d+)\),\((\d+),(\d+)\)", out_text)
        if m and image is not None:
            x1, y1, x2, y2 = map(int, m.groups())
            draw = ImageDraw.Draw(image)
            w, h = image.size
            draw.rectangle((x1/1000*w, y1/1000*h, x2/1000*w, y2/1000*h), outline="green", width=6)

        return image, out_text + f"\nDuration: {duration:.3f}s"



    # ─── Gradio App ─────────────────────────────────────────────────────
    with gr.Blocks() as demo:
        gr.Markdown("## 🎙️ Multimodal Audio + Image Transcription")

        with gr.Row():
          with gr.Column():
              image_input = gr.Image(type="pil", label="🖼️ Upload Image")
              audio_input = gr.Audio(sources=["microphone"], type="filepath", label="🎤 Record Audio")

          with gr.Column():
            image_output = gr.Image(label="📝 Detection Output", interactive=False)
            text_output = gr.Textbox(label="📝 Detection Output", interactive=False)

        # Trigger on audio change
        audio_input.change(  
            fn=run_inference,
            inputs=[image_input, audio_input],
            outputs=[image_output, text_output]
        )

    demo.launch(share=True, debug=True)
