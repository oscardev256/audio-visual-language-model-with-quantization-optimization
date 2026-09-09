# Audio-Visual Language Model (AVLM) with Quantization Optimization

A custom multimodal AI model that extends Qwen2-VL with audio understanding capabilities and applies advanced quantization techniques for production-scale deployment.

## Repository Structure

This repository is the **project write-up**. The model implementation lives on
fork branches of Transformers and vLLM, linked under
[Implementation Details](#implementation-details); what is checked in here is the
supporting material — examples, configuration, and the benchmark harness.

```
audio-visual-language-model-with-quantization-optimization/
├── README.md                    # This file
├── requirements.txt            # Dependencies for the supporting code
├── .gitignore                  # Git ignore patterns
│
├── benchmark_test.py           # Benchmark sweep driver
├── plot_benchmark_test_results.py  # Aggregation and plotting
│
├── docker-compose.yml          # Prometheus + Grafana monitoring stack
├── prometheus.yml              # Scrape config for the vLLM server
│
├── examples/                   # Usage examples
│   ├── inference_example.py    # Transformers path (requires the fork)
│   └── vllm_demo.py           # vLLM serving + Gradio demo
│
├── configs/                    # Configuration files
│   └── quantization_config.yaml   # Quantization parameters
│
├── benchmarks/                 # Performance benchmarks
│   ├── benchmark_comparison.png      # TPOT vs QPS comparison
│   ├── speedup_W8A8_vs_W16A16.png   # INT8 speedup visualization
│   ├── speedup_W4A16_vs_W16A16.png  # INT4 speedup visualization
│   └── evaluation_summary.md         # Quantization results table
│
└── docs/                       # Documentation
    ├── architecture.md         # Model architecture details
    └── deployment.md          # Deployment guide
```

## Project Overview

This project demonstrates the development of a task-specific, high-performance multimodal model that addresses the growing need for AI systems capable of processing both visual and audio inputs. By extending the Qwen2-VL vision-language model with audio capabilities and applying quantization optimization, this work showcases:

- **Custom Model Development**: Building specialized models for differentiated AI products
- **Performance Engineering**: Achieving 2.37x speedup while maintaining 99.88% accuracy
- **Production-Ready Deployment**: Integration with open source frameworks (Hugging Face, vLLM)

## Key Achievements

### 🎯 Model Performance
- **8.5% relative WER improvement** over Whisper tiny baseline for audio-language alignment
- **99.88% accuracy recovery** with INT8 W8A8 quantization
- **98.09% accuracy recovery** with INT4 W4A16 quantization
- **2.37x speedup** at peak performance (INT8 W8A8)
- **1.85x speedup** with INT4 quantization

### 📊 Performance Benchmarks

![Model Performance Comparison](benchmarks/benchmark_comparison.png)

The benchmark comparison shows Time Per Output Token (TPOT) vs Query Rate (QPS) across different quantization configurations:
- **W16A16** (Red): Baseline full precision model
- **W4A16** (Blue): 4-bit weight quantization
- **W8A8** (Green): 8-bit weight and activation quantization

### 🚀 Speedup Analysis

#### INT8 W8A8 vs W16A16 Speedup
![W8A8 Speedup](benchmarks/speedup_W8A8_vs_W16A16.png)

Maximum speedup of **2.37x** achieved at 5 QPS, demonstrating optimal performance for moderate to high query rates.

#### INT4 W4A16 vs W16A16 Speedup
![W4A16 Speedup](benchmarks/speedup_W4A16_vs_W16A16.png)

Maximum speedup of **1.85x** at low query rates (0.5 QPS), ideal for batch processing scenarios.

### 📈 Quantization Results Summary

| Metric | BF16 W16A16 (Baseline) | INT8 W8A8 | INT4 W4A16 |
|--------|------------------------|-----------|------------|
| **Accuracy (mean IoU)** | 0.8328 | 0.8235 | 0.8169 |
| **Recovery Rate** | 100% | 99.88% | 98.09% |
| **Model Size** | 15.55 GiB | 9.44 GiB | 6.49 GiB |
| **Max Speedup** | - | 2.37x | 1.85x |

## Technical Architecture

### Model Components

1. **Base Model**: Qwen2-VL (vision-language model)
2. **Audio Encoder**: Whisper encoder for robust audio feature extraction
3. **Audio Projection Layer**: Custom projection layer for audio-language alignment
4. **Quantization**: Applied only to language decoder to preserve feature extraction quality

### Training Approach

#### Multi-Stage Training Pipeline
1. **Stage 1: Audio-Language Alignment**
   - Validated alignment with 8.5% relative WER improvement
   - Ensured robust audio understanding capabilities

2. **Stage 2: Downstream Task Fine-tuning**
   - Object detection fine-tuning via QLoRA
   - Maintained multimodal understanding while optimizing for specific tasks

### Quantization Strategy

Following insights from the LLM Compressor approach, I implemented:

- **SmoothQuant and GPTQ**: For quantization with minimal accuracy loss
- **Selective Quantization**: Applied only to the language decoder, preserving the quality of visual and audio feature extractors
- **Calibration Dataset**: Carefully curated dataset for quantization calibration

## Implementation Details

### Hugging Face Transformers Integration

Repository: [oscardev256/transformers](https://github.com/oscardev256/transformers/tree/feature/audio_support)

Key components:
- **Model**: [`modeling_qwen2_vl.py#L2490`](https://github.com/oscardev256/transformers/blob/feature/audio_support/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L2490)
- **Processor**: [`processing_qwen2_vl.py#L303`](https://github.com/oscardev256/transformers/blob/feature/audio_support/src/transformers/models/qwen2_vl/processing_qwen2_vl.py#L303)
- **Utils**: [`vision_process.py#L321`](https://github.com/oscardev256/Qwen2.5-VL/blob/feature/qwen2_vl_audio_support/qwen-vl-utils/src/qwen_vl_utils/vision_process.py#L321)

### vLLM Framework Integration

Repository: [oscardev256/vllm-experimental](https://github.com/oscardev256/vllm-experimental/blob/qwen2vl_audio/vllm/model_executor/models/qwen2_vl_audio.py)

Features:
- Optimized inference server implementation
- Support for quantized model deployment
- Real-time monitoring integration

## Deployment Architecture

### Production Stack
- **Inference Engine**: vLLM for high-throughput serving
- **Cloud Platform**: Google Cloud Platform (GCP)
- **Monitoring**: Prometheus + Grafana for real-time metrics
- **Model Registry**: Hugging Face Hub for model versioning

### Deployment Flexibility
- Dual framework support (Hugging Face Transformers & vLLM)
- Modular architecture for component swapping
- Support for both online and batch inference

## Use Cases

This AVLM model enables various multimodal applications:

1. **Audio-Visual Question Answering**: Understanding content from both video and audio streams
2. **Multimodal Object Detection**: Leveraging audio cues to improve visual detection accuracy
3. **Accessibility Applications**: Converting audio-visual content for users with disabilities
4. **Content Moderation**: Analyzing both visual and audio content for policy compliance

## Installation & Usage

### Prerequisites

The audio pathway is not in upstream Transformers or vLLM — install the fork
branch for whichever framework you intend to use.

```bash
# Create virtual environment
python -m venv avlm-env
source avlm-env/bin/activate  # On Windows: avlm-env\Scripts\activate

# Supporting dependencies for this repository
pip install -r requirements.txt

# Model code: Hugging Face Transformers path
pip install git+https://github.com/oscardev256/transformers@feature/audio_support

# Model code: vLLM path
pip install git+https://github.com/oscardev256/vllm-experimental@qwen2vl_audio
```

### Quick Start with Hugging Face

```python
import librosa
from PIL import Image
from transformers import Qwen2VLAudioForConditionalGeneration, Qwen2VLProcessor

model_id = "OscarGD6/qwen2-vl-audio-prompt-coco-merged"
model = Qwen2VLAudioForConditionalGeneration.from_pretrained(model_id, device_map="auto")
processor = Qwen2VLProcessor.from_pretrained(model_id)

# Load multimodal input
image = Image.open("path/to/image.jpg").convert("RGB")
waveform, sample_rate = librosa.load("path/to/audio.wav", sr=16000)

# The chat template inserts <|image_pad|> and <|audio_pad|> placeholders,
# which the processor expands to match the encoded feature lengths.
conversation = [{
    "role": "user",
    "content": [{"type": "image", "image": image}, {"type": "audio", "audio": None}],
}]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

inputs = processor(
    text=[text],
    images=[image],
    audio_inputs=[(waveform, sample_rate)],
    return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=32)
response = processor.batch_decode(
    outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
)[0]
```

Full script: [`examples/inference_example.py`](examples/inference_example.py).

### Deployment with vLLM

```python
from vllm import LLM, SamplingParams

# The W8A8/W4A16 checkpoints are llm-compressor artifacts, so the quantization
# method is compressed-tensors for both.
llm = LLM(
    model="OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128",
    quantization="compressed-tensors",
    limit_mm_per_prompt={"image": 1, "audio": 1},
    trust_remote_code=True,
)

sampling_params = SamplingParams(temperature=0.7, max_tokens=256)
outputs = llm.generate(prompts, sampling_params)
```

Full script, including a Gradio front end:
[`examples/vllm_demo.py`](examples/vllm_demo.py).

## Technical Insights

### Why Custom Models Matter

As highlighted in the industry analysis, custom models are becoming crucial for:

1. **Task-Specific Excellence**: General models often fail at specialized tasks
2. **Product Differentiation**: Unique capabilities that set products apart
3. **Performance Optimization**: Ability to optimize for specific hardware and use cases

### Quantization Engineering Challenges

This project addresses key challenges in custom model optimization:

1. **Parameter Permutation Problem**: Finding optimal quantization parameters for specific workloads
2. **Accuracy Preservation**: Maintaining model quality while reducing precision
3. **Hardware Optimization**: Maximizing throughput on available GPU resources

## Future Work

1. **Extended Quantization Support**
   - FP8 quantization for newer hardware
   - Mixed-precision strategies for further optimization

2. **Hardware Expansion**
   - Support for non-NVIDIA accelerators
   - Edge deployment optimizations

3. **Model Capabilities**
   - Additional modalities (e.g., video understanding)
   - Larger model variants with audio support

## Acknowledgments

This project builds upon:
- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL) by Alibaba Cloud
- [Whisper](https://github.com/openai/whisper) by OpenAI
- [vLLM](https://github.com/vllm-project/vllm) project
- Quantization techniques from [LLM Compressor](https://github.com/vllm-project/llm-compressor)

---

*This project demonstrates the power of custom model development in the era of open-source AI, combining state-of-the-art models with innovative engineering to create production-ready solutions.*
