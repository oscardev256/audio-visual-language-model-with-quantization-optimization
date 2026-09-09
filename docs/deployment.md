# Deployment Guide

## Prerequisites

- Python 3.8+
- CUDA 11.8+ compatible GPU
- Minimum 16GB GPU memory for INT8, 12GB for INT4

## Installation

```bash
# Clone this repository (write-up, examples and benchmark harness)
git clone https://github.com/oscardev256/audio-visual-language-model-with-quantization-optimization.git
cd audio-visual-language-model-with-quantization-optimization

# Create virtual environment
python -m venv avlm-env
source avlm-env/bin/activate  # Linux/Mac
# or
avlm-env\Scripts\activate  # Windows

# Install the supporting dependencies
pip install -r requirements.txt
```

### Installing the model code

The model itself is not in this repository — it lives on fork branches of
Transformers and vLLM. Install whichever path you intend to use.

```bash
# Hugging Face Transformers path: adds Qwen2VLAudioForConditionalGeneration
pip install git+https://github.com/oscardev256/transformers@feature/audio_support

# Vision/audio preprocessing helpers
pip install "git+https://github.com/oscardev256/Qwen2.5-VL@feature/qwen2_vl_audio_support#subdirectory=qwen-vl-utils"

# vLLM path: registers the architecture for high-throughput serving
pip install git+https://github.com/oscardev256/vllm-experimental@qwen2vl_audio
```

The published checkpoints declare `"architectures": ["Qwen2VLAudioForConditionalGeneration"]`
in their `config.json`, so both frameworks resolve the correct class from the
model path without further configuration.

## Model Deployment Options

### Option 1: Hugging Face Transformers

Best for: Research, experimentation, custom pipelines

```python
from transformers import Qwen2VLAudioForConditionalGeneration, Qwen2VLProcessor

model_id = "OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128"
model = Qwen2VLAudioForConditionalGeneration.from_pretrained(model_id, device_map="auto")
processor = Qwen2VLProcessor.from_pretrained(model_id)
```

See [`examples/inference_example.py`](../examples/inference_example.py) for a
complete image + spoken-command run.

### Option 2: vLLM Server

Best for: Production, high-throughput serving

```bash
# Start vLLM server with a quantized checkpoint.
# Both W8A8 and W4A16 are llm-compressor checkpoints, so the quantization
# method is compressed-tensors in either case.
python -m vllm.entrypoints.openai.api_server \
    --model OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128 \
    --quantization compressed-tensors \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt image=1,audio=1 \
    --trust-remote-code
```

## Docker Deployment

```dockerfile
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

WORKDIR /app
COPY . .

# The audio architecture is registered by the vLLM fork, not by this repo.
RUN pip install -r requirements.txt \
 && pip install git+https://github.com/oscardev256/vllm-experimental@qwen2vl_audio

CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128", \
     "--quantization", "compressed-tensors", \
     "--trust-remote-code"]
```

## Monitoring Setup

### Prometheus Configuration

```yaml
scrape_configs:
  - job_name: 'vllm'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
```

### Key Metrics to Monitor

- `vllm_request_latency_seconds`: End-to-end request latency
- `vllm_model_forward_time_seconds`: Model inference time
- `vllm_gpu_memory_usage_bytes`: GPU memory utilization
- `vllm_batch_size`: Current batch size

## Performance Tuning

### Batch Size Optimization
```python
# Adjust based on GPU memory
optimal_batch_sizes = {
    "W16A16": 4,
    "W8A8": 8,
    "W4A16": 12
}
```

### GPU Memory Management
```bash
# Set memory fraction
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce batch size
   - Use more aggressive quantization (INT4)
   - Enable gradient checkpointing

2. **Slow Inference**
   - Check GPU utilization
   - Verify quantization is enabled
   - Profile with `nsys` or `nvprof`

3. **Accuracy Degradation**
   - Verify calibration dataset quality
   - Adjust quantization parameters
   - Consider mixed precision