# Deployment Guide

## Prerequisites

- Python 3.8+
- CUDA 11.8+ compatible GPU
- Minimum 16GB GPU memory for INT8, 12GB for INT4

## Installation

```bash
# Clone the repository
git clone https://github.com/oscardev256/audio-visual-language-model-with-quantization-optimization.git
cd audio-visual-language-model-with-quantization-optimization

# Create virtual environment
python -m venv avlm-env
source avlm-env/bin/activate  # Linux/Mac
# or
avlm-env\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[serving,quantization]"
```

## Model Deployment Options

### Option 1: Hugging Face Transformers

Best for: Research, experimentation, custom pipelines

```python
from transformers import AutoModel, AutoProcessor

model = AutoModel.from_pretrained("your-model-path")
processor = AutoProcessor.from_pretrained("your-model-path")
```

### Option 2: vLLM Server

Best for: Production, high-throughput serving

```bash
# Start vLLM server with quantized model
python -m vllm.entrypoints.openai.api_server \
    --model your-model-path \
    --quantization smoothquant \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.95
```

## Docker Deployment

```dockerfile
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

WORKDIR /app
COPY . .

RUN pip install -e ".[serving]"

CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "/models/avlm-quantized", \
     "--quantization", "smoothquant"]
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