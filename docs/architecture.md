# AVLM Architecture Documentation

## Model Architecture Overview

The Audio-Visual Language Model (AVLM) extends Qwen2-VL with audio understanding capabilities through a modular architecture:

```
Input → [Visual Encoder] → [Visual Features]
      ↘                                      ↘
         [Audio Encoder] → [Audio Projection] → [Multimodal Features] → [Language Decoder] → Output
```

## Components

### 1. Visual Encoder (Qwen2-VL)
- Processes image inputs using the native Qwen2-VL vision transformer
- Outputs visual feature embeddings

### 2. Audio Encoder (Whisper)
- Uses Whisper encoder for robust audio feature extraction
- Handles various audio formats and sampling rates
- Provides pre-trained audio understanding capabilities

### 3. Audio Projection Layer
- Custom neural network layer to align audio features with the language model's embedding space
- Trained during the audio-language alignment phase
- Ensures compatibility between audio and visual features

### 4. Language Decoder
- Qwen2-VL's language model component
- Processes multimodal features to generate text outputs
- Target for quantization optimization to improve inference speed

## Training Strategy

### Phase 1: Audio-Language Alignment
1. Freeze visual encoder and language decoder
2. Train only the audio projection layer
3. Use audio-text pairs for alignment
4. Validate with WER metrics

### Phase 2: Multimodal Fine-tuning
1. Use QLoRA for parameter-efficient fine-tuning
2. Train on downstream tasks (e.g., object detection with audio cues)
3. Maintain frozen encoders to preserve pre-trained features

## Quantization Architecture

### Selective Quantization
- **Preserved Components**: Visual encoder, audio encoder, audio projection
- **Quantized Component**: Language decoder only
- **Rationale**: Maintain feature extraction quality while optimizing generation speed

### Supported Quantization Methods
1. **SmoothQuant (INT8 W8A8)**
   - Symmetric quantization
   - Activation-aware scaling
   - Minimal accuracy loss

2. **GPTQ (INT4 W4A16)**
   - Weight-only quantization
   - Layer-wise optimization
   - Suitable for memory-constrained deployment