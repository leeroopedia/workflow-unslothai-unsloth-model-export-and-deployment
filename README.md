# Unsloth Model Export and Deployment

> Export fine-tuned LLMs to SafeTensors, GGUF, and HuggingFace Hub for production deployment.

## Overview

### What is this?

A post-training pipeline that takes a fine-tuned model (trained with Unsloth's QLoRA/LoRA) and converts it into deployment-ready formats. It handles merging LoRA adapter weights back into the base model and exporting to the format your inference engine needs.

### Why use this?

After fine-tuning a model with LoRA adapters, you can't directly deploy it — the adapters need to be merged into the base weights first, and the model needs to be converted to your target inference format. This workflow automates that entire pipeline: dequantizing 4-bit weights, merging LoRA deltas at full precision, exporting to SafeTensors or GGUF, generating Ollama Modelfiles, and uploading to HuggingFace Hub.

### When to use this?

Use this workflow after completing any fine-tuning run (SFT, GRPO, DPO, etc.) when you need to deploy the model for inference.

**Example use cases:**

- Export a QLoRA fine-tuned model to 16-bit SafeTensors for serving with vLLM or SGLang
- Convert a fine-tuned model to GGUF q4_k_m for running locally with Ollama or LM Studio
- Batch-export multiple GGUF quantization levels (q4_k_m, q8_0, q5_k_m) from a single merge
- Upload a merged model to HuggingFace Hub for team sharing or public release
- Generate an Ollama Modelfile with correct chat templates for 50+ model families

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (for model loading and dequantization)
- A fine-tuned model (e.g., from Unsloth QLoRA training)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-unslothai-unsloth-model-export-and-deployment.git
cd workflow-unslothai-unsloth-model-export-and-deployment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Export to SafeTensors (merged 16-bit)
python scripts/export_model.py --model outputs/my-finetuned-model --output exports/safetensors

# Convert to GGUF with q8_0 quantization
python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q8_0

# Push to HuggingFace Hub
python scripts/push_to_hub.py --model outputs/my-finetuned-model --repo username/my-model
```

---

## Project Structure

```
workflow-unslothai-unsloth-model-export-and-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── export_config.yaml          # Default export configuration
├── src/
│   ├── __init__.py
│   ├── merge/
│   │   ├── __init__.py
│   │   └── lora_merger.py           # LoRA adapter merge logic
│   ├── export/
│   │   ├── __init__.py
│   │   ├── safetensors_exporter.py  # SafeTensors format export
│   │   └── gguf_converter.py        # GGUF conversion + quantization
│   ├── templates/
│   │   ├── __init__.py
│   │   └── ollama_templates.py      # Ollama Modelfile generation
│   └── hub/
│       ├── __init__.py
│       └── hub_uploader.py          # HuggingFace Hub upload
└── scripts/
    ├── export_model.py              # Entry point: SafeTensors export
    ├── convert_to_gguf.py           # Entry point: GGUF conversion
    └── push_to_hub.py               # Entry point: Hub upload
```

**Why this structure?** The workflow has distinct responsibilities — merging, exporting, template generation, and uploading — each with different dependencies and configuration. Grouping by responsibility makes it straightforward to use only the parts you need (e.g., just GGUF conversion without Hub upload) and to extend with new export formats.

---

## Configuration

All scripts accept a `--config` flag pointing to a YAML file. See `config/export_config.yaml` for the full schema.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_path` | Path to fine-tuned model | — |
| `model.load_in_4bit` | Load with 4-bit quantization | `true` |
| `merge.save_method` | Merge strategy: `merged_16bit`, `merged_4bit_forced`, `lora` | `merged_16bit` |
| `merge.maximum_memory_usage` | GPU memory fraction for dequantization | `0.75` |
| `gguf.quantization_method` | GGUF quant type(s) | `q8_0` |
| `hub.repo_id` | HuggingFace Hub repository ID | — |
| `hub.private` | Create private repository | `false` |

---

## Detailed Usage

### Step 1: Export to SafeTensors

Merge LoRA adapters and save as SafeTensors:

```bash
# Default: merged 16-bit (highest quality)
python scripts/export_model.py --model outputs/my-finetuned-model

# Save only LoRA adapters (no merge, smaller files)
python scripts/export_model.py --model outputs/my-finetuned-model --save-method lora

# Custom shard size for very large models
python scripts/export_model.py --model outputs/my-finetuned-model --max-shard-size 2GB
```

### Step 2: Convert to GGUF

Convert to GGUF for llama.cpp, Ollama, or LM Studio:

```bash
# Single quantization
python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m

# Multiple quantizations from one merge (saves time)
python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m q8_0 q5_k_m

# With Ollama Modelfile generation
python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m --ollama-template chatml

# Auto-detect Ollama template from model architecture
python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m --ollama-auto

# List all available quantization methods
python scripts/convert_to_gguf.py --list-quants
```

### Step 3: Push to HuggingFace Hub

Upload to Hub for sharing:

```bash
# Upload merged SafeTensors
python scripts/push_to_hub.py --model outputs/my-finetuned-model --repo username/my-model

# Upload GGUF
python scripts/push_to_hub.py --model outputs/my-finetuned-model --repo username/my-model-GGUF --format gguf --quant q4_k_m

# Private repository
python scripts/push_to_hub.py --model outputs/my-finetuned-model --repo username/my-model --private

# With explicit HF token
python scripts/push_to_hub.py --model outputs/my-finetuned-model --repo username/my-model --token hf_xxxxx
```

### Using the Config File

For reproducible exports, use the YAML config:

```bash
# Edit config/export_config.yaml with your settings, then:
python scripts/export_model.py --config config/export_config.yaml
python scripts/convert_to_gguf.py --config config/export_config.yaml
python scripts/push_to_hub.py --config config/export_config.yaml
```

### Quantization Methods Reference

| Method | Bits | Quality | Size | Speed | Use Case |
|--------|------|---------|------|-------|----------|
| `f16` | 16 | Best | Largest | Slow | Maximum accuracy |
| `q8_0` | 8 | Very good | Large | Moderate | Development/testing |
| `q5_k_m` | 5 | Good | Medium | Good | Quality-focused deployment |
| `q4_k_m` | 4 | Balanced | Small | Fast | General deployment |
| `q3_k_m` | 3 | Acceptable | Smaller | Faster | Memory-constrained |
| `q2_k` | 2 | Low | Smallest | Fastest | Extreme compression |

---

## Development

### Code Style

This project follows standard Python conventions with type hints and docstrings.

```bash
# Type checking
mypy src/

# Linting
ruff check src/ scripts/
```

---

## References

- [Unsloth GitHub Repository](https://github.com/unslothai/unsloth)
- [Unsloth Documentation — Saving to GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf)
- [Unsloth Documentation — Deployment Guide](https://unsloth.ai/docs/basics/inference-and-deployment)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — GGUF format and quantization
- [Ollama](https://ollama.com/) — Local model serving
- [HuggingFace Hub](https://huggingface.co/) — Model hosting and sharing

---

## License

Apache-2.0
