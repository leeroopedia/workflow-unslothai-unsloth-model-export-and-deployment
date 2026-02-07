#!/usr/bin/env python3
"""
Export a fine-tuned Unsloth model to SafeTensors format.

Merges LoRA adapters into the base model and saves the result as
SafeTensors files that can be loaded by any HuggingFace-compatible
inference framework (vLLM, SGLang, text-generation-inference).

Usage:
    python scripts/export_model.py --model outputs/my-finetuned-model --output exports/safetensors
    python scripts/export_model.py --model outputs/my-finetuned-model --save-method lora
    python scripts/export_model.py --config config/export_config.yaml
    python scripts/export_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_config(config_path: str) -> dict:
    """Load export configuration from a YAML file."""
    import yaml

    with open(config_path) as f:
        return yaml.safe_load(f)


def load_model(model_path: str, max_seq_length: int, load_in_4bit: bool):
    """Load a fine-tuned model and tokenizer via Unsloth."""
    from unsloth import FastLanguageModel

    logger.info("Loading model from '%s'", model_path)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to fine-tuned model (local dir or HuggingFace model ID)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="exports/safetensors",
        help="Output directory for the exported model (default: exports/safetensors)",
    )
    parser.add_argument(
        "--save-method",
        type=str,
        default="merged_16bit",
        choices=["merged_16bit", "merged_4bit_forced", "lora"],
        help="Merge strategy (default: merged_16bit)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length (default: 2048)",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="Load model in 4-bit quantization (default: True)",
    )
    parser.add_argument(
        "--max-shard-size",
        type=str,
        default="5GB",
        help="Max shard size for SafeTensors files (default: 5GB)",
    )
    parser.add_argument(
        "--max-memory-usage",
        type=float,
        default=0.75,
        help="GPU memory fraction limit for dequantization (default: 0.75)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file (overrides CLI args where specified)",
    )
    args = parser.parse_args()

    # Load config if provided
    if args.config:
        cfg = load_config(args.config)
        model_path = cfg.get("model", {}).get("model_path", args.model)
        max_seq_length = cfg.get("model", {}).get("max_seq_length", args.max_seq_length)
        load_in_4bit = cfg.get("model", {}).get("load_in_4bit", args.load_in_4bit)
        output_dir = cfg.get("safetensors", {}).get("output_dir", args.output)
        save_method = cfg.get("merge", {}).get("save_method", args.save_method)
        max_shard_size = cfg.get("merge", {}).get("max_shard_size", args.max_shard_size)
        max_memory = cfg.get("merge", {}).get("maximum_memory_usage", args.max_memory_usage)
    else:
        model_path = args.model
        max_seq_length = args.max_seq_length
        load_in_4bit = args.load_in_4bit
        output_dir = args.output
        save_method = args.save_method
        max_shard_size = args.max_shard_size
        max_memory = args.max_memory_usage

    if not model_path:
        parser.error("--model is required (or specify model.model_path in config)")

    # Load model
    model, tokenizer = load_model(model_path, max_seq_length, load_in_4bit)

    # Export
    from src.export import SafeTensorsExporter

    exporter = SafeTensorsExporter(model, tokenizer)
    result_path = exporter.export(
        output_dir=output_dir,
        save_method=save_method,
        max_shard_size=max_shard_size,
        maximum_memory_usage=max_memory,
    )

    logger.info("Export complete! Model saved to: %s", result_path)


if __name__ == "__main__":
    main()
