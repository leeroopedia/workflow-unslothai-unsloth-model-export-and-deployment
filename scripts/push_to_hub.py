#!/usr/bin/env python3
"""
Push an exported model to HuggingFace Hub.

Uploads merged SafeTensors or GGUF models to HuggingFace Hub with
automatic repository creation, model card generation, and LFS handling.

Usage:
    python scripts/push_to_hub.py --model outputs/my-model --repo username/my-model
    python scripts/push_to_hub.py --model outputs/my-model --repo username/my-model-GGUF --format gguf --quant q4_k_m
    python scripts/push_to_hub.py --model outputs/my-model --repo username/my-model --private
    python scripts/push_to_hub.py --config config/export_config.yaml
    python scripts/push_to_hub.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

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
        "--repo",
        type=str,
        help="HuggingFace Hub repo ID (e.g., username/my-model)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="safetensors",
        choices=["safetensors", "gguf"],
        help="Upload format: safetensors or gguf (default: safetensors)",
    )
    parser.add_argument(
        "--save-method",
        type=str,
        default="merged_16bit",
        choices=["merged_16bit", "merged_4bit_forced", "lora"],
        help="LoRA merge method for SafeTensors upload (default: merged_16bit)",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="fast_quantized",
        help="Quantization method for GGUF upload (default: fast_quantized)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace auth token (or set HF_TOKEN env variable)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create a private repository",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Trained with Unsloth",
        help="Commit message for the upload",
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
        "--config",
        type=str,
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    # Load config if provided
    if args.config:
        cfg = load_config(args.config)
        model_path = cfg.get("model", {}).get("model_path", args.model)
        max_seq_length = cfg.get("model", {}).get("max_seq_length", args.max_seq_length)
        load_in_4bit = cfg.get("model", {}).get("load_in_4bit", args.load_in_4bit)
        repo_id = cfg.get("hub", {}).get("repo_id", args.repo)
        token = cfg.get("hub", {}).get("token", args.token)
        private = cfg.get("hub", {}).get("private", args.private)
        commit_message = cfg.get("hub", {}).get("commit_message", args.commit_message)
        upload_format = cfg.get("hub", {}).get("upload_format", args.format)
        quant = cfg.get("hub", {}).get("gguf_quantization", args.quant)
    else:
        model_path = args.model
        max_seq_length = args.max_seq_length
        load_in_4bit = args.load_in_4bit
        repo_id = args.repo
        token = args.token
        private = args.private
        commit_message = args.commit_message
        upload_format = args.format
        quant = args.quant

    if not model_path:
        parser.error("--model is required (or specify model.model_path in config)")
    if not repo_id:
        parser.error("--repo is required (or specify hub.repo_id in config)")

    # Resolve token from env if not set
    if token is None:
        token = os.environ.get("HF_TOKEN")

    # Load model
    model, tokenizer = load_model(model_path, max_seq_length, load_in_4bit)

    # Upload
    from src.hub import HubUploader

    uploader = HubUploader(model, tokenizer)

    if upload_format == "safetensors":
        url = uploader.push_merged(
            repo_id=repo_id,
            save_method=args.save_method,
            token=token,
            private=private,
            commit_message=commit_message,
        )
    else:
        url = uploader.push_gguf(
            repo_id=repo_id,
            quantization_method=quant,
            token=token,
            private=private,
            commit_message=commit_message,
        )

    logger.info("Upload complete! Model available at: %s", url)


if __name__ == "__main__":
    main()
