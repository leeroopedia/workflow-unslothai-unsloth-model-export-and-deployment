#!/usr/bin/env python3
"""
Convert a fine-tuned Unsloth model to GGUF format.

Merges LoRA adapters, converts to GGUF via llama.cpp, and applies
quantization. Optionally generates an Ollama Modelfile with the
correct chat template for the model family.

Usage:
    python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q8_0
    python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m q8_0 q5_k_m
    python scripts/convert_to_gguf.py --model outputs/my-finetuned-model --quant q4_k_m --ollama-template chatml
    python scripts/convert_to_gguf.py --config config/export_config.yaml
    python scripts/convert_to_gguf.py --list-quants
    python scripts/convert_to_gguf.py --help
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
        default="exports/gguf",
        help="Output directory for GGUF files (default: exports/gguf)",
    )
    parser.add_argument(
        "--quant",
        nargs="+",
        default=["fast_quantized"],
        help=(
            "Quantization method(s). Can specify multiple for batch conversion. "
            "Options: f16, bf16, q8_0, q4_k_m, q5_k_m, q4_0, q5_0, q6_k, etc. "
            "Aliases: not_quantized, fast_quantized, quantized. (default: fast_quantized)"
        ),
    )
    parser.add_argument(
        "--first-conversion",
        type=str,
        default=None,
        help="Initial conversion dtype (f16 or bf16). Auto-detected if not set.",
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
        "--max-memory-usage",
        type=float,
        default=0.85,
        help="GPU memory fraction limit (default: 0.85)",
    )
    parser.add_argument(
        "--ollama-template",
        type=str,
        default=None,
        help="Generate Ollama Modelfile with this template (e.g., chatml, llama-3, mistral)",
    )
    parser.add_argument(
        "--ollama-auto",
        action="store_true",
        help="Auto-detect Ollama template from model architecture (uses Unsloth mapper)",
    )
    parser.add_argument(
        "--system-message",
        type=str,
        default=None,
        help="Default system message for the Ollama Modelfile",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--list-quants",
        action="store_true",
        help="List all supported quantization methods and exit",
    )
    args = parser.parse_args()

    # List quantization methods
    if args.list_quants:
        from src.export import GGUFConverter

        methods = GGUFConverter.list_quantization_methods()
        print("\nSupported GGUF quantization methods:\n")
        for method, desc in methods.items():
            print(f"  {method:20s}  {desc}")
        print()
        return

    # Load config if provided
    if args.config:
        cfg = load_config(args.config)
        model_path = cfg.get("model", {}).get("model_path", args.model)
        max_seq_length = cfg.get("model", {}).get("max_seq_length", args.max_seq_length)
        load_in_4bit = cfg.get("model", {}).get("load_in_4bit", args.load_in_4bit)
        output_dir = cfg.get("gguf", {}).get("output_dir", args.output)
        quant = cfg.get("gguf", {}).get("quantization_method", args.quant)
        first_conversion = cfg.get("gguf", {}).get("first_conversion", args.first_conversion)
        max_memory = args.max_memory_usage
    else:
        model_path = args.model
        max_seq_length = args.max_seq_length
        load_in_4bit = args.load_in_4bit
        output_dir = args.output
        quant = args.quant
        first_conversion = args.first_conversion
        max_memory = args.max_memory_usage

    if not model_path:
        parser.error("--model is required (or specify model.model_path in config)")

    # Normalize quant to list
    if isinstance(quant, str):
        quant = [quant]

    # Load model
    model, tokenizer = load_model(model_path, max_seq_length, load_in_4bit)

    # Convert to GGUF
    from src.export import GGUFConverter

    converter = GGUFConverter(model, tokenizer)
    result_path = converter.convert(
        output_dir=output_dir,
        quantization_method=quant,
        first_conversion=first_conversion,
        maximum_memory_usage=max_memory,
    )

    # Generate Ollama Modelfile
    gguf_files = list(Path(result_path).glob("*.gguf"))
    if gguf_files and (args.ollama_template or args.ollama_auto):
        from src.templates import OllamaTemplateGenerator

        generator = OllamaTemplateGenerator()
        gguf_path = str(gguf_files[0])

        if args.ollama_auto:
            modelfile = generator.generate_from_unsloth(model, tokenizer, gguf_path)
            if modelfile:
                modelfile_path = Path(result_path) / "Modelfile"
                modelfile_path.write_text(modelfile)
                logger.info("Ollama Modelfile written to %s", modelfile_path)
        elif args.ollama_template:
            generator.save_modelfile(
                output_path=str(Path(result_path) / "Modelfile"),
                gguf_path=gguf_path,
                template_key=args.ollama_template,
                system_message=args.system_message,
            )

    logger.info("GGUF conversion complete! Files saved to: %s", result_path)


if __name__ == "__main__":
    main()
