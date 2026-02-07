"""
GGUF Conversion

Converts merged models to GGUF format for use with llama.cpp, Ollama, and LM Studio.
Handles automatic llama.cpp installation, HF-to-GGUF conversion, quantization, and
SentencePiece tokenizer compatibility fixes.
"""

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

# Supported quantization methods with descriptions
QUANTIZATION_METHODS = {
    "not_quantized": "Full precision (f16/bf16). Largest file, best quality.",
    "fast_quantized": "Quick 8-bit quantization (q8_0). Good quality, moderate size.",
    "quantized": "4-bit K-means quantization (q4_k_m). Balanced quality and size.",
    "f32": "32-bit float. Maximum precision but very large and slow.",
    "bf16": "Bfloat16. Full accuracy, requires bf16-capable hardware.",
    "f16": "Float16. Full accuracy, large file size.",
    "q8_0": "8-bit quantization. High quality, moderate compression.",
    "q4_k_m": "4-bit K-means (mixed). Recommended balance of quality and size.",
    "q5_k_m": "5-bit K-means (mixed). Higher quality than q4_k_m.",
    "q4_0": "Original 4-bit quantization.",
    "q4_1": "4-bit with higher accuracy than q4_0.",
    "q5_0": "5-bit quantization. Higher accuracy than q4.",
    "q5_1": "5-bit with higher accuracy than q5_0.",
    "q4_k_s": "4-bit K-means (small). Uses Q4_K for all tensors.",
    "q5_k_s": "5-bit K-means (small). Uses Q5_K for all tensors.",
    "q3_k_l": "3-bit K-means (large). Uses Q5_K for key tensors.",
    "q3_k_m": "3-bit K-means (medium). Uses Q4_K for key tensors.",
    "q3_k_s": "3-bit K-means (small). Uses Q3_K for all tensors.",
    "q6_k": "6-bit K-means. Uses Q8_K internally.",
    "q2_k": "2-bit K-means. Smallest size, lowest quality.",
}


class GGUFConverter:
    """Convert merged HuggingFace models to GGUF format.

    Uses Unsloth's built-in GGUF conversion which handles:
      - Automatic llama.cpp clone and cmake build
      - Running convert_hf_to_gguf.py for HF-to-GGUF translation
      - Applying quantization with llama-quantize
      - SentencePiece tokenizer compatibility fixes

    Args:
        model: PeftModel or merged model to convert.
        tokenizer: HuggingFace tokenizer associated with the model.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def convert(
        self,
        output_dir: Union[str, Path],
        quantization_method: Union[str, list[str]] = "fast_quantized",
        first_conversion: Optional[str] = None,
        maximum_memory_usage: float = 0.85,
    ) -> Path:
        """Convert the model to GGUF format with specified quantization.

        If the model has LoRA adapters, they will be merged first. The method
        then runs llama.cpp's conversion pipeline to produce .gguf files.

        Multiple quantization methods can be applied from a single merge by
        passing a list (e.g., ["q4_k_m", "q8_0", "q5_k_m"]).

        Args:
            output_dir: Directory to write the .gguf file(s).
            quantization_method: Quantization type or list of types. See
                QUANTIZATION_METHODS for available options.
            first_conversion: Initial conversion dtype ("f16" or "bf16").
                None for automatic selection.
            maximum_memory_usage: GPU memory fraction limit for the merge step.

        Returns:
            Path to the output directory containing .gguf files.

        Raises:
            ValueError: If an unsupported quantization method is specified.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        methods = self._validate_quantization(quantization_method)

        logger.info(
            "Converting model to GGUF with quantization=%s at '%s'",
            methods,
            output_dir,
        )

        self.model.save_pretrained_gguf(
            save_directory=str(output_dir),
            tokenizer=self.tokenizer,
            quantization_method=methods if len(methods) > 1 else methods[0],
            first_conversion=first_conversion,
            maximum_memory_usage=maximum_memory_usage,
        )

        self._log_output_files(output_dir)
        return output_dir

    def _validate_quantization(
        self, quantization_method: Union[str, list[str]]
    ) -> list[str]:
        """Normalize and validate quantization method(s)."""
        if isinstance(quantization_method, str):
            methods = [quantization_method]
        elif isinstance(quantization_method, (list, tuple)):
            methods = list(quantization_method)
        else:
            raise TypeError(
                f"quantization_method must be str or list[str], got {type(quantization_method)}"
            )

        for m in methods:
            if m not in QUANTIZATION_METHODS:
                raise ValueError(
                    f"Unknown quantization method '{m}'. "
                    f"Available: {list(QUANTIZATION_METHODS.keys())}"
                )

        return methods

    def _log_output_files(self, output_dir: Path) -> None:
        """Log any .gguf files produced."""
        gguf_files = list(output_dir.glob("*.gguf"))
        if gguf_files:
            logger.info("Produced %d GGUF file(s):", len(gguf_files))
            for f in gguf_files:
                size_gb = f.stat().st_size / (1024**3)
                logger.info("  %s (%.2f GB)", f.name, size_gb)
        else:
            logger.warning("No .gguf files found in '%s'", output_dir)

    @staticmethod
    def list_quantization_methods() -> dict[str, str]:
        """Return all supported quantization methods with descriptions."""
        return dict(QUANTIZATION_METHODS)
