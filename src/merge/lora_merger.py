"""
LoRA Adapter Merge

Merges trained LoRA adapter weights back into the base model by dequantizing
4-bit base weights to full precision and computing the LoRA delta (B @ A * alpha/rank).
Handles edge cases like shared embedding/LM head weights and layernorm parameters.
"""

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


class LoRAMerger:
    """Handles merging LoRA adapters into base model weights.

    Supports three save methods:
      - merged_16bit: Dequantize 4-bit weights and merge LoRA at full precision (recommended)
      - merged_4bit: Re-quantize after merge for smaller model size
      - lora: Save only adapter weights (requires base model at inference time)

    Args:
        model: PeftModel with trained LoRA adapters.
        tokenizer: HuggingFace tokenizer associated with the model.
    """

    SAVE_METHODS = ("merged_16bit", "merged_4bit_forced", "lora")

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def merge_and_save(
        self,
        save_directory: Union[str, Path],
        save_method: str = "merged_16bit",
        max_shard_size: str = "5GB",
        safe_serialization: bool = True,
        maximum_memory_usage: float = 0.75,
    ) -> Path:
        """Merge LoRA weights and save the full model.

        This calls Unsloth's ``save_pretrained_merged`` which iterates over all
        model layers, dequantizes 4-bit base weights to float32, computes the
        LoRA delta (B @ A scaled by alpha/rank), adds it to the base weights,
        and writes the merged weights as SafeTensors shards.

        Args:
            save_directory: Output directory for the merged model.
            save_method: Merge strategy — one of "merged_16bit", "merged_4bit_forced", "lora".
            max_shard_size: Maximum size for individual SafeTensors shard files.
            safe_serialization: Whether to use SafeTensors format (recommended).
            maximum_memory_usage: GPU memory fraction limit for layer-by-layer dequantization.

        Returns:
            Path to the saved model directory.

        Raises:
            ValueError: If save_method is not one of the supported methods.
        """
        if save_method not in self.SAVE_METHODS:
            raise ValueError(
                f"save_method must be one of {self.SAVE_METHODS}, got '{save_method}'"
            )

        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Merging LoRA adapters with method='%s' into '%s'",
            save_method,
            save_directory,
        )

        self.model.save_pretrained_merged(
            save_directory=str(save_directory),
            tokenizer=self.tokenizer,
            save_method=save_method,
            max_shard_size=max_shard_size,
            safe_serialization=safe_serialization,
            maximum_memory_usage=maximum_memory_usage,
        )

        logger.info("Merge complete. Model saved to '%s'", save_directory)
        return save_directory

    @staticmethod
    def list_save_methods() -> dict[str, str]:
        """Return a mapping of save method names to descriptions."""
        return {
            "merged_16bit": "Merge LoRA into float16 weights (highest quality, recommended for GGUF/llama.cpp)",
            "merged_4bit_forced": "Merge LoRA into int4 weights (smaller size, some quality loss)",
            "lora": "Save LoRA adapters only (requires base model at inference time)",
        }
