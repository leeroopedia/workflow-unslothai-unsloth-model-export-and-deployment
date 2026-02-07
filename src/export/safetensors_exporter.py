"""
SafeTensors Export

Saves merged model weights in HuggingFace SafeTensors format with all necessary
metadata: config.json, tokenizer files, generation_config.json, and sharded weight files.
"""

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


class SafeTensorsExporter:
    """Export merged models to SafeTensors format.

    Produces a directory that can be loaded by any HuggingFace-compatible
    framework (vLLM, SGLang, text-generation-inference, etc.).

    Output contents:
      - model.safetensors (or sharded model-00001-of-N.safetensors files)
      - config.json
      - tokenizer.json, tokenizer_config.json
      - generation_config.json, special_tokens_map.json

    Args:
        model: PeftModel (will be merged during export) or already-merged model.
        tokenizer: HuggingFace tokenizer associated with the model.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def export(
        self,
        output_dir: Union[str, Path],
        save_method: str = "merged_16bit",
        max_shard_size: str = "5GB",
        safe_serialization: bool = True,
        maximum_memory_usage: float = 0.75,
    ) -> Path:
        """Export the model to SafeTensors format.

        If the model has LoRA adapters, they will be merged during this step.
        The resulting directory is a complete HuggingFace model that can be
        loaded with ``AutoModelForCausalLM.from_pretrained()``.

        Args:
            output_dir: Directory to write the exported model.
            save_method: How to handle LoRA merge — "merged_16bit" (recommended),
                "merged_4bit_forced", or "lora".
            max_shard_size: Maximum shard size for SafeTensors files.
            safe_serialization: Use SafeTensors format (True) or PyTorch bin (False).
            maximum_memory_usage: GPU memory fraction limit for dequantization.

        Returns:
            Path to the output directory.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Exporting model to SafeTensors at '%s'", output_dir)

        self.model.save_pretrained_merged(
            save_directory=str(output_dir),
            tokenizer=self.tokenizer,
            save_method=save_method,
            max_shard_size=max_shard_size,
            safe_serialization=safe_serialization,
            maximum_memory_usage=maximum_memory_usage,
        )

        self._log_output_contents(output_dir)
        return output_dir

    def _log_output_contents(self, output_dir: Path) -> None:
        """Log the files produced in the output directory."""
        files = sorted(output_dir.iterdir())
        logger.info("Export produced %d files:", len(files))
        for f in files:
            size_mb = f.stat().st_size / (1024 * 1024)
            logger.info("  %s (%.1f MB)", f.name, size_mb)
