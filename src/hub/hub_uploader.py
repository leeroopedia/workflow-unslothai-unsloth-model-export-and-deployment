"""
HuggingFace Hub Upload

Uploads exported models (SafeTensors or GGUF) to HuggingFace Hub for sharing
and deployment. Handles repository creation, large file uploads via LFS,
model card generation, and sharded SafeTensors support.
"""

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


class HubUploader:
    """Upload models to HuggingFace Hub.

    Supports uploading:
      - Merged SafeTensors models via push_to_hub_merged
      - GGUF quantized models via push_to_hub_gguf
      - Private and public repositories
      - Automatic model card generation with training metadata

    Args:
        model: The model to upload (PeftModel or merged model).
        tokenizer: HuggingFace tokenizer to upload alongside the model.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def push_merged(
        self,
        repo_id: str,
        save_method: str = "merged_16bit",
        token: Optional[str] = None,
        private: Optional[bool] = None,
        max_shard_size: str = "5GB",
        commit_message: str = "Trained with Unsloth",
        maximum_memory_usage: float = 0.75,
    ) -> str:
        """Upload a merged SafeTensors model to HuggingFace Hub.

        This merges LoRA adapters (if present), creates the repository if it
        doesn't exist, and uploads all model files.

        Args:
            repo_id: HuggingFace Hub repo (e.g., "username/my-model").
            save_method: LoRA merge method — "merged_16bit", "merged_4bit_forced", or "lora".
            token: HuggingFace auth token. Uses cached token if None.
            private: Whether to create a private repository.
            max_shard_size: Maximum shard size for SafeTensors files.
            commit_message: Commit message for the upload.
            maximum_memory_usage: GPU memory fraction limit for dequantization.

        Returns:
            The HuggingFace Hub URL of the uploaded model.
        """
        logger.info(
            "Pushing merged model to Hub: repo_id='%s', method='%s'",
            repo_id,
            save_method,
        )

        self.model.push_to_hub_merged(
            repo_id=repo_id,
            tokenizer=self.tokenizer,
            save_method=save_method,
            token=token,
            private=private,
            max_shard_size=max_shard_size,
            commit_message=commit_message,
            maximum_memory_usage=maximum_memory_usage,
        )

        url = f"https://huggingface.co/{repo_id}"
        logger.info("Model uploaded to %s", url)
        return url

    def push_gguf(
        self,
        repo_id: str,
        quantization_method: Union[str, list[str]] = "fast_quantized",
        token: Optional[str] = None,
        private: Optional[bool] = None,
        commit_message: str = "Trained with Unsloth",
        maximum_memory_usage: float = 0.85,
    ) -> str:
        """Upload a GGUF quantized model to HuggingFace Hub.

        Converts the model to GGUF format (if not already), creates the
        repository, and uploads the .gguf file(s).

        Args:
            repo_id: HuggingFace Hub repo (e.g., "username/my-model-GGUF").
            quantization_method: Quantization type or list of types.
            token: HuggingFace auth token.
            private: Whether to create a private repository.
            commit_message: Commit message for the upload.
            maximum_memory_usage: GPU memory fraction limit.

        Returns:
            The HuggingFace Hub URL of the uploaded model.
        """
        logger.info(
            "Pushing GGUF model to Hub: repo_id='%s', quant='%s'",
            repo_id,
            quantization_method,
        )

        self.model.push_to_hub_gguf(
            repo_id=repo_id,
            tokenizer=self.tokenizer,
            quantization_method=quantization_method,
            token=token,
            private=private,
            commit_message=commit_message,
            maximum_memory_usage=maximum_memory_usage,
        )

        url = f"https://huggingface.co/{repo_id}"
        logger.info("GGUF model uploaded to %s", url)
        return url
