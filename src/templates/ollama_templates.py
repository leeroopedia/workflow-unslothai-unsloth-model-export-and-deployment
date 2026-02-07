"""
Ollama Template Generation

Generates Ollama Modelfile templates with correct chat template mappings for
50+ model families. Ensures deployed models use proper prompt formatting,
stop tokens, and sampling parameters for inference.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Subset of common templates demonstrating the pattern.
# In production, Unsloth's OLLAMA_TEMPLATES dict covers 50+ model families.
COMMON_TEMPLATES = {
    "chatml": {
        "template": (
            '{{ if .System }}<|im_start|>system\n'
            '{{ .System }}<|im_end|>\n'
            '{{ end }}{{ if .Prompt }}<|im_start|>user\n'
            '{{ .Prompt }}<|im_end|>\n'
            '{{ end }}<|im_start|>assistant\n'
            '{{ .Response }}<|im_end|>'
        ),
        "stop_tokens": ["<|im_start|>", "<|im_end|>"],
        "models": ["qwen", "qwen2", "yi"],
    },
    "llama-3": {
        "template": (
            '{{ if .System }}<|start_header_id|>system<|end_header_id|>\n\n'
            '{{ .System }}<|eot_id|>{{ end }}'
            '{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>\n\n'
            '{{ .Prompt }}<|eot_id|>{{ end }}'
            '<|start_header_id|>assistant<|end_header_id|>\n\n'
            '{{ .Response }}<|eot_id|>'
        ),
        "stop_tokens": ["<|eot_id|>"],
        "models": ["llama-3", "llama-3.1", "llama-3.2", "llama-3.3"],
    },
    "mistral": {
        "template": (
            '[INST] {{ if .System }}{{ .System }}\n\n{{ end }}'
            '{{ .Prompt }} [/INST] {{ .Response }}'
        ),
        "stop_tokens": ["[INST]", "[/INST]"],
        "models": ["mistral", "mistral-v0.1", "mistral-v0.2"],
    },
    "gemma": {
        "template": (
            '{{ if .System }}<start_of_turn>user\n'
            '{{ .System }}{{ end }}\n'
            '<start_of_turn>user\n'
            '{{ .Prompt }}<end_of_turn>\n'
            '<start_of_turn>model\n'
            '{{ .Response }}<end_of_turn>'
        ),
        "stop_tokens": ["<end_of_turn>"],
        "models": ["gemma", "gemma-2", "gemma-3"],
    },
    "phi-3": {
        "template": (
            '{{ if .System }}<|system|>\n'
            '{{ .System }}<|end|>\n{{ end }}'
            '{{ if .Prompt }}<|user|>\n'
            '{{ .Prompt }}<|end|>\n{{ end }}'
            '<|assistant|>\n{{ .Response }}<|end|>'
        ),
        "stop_tokens": ["<|end|>", "<|user|>", "<|assistant|>"],
        "models": ["phi-3", "phi-3.5", "phi-4"],
    },
}


class OllamaTemplateGenerator:
    """Generate Ollama Modelfile templates for GGUF models.

    Unsloth maintains template mappings for 50+ model families. This class
    wraps that functionality to produce ready-to-use Modelfiles that include
    the correct FROM path, TEMPLATE definition, stop tokens, and recommended
    sampling parameters.
    """

    DEFAULT_TEMPERATURE = 1.5
    DEFAULT_MIN_P = 0.1

    def generate_modelfile(
        self,
        gguf_path: str,
        template_key: str,
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        min_p: Optional[float] = None,
    ) -> str:
        """Generate an Ollama Modelfile string for a given GGUF model.

        Args:
            gguf_path: Path to the .gguf model file.
            template_key: Template key (e.g., "chatml", "llama-3", "mistral").
            system_message: Optional default system prompt.
            temperature: Sampling temperature (default 1.5).
            min_p: Minimum probability threshold (default 0.1).

        Returns:
            Complete Ollama Modelfile as a string.

        Raises:
            KeyError: If template_key is not found in known templates.
        """
        if template_key not in COMMON_TEMPLATES:
            available = list(COMMON_TEMPLATES.keys())
            raise KeyError(
                f"Unknown template '{template_key}'. Available: {available}. "
                f"For the full set of 50+ templates, use Unsloth's "
                f"OLLAMA_TEMPLATES dict directly."
            )

        tmpl = COMMON_TEMPLATES[template_key]
        temp = temperature if temperature is not None else self.DEFAULT_TEMPERATURE
        mp = min_p if min_p is not None else self.DEFAULT_MIN_P

        lines = [
            f'FROM {gguf_path}',
            f'TEMPLATE """{tmpl["template"]}"""',
        ]

        for stop_token in tmpl["stop_tokens"]:
            lines.append(f'PARAMETER stop "{stop_token}"')

        lines.append(f"PARAMETER temperature {temp}")
        lines.append(f"PARAMETER min_p {mp}")

        if system_message:
            lines.append(f'SYSTEM """{system_message}"""')

        modelfile = "\n".join(lines) + "\n"

        logger.info(
            "Generated Ollama Modelfile for template='%s', gguf='%s'",
            template_key,
            gguf_path,
        )
        return modelfile

    def save_modelfile(
        self,
        output_path: str,
        gguf_path: str,
        template_key: str,
        system_message: Optional[str] = None,
    ) -> Path:
        """Generate and save an Ollama Modelfile to disk.

        Args:
            output_path: Path to write the Modelfile.
            gguf_path: Path to the .gguf model file.
            template_key: Template key for the model family.
            system_message: Optional default system prompt.

        Returns:
            Path to the written Modelfile.
        """
        content = self.generate_modelfile(gguf_path, template_key, system_message)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content)
        logger.info("Modelfile written to '%s'", out)
        return out

    def generate_from_unsloth(
        self,
        model,
        tokenizer,
        gguf_path: str,
    ) -> Optional[str]:
        """Use Unsloth's built-in template mapper to generate a Modelfile.

        This leverages the full set of 50+ model family templates provided by
        Unsloth's ``MODEL_TO_OLLAMA_TEMPLATE_MAPPER``.

        Args:
            model: The loaded model (used to detect architecture).
            tokenizer: The model's tokenizer.
            gguf_path: Path to the .gguf file.

        Returns:
            Modelfile string if a mapping is found, None otherwise.
        """
        try:
            from unsloth.ollama_template_mappers import (
                MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
                OLLAMA_TEMPLATES,
            )

            model_name = getattr(model.config, "_name_or_path", "")

            for pattern, template_key in MODEL_TO_OLLAMA_TEMPLATE_MAPPER.items():
                if pattern.lower() in model_name.lower():
                    template = OLLAMA_TEMPLATES[template_key]
                    eos = getattr(tokenizer, "eos_token", "<|im_end|>")
                    modelfile = template.replace("{__FILE_LOCATION__}", gguf_path)
                    modelfile = modelfile.replace("{__EOS_TOKEN__}", eos)
                    logger.info(
                        "Generated Modelfile via Unsloth mapper: template='%s'",
                        template_key,
                    )
                    return modelfile

            logger.warning(
                "No Ollama template mapping found for model '%s'", model_name
            )
            return None

        except ImportError:
            logger.warning(
                "Unsloth not installed — cannot use built-in Ollama template mapper"
            )
            return None

    @staticmethod
    def list_templates() -> dict[str, list[str]]:
        """Return available template keys and their associated model families."""
        return {
            key: info["models"] for key, info in COMMON_TEMPLATES.items()
        }
