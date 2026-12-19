import argparse
import os
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LLAMA3_BASE = "meta-llama/Meta-Llama-3-8B-Instruct"
LEGACY_LOCAL_LLAMA3_PATH = "Models/llama3-8b-instruct"


def resolve_base_model_path(
    adapter_base_model_path: Optional[str],
    override_base_model_path: Optional[str] = None,
) -> str:
    """Resolve the base model path for merging a LoRA adapter.

    Official `chengpingan/ExpandR_LLM/adapter_config.json` records a local training path
    (`Models/llama3-8b-instruct`). When `--base_model_name_or_path` is not explicitly given
    and that local directory does not exist, fall back cleanly to
    `meta-llama/Meta-Llama-3-8B-Instruct`.
    """
    if override_base_model_path:
        return override_base_model_path
    if (
        adapter_base_model_path == LEGACY_LOCAL_LLAMA3_PATH
        and not os.path.exists(adapter_base_model_path)
    ):
        return DEFAULT_LLAMA3_BASE
    if not adapter_base_model_path:
        return DEFAULT_LLAMA3_BASE
    return adapter_base_model_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge an ExpandR LoRA checkpoint with its base Llama-3-8B-Instruct model."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path or HuggingFace repo ID of the LoRA checkpoint (e.g., chengpingan/ExpandR_LLM).",
    )
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default=None,
        help=(
            "Optional override for the base causal LM path or HF ID. "
            f"Defaults to {DEFAULT_LLAMA3_BASE} if adapter_config.json points to missing "
            f"local path `{LEGACY_LOCAL_LLAMA3_PATH}`."
        ),
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Destination directory for the merged HuggingFace checkpoint.",
    )
    return parser


def merge_lora_checkpoint(
    model_name_or_path: str,
    save_path: str,
    base_model_name_or_path: Optional[str] = None,
) -> str:
    from peft import PeftConfig, PeftModel

    config = PeftConfig.from_pretrained(model_name_or_path)
    resolved_base = resolve_base_model_path(
        config.base_model_name_or_path, base_model_name_or_path
    )

    base_tokenizer = AutoTokenizer.from_pretrained(resolved_base)
    model = AutoModelForCausalLM.from_pretrained(
        resolved_base,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, model_name_or_path)

    model = model.merge_and_unload()
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    base_tokenizer.save_pretrained(save_path)
    return save_path


def main():
    parser = build_parser()
    args = parser.parse_args()
    merge_lora_checkpoint(
        model_name_or_path=args.model_name_or_path,
        save_path=args.save_path,
        base_model_name_or_path=args.base_model_name_or_path,
    )


if __name__ == "__main__":
    main()
