#!/usr/bin/env python3
"""
Quantize Fine-tuned Model to GGUF Format

Uses llama.cpp to convert merged LoRA adapter to quantized GGUF for efficient deployment.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from loguru import logger

# ──────────────────────────────────────────────────────────────
# Merge LoRA Adapter
# ──────────────────────────────────────────────────────────────

def merge_lora_adapter(base_model: str, adapter_path: str, output_path: str):
    """Merge LoRA adapter into base model and save."""
    logger.info(f"Merging adapter {adapter_path} into {base_model}")

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        # Load base model
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="cpu",  # Merge on CPU to save VRAM
            trust_remote_code=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

        # Load and merge adapter
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

        # Save merged model
        logger.info(f"Saving merged model to {output_path}")
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(output_path, safe_serialization=True)
        tokenizer.save_pretrained(output_path)

        logger.success("Merge complete!")
        return str(output_path)

    except Exception as e:
        logger.error(f"Merge failed: {e}")
        raise


# ──────────────────────────────────────────────────────────────
# Convert to GGUF (llama.cpp)
# ──────────────────────────────────────────────────────────────

def convert_to_gguf(model_path: str, output_dir: str, out_type: str = "q4_k_m"):
    """Convert Hugging Face model to GGUF using llama.cpp."""
    logger.info(f"Converting {model_path} to GGUF ({out_type})")

    # Check for llama.cpp
    llama_cpp_dir = Path.home() / "llama.cpp"
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"

    if not convert_script.exists():
        logger.info("llama.cpp not found, cloning...")
        subprocess.run(
            ["git", "clone", "https://github.com/ggerganov/llama.cpp", str(llama_cpp_dir)],
            check=True,
        )
        # Install requirements
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(llama_cpp_dir / "requirements.txt")],
            check=True,
        )

    # Run conversion
    gguf_path = Path(output_dir) / f"model.{out_type}.gguf"
    gguf_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(convert_script),
        model_path,
        "--outfile", str(gguf_path),
        "--outtype", out_type,
    ]

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"Conversion failed: {result.stderr}")
        raise RuntimeError(f"GGUF conversion failed: {result.stderr}")

    logger.success(f"GGUF model saved to {gguf_path}")
    return str(gguf_path)


def quantize_gguf(gguf_path: str, output_dir: str, quant_type: str = "q4_k_m"):
    """Quantize existing GGUF to different quantization (using llama.cpp quantize)."""
    logger.info(f"Quantizing {gguf_path} to {quant_type}")

    llama_cpp_dir = Path.home() / "llama.cpp"
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"

    if not quantize_bin.exists():
        # Build llama.cpp
        logger.info("Building llama.cpp...")
        build_dir = llama_cpp_dir / "build"
        build_dir.mkdir(exist_ok=True)
        subprocess.run(["cmake", "..", "-DLLAMA_BUILD_TOOLS=ON"], cwd=build_dir, check=True)
        subprocess.run(["make", "-j$(nproc)"], cwd=build_dir, shell=True, check=True)

    output_path = Path(output_dir) / f"model.{quant_type}.gguf"

    cmd = [
        str(quantize_bin),
        gguf_path,
        str(output_path),
        quant_type,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"Quantization failed: {result.stderr}")
        raise RuntimeError(f"Quantization failed: {result.stderr}")

    logger.success(f"Quantized model saved to {output_path}")
    return str(output_path)


# ──────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────

def validate_gguf(gguf_path: str):
    """Quick validation of GGUF model."""
    try:
        from llama_cpp import Llama
        logger.info("Validating GGUF model...")
        llm = Llama(model_path=gguf_path, n_ctx=512, n_gpu_layers=0, verbose=False)
        output = llm("Test prompt: convert df.groupby('x').sum() to polars", max_tokens=50)
        logger.success(f"Validation output: {output['choices'][0]['text'][:100]}")
        return True
    except Exception as e:
        logger.warning(f"Validation failed (may need llama-cpp-python): {e}")
        return False


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Quantize fine-tuned model to GGUF")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter-path", required=True, help="Path to LoRA adapter")
    parser.add_argument("--output-dir", default="models/gguf", help="Output directory")
    parser.add_argument("--merged-dir", default="models/merged", help="Temp merged model dir")
    parser.add_argument("--quant-type", default="q4_k_m", choices=[
        "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q8_0", "f16", "f32"
    ])
    parser.add_argument("--skip-merge", action="store_true", help="Assume merged model exists")
    parser.add_argument("--validate", action="store_true", help="Validate output model")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Merge adapter
    if not args.skip_merge:
        merged_path = merge_lora_adapter(args.base_model, args.adapter_path, args.merged_dir)
    else:
        merged_path = args.merged_dir
        logger.info(f"Using existing merged model at {merged_path}")

    # Step 2: Convert to GGUF
    gguf_path = convert_to_gguf(merged_path, args.output_dir, args.quant_type)

    # Step 3: Validate
    if args.validate:
        validate_gguf(gguf_path)

    logger.success(f"\nDone! Quantized model: {gguf_path}")
    logger.info(f"Size: {Path(gguf_path).stat().st_size / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()