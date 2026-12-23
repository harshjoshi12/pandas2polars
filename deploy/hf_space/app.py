#!/usr/bin/env python3
"""
Hugging Face Spaces Deployment for Pandas → Polars Translator

This file runs on HF Spaces (CPU or GPU).
For GPU spaces, use vLLM. For CPU spaces, use llama-cpp-python.
"""

import os
import gradio as gr
from loguru import logger

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

# Detect hardware
IS_GPU = os.environ.get("SPACE_HARDWARE", "").lower() in ["t4", "a10g", "a100", "h100"]
MODEL_REPO = os.environ.get("MODEL_REPO", "your-username/pandas2polars-qwen1.5b-gguf")
MODEL_FILE = os.environ.get("MODEL_FILE", "model.q4_k_m.gguf")

logger.info(f"Hardware: {'GPU' if IS_GPU else 'CPU'}")
logger.info(f"Model: {MODEL_REPO}/{MODEL_FILE}")

# ──────────────────────────────────────────────────────────────
# Model Loading (Lazy)
# ──────────────────────────────────────────────────────────────

_model = None
_tokenizer = None

def get_model():
    """Lazy load model based on hardware."""
    global _model, _tokenizer

    if _model is not None:
        return _model, _tokenizer

    if IS_GPU:
        # GPU: Use vLLM
        logger.info("Loading vLLM model...")
        from vllm import LLM
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(repo_id=MODEL_REPO, allow_patterns=[MODEL_FILE])
        model_file = os.path.join(model_path, MODEL_FILE)

        _model = LLM(model=model_file, trust_remote_code=True, gpu_memory_utilization=0.9)
        _tokenizer = None  # vLLM handles tokenization internally

    else:
        # CPU: Use llama-cpp-python
        logger.info("Loading llama-cpp model...")
        from llama_cpp import Llama
        from huggingface_hub import hf_hub_download

        model_file = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)

        _model = Llama(
            model_path=model_file,
            n_ctx=2048,
            n_gpu_layers=0,
            verbose=False,
        )
        _tokenizer = None

    return _model, _tokenizer


# ──────────────────────────────────────────────────────────────
# Prompt Formatting
# ──────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """<|im_start|>system
You are an expert Python developer specializing in data manipulation libraries. Convert the given pandas code to idiomatic Polars code. Follow these rules:
- Use Polars expressions (pl.col, pl.when, etc.) over Python loops
- Prefer method chaining
- Use lazy evaluation where appropriate (LazyFrame)
- Maintain exact same output/behavior
- No explanations, only code<|im_end|>
<|im_start|>user
Convert this pandas code to Polars:

```python
{pandas_code}
```<|im_end|>
<|im_start|>assistant
```python
"""


def format_prompt(pandas_code: str) -> str:
    return PROMPT_TEMPLATE.format(pandas_code=pandas_code.strip())


def extract_code(response: str) -> str:
    if "```python" in response:
        response = response.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in response:
        response = response.split("```", 1)[0]
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>", 1)[0]
    return response.strip()


# ──────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────

def translate(pandas_code: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
    if not pandas_code.strip():
        return "Enter pandas code above..."

    prompt = format_prompt(pandas_code)
    model, _ = get_model()

    if IS_GPU:
        # vLLM
        from vllm import SamplingParams
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
        )
        outputs = model.generate([prompt], params)
        result = outputs[0].outputs[0].text
    else:
        # llama-cpp
        output = model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
        )
        result = output["choices"][0]["text"]

    return extract_code(result)


# ──────────────────────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────────────────────

EXAMPLES = [
    "df.groupby('category')['value'].sum()",
    "df[df['age'] > 30].sort_values('salary', ascending=False)",
    "df.merge(other, on='id', how='left')",
    "df.pivot_table(index='date', columns='category', values='sales', aggfunc='mean')",
    "df['new_col'] = df['a'] + df['b']",
    "df.fillna(method='ffill')",
    "df.resample('D', on='timestamp').agg({'value': 'mean'})",
    "pd.melt(df, id_vars=['id'], value_vars=['jan', 'feb', 'mar'])",
    "df.groupby('group')['value'].transform('mean')",
    "df.rolling(window=7).mean()",
]

css = """
.gradio-container { max-width: 900px !important; margin: auto !important; }
.code-input textarea, .code-output code { font-family: 'Fira Code', monospace !important; font-size: 14px !important; }
"""

with gr.Blocks(css=css, title="Pandas → Polars Translator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"""
    # 🐼 → ⚡ Pandas to Polars Translator

    Fine-tuned **Qwen2.5-Coder-1.5B** (QLoRA) for translating pandas code to idiomatic Polars.

    **Running on**: {'GPU (vLLM)' if IS_GPU else 'CPU (llama.cpp)'} | **Model**: `{MODEL_REPO}`
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input (Pandas)")
            pandas_input = gr.Code(
                label="Pandas Code",
                language="python",
                lines=12,
                placeholder="df.groupby('category')['value'].sum()",
            )

            with gr.Row():
                temperature = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature")
                max_tokens = gr.Slider(64, 1024, value=512, step=64, label="Max Tokens")

            with gr.Row():
                translate_btn = gr.Button("🔄 Translate", variant="primary", size="lg")
                clear_btn = gr.Button("Clear", variant="secondary")

            gr.Markdown("### Quick Examples")
            gr.Examples(examples=[[ex] for ex in EXAMPLES], inputs=pandas_input)

        with gr.Column(scale=1):
            gr.Markdown("### Output (Polars)")
            polars_output = gr.Code(
                label="Polars Code",
                language="python",
                lines=12,
                interactive=False,
            )

    gr.Markdown("""
    ---
    **Links**: [Model Hub](https://huggingface.co/your-username/pandas2polars-qwen1.5b) • [GitHub](https://github.com/your-username/pandas2polars) • [Evaluation Report](https://github.com/your-username/pandas2polars/blob/main/eval/results.md)
    """)

    translate_btn.click(translate, [pandas_input, temperature, max_tokens], polars_output)
    clear_btn.click(lambda: ("", ""), outputs=[pandas_input, polars_output])
    pandas_input.submit(translate, [pandas_input, temperature, max_tokens], polars_output)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)