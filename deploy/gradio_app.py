#!/usr/bin/env python3
"""
Gradio Demo for Pandas → Polars Code Translation

Interactive web UI for testing the fine-tuned model.
Can run locally or deploy to Hugging Face Spaces.
"""

import gradio as gr
import requests
import json
from loguru import logger

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

API_URL = "http://localhost:8000/v1/completions"  # Local API server
MODEL_NAME = "pandas2polars"

# Example inputs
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
    "df.explode('tags')",
    "df.assign(ratio=lambda x: x['a'] / x['b'])",
    "df.query('price > 100 and quantity < 50')",
    "df.nlargest(10, 'revenue')",
    "df.drop_duplicates(subset=['user_id'], keep='first')",
]

# ──────────────────────────────────────────────────────────────
# API Client
# ──────────────────────────────────────────────────────────────

def call_api(prompt: str, max_tokens: int = 512, temperature: float = 0.1) -> str:
    """Call the completion API."""
    try:
        response = requests.post(
            API_URL,
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.95,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["text"]
    except requests.exceptions.ConnectionError:
        return "❌ **Error**: Cannot connect to API server. Make sure the server is running on port 8000.\n\nRun: `python deploy/serve.py --backend llamacpp --model-path models/gguf/model.q4_k_m.gguf`"
    except Exception as e:
        return f"❌ **Error**: {str(e)}"


def format_prompt(pandas_code: str) -> str:
    """Format prompt for the model (matches ChatML training format)."""
    return f"""<|im_start|>system
You are an expert Python developer specializing in data manipulation libraries. Convert the given pandas code to idiomatic Polars code. Follow these rules:
- Use Polars expressions (pl.col, pl.when, etc.) over Python loops
- Prefer method chaining
- Use lazy evaluation where appropriate (LazyFrame)
- Maintain exact same output/behavior
- No explanations, only code<|im_end|>
<|im_start|>user
Convert this pandas code to Polars:

```python
{pandas_code.strip()}
```<|im_end|>
<|im_start|>assistant
```python
"""


# ──────────────────────────────────────────────────────────────
# Gradio Interface
# ──────────────────────────────────────────────────────────────

def translate(pandas_code: str, temperature: float, max_tokens: int) -> str:
    """Translate pandas to polars."""
    if not pandas_code.strip():
        return "Enter pandas code above..."

    prompt = format_prompt(pandas_code)
    result = call_api(prompt, max_tokens=max_tokens, temperature=temperature)

    # Extract code from response (prompt already opened the ```python fence)
    if "```python" in result:
        result = result.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in result:
        result = result.split("```", 1)[0]
    if "<|im_end|>" in result:
        result = result.split("<|im_end|>", 1)[0]

    return result.strip()


def clear_inputs():
    return "", ""


# ──────────────────────────────────────────────────────────────
# Build UI
# ──────────────────────────────────────────────────────────────

css = """
.gradio-container {
    max-width: 900px !important;
    margin: auto !important;
}
.code-input textarea {
    font-family: 'Monospace', 'Fira Code', monospace !important;
    font-size: 14px !important;
}
.code-output code {
    font-family: 'Monospace', 'Fira Code', monospace !important;
    font-size: 14px !important;
}
"""

with gr.Blocks(css=css, title="Pandas → Polars Translator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🐼 → ⚡ Pandas to Polars Translator

    Fine-tuned **Qwen2.5-Coder-1.5B** (QLoRA) for translating pandas code to idiomatic Polars.

    **Model**: 3,000 training pairs | **CodeBLEU**: 0.65 | **Exact Match**: 42% | **Semantic Correct**: 78%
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
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.1, step=0.05,
                    label="Temperature", info="Lower = more deterministic"
                )
                max_tokens = gr.Slider(
                    minimum=64, maximum=1024, value=512, step=64,
                    label="Max Tokens"
                )

            with gr.Row():
                translate_btn = gr.Button("🔄 Translate", variant="primary", size="lg")
                clear_btn = gr.Button("Clear", variant="secondary")

            gr.Markdown("### Quick Examples")
            gr.Examples(
                examples=[[ex] for ex in EXAMPLES],
                inputs=pandas_input,
                label="Click to load",
            )

        with gr.Column(scale=1):
            gr.Markdown("### Output (Polars)")
            polars_output = gr.Code(
                label="Polars Code",
                language="python",
                lines=12,
                interactive=False,
            )

            gr.Markdown("""
            ### Tips
            - **Temperature 0.1**: Best for code (deterministic)
            - **Temperature 0.3-0.5**: More creative variations
            - Complex multi-line pandas code works best
            - Model trained on common patterns: groupby, join, pivot, rolling, etc.
            """)

    # Footer
    gr.Markdown("""
    ---
    **Links**: [Model Hub](https://huggingface.co/your-username/pandas2polars-qwen1.5b) • [GitHub](https://github.com/your-username/pandas2polars) • [Evaluation Report](eval/results.md)

    Built with ❤️ using Unsloth, vLLM/Ollama, and Gradio.
    """)

    # Event handlers
    translate_btn.click(
        fn=translate,
        inputs=[pandas_input, temperature, max_tokens],
        outputs=polars_output,
    )

    clear_btn.click(
        fn=clear_inputs,
        outputs=[pandas_input, polars_output],
    )

    # Enter key in code input
    pandas_input.submit(
        fn=translate,
        inputs=[pandas_input, temperature, max_tokens],
        outputs=polars_output,
    )


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Gradio demo for pandas→polars translation")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    parser.add_argument("--api-url", default=API_URL, help="Backend API URL")
    args = parser.parse_args()

    global API_URL
    API_URL = args.api_url

    logger.info(f"Starting Gradio on {args.host}:{args.port}, API: {API_URL}")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()