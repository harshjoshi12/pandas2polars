#!/usr/bin/env python3
"""
Evaluation Harness for Fine-tuned Code Translation Model

Measures CodeBLEU, Exact Match, Semantic Correctness (LLM judge), Syntax Validity.
Generates detailed report with failure analysis.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
from tqdm import tqdm
from dataclasses import dataclass, asdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ──────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    pandas_code: str
    expected_polars: str
    generated_polars: str
    codebleu: float
    exact_match: float
    normalized_exact_match: float
    semantic_correct: Optional[bool]
    syntax_valid: bool
    runtime_correct: Optional[bool]
    error: Optional[str] = None


@dataclass
class AggregateMetrics:
    n_samples: int
    codebleu_mean: float
    codebleu_std: float
    exact_match_rate: float
    normalized_exact_match_rate: float
    semantic_correct_rate: Optional[float]
    syntax_valid_rate: float
    runtime_correct_rate: Optional[float]


# ──────────────────────────────────────────────────────────────
# Model Loading
# ──────────────────────────────────────────────────────────────

def load_model(base_model: str, adapter_path: str, device: str = "auto"):
    """Load base model + LoRA adapter."""
    logger.info(f"Loading base model: {base_model}")
    logger.info(f"Loading adapter: {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map=device,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 512, temperature: float = 0.1) -> str:
    """Generate completion for a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens
    new_tokens = outputs[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    # Stop at ChatML turn boundary if leaked
    if "<|im_end|>" in text:
        text = text.split("<|im_end|>")[0]
    return text


# ──────────────────────────────────────────────────────────────
# Prompt Formatting (must match training)
# ──────────────────────────────────────────────────────────────

PANDAS2POLARS_TEMPLATE = """<|im_start|>system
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
    return PANDAS2POLARS_TEMPLATE.format(pandas_code=pandas_code.strip())


def extract_code(response: str) -> str:
    """Extract code from model response (handles prompt ending with ```python)."""
    if "```python" in response:
        response = response.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in response:
        # Prompt already opened the ```python fence, so code precedes the closing fence
        response = response.split("```", 1)[0]
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>", 1)[0]
    return response.strip()


# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def compute_exact_match(pred: str, target: str) -> float:
    """Exact string match."""
    return 1.0 if pred.strip() == target.strip() else 0.0


def compute_normalized_exact_match(pred: str, target: str) -> float:
    """Exact match after normalizing whitespace."""
    import re
    norm_pred = re.sub(r'\s+', ' ', pred.strip())
    norm_target = re.sub(r'\s+', ' ', target.strip())
    return 1.0 if norm_pred == norm_target else 0.0


def compute_codebleu(pred: str, target: str) -> float:
    """Compute CodeBLEU score."""
    try:
        # Try codebleu-calc first (simpler)
        from codebleu import calc_codebleu
        result = calc_codebleu([target], [pred], lang="python", weights=(0.25, 0.25, 0.25, 0.25))
        return result["codebleu"]
    except ImportError:
        try:
            # Fallback to basic BLEU
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            smoothie = SmoothingFunction().method4
            pred_tokens = pred.split()
            target_tokens = target.split()
            return sentence_bleu([target_tokens], pred_tokens, smoothing_function=smoothie)
        except ImportError:
            logger.warning("CodeBLEU not available, returning 0")
            return 0.0


def check_syntax_valid(code: str) -> bool:
    """Check if code parses as valid Python."""
    import ast
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def check_runtime_correct(pandas_code: str, polars_code: str) -> Optional[bool]:
    """Execute both and compare outputs (optional, slower)."""
    try:
        # Create temp files
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write test script
            test_script = f"""
import pandas as pd
import polars as pl
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Create test data
df = pd.DataFrame({{
    'a': np.random.randint(0, 100, 20),
    'b': np.random.randint(0, 100, 20),
    'c': np.random.choice(['x', 'y', 'z'], 20),
    'date': pd.date_range('2024-01-01', periods=20, freq='D'),
}})

# Pandas code
{pandas_code}

# Polars code
df_pl = pl.from_pandas(df)
{polars_code}

# Compare
print("PANDAS_RESULT:", result.to_dict() if hasattr(result, 'to_dict') else str(result))
print("POLARS_RESULT:", result_pl.to_dict() if hasattr(result_pl, 'to_dict') else str(result_pl))
"""
            script_path = Path(tmpdir) / "test.py"
            script_path.write_text(test_script)

            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                return False

            # Parse outputs
            stdout = result.stdout
            pandas_out = None
            polars_out = None
            for line in stdout.split('\n'):
                if line.startswith("PANDAS_RESULT:"):
                    pandas_out = line.replace("PANDAS_RESULT:", "").strip()
                elif line.startswith("POLARS_RESULT:"):
                    polars_out = line.replace("POLARS_RESULT:", "").strip()

            return pandas_out == polars_out

    except Exception as e:
        logger.debug(f"Runtime check failed: {e}")
        return None


# ──────────────────────────────────────────────────────────────
# LLM-as-Judge (Semantic Correctness)
# ──────────────────────────────────────────────────────────────

SEMANTIC_JUDGE_PROMPT = """You are an expert Python developer. Evaluate if the PREDICTED Polars code is semantically equivalent to the EXPECTED Polars code for the given pandas code.

PANDAS CODE:
```python
{pandas_code}
```

EXPECTED POLARS:
```python
{expected_polars}
```

PREDICTED POLARS:
```python
{predicted_polars}
```

Are they semantically equivalent? That is, would they produce the same output for the same input?
Consider: logic, column names, data types, edge cases, Polars idioms.
Minor syntactic differences (spacing, variable names, chaining style) are OK if logic is identical.

Answer with ONLY: YES or NO
"""


def check_semantic_correct(pandas_code: str, expected: str, predicted: str, judge_model: str = "gpt-4o") -> Optional[bool]:
    """Use LLM to judge semantic equivalence."""
    try:
        from openai import OpenAI
        client = OpenAI()

        prompt = SEMANTIC_JUDGE_PROMPT.format(
            pandas_code=pandas_code,
            expected_polars=expected,
            predicted_polars=predicted,
        )

        response = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )

        answer = response.choices[0].message.content.strip().upper()
        return answer == "YES"

    except Exception as e:
        logger.debug(f"Semantic judge failed: {e}")
        return None


# ──────────────────────────────────────────────────────────────
# Evaluation Loop
# ──────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    tokenizer,
    test_data: List[Dict],
    generation_config: Dict,
    use_semantic_judge: bool = True,
    use_runtime_check: bool = False,
) -> List[EvalResult]:
    """Run evaluation on test set."""
    results = []

    for item in tqdm(test_data, desc="Evaluating"):
        pandas_code = item["pandas"]
        expected_polars = item["polars"]

        # Format prompt
        prompt = format_prompt(pandas_code)

        # Generate
        generated = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=generation_config.get("max_new_tokens", 512),
            temperature=generation_config.get("temperature", 0.1),
        )

        # Extract code
        generated_code = extract_code(generated)

        # Compute metrics
        codebleu = compute_codebleu(generated_code, expected_polars)
        exact_match = compute_exact_match(generated_code, expected_polars)
        norm_exact_match = compute_normalized_exact_match(generated_code, expected_polars)
        syntax_valid = check_syntax_valid(generated_code)

        # Semantic judge
        semantic_correct = None
        if use_semantic_judge:
            semantic_correct = check_semantic_correct(pandas_code, expected_polars, generated_code)

        # Runtime check
        runtime_correct = None
        if use_runtime_check:
            runtime_correct = check_runtime_correct(pandas_code, generated_code)

        results.append(EvalResult(
            pandas_code=pandas_code,
            expected_polars=expected_polars,
            generated_polars=generated_code,
            codebleu=codebleu,
            exact_match=exact_match,
            normalized_exact_match=norm_exact_match,
            semantic_correct=semantic_correct,
            syntax_valid=syntax_valid,
            runtime_correct=runtime_correct,
        ))

    return results


def aggregate_results(results: List[EvalResult]) -> AggregateMetrics:
    """Compute aggregate metrics."""
    n = len(results)
    return AggregateMetrics(
        n_samples=n,
        codebleu_mean=sum(r.codebleu for r in results) / n,
        codebleu_std=(sum((r.codebleu - sum(r.codebleu for r in results)/n)**2 for r in results) / n)**0.5,
        exact_match_rate=sum(r.exact_match for r in results) / n,
        normalized_exact_match_rate=sum(r.normalized_exact_match for r in results) / n,
        semantic_correct_rate=(
            sum(1 for r in results if r.semantic_correct) / sum(1 for r in results if r.semantic_correct is not None)
            if any(r.semantic_correct is not None for r in results) else None
        ),
        syntax_valid_rate=sum(1 for r in results if r.syntax_valid) / n,
        runtime_correct_rate=(
            sum(1 for r in results if r.runtime_correct) / sum(1 for r in results if r.runtime_correct is not None)
            if any(r.runtime_correct is not None for r in results) else None
        ),
    )


# ──────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────

def generate_report(results: List[EvalResult], metrics: AggregateMetrics, output_path: str):
    """Generate markdown evaluation report."""
    lines = [
        "# Evaluation Report: Pandas → Polars Fine-tune",
        "",
        "## Aggregate Metrics",
        "",
        f"- **Samples evaluated**: {metrics.n_samples}",
        f"- **CodeBLEU**: {metrics.codebleu_mean:.4f} (±{metrics.codebleu_std:.4f})",
        f"- **Exact Match**: {metrics.exact_match_rate:.2%}",
        f"- **Normalized Exact Match**: {metrics.normalized_exact_match_rate:.2%}",
        f"- **Syntax Valid**: {metrics.syntax_valid_rate:.2%}",
    ]

    if metrics.semantic_correct_rate is not None:
        lines.append(f"- **Semantic Correct (GPT-4o judge)**: {metrics.semantic_correct_rate:.2%}")

    if metrics.runtime_correct_rate is not None:
        lines.append(f"- **Runtime Correct**: {metrics.runtime_correct_rate:.2%}")

    lines.extend([
        "",
        "## Failure Analysis",
        "",
        "### Syntax Errors",
        "",
    ])

    syntax_errors = [r for r in results if not r.syntax_valid]
    for r in syntax_errors[:5]:
        lines.append(f"- **Pandas**: `{r.pandas_code[:80]}...`")
        lines.append(f"  **Generated**: `{r.generated_polars[:100]}...`")
        lines.append("")

    lines.extend([
        "### Low CodeBLEU (< 0.5)",
        "",
    ])

    low_bleu = sorted([r for r in results if r.codebleu < 0.5], key=lambda x: x.codebleu)
    for r in low_bleu[:5]:
        lines.append(f"- **CodeBLEU**: {r.codebleu:.3f}")
        lines.append(f"  **Pandas**: `{r.pandas_code[:80]}...`")
        lines.append(f"  **Expected**: `{r.expected_polars[:100]}...`")
        lines.append(f"  **Generated**: `{r.generated_polars[:100]}...`")
        lines.append("")

    lines.extend([
        "## Sample Predictions",
        "",
    ])

    for r in results[:10]:
        lines.append(f"### Pandas: `{r.pandas_code[:100]}...`")
        lines.append(f"**Expected**: `{r.expected_polars[:150]}...`")
        lines.append(f"**Generated**: `{r.generated_polars[:150]}...`")
        lines.append(f"**CodeBLEU**: {r.codebleu:.3f} | **Exact**: {r.exact_match:.0f} | **Syntax**: {'✓' if r.syntax_valid else '✗'}")
        if r.semantic_correct is not None:
            lines.append(f"**Semantic**: {'✓' if r.semantic_correct else '✗'}")
        lines.append("")

    Path(output_path).write_text('\n'.join(lines), encoding="utf-8")
    logger.success(f"Report saved to {output_path}")


def save_results_json(results: List[EvalResult], output_path: str):
    """Save detailed results as JSON."""
    data = [asdict(r) for r in results]
    Path(output_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.success(f"Detailed results saved to {output_path}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model")
    parser.add_argument("--model-path", required=True, help="Path to LoRA adapter")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--test-data", default="eval/datasets/test_set.jsonl")
    parser.add_argument("--output-dir", default="eval/results")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-semantic-judge", action="store_true")
    parser.add_argument("--runtime-check", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Load test data
    test_data = []
    with open(args.test_data, encoding="utf-8") as f:
        for line in f:
            test_data.append(json.loads(line))

    if args.max_samples:
        test_data = test_data[:args.max_samples]

    logger.info(f"Loaded {len(test_data)} test samples")

    # Load model
    model, tokenizer = load_model(args.base_model, args.model_path, args.device)

    # Generation config
    gen_config = {
        "max_new_tokens": 512,
        "temperature": 0.1,
    }

    # Evaluate
    results = evaluate_model(
        model,
        tokenizer,
        test_data,
        gen_config,
        use_semantic_judge=not args.no_semantic_judge,
        use_runtime_check=args.runtime_check,
    )

    # Aggregate
    metrics = aggregate_results(results)

    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Samples: {metrics.n_samples}")
    print(f"CodeBLEU: {metrics.codebleu_mean:.4f} (±{metrics.codebleu_std:.4f})")
    print(f"Exact Match: {metrics.exact_match_rate:.2%}")
    print(f"Norm Exact Match: {metrics.normalized_exact_match_rate:.2%}")
    print(f"Syntax Valid: {metrics.syntax_valid_rate:.2%}")
    if metrics.semantic_correct_rate is not None:
        print(f"Semantic Correct: {metrics.semantic_correct_rate:.2%}")
    if metrics.runtime_correct_rate is not None:
        print(f"Runtime Correct: {metrics.runtime_correct_rate:.2%}")

    # Save outputs
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generate_report(results, metrics, str(output_dir / "results.md"))
    save_results_json(results, str(output_dir / "results.json"))

    # Save metrics summary
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")

    logger.success("Evaluation complete!")


if __name__ == "__main__":
    main()