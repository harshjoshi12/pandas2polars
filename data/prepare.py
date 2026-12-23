#!/usr/bin/env python3
"""
Data Preparation for Pandas → Polars Fine-tuning

Downloads, cleans, and formats code translation pairs for training.
Supports multiple sources: synthetic generation, GitHub mining, manual curation.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
import pandas as pd
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────
# Prompt Templates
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
{polars_code}
```<|im_end|>"""

ALPACA_TEMPLATE = """<|im_start|>system
You are an expert Python developer. Convert pandas code to Polars.<|im_end|>
<|im_start|>user
{pandas_code}<|im_end|>
<|im_start|>assistant
{polars_code}<|im_end|>"""

# ──────────────────────────────────────────────────────────────
# Synthetic Data Generation (LLM-based)
# ──────────────────────────────────────────────────────────────

SYNTHETIC_PATTERNS = [
    # (pandas pattern, description)
    ("df.groupby('col').agg({'val': 'sum'})", "groupby aggregation"),
    ("df.pivot_table(index='idx', columns='col', values='val')", "pivot table"),
    ("df.merge(other, on='key', how='left')", "left join"),
    ("df[df['col'] > 5].sort_values('val')", "filter + sort"),
    ("df.apply(lambda x: x['a'] + x['b'], axis=1)", "row-wise apply"),
    ("df['new'] = df['a'] + df['b']", "column arithmetic"),
    ("df.fillna(method='ffill')", "forward fill"),
    ("df.resample('D').mean()", "time resample"),
    ("pd.melt(df, id_vars=['id'], value_vars=['a', 'b'])", "melt/unpivot"),
    ("df.groupby('g')['val'].transform('mean')", "groupby transform"),
    ("df.rolling(7).mean()", "rolling window"),
    ("df.explode('list_col')", "explode lists"),
    ("df.assign(new=lambda x: x.a * 2)", "assign with lambda"),
    ("df.query('col > 5 and col < 10')", "query string"),
    ("df.nlargest(5, 'val')", "top-k rows"),
    ("df.drop_duplicates(subset=['id'])", "drop duplicates"),
    ("df['col'].str.contains('pattern')", "string contains"),
    ("df['date'].dt.year", "datetime accessor"),
    ("df.sample(n=100, random_state=42)", "random sample"),
    ("df.astype({'col': 'int32'})", "type casting"),
]

POLARS_EQUIVALENTS = {
    "groupby aggregation": "df.group_by('col').agg(pl.col('val').sum())",
    "pivot table": "df.pivot(values='val', index='idx', columns='col')",
    "left join": "df.join(other, on='key', how='left')",
    "filter + sort": "df.filter(pl.col('col') > 5).sort('val')",
    "row-wise apply": "df.with_columns((pl.col('a') + pl.col('b')).alias('new'))",
    "column arithmetic": "df.with_columns((pl.col('a') + pl.col('b')).alias('new'))",
    "forward fill": "df.fill_null(strategy='forward')",
    "time resample": "df.group_by_dynamic('date', every='1d').agg(pl.col('val').mean())",
    "melt/unpivot": "df.melt(id_vars=['id'], value_vars=['a', 'b'])",
    "groupby transform": "df.with_columns(pl.col('val').mean().over('g'))",
    "rolling window": "df.sort('date').rolling(index_column='date', period='7d').agg(pl.col('val').mean())",
    "explode lists": "df.explode('list_col')",
    "assign with lambda": "df.with_columns((pl.col('a') * 2).alias('new'))",
    "query string": "df.filter((pl.col('col') > 5) & (pl.col('col') < 10))",
    "top-k rows": "df.top_k(5, by='val')",
    "drop duplicates": "df.unique(subset=['id'])",
    "string contains": "pl.col('col').str.contains('pattern')",
    "datetime accessor": "pl.col('date').dt.year()",
    "random sample": "df.sample(n=100, seed=42)",
    "type casting": "df.with_columns(pl.col('col').cast(pl.Int32))",
}


def generate_synthetic_samples(n: int, seed: int = 42) -> List[Dict]:
    """Generate synthetic pandas→polars pairs using templates with combinatorial variations."""
    random.seed(seed)
    samples = []

    columns_pool = ['col', 'val', 'a', 'b', 'id', 'category', 'date', 'price', 'quantity', 'group']

    # Base patterns with placeholders (using double braces for dicts)
    base_templates = [
        ("df.groupby('{col}').agg({{'val': 'sum'}})", "groupby aggregation", "df.group_by('{col}').agg(pl.col('val').sum())"),
        ("df.pivot_table(index='{idx}', columns='{col}', values='{val}')", "pivot table", "df.pivot(values='{val}', index='{idx}', columns='{col}')"),
        ("df.merge(other, on='{key}', how='left')", "left join", "df.join(other, on='{key}', how='left')"),
        ("df[df['{col}'] > {num}].sort_values('{val}')", "filter + sort", "df.filter(pl.col('{col}') > {num}).sort('{val}')"),
        ("df['{new}'] = df['{a}'] + df['{b}']", "column arithmetic", "df.with_columns((pl.col('{a}') + pl.col('{b}')).alias('{new}'))"),
        ("df.fillna(method='ffill')", "forward fill", "df.fill_null(strategy='forward')"),
        ("pd.melt(df, id_vars=['{id}'], value_vars=['{a}', '{b}'])", "melt/unpivot", "df.melt(id_vars=['{id}'], value_vars=['{a}', '{b}'])"),
        ("df.groupby('{g}')['{val}'].transform('mean')", "groupby transform", "df.with_columns(pl.col('{val}').mean().over('{g}'))"),
        ("df.rolling({num}).mean()", "rolling window", "df.sort('date').rolling(index_column='date', period='{num}d').agg(pl.col('val').mean())"),
        ("df.drop_duplicates(subset=['{id}'])", "drop duplicates", "df.unique(subset=['{id}'])"),
        ("df['{col}'].str.contains('{pat}')", "string contains", "pl.col('{col}').str.contains('{pat}')"),
        ("df['{date}'].dt.year", "datetime accessor", "pl.col('{date}').dt.year()"),
        ("df.sample(n={num}, random_state={seed})", "random sample", "df.sample(n={num}, seed={seed})"),
        ("df.astype({'{col}': 'int32'})", "type casting", "df.with_columns(pl.col('{col}').cast(pl.Int32))"),
        ("df.nlargest({num}, '{val}')", "top-k rows", "df.top_k({num}, by='{val}')"),
        ("df.query('{col} > {num} and {col} < {num2}')", "query string", "df.filter((pl.col('{col}') > {num}) & (pl.col('{col}') < {num2}))"),
    ]

    while len(samples) < n:
        tpl = random.choice(base_templates)
        col = random.choice(columns_pool)
        val = random.choice(columns_pool)
        idx = random.choice(columns_pool)
        key = random.choice(columns_pool)
        a = random.choice(columns_pool)
        b = random.choice(columns_pool)
        g = random.choice(columns_pool)
        date = random.choice(['date', 'timestamp', 'dt'])
        pat = random.choice(['abc', 'test', 'error', 'val'])
        num = random.randint(1, 100)
        num2 = num + random.randint(10, 50)

        try:
            p_code = tpl[0].format(col=col, val=val, idx=idx, key=key, a=a, b=b, new='new_'+col, g=g, date=date, pat=pat, num=num, num2=num2, seed=seed)
            po_code = tpl[2].format(col=col, val=val, idx=idx, key=key, a=a, b=b, new='new_'+col, g=g, date=date, pat=pat, num=num, num2=num2, seed=seed)

            desc = tpl[1]

            # Add minor variations
            variations = [
                p_code,
                f"result = {p_code}",
                f"# {desc}\n{p_code}",
            ]
            p_code_final = random.choice(variations)

            samples.append({
                "pandas": p_code_final.strip(),
                "polars": po_code.strip(),
                "source": "synthetic",
                "pattern": desc,
            })
        except Exception:
            continue

    logger.info(f"Generated {len(samples)} synthetic samples")
    return samples


# ──────────────────────────────────────────────────────────────
# Data Cleaning & Validation
# ──────────────────────────────────────────────────────────────

def clean_code(code: str) -> str:
    """Clean and normalize code snippets."""
    if not code:
        return ""

    # Remove markdown code fences
    code = re.sub(r'^```\w*\n', '', code)
    code = re.sub(r'\n```$', '', code)

    # Normalize whitespace
    lines = [line.rstrip() for line in code.split('\n')]
    # Remove leading/trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    return '\n'.join(lines)


def validate_pair(pandas_code: str, polars_code: str) -> bool:
    """Basic validation of a translation pair."""
    if not pandas_code or not polars_code:
        return False

    # Must contain pandas-like syntax
    pandas_indicators = ['pd.', 'pandas', 'DataFrame', 'groupby', 'merge', 'apply', 'pivot', 'df[', 'df.']
    has_pandas = any(ind in pandas_code for ind in pandas_indicators)

    # Must contain polars-like syntax
    polars_indicators = ['pl.', 'polars', 'LazyFrame', 'col(', 'Expr', 'group_by', 'join', 'df.', '.filter(', '.sort(', '.with_columns(']
    has_polars = any(ind in polars_code for ind in polars_indicators)

    if not has_pandas or not has_polars:
        return False

    # Reasonable length (relaxed for short expressions)
    if len(pandas_code) < 5 or len(polars_code) < 5:
        return False
    if len(pandas_code) > 2000 or len(polars_code) > 2000:
        return False

    return True


def deduplicate_samples(samples: List[Dict]) -> List[Dict]:
    """Remove duplicate or near-duplicate samples."""
    seen = set()
    unique = []
    for s in samples:
        key = (s['pandas'][:100], s['polars'][:100])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    logger.info(f"Deduplicated: {len(samples)} → {len(unique)}")
    return unique


# ──────────────────────────────────────────────────────────────
# Formatting for Training
# ──────────────────────────────────────────────────────────────

def format_sample(pandas_code: str, polars_code: str, template: str = "chat") -> Dict:
    """Format a pair for training."""
    pandas_clean = clean_code(pandas_code)
    polars_clean = clean_code(polars_code)

    if template == "chat":
        text = PANDAS2POLARS_TEMPLATE.format(
            pandas_code=pandas_clean,
            polars_code=polars_clean
        )
    elif template == "alpaca":
        text = ALPACA_TEMPLATE.format(
            pandas_code=pandas_clean,
            polars_code=polars_clean
        )
    else:
        raise ValueError(f"Unknown template: {template}")

    return {
        "text": text,
        "pandas": pandas_clean,
        "polars": polars_clean,
    }


# ──────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────

def prepare_data(
    source: str,
    output_path: str,
    val_split: float = 0.1,
    max_samples: Optional[int] = None,
    template: str = "chat",
    seed: int = 42,
):
    """Main data preparation pipeline."""
    logger.info(f"Preparing data from source: {source}")

    all_samples = []

    if source == "synthetic":
        n = max_samples or 3000
        all_samples = generate_synthetic_samples(n, seed)

    elif source == "github":
        # Placeholder for GitHub mining
        logger.warning("GitHub mining not implemented yet. Use synthetic for now.")
        all_samples = generate_synthetic_samples(max_samples or 3000, seed)

    elif source == "file":
        # Load from existing JSONL
        logger.warning("File loading not implemented yet.")
        all_samples = generate_synthetic_samples(max_samples or 3000, seed)

    else:
        raise ValueError(f"Unknown source: {source}")

    # Validate
    valid_samples = []
    for s in all_samples:
        if validate_pair(s['pandas'], s['polars']):
            valid_samples.append(s)
    logger.info(f"Validated: {len(all_samples)} → {len(valid_samples)}")

    # Deduplicate
    valid_samples = deduplicate_samples(valid_samples)

    # Format for training
    formatted = [format_sample(s['pandas'], s['polars'], template) for s in valid_samples]

    # Shuffle and split
    random.seed(seed)
    random.shuffle(formatted)

    n_val = int(len(formatted) * val_split)
    train_data = formatted[n_val:]
    val_data = formatted[:n_val]

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_file = output_path.with_name("train.jsonl")
    val_file = output_path.with_name("val.jsonl")

    with open(train_file, 'w') as f:
        for item in train_data:
            f.write(json.dumps(item) + '\n')

    with open(val_file, 'w') as f:
        for item in val_data:
            f.write(json.dumps(item) + '\n')

    logger.success(f"Saved {len(train_data)} train + {len(val_data)} val samples to {output_path.parent}")

    # Print samples
    print("\n--- Sample Training Example ---")
    print(train_data[0]['text'][:500] + "...")


def main():
    parser = argparse.ArgumentParser(description="Prepare pandas→polars training data")
    parser.add_argument("--source", choices=["synthetic", "github", "file"], default="synthetic")
    parser.add_argument("--output", default="data/train.jsonl", help="Output path (train.jsonl, val.jsonl created)")
    parser.add_argument("--samples", type=int, default=3000, help="Number of samples to generate")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--template", choices=["chat", "alpaca"], default="chat")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_data(
        source=args.source,
        output_path=args.output,
        val_split=args.val_split,
        max_samples=args.samples,
        template=args.template,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()