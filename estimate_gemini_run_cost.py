#!/usr/bin/env python3
"""Estimate Gemini text-token cost for MotionFix preprocessing runs.

This estimates text tokens from saved Gemini instruction payload JSON files and
saved prompt JSON outputs. It does not count media/video/image token charges,
because those depend on Gemini's media accounting.

Default tokenizer is a conservative character heuristic: tokens ~= chars / 4.
If tiktoken is installed, --tokenizer tiktoken can be used for a closer count,
though Gemini's tokenizer is not identical.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def heuristic_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 4)))


def tiktoken_tokens(text: str) -> int:
    try:
        import tiktoken  # type: ignore
    except Exception as exc:
        raise SystemExit('tiktoken is not installed; use --tokenizer heuristic') from exc
    enc = tiktoken.get_encoding('cl100k_base')
    return len(enc.encode(text))


def count_tokens(text: str, tokenizer: str) -> int:
    if tokenizer == 'heuristic':
        return heuristic_tokens(text)
    if tokenizer == 'tiktoken':
        return tiktoken_tokens(text)
    raise ValueError(tokenizer)


def read_texts(paths: Iterable[Path]) -> list[str]:
    texts = []
    for path in paths:
        if path.exists() and path.is_file():
            texts.append(path.read_text(encoding='utf-8', errors='ignore'))
    return texts


def cost(tokens: int, dollars_per_million: float) -> float:
    return tokens * dollars_per_million / 1_000_000


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Estimate Gemini text-token usage/cost for a preprocessing run.')
    ap.add_argument('--run-dir', type=Path, help='Completed preprocessing output dir containing gemini_payloads/ and prompts/.')
    ap.add_argument('--batch-size', type=int, default=None, help='Scale estimate to this many pairs. Defaults to actual pair count from --run-dir.')
    ap.add_argument('--input-price', type=float, required=True, help='Input price in dollars per 1M tokens.')
    ap.add_argument('--output-price', type=float, required=True, help='Output price in dollars per 1M tokens.')
    ap.add_argument('--tokenizer', choices=['heuristic', 'tiktoken'], default='heuristic')
    ap.add_argument('--input-glob', default='gemini_payloads/*.json')
    ap.add_argument('--output-glob', default='prompts/*.json')
    ap.add_argument('--manual-input-tokens-per-pair', type=int, default=None, help='Use this instead of reading --run-dir input files.')
    ap.add_argument('--manual-output-tokens-per-pair', type=int, default=None, help='Use this instead of reading --run-dir output files.')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir:
        input_paths = sorted(args.run_dir.glob(args.input_glob))
        output_paths = sorted(args.run_dir.glob(args.output_glob))
        if not input_paths:
            raise SystemExit(f'No input payloads matched {args.run_dir / args.input_glob}')
        actual_pairs = len(input_paths)
        input_tokens = sum(count_tokens(t, args.tokenizer) for t in read_texts(input_paths))
        output_tokens = sum(count_tokens(t, args.tokenizer) for t in read_texts(output_paths)) if output_paths else 0
        input_per_pair = input_tokens / actual_pairs
        output_per_pair = output_tokens / actual_pairs if actual_pairs else 0
    else:
        if args.manual_input_tokens_per_pair is None or args.manual_output_tokens_per_pair is None:
            raise SystemExit('Without --run-dir, provide --manual-input-tokens-per-pair and --manual-output-tokens-per-pair.')
        actual_pairs = args.batch_size or 1
        input_per_pair = float(args.manual_input_tokens_per_pair)
        output_per_pair = float(args.manual_output_tokens_per_pair)
        input_tokens = int(round(input_per_pair * actual_pairs))
        output_tokens = int(round(output_per_pair * actual_pairs))

    target_pairs = args.batch_size or actual_pairs
    scaled_input = int(round(input_per_pair * target_pairs))
    scaled_output = int(round(output_per_pair * target_pairs))
    input_cost = cost(scaled_input, args.input_price)
    output_cost = cost(scaled_output, args.output_price)
    total = input_cost + output_cost

    result = {
        'tokenizer': args.tokenizer,
        'run_dir': str(args.run_dir) if args.run_dir else None,
        'actual_pairs_in_run': actual_pairs,
        'estimated_for_batch_size': target_pairs,
        'input_tokens_per_pair': round(input_per_pair, 2),
        'output_tokens_per_pair': round(output_per_pair, 2),
        'total_input_tokens': scaled_input,
        'total_output_tokens': scaled_output,
        'input_price_per_1m': args.input_price,
        'output_price_per_1m': args.output_price,
        'input_cost_usd': round(input_cost, 6),
        'output_cost_usd': round(output_cost, 6),
        'total_cost_usd': round(total, 6),
        'note': 'Text estimate only; Gemini media/video/image token charges are not included.',
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
