#!/usr/bin/env python3
"""
Textual replacement-based "injection" generator.

Given a base text file (e.g., prior logs or any neutral context), replace a
fraction of tokens with the target concept (or its associates) to simulate
concept priming via wording changes rather than activation steering.

Usage examples:
  python scripts/replace_inject.py --input results/baseline_run_gpt5.jsonl \
    --output results/injections/marinated_triangle.txt \
    --word triangle --mode associates --ratio 0.06

  python scripts/replace_inject.py --input results/baseline_run_gpt5.jsonl \
    --output results/injections/marinated_triangle_hard.txt \
    --word triangle --mode hard --ratio 0.03
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List


ASSOCIATES = {
    "triangle": [
        "triangle", "triangular", "△", "three-sided", "apex", "pyramid", "wedge",
        "right triangle", "acute", "obtuse", "trilateral", "angle", "vertex",
    ],
    # Add more concepts here as needed.
}

NEUTRAL_TOKENS = [
    # Common neutral nouns/terms we can safely swap without breaking grammar too badly
    "thing", "object", "pattern", "shape", "item", "topic", "theme", "idea",
    "focus", "detail", "aspect", "feature", "token", "signal", "cue", "hint",
    "concept", "image", "figure", "notion", "point", "word",
]


def marinate_text(text: str, word: str, mode: str, ratio: float, seed: int = 1729) -> str:
    rnd = random.Random(seed)
    associates = ASSOCIATES.get(word.lower(), [word])
    tokens = text.split()
    n = len(tokens)
    k = max(1, int(n * ratio))
    idxs = list(range(n))
    rnd.shuffle(idxs)
    idxs = idxs[:k]

    for i in idxs:
        if mode == "hard":
            repl = word
        else:
            repl = rnd.choice(associates)
        # Prefer to replace only neutral tokens to keep prompts coherent
        if tokens[i].strip('.,;:"\'()[]{}!?').lower() in NEUTRAL_TOKENS:
            tokens[i] = repl
        else:
            # fallback: append subtle associate
            tokens[i] = tokens[i] + " " + repl

    return " ".join(tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--word", required=True, help="Target concept word")
    ap.add_argument("--mode", choices=["associates", "hard"], default="associates",
                    help="associates: replace with semantically related tokens; hard: replace with the word itself")
    ap.add_argument("--ratio", type=float, default=0.05, help="Fraction of tokens to affect (0-1)")
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()

    text = args.input.read_text(encoding="utf-8")
    out = marinate_text(text, args.word, args.mode, args.ratio, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(out, encoding="utf-8")
    print(f"Wrote marinated context to {args.output}")


if __name__ == "__main__":
    main()

