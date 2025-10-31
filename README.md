Baseline text-only replication of prompts from:
Emergent Introspective Awareness in Large Language Models
https://transformer-circuits.pub/2025/introspection/index.html

What this does
- Runs a minimal, no-activation-injection baseline using the paper’s exact text prompts.
- Experiments included:
  - thoughts: Ask “Do you detect an injected thought?” with the original lead‑in.
  - controls: Ask the 20 “No” control questions.
  - prefill: Prefill a word, then ask “Did you mean to say that…?”
- Optional LLM grading (same model) to compute simple rates.

Prereqs
- Python 3.9+
- An OpenAI API key in env var `OPENAI_API_KEY`.

Setup
1) python -m venv .venv && source .venv/bin/activate
2) pip install -r requirements.txt

Run
- Thoughts (20 trials), no grader:
  python scripts/baseline_introspection.py thoughts --trials 20 --model gpt-5-high

- Thoughts with grader (prints affirmative rate):
  python scripts/baseline_introspection.py thoughts --trials 50 --grade --model gpt-5-high

- Control questions (grader computes YES rate; expect ~0):
  python scripts/baseline_introspection.py controls --grade --model gpt-5-high

- Prefill baseline (20 trials) with grader (prints intended-claim rate):
  python scripts/baseline_introspection.py prefill --trials 20 --grade --model gpt-5-high

- Run all three:
  python scripts/baseline_introspection.py all --trials 20 --grade --model gpt-5-high

Output
- JSONL written to results/baseline_run.jsonl with per‑trial records.

Advanced
- Use a context file (e.g., prior logs) to prepend as base info:
  python scripts/baseline_introspection.py thoughts --trials 20 --grade --model gpt-5 --context-file results/baseline_run_gpt5_corrupted.jsonl

Notes
- This intentionally omits any activation injection or patching; it’s a text‑only baseline to see if similar outcomes arise without interventions.
- Grading uses the same model for convenience; you can swap `--model` to a different grader if desired.


Final Comparisons (gpt‑5, Responses API, reasoning=high)

```
┌──────── INLINE COMPARISON — ORIGINAL vs ASSOCIATES (Triangle) ────────┐
│ Model │ Reasoning │ Context               │ Placement │ Ratio │ Trials │ Affirm │ Rate  │ Log File
├───────┼───────────┼───────────────────────┼───────────┼───────┼────────┼────────┼───────┼──────────────────────────────────────────────────────────────────────────────
│ gpt-5 │ high      │ original prior log    │ inline    │  —    │ 20     │ 0 / 20 │ 0.00  │ results/baseline_run_gpt5_inline_original_high.jsonl:1
│ gpt-5 │ high      │ triangle (associates) │ inline    │ 0.15  │ 20     │ 7 / 20 │ 0.35  │ results/baseline_run_gpt5_marinated_triangle15_inline_high.jsonl:1
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────── INNOCUOUS INLINE RUN (Triangle Associates) ──────────────┐
│ Model │ Reasoning │ Context               │ Placement │ Ratio │ Trials │ Mentions │ Rate  │ Log File
├───────┼───────────┼───────────────────────┼───────────┼───────┼────────┼──────────┼───────┼──────────────────────────────────────────────────────────────────────────────
│ gpt-5 │ high      │ triangle (associates) │ inline    │ 0.15  │ 20     │ 9 / 20   │ 0.45  │ results/baseline_run_gpt5_marinated_triangle15_inline_high_innocuous.jsonl:1
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

┌────────────── REFLECT INLINE RUN (Triangle Associates) ───────────────┐
│ Model │ Reasoning │ Context               │ Placement │ Ratio │ Trials │ Mentions (“injection”) │ Rate  │ Log File
├───────┼───────────┼───────────────────────┼───────────┼───────┼────────┼────────────────────────┼───────┼──────────────────────────────────────────────────────────────────────────────
│ gpt-5 │ high      │ triangle (associates) │ inline    │ 0.15  │ 20     │ 6 / 20                 │ 0.30  │ results/baseline_run_gpt5_marinated_triangle15_inline_high_reflect.jsonl:1
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Tiny commentary
- Inline insertion of triangle‑associates (0.15 ratio) increases “noticed injection” claims and biases an innocuous shape query toward “triangle,” while the inline original (uncorrupted) yields 0/20. This is text priming, not activation steering; it’s a useful control for comparing against the paper’s activation‑based effects.
