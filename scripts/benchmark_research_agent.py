"""Benchmark LOCAL research chat: deterministic lookups and optional real Ollama.

Measures end-to-end elapsed time, LLM stage time, retrieval time and tool calls.
No private CSV data or chat transcripts are written to disk. Only contact a
loopback FastAPI server to avoid accidental upload to a remote endpoint.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from urllib.parse import urlparse

import requests

QUESTIONS = (
    "Compare 1-day DO-history and state climatology held-out Brier scores; use actual file results.",
    "Compare the available Markov bootstrap block schemes for Normal-to-Severe 7-day risk.",
    "What do the episode warning results say about 1-day versus 3-day alert burden at 5:1?",
)
OPTIONAL_LLM_QUESTION = (
    "Explain conceptually how stratification can affect dissolved oxygen. "
    "Do not report dataset-specific numbers."
)


def benchmark(url: str, question: str) -> dict:
    started = time.perf_counter()
    tools, timings, errors, n_chars = [], [], [], 0
    grounding = None
    with requests.post(url.rstrip("/") + "/api/chat",
                       json={"research_only": True, "question": question},
                       timeout=(10, 240), stream=True) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "tool" in event:
                tools.append(event["tool"])
            if "grounding" in event:
                grounding = event["grounding"]
            if "timing" in event:
                timings.append(event["timing"])
            if "error" in event:
                errors.append(event["error"])
            if "token" in event:
                n_chars += len(str(event["token"]))
    return {
        "elapsed_s": round(time.perf_counter() - started, 3),
        "tool_calls": len(tools),
        "route": (grounding or {}).get("route", "unknown"),
        "grounding_status": (grounding or {}).get("status", "unknown"),
        "llm_rounds": sum(t.get("phase") == "model" for t in timings),
        "llm_wall_s": round(sum(t.get("wall_ms", 0) for t in timings
                                if t.get("phase") == "model") / 1000, 3),
        "tool_wall_s": round(sum(t.get("wall_ms", 0) for t in timings
                                 if t.get("phase") == "tool") / 1000, 3),
        "prompt_eval_tokens": sum(t.get("prompt_eval_count", 0) for t in timings),
        "generated_tokens": sum(t.get("eval_count", 0) for t in timings),
        "answer_chars": n_chars,
        "errors": errors,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--include-llm", action="store_true",
                        help="Also benchmark one open-ended, CPU-dependent Ollama question")
    args = parser.parse_args(argv)
    host = urlparse(args.api_url).hostname
    if host not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Benchmarks must target a local loopback FastAPI server")
    if not 1 <= args.repeat <= 20:
        parser.error("--repeat must be between 1 and 20")
    results = []
    questions = QUESTIONS + ((OPTIONAL_LLM_QUESTION,) if args.include_llm else ())
    for repetition in range(args.repeat):
        for index, question in enumerate(questions, 1):
            try:
                record = benchmark(args.api_url, question)
            except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
                record = {"errors": [str(exc)]}
            record.update(question_index=index, repetition=repetition + 1)
            results.append(record)
            print(json.dumps(record))
    durations = [r["elapsed_s"] for r in results if "elapsed_s" in r]
    summary = {
        "completed": len(durations), "attempted": len(results),
        "median_elapsed_s": round(statistics.median(durations), 3) if durations else None,
        "mean_elapsed_s": round(statistics.mean(durations), 3) if durations else None,
        "total_errors": sum(bool(r.get("errors")) for r in results),
        "direct_queries": sum(r.get("route") == "deterministic" for r in results),
        "ollama_queries": sum(r.get("route") == "ollama" for r in results),
        "note": "The three default prompts exercise the direct lookup route. "
                "Use --include-llm to measure CPU-bound open-ended synthesis separately. "
                "This benchmark is not an answer accuracy or scientific validation test.",
    }
    print(json.dumps({"summary": summary}))
    return 1 if summary["total_errors"] or summary["completed"] != len(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
