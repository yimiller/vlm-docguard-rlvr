"""Async Multimodal vLLM Serving Throughput (QPS) & Streaming TTFT / TPOT Benchmark.

Designed to run on the ModelScope NVIDIA CUDA 24G free instance against `vllm serve`
(comparing BF16 vs. AWQ-INT4 quantized checkpoints).

Usage:
    # Terminal 1: Start vLLM OpenAI-compatible server
    vllm serve outputs/grpo_full_merged --served-model-name docguard-7b --max-model-len 4096 --port 8000

    # Terminal 2: Run concurrency & latency benchmark + save predictions for accuracy check
    python -m docguard.eval.benchmark_vllm \
        --base-url http://127.0.0.1:8000/v1 \
        --model docguard-7b \
        --dataset data/processed/test_eval.jsonl \
        --concurrency 8 \
        --max-samples 200 \
        --save-preds outputs/preds_vllm.jsonl \
        --report-json outputs/vllm_bench.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from docguard.data.prompts import SYSTEM_PROMPT


def _encode_image_data_uri(image_path: str) -> str:
    raw = Path(image_path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    ext = Path(image_path).suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    return f"data:image/{mime};base64,{b64}"


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


async def _send_streaming_request(
    session: Any,
    url: str,
    model: str,
    row: Dict[str, Any],
    sem: asyncio.Semaphore,
    max_tokens: int = 768,
) -> Tuple[str, float, float, int]:
    """Send one streaming multimodal request; return (text, ttft_ms, total_ms, chunk_count)."""
    img_uri = _encode_image_data_uri(row["images"][0])
    user_text = row["messages"][-1]["content"].replace("<image>", "").strip()

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }

    async with sem:
        t0 = time.perf_counter()
        ttft: float | None = None
        chunks: List[str] = []
        async with session.post(url, json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                    delta = event["choices"][0].get("delta", {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
        total_ms = (time.perf_counter() - t0) * 1000.0
        return "".join(chunks), (ttft if ttft is not None else total_ms), total_ms, len(chunks)


async def run_benchmark(
    base_url: str,
    model: str,
    dataset_path: Path,
    concurrency: int,
    max_samples: int,
    save_preds: Path | None,
    report_json: Path,
) -> Dict[str, Any]:
    import aiohttp  # Lazy import so unit tests run without aiohttp installed

    rows: List[Dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= max_samples:
                break

    endpoint = base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(concurrency)

    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warmup 2 requests
        for w_row in rows[: min(2, len(rows))]:
            await _send_streaming_request(session, endpoint, model, w_row, sem)

        wall_t0 = time.perf_counter()
        tasks = [_send_streaming_request(session, endpoint, model, r, sem) for r in rows]
        results = await asyncio.gather(*tasks)
        wall_sec = time.perf_counter() - wall_t0

    texts = [r[0] for r in results]
    ttfts = sorted(r[1] for r in results)
    latencies = sorted(r[2] for r in results)
    tpots = [
        (lat - ttft) / max(1, n_tok - 1)
        for (_, ttft, lat, n_tok) in results
        if n_tok > 1 and lat > ttft
    ]

    if save_preds is not None:
        save_preds.parent.mkdir(parents=True, exist_ok=True)
        with save_preds.open("w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"response": text}, ensure_ascii=False) + "\n")

    metrics = {
        "model": model,
        "concurrency": concurrency,
        "num_requests": len(rows),
        "wall_time_sec": round(wall_sec, 2),
        "qps": round(len(rows) / max(wall_sec, 1e-6), 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 1),
        "e2e_p50_ms": round(_percentile(latencies, 50), 1),
        "e2e_p95_ms": round(_percentile(latencies, 95), 1),
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM multimodal QPS & streaming TTFT.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="docguard-7b")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--save-preds", type=Path, default=Path("outputs/preds_vllm.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("outputs/vllm_bench.json"))
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            model=args.model,
            dataset_path=args.dataset,
            concurrency=args.concurrency,
            max_samples=args.max_samples,
            save_preds=args.save_preds,
            report_json=args.report_json,
        )
    )
    print("[DocGuard vLLM Benchmark]:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
