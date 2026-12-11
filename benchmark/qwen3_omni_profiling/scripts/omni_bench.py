"""Closed-loop concurrency sweep for Qwen3-Omni across engines, built on the repo harness.

It reuses benchmark.runner's closed-loop driver (Benchmark._run_concurrent_closed_loop),
benchmark.request's RequestInput / RequestMetrics / SSE parsing and the Qwen3Omni model
metadata, and adds what the repo harness lacks for this campaign:

- one OpenAI chat adapter (OmniChat) that sends the same body to every engine: the system
  prompt from benchmark.base.Qwen3Omni, an image data URL plus the question as content
  parts, greedy Thinker sampling and a fixed max_tokens. Per engine only the audio format
  name and the modalities field differ, as each server's API requires.
- audio chunks decoded to PCM16 whatever container the engine streams (WAV or raw PCM),
  so audio seconds come from samples, not from a byte count.
- a warmup drawn from images the measured requests do not use, and a fresh slice of
  images per point, so no measured request hits a prefix or encoder cache filled by an
  earlier request of the same server.
- one JSONL line per request, and the saved text and FLAC audio for the quality checks.
- a textonly workload: the text workload's questions without their images, to separate
  the image path from the rest of a request.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np

from benchmark.base import ModelType, RequestType, Status
from benchmark.request import (
    InferenceSystem,
    RequestInput,
    RequestMetrics,
    _build_openai_user_message,
    _parse_sse_chunk,
)
from benchmark.runner import Benchmark

PCM_RATE = 24000

# Per-engine request differences, all forced by the servers' APIs:
#  audio_format: the streaming audio container name each server accepts for raw PCM16
#  modalities: plain vLLM and SGLang have no talker and take no modalities field
ENGINES = {
    "mstar": {"audio_format": "pcm16", "modalities": True},
    "vllm-omni": {"audio_format": "pcm16", "modalities": True},
    "sglang-omni": {"audio_format": "pcm", "modalities": True},
    "vllm": {"audio_format": None, "modalities": False},
    "sglang": {"audio_format": None, "modalities": False},
}


def pcm16_from_chunk(data: bytes) -> tuple[bytes, int]:
    """Raw PCM16 mono bytes and sample rate of one streamed audio chunk."""
    if data[:4] != b"RIFF":
        return data, PCM_RATE
    pos, fmt, rate, channels, bits, payload = 12, 1, PCM_RATE, 1, 16, b""
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt, channels, rate = struct.unpack("<HHI", body[:8])
            bits = struct.unpack("<H", body[14:16])[0]
        elif cid == b"data":
            # streamed WAV chunks may carry a placeholder size; take the rest
            payload = data[pos + 8 :] if size in (0, 0xFFFFFFFF) or pos + 8 + size > len(data) else body
            break
        pos += 8 + size + (size & 1)
    if fmt == 3 and bits == 32:
        arr = np.frombuffer(payload, dtype=np.float32)
    else:
        arr = np.frombuffer(payload[: len(payload) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return pcm, rate


class OmniChat(InferenceSystem):
    """OpenAI /v1/chat/completions client for M*, vLLM-Omni, SGLang-Omni, vLLM and SGLang."""

    def __init__(self, engine: str, workload: str, max_tokens: int, model_name: str):
        self.profile = ENGINES[engine]
        self.workload = workload
        self.max_tokens = max_tokens
        self.model_name = model_name
        self.rates: set[int] = set()

    def payload(self, req_input: RequestInput, model) -> dict:
        # the system text from benchmark.base.Qwen3Omni, sent as a plain string, which every
        # engine's chat template takes
        system = {"role": "system", "content": model.get_openai_system_message()["content"][0]["text"]}
        if self.workload == "textonly":
            user = {"role": "user", "content": req_input.prompt}
        else:
            user = _build_openai_user_message(req_input.prompt, "image", req_input)
        body = {
            "model": self.model_name,
            "messages": [system, user],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.workload == "speech":
            body["modalities"] = ["text", "audio"]
            body["audio"] = {"format": self.profile["audio_format"]}
        else:
            body["ignore_eos"] = True
            if self.profile["modalities"]:
                body["modalities"] = ["text"]
        return body

    async def send_request(self, session, req_input, base_url, request_id, model, additional_model_kwargs={}):
        expected = ["text", "audio"] if self.workload == "speech" else ["text"]
        m = RequestMetrics(request_id=request_id, type=req_input.req_type, expected_output_modalities=expected)
        m.finish_reason = None
        m.usage_tokens = 0
        body = self.payload(req_input, model)
        try:
            m.start_time = time.monotonic()
            async with session.post(
                f"{base_url}/v1/chat/completions", json=body, read_bufsize=2**24,
                timeout=aiohttp.ClientTimeout(total=None, sock_read=900),
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
                buf = b""
                async for raw in resp.content.iter_any():
                    buf += raw
                    while b"\n\n" in buf:
                        msg, buf = buf.split(b"\n\n", 1)
                        for line in msg.split(b"\n"):
                            chunk = _parse_sse_chunk(line)
                            if chunk is None or chunk.get("_done"):
                                continue
                            self._record(chunk, m)
                for line in buf.split(b"\n"):
                    chunk = _parse_sse_chunk(line)
                    if chunk is not None and not chunk.get("_done"):
                        self._record(chunk, m)
        except Exception as e:  # noqa: BLE001 - every failure is data
            m.record_error(f"{type(e).__name__}: {e}")
        else:
            if m.error is None:
                m.record_completion()
        return m

    def _record(self, chunk: dict, m: RequestMetrics) -> None:
        now = time.monotonic()
        if "error" in chunk and not chunk.get("choices"):
            err = chunk["error"]
            m.record_error(f"in-band error: {json.dumps(err)[:500]}")
            return
        usage = chunk.get("usage")
        if usage:
            if usage.get("completion_tokens"):
                m.usage_tokens = usage["completion_tokens"]
            if usage.get("prompt_tokens") is not None:
                m.input_tokens = usage["prompt_tokens"]
        top_modality = chunk.get("modality")
        for choice in chunk.get("choices") or []:
            if choice.get("finish_reason"):
                m.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            content = delta.get("content")
            audio = delta.get("audio") if isinstance(delta.get("audio"), dict) else None
            if content and top_modality == "audio":
                self._audio(base64.b64decode(content), m, now)
            elif content:
                m.record_output_chunk("text", base64.b64encode(content.encode()).decode(), arrival_time=now)
            if audio and audio.get("data"):
                self._audio(base64.b64decode(audio["data"]), m, now)

    def _audio(self, data: bytes, m: RequestMetrics, now: float) -> None:
        pcm, rate = pcm16_from_chunk(data)
        self.rates.add(rate)
        if rate != PCM_RATE:
            m.record_error(f"unexpected audio sample rate {rate}")
            return
        if pcm:
            m.record_output_chunk("audio", base64.b64encode(pcm).decode(), arrival_time=now)


def load_manifest(path: str, pool: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    return [r for r in rows if r["pool"] == pool]


def make_inputs(rows: list[dict], data_dir: str) -> list[RequestInput]:
    return [RequestInput(req_type=RequestType.I2S, prompt=r["prompt"], image_path=os.path.join(data_dir, r["image"])) for r in rows]


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def write_flac(pcm: bytes, path: str) -> None:
    import soundfile as sf

    sf.write(path, np.frombuffer(pcm, dtype=np.int16), PCM_RATE, format="FLAC")


async def run_point(args, client: OmniChat, model, rows: list[dict], concurrency: int, offset: int) -> dict:
    n = max(args.min_requests, 4 * concurrency)
    n_warm = max(concurrency, args.min_warmup)
    measured_rows = rows[offset : offset + n]
    warm_rows = rows[offset + n : offset + n + n_warm]
    if len(measured_rows) < n or len(warm_rows) < n_warm:
        raise SystemExit(f"manifest pool too small: need {offset + n + n_warm} rows, have {len(rows)}")
    measured, warm = make_inputs(measured_rows, args.data_dir), make_inputs(warm_rows, args.data_dir)
    shim = SimpleNamespace(
        config=SimpleNamespace(max_concurrency=concurrency, url=args.url, model=model),
        inference_system=client,
    )
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_read=900),
        connector=aiohttp.TCPConnector(limit=0),
        read_bufsize=5 * 2**20,
    ) as session:
        warm_metrics = await Benchmark._run_concurrent_closed_loop(shim, session, warm)
        t0 = time.monotonic()
        wall_start = time.time()
        metrics = await Benchmark._run_concurrent_closed_loop(shim, session, measured)
        wall = time.monotonic() - t0
    return {"metrics": metrics, "warm_errors": sum(1 for x in warm_metrics if x.error), "wall": wall,
            "wall_start_unix": wall_start, "rows": measured_rows, "n": n, "n_warm": n_warm}


def summarize(args, res: dict, tok) -> tuple[dict, list[dict]]:
    lines, ok = [], []
    out_dir = Path(args.out_dir)
    audio_dir = Path(args.audio_dir) if args.audio_dir else None
    for m, row in zip(res["metrics"], res["rows"], strict=True):
        text = b"".join(m._text_chunks).decode("utf-8", errors="replace")
        pcm = m._audio_pcm.getvalue()
        retok = len(tok.encode(text, add_special_tokens=False)) if tok is not None and text else 0
        tokens = m.usage_tokens or m.output_text_tokens
        ttft = m.ttft.get("text")
        e2e = m.e2e_latency
        line = {
            "request": m.request_id, "manifest_index": row["index"], "image": row["image"], "prompt": row["prompt"],
            "start_s": (m.start_time - res["metrics"][0].start_time) if m.start_time and res["metrics"][0].start_time else None,
            "ok": m.error is None and m.status == Status.SUCCESS,
            "error": m.error, "finish_reason": m.finish_reason,
            "ttft_s": ttft, "ttfa_s": m.ttft.get("audio"), "e2e_s": e2e,
            "output_tokens": tokens, "usage_tokens": m.usage_tokens, "text_chunks": m.response_chunks.get("text", 0),
            "retokenized_tokens": retok, "prompt_tokens": m.input_tokens,
            "tpot_s": ((e2e - ttft) / (tokens - 1)) if (ttft is not None and e2e and tokens and tokens > 1) else None,
            "audio_s": len(pcm) / (2 * PCM_RATE), "audio_chunks": m.response_chunks.get("audio", 0),
            "rtf": (e2e / (len(pcm) / (2 * PCM_RATE))) if pcm and e2e else None,
            "streaming_viability": m.streaming_viability,
            "max_audio_gap_s": max(m.chunk_gaps.get("audio", [0.0]) or [0.0]),
            "text": text,
        }
        if pcm and audio_dir is not None:
            audio_dir.mkdir(parents=True, exist_ok=True)
            p = audio_dir / f"req_{m.request_id}.flac"
            write_flac(pcm, str(p))
            line["audio_file"] = str(p)  # local during the job; kept afterwards in r<R>_audio.tar
            line["audio_member"] = f"r{args.repeat}_audio.tar:req_{m.request_id}.flac"
        lines.append(line)
        if line["ok"]:
            ok.append(line)
    gpus = args.gpus
    wall = res["wall"]
    summ = {
        "engine": args.engine, "arm": args.arm, "layout": args.layout, "gpus": gpus, "workload": args.workload,
        "concurrency": args.concurrency_now, "repeat": args.repeat, "requests": len(lines), "ok": len(ok),
        "errors": len(lines) - len(ok), "warmup_requests": res["n_warm"], "warmup_errors": res["warm_errors"],
        "wall_s": wall, "wall_start_unix": res["wall_start_unix"],
        "audio_rates_seen": sorted(client_rates),
    }
    ttft = [x["ttft_s"] for x in ok if x["ttft_s"] is not None]
    e2e = [x["e2e_s"] for x in ok if x["e2e_s"] is not None]
    toks = [x["output_tokens"] for x in ok]
    for name, vals in (("ttft_s", ttft), ("e2e_s", e2e), ("output_tokens", toks)):
        summ[f"{name}_p50"], summ[f"{name}_p90"], summ[f"{name}_mean"] = pct(vals, 50), pct(vals, 90), (statistics.mean(vals) if vals else None)
    if args.workload == "speech":
        ttfa = [x["ttfa_s"] for x in ok if x["ttfa_s"] is not None]
        audio = [x["audio_s"] for x in ok]
        rtf = [x["rtf"] for x in ok if x["rtf"] is not None]
        sv = [x["streaming_viability"] for x in ok if x["streaming_viability"] is not None]
        summ.update({
            "audio_s_total": sum(audio), "audio_s_per_s": sum(audio) / wall if wall else None,
            "audio_s_per_s_per_gpu": sum(audio) / wall / gpus if wall else None,
            "ttfa_s_p50": pct(ttfa, 50), "ttfa_s_p90": pct(ttfa, 90), "ttfa_s_mean": statistics.mean(ttfa) if ttfa else None,
            "inv_ttfa_p50": (1.0 / pct(ttfa, 50)) if ttfa else None,
            "audio_s_p50": pct(audio, 50), "audio_s_p90": pct(audio, 90), "audio_s_mean": statistics.mean(audio) if audio else None,
            "rtf_p50": pct(rtf, 50), "rtf_p90": pct(rtf, 90),
            "streaming_viability_p50": pct(sv, 50), "streaming_viability_mean": statistics.mean(sv) if sv else None,
        })
    else:
        tpot = [x["tpot_s"] for x in ok if x["tpot_s"] is not None]
        summ.update({
            "output_tokens_total": sum(toks), "tok_per_s": sum(toks) / wall if wall else None,
            "tok_per_s_per_gpu": sum(toks) / wall / gpus if wall else None,
            "tpot_s_p50": pct(tpot, 50), "tpot_s_p90": pct(tpot, 90),
            "tok_per_s_per_user": (1.0 / pct(tpot, 50)) if tpot else None,
            "exact_length_fraction": (sum(1 for t in toks if t == args.max_tokens) / len(toks)) if toks else None,
        })
    return summ, lines


client_rates: set[int] = set()


async def main_async(args) -> int:
    global client_rates
    model = ModelType.QWEN3OMNI.inst()
    tok = model.get_tokenizer()
    client = OmniChat(args.engine, args.workload, args.max_tokens, args.model_name)
    client_rates = client.rates
    rows = load_manifest(args.manifest, args.pool)
    offset = 0
    stop_reason = None
    for c in args.concurrency:
        args.concurrency_now = c
        point_dir = Path(args.raw_root) / args.engine / args.arm / args.layout_dir / args.workload / f"c{c}"
        point_dir.mkdir(parents=True, exist_ok=True)
        args.out_dir = str(point_dir)
        args.audio_dir = (os.path.join(args.audio_root, args.engine, args.arm, args.layout_dir, f"c{c}", f"r{args.repeat}")
                          if args.workload == "speech" else None)
        print(f"[{time.strftime('%H:%M:%S')}] {args.engine} {args.arm} {args.layout_dir} {args.workload} c={c} r={args.repeat} offset={offset}", flush=True)
        res = await run_point(args, client, model, rows, c, offset)
        offset += res["n"] + res["n_warm"]
        summ, lines = summarize(args, res, tok)
        with open(point_dir / f"r{args.repeat}.jsonl", "w") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        with open(point_dir / f"r{args.repeat}.summary.json", "w") as f:
            json.dump(summ, f, indent=1)
        keys = ["ok", "errors", "wall_s", "ttft_s_p50", "ttfa_s_p50", "audio_s_per_s_per_gpu", "tok_per_s_per_gpu", "tok_per_s_per_user", "output_tokens_p50", "audio_s_p50", "exact_length_fraction"]
        print("   " + " ".join(f"{k}={summ[k]:.4g}" if isinstance(summ.get(k), float) else f"{k}={summ.get(k)}" for k in keys if k in summ), flush=True)
        if summ["errors"] > 0:
            errs = sorted({x["error"][:300] for x in lines if x["error"]})
            print(f"   errors: {errs[:5]}", flush=True)
        if summ["errors"] > 0.1 * summ["requests"]:
            stop_reason = f"c={c}: {summ['errors']}/{summ['requests']} requests failed; higher concurrency not run"
            break
    if stop_reason:
        print("SWEEP_STOPPED " + stop_reason, flush=True)
        return 3
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=sorted(ENGINES))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--layout", required=True, help="human-readable layout, e.g. '2 GPU'")
    ap.add_argument("--layout-dir", required=True, help="raw/ subdirectory name, e.g. 2gpu")
    ap.add_argument("--gpus", type=int, required=True, help="every GPU the deployment holds")
    ap.add_argument("--workload", required=True, choices=["speech", "text", "textonly"])
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model-name", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pool", default=None)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--min-requests", type=int, default=64)
    ap.add_argument("--min-warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    args.pool = args.pool or ("text" if args.workload == "textonly" else args.workload)
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
