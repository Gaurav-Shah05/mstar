"""Output checks for the points one job produced, the same for every engine.

Spoken reply: each answer's audio is transcribed by Whisper large-v3-turbo through the repo's
benchmark.tts_wer.transcribe (windowed past 30 s) and scored against the same answer's own text
after Whisper's English normalizer, as benchmark/answer_audio_wer.py does. A point passes when
every successful request returned audio, the median WER is at most 0.2 and at most 10% of the
answers are above 0.5 (the repo's threshold for a garbled answer). These thresholds were fixed
before any engine ran.

Text-only Thinker: a point passes when every successful request returned non-empty text and
exactly --max-tokens output tokens, or fewer with finish_reason stop for an engine that cannot
ignore the end token (SGLang-Omni). The share at exactly --max-tokens is reported as the value.

    python quality.py --points raw/mstar/default/2gpu/speech/c1 ... --repeat 1
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def pct(v, p):
    if not v:
        return None
    v = sorted(v)
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", nargs="+", required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    speech_jobs = []  # (point, lines)
    for p in map(Path, args.points):
        f = p / f"r{args.repeat}.jsonl"
        if not f.exists():
            continue
        lines = [json.loads(x) for x in open(f)]
        if p.parent.name == "speech":
            speech_jobs.append((p, lines))
        else:
            ok = [x for x in lines if x["ok"]]
            exact = sum(1 for x in ok if x["output_tokens"] == args.max_tokens)
            # SGLang-Omni's Qwen3-Omni Thinker takes no ignore_eos, so its requests may end at
            # their own end token: such a request passes when it says so (finish_reason stop)
            natural = sum(1 for x in ok if x["finish_reason"] == "stop" and 0 < x["output_tokens"] < args.max_tokens)
            empty = sum(1 for x in ok if not x["text"].strip())
            q = {
                "metric": "non-empty text, ending at exactly max_tokens or at the model's end token",
                "requests_ok": len(ok), "exact_length": exact, "natural_stop": natural, "empty_text": empty,
                "value": exact / len(ok) if ok else 0.0,
                "output_tokens_mean": (sum(x["output_tokens"] for x in ok) / len(ok)) if ok else None,
                "passed": bool(ok) and exact + natural == len(ok) and empty == 0,
            }
            (p / f"r{args.repeat}.quality.json").write_text(json.dumps(q, indent=1))
            print(p, q)

    if not speech_jobs:
        return
    import jiwer
    from transformers import WhisperTokenizer

    from benchmark.tts_wer import transcribe

    normalize = WhisperTokenizer.from_pretrained(args.asr_model).normalize
    files, owners = [], []
    for j, (p, lines) in enumerate(speech_jobs):
        for i, x in enumerate(lines):
            if x["ok"] and x.get("audio_file"):
                files.append(Path(x["audio_file"]))
                owners.append((j, i))
    hyps = transcribe(files, args.asr_model, args.device, args.batch_size, windowed=True) if files else []
    heard = {o: h for o, h in zip(owners, hyps, strict=True)}
    for j, (p, lines) in enumerate(speech_jobs):
        rows = []
        for i, x in enumerate(lines):
            if not x["ok"]:
                continue
            h = heard.get((j, i))
            ref = normalize(x["text"])
            wer = None if (h is None or not ref) else jiwer.wer(ref, normalize(h))
            words = len(ref.split())
            rows.append({"request": x["request"], "wer": wer, "heard": h, "text": x["text"], "audio_s": x["audio_s"],
                         "words": words, "s_per_word": (x["audio_s"] / words) if words else None})
        with open(p / f"r{args.repeat}.wer.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        scored = [r["wer"] for r in rows if r["wer"] is not None]
        no_audio = sum(1 for r in rows if r["heard"] is None)
        above = sum(1 for w in scored if w > 0.5)
        spw = [r["s_per_word"] for r in rows if r["s_per_word"] is not None and r["audio_s"] > 0]
        med = statistics.median(scored) if scored else None
        q = {
            "metric": "WER of the audio against its own text (whisper-large-v3-turbo)",
            "requests_ok": len(rows), "scored": len(scored), "missing_audio": no_audio,
            "value": statistics.mean(scored) if scored else None, "wer_median": med, "wer_p90": pct(scored, 90),
            "above_0.5": above, "above_0.5_fraction": above / len(scored) if scored else None,
            "audio_s_per_word_median": statistics.median(spw) if spw else None,
            "passed": bool(scored) and no_audio == 0 and med <= 0.2 and above <= 0.10 * len(scored),
        }
        (p / f"r{args.repeat}.quality.json").write_text(json.dumps(q, indent=1))
        print(p, {k: q[k] for k in ("scored", "value", "wer_median", "above_0.5", "missing_audio", "passed")})


if __name__ == "__main__":
    main()
