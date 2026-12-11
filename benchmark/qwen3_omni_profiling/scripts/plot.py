#!/usr/bin/env python3
"""Frontier plots from results.json: throughput per GPU against interactivity.

One figure per layout. Rows are the two workloads (spoken reply, text-only Thinker), columns the
arms that ran on that layout. Each engine is one line joined in concurrency order. A point marked
failed in results.json (output check failed or more than 10% of requests errored) is drawn hollow
and left off the line.

    python plot.py results.json frontier_2gpu.png "2 GPU"
    python plot.py results.json frontier_1gpu.png "1 GPU"
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# fixed categorical slots in the reference order (blue, orange, aqua, yellow, magenta), the same
# engine-to-color map the TTS category uses, so an engine keeps its color in every figure
COLORS = {"mstar": "#257de0", "vllm-omni": "#f47230", "sglang-omni": "#00b894",
          "vllm": "#f2a600", "sglang": "#ee7fac"}
NAMES = {"mstar": "M*", "vllm-omni": "vLLM-Omni", "sglang-omni": "SGLang-Omni",
         "vllm": "vLLM (Thinker only)", "sglang": "SGLang (Thinker only)"}
# plain vLLM and SGLang serve the Thinker alone: dashed, a second cue besides color
STYLE = {"vllm": "--", "sglang": "--"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

WORKLOADS = {
    "speech": ("Spoken reply (image + question in, text and streamed audio out)",
               "1 / median time to first audio (1/s)", "seconds of audio per second per GPU"),
    "text": ("Text-only Thinker (256 output tokens)",
             "output tokens per second per user (1 / median time per output token)",
             "output tokens per second per GPU"),
}


def draw(ax, pts_all, engine, name_label=True, c_first=True):
    pts = sorted((p for p in pts_all if p["engine"] == engine and p.get("interactivity")),
                 key=lambda p: p["concurrency"])
    if not pts:
        return
    col, ls = COLORS[engine], STYLE.get(engine, "-")
    ok = [p for p in pts if not p.get("failed")]
    if ok:
        ax.plot([p["interactivity"] for p in ok], [p["throughput_per_gpu"] for p in ok],
                color=col, lw=2, ls=ls, zorder=2)
    for p in pts:
        bad = bool(p.get("failed"))
        ax.scatter([p["interactivity"]], [p["throughput_per_gpu"]], s=64, zorder=3,
                   color="white" if bad else col, edgecolors=col if bad else "white",
                   linewidths=2 if bad else 1.5)
    for p in ((pts[0], pts[-1]) if c_first else (pts[-1],)):
        ax.annotate(f"c={p['concurrency']}", (p["interactivity"], p["throughput_per_gpu"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7.5, color=TEXT2)
    if name_label:
        top = max(pts, key=lambda p: p["throughput_per_gpu"])
        ax.annotate(NAMES[engine], (top["interactivity"], top["throughput_per_gpu"]),
                    textcoords="offset points", xytext=(6, -12), fontsize=8.5, color=TEXT,
                    fontweight="bold")


def main(results: str, out: str, layout: str) -> None:
    res = json.loads(Path(results).read_text())
    pts = [p for p in res["points"] if p["layout"] == layout]
    arms = [a for a in ("default", "matched", "samekernel") if any(p["arm"] == a for p in pts)]
    if not arms:
        raise SystemExit(f"no points for layout {layout!r}")
    fig, axes = plt.subplots(2, len(arms), figsize=(6.4 * len(arms), 9.2), squeeze=False)
    for col, arm in enumerate(arms):
        for row, wl in enumerate(("speech", "text")):
            ax = axes[row][col]
            sub = [p for p in pts if p["arm"] == arm and p["workload"] == wl]
            engines = [e for e in COLORS if any(p["engine"] == e for p in sub)]
            # up to 4 lines get direct name labels; past that the legend alone names them, and
            # only the c=128 end is marked, since the c=1 ends sit on top of each other
            for eng in engines:
                draw(ax, sub, eng, name_label=len(engines) <= 4, c_first=len(engines) <= 4)
            title, xl, yl = WORKLOADS[wl]
            ax.set_title(f"{title}\n{arm} arm", color=TEXT, fontsize=9.5, loc="left")
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel(xl, color=TEXT2, fontsize=8.5)
            ax.set_ylabel(yl, color=TEXT2, fontsize=8.5)
            ax.set_ylim(bottom=0)
            ax.grid(True, color=GRID, lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=TEXT2, labelsize=8)
    present = [e for e in COLORS if any(p["engine"] == e for p in pts)]
    handles = [plt.Line2D([], [], color=COLORS[e], lw=2, ls=STYLE.get(e, "-"), marker="o",
                          label=NAMES[e]) for e in present]
    handles.append(plt.Line2D([], [], color=TEXT2, lw=0, marker="o", markerfacecolor="white",
                              label="failed output check or >10% errors"))
    n = layout.split()[0]
    fig.suptitle(f"Qwen3-Omni-30B-A3B-Instruct on H200, {n} GPU{'s' if n != '1' else ''} per "
                 f"deployment, closed-loop concurrency 1 to 128, mean of 3 repeats",
                 color=TEXT, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "2 GPU")
