"""Build the image set both workloads draw from.

The same images and prompts as benchmark.dataset.Food101Dataset: ethz/food101's validation
split shuffled with seed 42, each image paired with FOOD101_IMAGE_PROMPTS[i % 5]. The repo's
loader keeps the first 100 and repeats them; this keeps the first 3,200 so that no request in
one server's lifetime repeats an image. Images 0-1599 are the spoken-reply pool and
1600-3199 the text-only pool, so the second workload on a server never meets an image the
first one cached.

    python make_dataset.py --out /shared/bench-pareto-1204/omni/data
"""

import argparse
import json
import os

from benchmark.dataset import FOOD101_IMAGE_PROMPTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3200)
    ap.add_argument("--speech", type=int, default=1600)
    args = ap.parse_args()
    from datasets import load_dataset

    raw = load_dataset("ethz/food101", split="validation").shuffle(seed=42).select(range(args.n))
    names = raw.features["label"].names
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    with open(os.path.join(args.out, "manifest.jsonl"), "w") as f:
        for i, row in enumerate(raw):
            label = names[row["label"]]
            rel = f"images/{i:04d}_{label}.jpg"
            img = row["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(os.path.join(args.out, rel), quality=95)
            f.write(json.dumps({
                "index": i, "image": rel, "label": label, "width": img.width, "height": img.height,
                "prompt": FOOD101_IMAGE_PROMPTS[i % len(FOOD101_IMAGE_PROMPTS)],
                "pool": "speech" if i < args.speech else "text",
            }) + "\n")
    print(f"wrote {args.n} images to {args.out}")


if __name__ == "__main__":
    main()
