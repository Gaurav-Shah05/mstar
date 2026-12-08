"""Let the Qwen3-Omni Thinker capture decode graphs up to batch 64 (profiling only)."""
import pathlib
import sys

path = pathlib.Path(sys.argv[1]) / "mstar/model/qwen3_omni/submodules.py"
old = (
    "                capture_batch_sizes=[1, 2, 4, 8, 16, 32],\n"
    '            ) for walk in (THINKER_TEXT_DECODE, "thinker_decode")),\n'
)
new = old.replace("[1, 2, 4, 8, 16, 32]", "[1, 2, 4, 8, 16, 32, 48, 64]")
text = path.read_text()
assert text.count(old) == 1, "the Thinker decode capture list moved"
path.write_text(text.replace(old, new))
print("patched", path)
