#!/bin/bash
# The x1211 trees: dba434f05 with #1659 and #1660, then #1682, #1688 and #1690 in order.
set -x
X=/shared/bench-pareto-1204/omni-exp1207; P=$X/x1211/patches
cd /shared/bench-pareto-1204/mstar
apply() { d=$1; shift; for p in p1659_1660 "$@"; do git -C $d apply --3way --index $P/$p.diff || { echo "FAILED $d $p"; return 1; }; done; echo "OK $d"; }
apply $X/mstar-x1211-1682 p1682
for t in 1688 1690; do git worktree add -q --detach $X/mstar-x1211-$t dba434f05 || echo "FAILED worktree $t"; done
apply $X/mstar-x1211-1688 p1682 p1688
apply $X/mstar-x1211-1690 p1682 p1688 p1690
for t in 1682 1688 1690; do echo "$t grids=$(grep -c VISION_GRIDS $X/mstar-x1211-$t/mstar/model/qwen3_omni/qwen3_omni_model.py) $(grep -n 'MAX_BATCH_SIZE = \|MAX_BATCH_TOKENS = ' $X/mstar-x1211-$t/mstar/model/qwen3_omni/submodules.py | tr '\n' ' ')"; done
echo DONE
