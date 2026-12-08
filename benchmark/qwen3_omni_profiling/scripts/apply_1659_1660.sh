#!/bin/bash
# Builds the two M* trees Exp 3 and Exp 4 run: dba434f05 with #1659 and #1660, and the
# same-kernel tree (013b25224) with the same three commits. #1660 is stacked on #1659, so its
# head carries all three. The commits are applied without committing, on detached worktrees.
set -euo pipefail
REPO=${REPO:-/shared/bench-pareto-1204/mstar}
SK_REPO=${SK_REPO:-/shared/bench-pareto-1204/mstar-samekernel}
X=${X:-/shared/bench-pareto-1204/omni-exp1207}
COMMITS="276773a7b 2dda4d8f0 fc7a993b0"
git -C $REPO fetch origin refs/pull/1660/head:refs/heads/pr-1660
git -C $REPO worktree add --detach $X/mstar-1659-1660 dba434f05
git -C $X/mstar-1659-1660 cherry-pick -n $COMMITS
git -C $SK_REPO fetch $REPO pr-1660:pr-1660
git -C $SK_REPO worktree add --detach $X/mstar-1659-1660-sk 013b25224
git -C $X/mstar-1659-1660-sk cherry-pick -n $COMMITS
