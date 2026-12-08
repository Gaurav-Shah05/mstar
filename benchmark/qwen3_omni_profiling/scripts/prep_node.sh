#!/bin/bash
# Make this node ready: unpack the named venvs to /workspace/root-bench/omni/envs/<engine>
# (the path they were built at), and copy the checkpoints and the image set to local NVMe.
# Safe to run from several jobs at once: each step takes a lock and skips finished work.
#   prep_node.sh client mstar vllm-omni ...
set -euo pipefail
OMNI=/shared/bench-pareto-1204/omni
W=/workspace/root-bench/omni
mkdir -p $W/envs $W/hf/hub $W/locks

# A job listed in control/takeover becomes a driver (scripts/driver.sh) the first time it
# preps, so a queued job can be turned into one without giving up its place in the queue.
if [ -z "${DRIVER_ACTIVE:-}" ] && [ -n "${SLURM_JOB_ID:-}" ] && grep -qx "$SLURM_JOB_ID" $OMNI/control/takeover 2>/dev/null; then
  bash $OMNI/scripts/driver.sh
  exit 7
fi

for e in "$@"; do
  want=$(cat $OMNI/envs/$e/env.stamp)
  (
    flock 9
    if [ "$(cat $W/envs/$e/.stamp 2>/dev/null)" != "$want" ]; then
      echo "unpacking $e ($want)"
      rm -rf $W/envs/$e
      zstd -dc -T16 $OMNI/envs/$e/env.tar.zst | tar -C $W/envs -xf -
      echo "$want" > $W/envs/$e/.stamp
    fi
  ) 9>$W/locks/env-$e.lock
done

copy_model() {  # repo revision: a plain-file HF cache entry under $W/hf (offline mode reads it)
  local repo=$1 rev=$2 d=$W/hf/hub/models--${1//\//--}
  local src=/shared/hf/hub/models--${repo//\//--}/snapshots/$rev
  (
    flock 9
    [ -f $d/.complete-$rev ] && exit 0
    echo "copying $repo@$rev"
    mkdir -p $d/refs $d/snapshots/$rev
    printf '%s' $rev > $d/refs/main
    ls -A $src | xargs -P 16 -I{} cp -rL $src/{} $d/snapshots/$rev/
    touch $d/.complete-$rev
  ) 9>$W/locks/model-${repo//\//--}.lock
}
copy_model Qwen/Qwen3-Omni-30B-A3B-Instruct 26291f793822fb6be9555850f06dfe95f2d7e695
copy_model openai/whisper-large-v3-turbo $(cat /shared/hf/hub/models--openai--whisper-large-v3-turbo/refs/main)

(
  flock 9
  if [ "$(cat $W/data/.stamp 2>/dev/null)" != "$(cat $OMNI/data/images.stamp)" ]; then
    rm -rf $W/data; mkdir -p $W/data
    tar -C $W/data -xf $OMNI/data/images.tar
    cp $OMNI/data/manifest.jsonl $W/data/
    cp $OMNI/data/images.stamp $W/data/.stamp
  fi
) 9>$W/locks/data.lock
echo "node ready"
