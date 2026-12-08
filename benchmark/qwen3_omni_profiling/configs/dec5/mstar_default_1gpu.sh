# M* default arm, 1 GPU (extra layout): configs/qwen3omni_colocated.yaml, M*'s only one-GPU config
# for this model (every node on one GPU, a 176-page Thinker KV pool sized for 80 GB GPUs), at -O2.
ENGINE=mstar; ENV=mstar; ARM=default; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_colocated.yaml -O2 --port PORT)
