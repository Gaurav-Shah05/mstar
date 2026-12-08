# Experiment 1: M* as shipped (decode cap 32), the 2-GPU matched layout. Only the Thinker's GPU is counted.
ENGINE=mstar; ENV=mstar; ARM=matched-stock; LAYOUT="Thinker on 1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_matched.yaml -O2 --port PORT)
