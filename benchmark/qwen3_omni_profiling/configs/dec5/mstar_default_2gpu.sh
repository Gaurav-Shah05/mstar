# M* default arm, 2 GPUs: the model's default config (Thinker and encoders on one GPU, Talker
# and Code2Wav on the other), compiled at -O2 as docs/serving.rst says to for numbers quoted
# against other engines ("Use -O2 for numbers quoted against other engines").
ENGINE=mstar; ENV=mstar; ARM=default; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu.yaml -O2 --port PORT)
