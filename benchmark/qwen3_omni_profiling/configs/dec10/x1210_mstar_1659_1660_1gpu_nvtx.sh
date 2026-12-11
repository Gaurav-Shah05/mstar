# Exp 5: M* with #1659 and #1660, Thinker on one GPU, traced at c=64 with NVTX ranges on every worker phase
# (--enable-nvtx with MSTAR_PHASE_TIMING), so each GPU idle gap can be matched to the host phase around it.
source $OMNI/configs/x1208_mstar_1659_1660_1gpu.sh
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_matched.yaml -O2 --enable-nvtx --port PORT)
EXTRA_ENV="$EXTRA_ENV MSTAR_PHASE_TIMING=200"
