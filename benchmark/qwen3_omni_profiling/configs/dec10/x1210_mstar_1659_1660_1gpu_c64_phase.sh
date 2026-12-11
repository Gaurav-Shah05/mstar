# Exp 5: the same server without Nsight, for its MSTAR_PHASE_TIMING log at c=64.
source $OMNI/configs/x1208_mstar_1659_1660_1gpu.sh
EXTRA_ENV="$EXTRA_ENV MSTAR_PHASE_TIMING=200"
