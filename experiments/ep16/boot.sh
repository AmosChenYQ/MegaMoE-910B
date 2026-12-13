#!/bin/bash
# Start a test container on each of the two EP16 hosts and build MegaMoE inside it.
#
# Usage: bash boot.sh <repo-dir>
#   repo-dir  path to a MegaMoE-910C checkout on this host, mounted read-only at /src
#
# Required environment:
#   MODEL_DIR   DeepSeek V4.1 Flash w8a8 checkpoint directory, mounted read-only at /v41
#
# Optional environment:
#   CONTAINER   container name, default megapipe
#   IMAGE       image reference, default the validated vllm-ascend build
#
# The build result is written to /tmp/build.rc inside the container: wait for the file to
# appear on both hosts and read it before launching run.sh. 0 means the extension built.
set -eu
: "${MODEL_DIR:?set MODEL_DIR to the checkpoint directory}"
repo=${1:?usage: bash boot.sh <repo-dir>}
c=${CONTAINER:-megapipe}
image=${IMAGE:-quay.io/ascend/vllm-ascend:v0.30.0rc1}

dev=()
for i in {0..7}; do dev+=("--device=/dev/davinci$i"); done
docker run -d --network host --name "$c" --shm-size 24g --ulimit memlock=-1:-1 \
  "${dev[@]}" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v "$MODEL_DIR":/v41:ro -v "$repo":/src:ro \
  --entrypoint bash "$image" -c 'sleep 14400'

# Build from the checkout instead of a source tarball, so the tree under test is the commit
# being measured. The 910B4-1 settings match the validation image (CANN 9.1, GCC 11, 20 cores).
docker exec -d "$c" bash -c '
  mkdir -p /tmp/mm && cp -r /src/. /tmp/mm && cd /tmp/mm
  export MEGA_MOE_NUM_AIC=20 MEGA_MOE_HOST_OPT=-O1 MEGA_MOE_FMT_HEADER_ONLY=1
  export MEGA_MOE_JIT_FLAGS=-DMEGA_MOE_CANN_91=1 MEGA_MOE_DEEP_JIT_PATCH=910b
  export MAX_JOBS=3 OMP_NUM_THREADS=2 MEGA_MOE_USE_LOCAL_VERSION=0
  (python3 setup.py build_ext --inplace) >/tmp/build.log 2>&1; echo $? >/tmp/build.rc'
