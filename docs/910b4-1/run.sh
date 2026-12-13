#!/usr/bin/env bash
# Correctness and benchmark run on a single host with two idle 910B4-1 cards.
#
# Usage: bash run.sh <npu-id-1> <npu-id-2>
#
# Builds from the checkout this script lives in, so the tree under test is the commit being
# measured and no source tarball is needed. The image is expected to be present locally.
# The container has no external network; the HCCL process group is built over loopback.
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/../.." && pwd)
first=${1:?Supply two idle physical NPU IDs, e.g. bash run.sh 6 7}
second=${2:?Supply a second idle physical NPU ID}
[[ $first =~ ^[0-9]+$ && $second =~ ^[0-9]+$ && $first != "$second" ]]
image=${IMAGE:-quay.io/ascend/vllm-ascend:v0.30.0rc1}
docker image inspect "$image" --format '{{.Id}}'

docker run --rm -i --network none --shm-size 2g \
  --device="/dev/davinci$first" --device="/dev/davinci$second" \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v "$repo_dir":/src:ro \
  --entrypoint bash "$image" -ec '
  mkdir -p /tmp/mm && cp -r /src/. /tmp/mm && cd /tmp/mm
  export MEGA_MOE_NUM_AIC=20 MEGA_MOE_HOST_OPT=-O1 MEGA_MOE_FMT_HEADER_ONLY=1
  export MEGA_MOE_JIT_FLAGS=-DMEGA_MOE_CANN_91=1 MEGA_MOE_DEEP_JIT_PATCH=910b
  export MAX_JOBS=2 OMP_NUM_THREADS=4 MEGA_MOE_USE_LOCAL_VERSION=0 PYTHONPATH=$PWD
  export DG_JIT_PRINT_COMPILER_COMMAND=1 HCCL_CONNECT_TIMEOUT=120 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo

  python3 - <<PY
import torch, torch_npu
assert torch.npu.device_count() == 2
for i in range(2):
    d = torch.npu.get_device_properties(i)
    print(d.name, d.cube_core_num, d.vector_core_num)
    assert d.name == "Ascend910B4-1" and (d.cube_core_num, d.vector_core_num) == (20, 40)
PY

  python3 setup.py build_ext --inplace
  timeout -k 15s 210s python3 -u tests/test_mega_moe.py --num-processes 1 --hidden 4096 --intermediate-hidden 2048 --num-experts 8 --num-topk 2 --num-shared-experts 0 --num-tokens 32
  timeout -k 15s 210s python3 -u tests/test_mega_moe.py --num-processes 2 --hidden 4096 --intermediate-hidden 2048 --num-experts 16 --num-topk 8 --num-shared-experts 0 1 --num-tokens 32 128 --num-max-tokens-per-rank 128
  timeout -k 15s 210s python3 -u tests/bench_mega_moe.py --num-processes 2 --hidden 4096 --intermediate-hidden 2048 --num-experts 16 --num-topk 8 --num-shared-experts 1 --num-tokens 128 --num-max-tokens-per-rank 128 --warmups 3 --iters 7
  '
