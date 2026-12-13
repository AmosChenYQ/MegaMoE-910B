#!/bin/bash
# Serve DeepSeek V4.1 Flash across two EP16 hosts with the MegaMoE build under test.
#
# Usage: bash serve.sh <rank> <mode>
#   rank  0 on the DP master host, 1 on the peer
#   mode  value exported as MEGA16, selecting the MegaMoE variant in the serving path
#
# Required environment:
#   DP_ADDR      IP or hostname of the rank-0 host, used for data-parallel rendezvous
#   LOCAL_IP     this host IP on the HCCL network
#   HCCL_IFNAME  HCCL/Gloo/TP socket interface
#
# Assumes the extension was built into /tmp/mm by boot.sh and the checkout is mounted at /work.
set -eu
: "${DP_ADDR:?set DP_ADDR to the rank-0 host address}"
: "${LOCAL_IP:?set LOCAL_IP to this host HCCL network address}"
: "${HCCL_IFNAME:?set HCCL_IFNAME to the HCCL socket interface}"
rank=$1
mode=$2

export VLLM_HOST_IP=$LOCAL_IP HCCL_SOCKET_IFNAME=$HCCL_IFNAME GLOO_SOCKET_IFNAME=$HCCL_IFNAME TP_SOCKET_IFNAME=$HCCL_IFNAME
export HCCL_IF_IP=$VLLM_HOST_IP HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=300 HCCL_BUFFSIZE=512
export OMP_NUM_THREADS=6 OMP_PROC_BIND=false PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/tmp/mm:/work:${PYTHONPATH:-}
export MEGA16=$mode
cd /tmp
exec vllm serve /v41 --host 127.0.0.1 --port 20681 --data-parallel-address "$DP_ADDR" --data-parallel-rpc-port 20682 \
 --data-parallel-size 2 --data-parallel-rank "$rank" --tensor-parallel-size 8 --enable-expert-parallel \
 --served-model-name dsv41 --seed 1024 --max-model-len 20480 --max-num-batched-tokens 16384 --max-num-seqs 16 \
 --gpu-memory-utilization 0.92 --block-size 128 --tokenizer-mode deepseek_v41 --trust-remote-code \
 --no-enable-prefix-caching --safetensors-load-strategy lazy --quantization ascend --enforce-eager \
 --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
 --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true}'
