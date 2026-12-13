#!/bin/bash
# Launch rank 0 or 1 of the two-host EP16 prototype measurement.
#
# Usage: bash run.sh <rank> <master-port> [token counts...]
#   rank         0 on the first host, 1 on the second
#   master-port  rendezvous port; each measurement round needs a fresh one
#
# Required environment (no defaults: these are site-specific):
#   MASTER_ADDR    IP or hostname of the rank-0 host
#   LOCAL_IP       this host IP on the HCCL network
#   HCCL_IFNAME    HCCL/Gloo/TP socket interface, e.g. the bonded business interface
set -eu
cd /tmp/mm
: "${MASTER_ADDR:?set MASTER_ADDR to the rank-0 host address}"
: "${LOCAL_IP:?set LOCAL_IP to this host HCCL network address}"
: "${HCCL_IFNAME:?set HCCL_IFNAME to the HCCL socket interface}"

export PYTHONPATH=$PWD:${PYTHONPATH:-}
export OMP_NUM_THREADS=3 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 HCCL_BUFFSIZE=512
export HCCL_SOCKET_IFNAME=$HCCL_IFNAME GLOO_SOCKET_IFNAME=$HCCL_IFNAME TP_SOCKET_IFNAME=$HCCL_IFNAME
export HCCL_IF_IP=$LOCAL_IP
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
custom=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH=$custom LD_LIBRARY_PATH=$custom/op_api/lib:$LD_LIBRARY_PATH
rank=$1; port=$2; shift 2
exec timeout -k 20s 1200s torchrun --nnodes 2 --node-rank "$rank" \
  --master-addr "$MASTER_ADDR" --master-port "$port" --nproc-per-node 8 /work/ep16.py "$@"
