# DeepSeek V4.1 Flash 双机 EP16 现场核验

> 现场记录，主机标识已替换为角色名。`P1`/`P2` 为 P 组两台，`D1`/`D2` 为 D 组两台；`-mgmt` 指管理网，`-biz` 指业务网，`roce-*` 是 RoCE 建链端点。原始地址未收录。

2026-12-13 北京时间。登录六台机器，检查容器、进程、服务日志、HCCL 建链记录和现有算子采样。通过当前代理执行两次合成请求。未改配置、重启服务、开启新采样或重跑压力测试。

## 实际部署

P-host-1 的 8 张卡空闲，P-host-2 运行两套 Qwen3.8-27B TP4。DeepSeek 使用以下四台 910B4-1，每台 8 卡。容器为 `dsv41-opt-20261210`，镜像为 `quay.io/ascend/vllm-ascend:v0.30.0rc1`，服务名为 `dsv41`，模型路径为 `/data/DeepSeek-V4.1-Flash-1017-w8a8`。

| 主机（管理网） | 主机（业务网） | 服务与端口 | DP rank | TP rank | EP rank | 每层路由专家编号 |
|---|---|---|---|---|---|---|
| P1-mgmt | P1-biz | P 7100–7101 | 0–1 | 0–3 | 0–7 | 0–191 |
| P2-mgmt | P2-biz | P 7100–7101 | 2–3 | 0–3 | 8–15 | 192–383 |
| D1-mgmt | D1-biz | D 7100–7103 | 0–3 | 0–1 | 0–7 | 0–191 |
| D2-mgmt | D2-biz | D 7100–7103 | 4–7 | 0–1 | 8–15 | 192–383 |

两组均启用 `--enable-expert-parallel`，PP=1。当前布局中 EP rank = DP rank × TP size + TP rank。P 和 D 分别拥有一套完整专家。主模型 H=5120，MoE 中间维度为 2304，384 个路由专家，Top-6，另有 1 个共享专家。linear 放置下每卡 24 个路由专家。DSpark 草稿模型单独计算，每卡 8 个路由专家。

## 运行时通信

32 个在运行的 worker 均有 HCCL 的 `rankSize[16] serverNum[2]`、`udi[mc2]` 和 `MC2MultiServer` 建链记录。每个 worker 都能查到另外一台机器的 8 个不同 rank，传输类型为 ROCE。P 的 rank 0 → 8 为 roce-p1-r0 → roce-p2-r8，D 为 roce-d1-r0 → roce-d2-r8。建链记录不能用于推算单次请求实际流量。P 到 D 的 KV 传输由 MooncakeHybridConnector 负责。

以下文件以容器内 `/vllm-workspace/vllm-ascend/vllm_ascend/` 为根目录。

| 文件与行号 | 核查内容 |
|---|---|
| `worker/model_runner_v1.py:850-883`、`ascend_forward_context.py:146-160` | 取本轮各 DP 的最大 token 数，考虑运行时对齐和补齐 |
| `device/hardware_profile.py:286-294`、`ascend_forward_context.py:243-315,373-415` | A2 平台的容量和专家密度判断。EP ≥ 16、每卡专家 ≤ 24、token 数在容量内时选 MC2 |
| `ops/fused_moe/token_dispatcher.py:232,331` | MC2 路径调用 npu_moe_distribute_dispatch_v2 和 npu_moe_distribute_combine_v2，中间执行本地专家分组矩阵乘 |
| `ops/fused_moe/prepare_finalize.py:370-450`、`ops/fused_moe/token_dispatcher.py:336-440` | AllGather 路径收集输入和路由信息，筛选本地专家，分组矩阵乘后恢复顺序，再 ReduceScatter |

本次按现场参数从 P、D 容器源码提取容量函数和 A2 选择函数，在独立 Python 进程做边界测试。未在运行中的 worker 内插桩。

| 阶段 | 容量来源 | MC2 | AllGather |
|---|---|---|---|
| P | eager，16 个序列 × (1 + 5 个推测 token)，按 TP4 对齐 | 96 及以下 | 97 起 |
| D | 图捕获上限 128，按 TP2 对齐 | 128 及以下 | 129 起 |

边界按选择函数输入表示。图模式、实际调度和补齐会限制可出现的值。短输入与长输入不能直接等同于某一分支。当前服务的日志未逐轮输出所选分支。

12 月 3 日历史采样位于 `/data/logs/profiling-dsv4.1-flash/analysis-stop-32k5-20261203-180916/`。每台抽取一份 `kernel_details.csv`，分别是两组的 EP0、EP8。P 的 DispatchV2/CombineV2 各出现 1523、2472 次，另有 InitRoutingV3/TokenUnpermute 各 240、280 次。D 的 DispatchV2/CombineV2 各出现 3440、4816 次。采样窗口不同，次数不能跨卡比较性能。

## MC2 与专家计算的重叠

12 月 13 日再次核对运行镜像。D 启动参数中 `multistream_overlap_shared_expert=true`，P 使用默认值 false。P 的 `enable_shared_expert_dp` 控制专家分布。源码 `ops/fused_moe/moe_comm_method.py:154-190,241-251` 依次提交 Dispatch、专家 MLP 和 Combine，并记录供共享专家使用的事件。`ops/fused_moe/shared_experts.py:460-554` 在另一条流上调度 Gate-Up、激活和 Down。启用 `enable_fused_mc2=1` 会触发此版 `ascend_config.py:842-846` 的共享专家多流互斥逻辑，评估融合方案时应计入这部分影响。

随后对上述 12 月 3 日采样中 32 份 kernel_details.csv 做逐 rank 时间区间分析。使用同一次采样，按 P、D 分开统计。过滤掉 AI_CPU 伴随事件、AllGather、Top-3 草稿模型，按 Top-6 和每卡 24 个专家识别主模型，按每个 rank 的设备时间排序。重叠量为两个区间交集的长度。统计次数是各卡逐层调用次数，包含各自采样窗口的所有匹配调用。没有将不同 rank 视作相互独立的请求。

![Decode 实例](ep16-overlap.svg)

| 主模型 MC2 路由链 | 调用数 | 四个算子同流 | Dispatch 与 GMM1 重叠 | GMM2 与 Combine 重叠 |
|---|---:|---:|---:|---:|
| P 的 16 卡 | 29,600 | 29,600 | 0 | 0 |
| D 的 16 卡 | 70,400 | 70,400 | 0 | 0 |

| D 跨流算子 | 重叠次数 / 70,400 | D1 重叠时长中位数 μs | D2 重叠时长中位数 μs |
|---|---:|---:|---:|
| Dispatch 与共享 Gate-Up | 70,000 | 8.180 | 8.100 |
| GMM1 与共享激活 | 70,400 | 13.461 | 13.180 |
| Combine 与共享 Down | 70,400 | 141.283 | 140.076 |

| 观察范围 | 直接证据 | 判断边界 |
|---|---|---|
| 路由分支 | DispatchV2 → GroupedMatmulSwigluQuant → GroupedMatmul → CombineV2 | 样本中未见相邻阶段分块交错 |
| 共享分支 | D 的两段量化矩阵乘和激活均在另一条流。P 匹配到 27,530 条完整共享链，同流，余下 2,070 条未计入共享统计 | D 样本的 Dispatch 输入均为 3×5120，不能外推到所有 batch |
| MC2 内部 | Dispatch、Combine 的设备算子起止时间包含同步等待 | 无法从中分解纯 RoCE 时间，无法推出可节省多少时间 |

图中 D1 的 EP0 Dispatch 开始于 1796292624002921.235 μs，Down 算子持续 110.903 μs，aic_mac_time 仅 0.764 μs。时间区间有交集不能证明 Cube 在整个交集内持续做乘加。可用 [ep16_overlap.py](ep16_overlap.py) 在每台节点读取现有 CSV 复核。优化收益需要固定输入和路由，对比完整 MoE 层最慢 rank 耗时与服务 TPOT。

## 业务验证与复查

12 月 13 日 20:02 在 P1 经 `127.0.0.1:18000/v1/chat/completions` 发起两次请求。12 个后端的 `/v1/models` 均返回 dsv41。以下两条生成请求均经 P1-biz:7101 → D1-biz:7100，返回 HTTP 200、OK、2 个输出 token，重试次数为 0。

| X-Request-Id | 输入 token | 后端请求 ID |
|---|---:|---|
| ep16-check-43992a4fcdc3 | 24 | 6939e339-eae3-4cba-a935-05085b2a285e |
| ep16-check-05c18ed43019 | 247 | d82165a1-47f0-4945-b5ab-1fba9a4376d9 |

以下为宿主机只读复查命令，需具备读取 Docker 和日志的权限。当前进程重启或日志轮转后，PID 和文件可能发生变化。

```bash
c=dsv41-opt-20261210
l=/data/logs/$c
docker top "$c" -eo pid,args | grep -oE 'VLLM::Worker_DP[0-9]+_TP[0-9]+_EP[0-9]+' | sort
grep -hE 'rank [0-9]+ in world size 16|Local/global number of experts: 24/384' "$l"/*_dp*_p71*.log | head -20
docker exec "$c" sh -c 'grep -hF "MC2MultiServer" /root/ascend/log/run/plog/plog-* | grep -F "transporttype[ROCE]" | grep -F "local rank[0]," | grep -F "remote rank[8]," | tail -2'
# 在 P1 上按请求 ID 复查代理路由与结果
grep -E 'ep16-check-43992a4fcdc3|ep16-check-05c18ed43019' "$l/proxy.log" | grep -E 'DISPATCH_USING|REQUEST_END'
```

## 已有端到端压测

P1 的 `/data/dsv41-opt-20261210/bench_20261211b.sh` 先检查 12 个后端和代理，预热后执行 12 组 AISBench 场景。输入 1K、16K、64K、128K，输出目标 1024，普通数据或 90% 前缀复用，最大并发按场景为 3、8、32、48、64。前缀复用比例是数据集参数，实际命中率另计。

- `/data/logs/dsv41-opt-20261210/bench_20261211b.status` 记录 11 组失败数为 0。另 1 组 `m_64k_0p_c32` 的 `bench_outputs_20261211b/m_64k_0p_c32/gsm8kdataset.json` 显示共 128 条，成功 30，失败 98。北京时间 12 月 11 日 14:50:23 至 14:55:50 的代理日志中有 98 条 Prefill ReadTimeout、20 条 decode_stream cancelled 和 10 条成功。客户端与代理的成功口径不同，现有信息不能把超时归因于 EP 通信。
- 脚本传入 `--npu_num 64`，`aisbench_tool/save_file.py` 用它除总吞吐计算单卡值。按当前 32 卡服务统计应除以 32。这个参数不设置 EP 大小。
