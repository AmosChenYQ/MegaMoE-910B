# MegaMoE 双机 EP16 原型与测试记录

> 主机标识已替换为代号。`host-1`/`host-2` 是本次实测的两台（各 8 张 910B4-1）；`prod-p1`…`prod-d2` 指另四台生产机，仅用于说明配置哈希差异。原始地址、容器名与网卡名未收录。

2026-12-13 在 host-1、host-2 两台 8 × 910B4-1 机器实测。打开 report.html 查看 13 档主测、6 档换种子复测及两档设备时间线。两台主机原有的模型服务和测试容器均未包含在压缩包中。

## 数据范围

- 使用 /data/DeepSeek-V4.1-Flash-w8a8 的 layers.10 真实权重、路由矩阵、偏置和归一化权重。两台 config.json 的 SHA256 均为 1b2ed579c6a221f68f49222d470dab2068b23a3efc17d969b7a909e684e06316。与 prod-p1 至 prod-d2 上的 1017 版本配置哈希不同。H=5120，I=2304，E=384，K=6，1 个共享专家，routed_scaling_factor=1.5，swiglu_limit=10。
- 合成激活经归一化后乘真实路由矩阵。所有方法都从相同 BF16 激活和预先计算的 FP32 logits 开始，含文本 Top-K、量化、通信、专家计算及合并。各 rank 的输入 token 数相等。未计入路由矩阵乘、权重整理、编译、图捕获、Attention、KV 或服务开销。
- 主测 r3、r4 使用种子 910000 + rank，复测 r5 使用 932000 + rank。每个图先校验，计时前各自回放 3 次。按正反序交替四轮，每轮各方法 6 次丢弃首个。每次图回放前将 336 MiB 缓冲区清零并同步 16 卡，此步骤在计时区间以外。每次取 16 卡 NPU Event 最大值，20 个最大值取中位数及最近秩 P95。
- 输出以 AG 结果为基准，要求所有卡相对 L2 小于 0.035，余弦大于 0.999。实测 MegaMoE 最大相对 L2 为 0.012624 以内，最低余弦 0.999920 以上。未分块时对照全局 Top-K 直方图核对每个专家收件数。分块串行和相同块数的异步图输出相对 L2 为 0。r5 在计时后将种子再加 100，原地修改输入与 logits，确认路由改变，图回放仍满足校验。单层结果不能证明全模型精度。
- 现场镜像 quay.io/ascend/vllm-ascend:v0.30.0rc1，ID sha256:b1f5d0374736026b9c56c6b9edcec3b6016b5c9c368d91b3126185f7df006cba。Torch 2.10.0+cpu，torch_npu 2.10.0.post4。source.tgz 为 EP8 实测的 unknown918/MegaMoE-910C 源码包（30e069c9141aa8408d1d7a8eb648d33e50d8038f），含 DeepJIT 依赖，910b.patch 为原 EP8 适配补丁。EP16 改动在 ep16.py。

## 方法

|标识|实现|
|---|---|
|ag|16 卡 AllGather 量化激活、路由 logits、scale 和文本 ID，按本卡专家筛选，融合 GMM1、GMM2、恢复顺序、ReduceScatter，再加共享分支。|
|mc2|调用 torch_npu 的 DispatchV2、GMM、CombineV2，在辅助流计算共享专家。每卡 64 token 以内进行对比。|
|one|每台机器处理本机的 192 个路由专家。8 对同号 rank 各做一次双卡 AllGather 和一次双卡 ReduceScatter。|
|serial2、serial4|同上，按 token 等量拆成 2 或 4 块，每块通信与内核提交顺序串行。|
|pipe2、pipe4|提前提交下一块 AllGather，延后等待当前块 ReduceScatter，直到所有块提交完成再汇合。|

所有 MegaMoE 方法在一台机器内使用原生 IPC SymmBuffer 和 w8a8_mega_moe。跨机消息每个 token 包含 5120 字节 INT8 激活、4 字节 scale、24 字节路由权重、24 字节专家 ID。下半区机器从专家 ID 减 192，机内内核会跳过所有超出 0–191 的 ID。共享专家在两台重复计算，输出投影 scale 各减半，BF16 ReduceScatter 合并两侧结果。此实现需要同一轮各卡等长、可整除块数的输入。暂未集成 vLLM 调度、非均匀负载、故障回退或生产服务。AG 和 MC2 是通过镜像算子构造的单层对照，通信组、共享专家切分和投影实现与服务有差异。

## 结果解读

2,048 token/卡时两块流水比不分块降低 0.89%，复测降低 1.68%。4,096 和 8,192 时主测分别降低 8.56% 和 11.09%，复测降低 8.74% 和 11.19%。在小批量下，拆块引入的额外调用成本更高。若按目前 P 的 TP4、每个 DP 8192 token 上限进行序列均分，约为 2048 token/卡。实际部署不宜直接使用更大压力测试点的收益。

trace3、trace4 对应 2048 和 8192 token/卡。仅 EP rank 0 在独立计时后采样。Profiler 有停止时仍处于 RECORD 的提示，已核实每份 CSV 含 12 次完整回放、36 个 MegaMoE、36 个 AG 和 36 个 RS。每种配置 3 次。两块串行的交集均为零，流水的交集中位数分别为 872.657 和 3260.245 μs。交集包含算子内部等待时间。四块流水虽有更多交集，但两档实测中位耗时均比两块流水高。

## 复算与复跑

本地 Python 3.10 以上，仅使用标准库。r2 是首轮冒烟，r3 和 r4 用于主测，r5 单独复测。jsonl 中 rank_us 的第二维按 us 的键顺序排列。主测的 EP16 源码在复测前新增可选 SEED、RECHECK，默认行为相同。

```bash
python analyze.py
python analyze.py r5_224.jsonl
python trace.py
python report.py
```

在这两台服务器上复跑时，分别在同一份目录下执行。先确认各 8 张卡空闲。脚本不管理其他服务。已停止的 megapipe1213 容器保留了编译缓存，原目录 /work/mega_ep16_1213p1。在全新目录可使用下面的方式新建独立容器。需预置本地镜像、模型、驱动、设备、业务网卡和 HCCL 网络。环境变量 CONTAINER 仅用于指定新容器名称。

```bash
export CONTAINER=megapipe_repeat
bash boot.sh
# 两端分别等待 /tmp/build.rc 出现并确认为 0
docker exec "$CONTAINER" cat /tmp/build.rc
# host-1 上用 rank=0，host-2 上用 rank=1。在两端同时执行同一轮
rank=0
docker exec -e TAG=r3 -e PROFILE=2048 "$CONTAINER" bash /work/run.sh "$rank" 20643 1 4 8 16 32 64 128 256 512 1024 2048
docker exec -e TAG=r4 -e PROFILE=8192 "$CONTAINER" bash /work/run.sh "$rank" 20644 4096 8192
docker exec -e TAG=r5 -e SEED=932000 -e RECHECK=1 "$CONTAINER" bash /work/run.sh "$rank" 20645 3 64 1024 2048 4096 8192
```

每次同名 TAG 会追加写入，重复执行时使用新的 TAG。容器内 rank 0 输出 /tmp/<TAG>.jsonl，采样在 /tmp/trace_<TAG>。测试结束后可停止该测试容器。
