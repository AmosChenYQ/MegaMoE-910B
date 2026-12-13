# 910B4-1 experiment harnesses

Measurement scripts used to characterize the kernel on an 8-card 910B4-1 host (and, for EP16,
a pair of them). They are **not** part of the kernel's test suite — `tests/` and
`mega_moe/testing/` fill that role. These drive the real DeepSeek V4.1 Flash `layers.10`
weights through several MoE implementations and write raw timings that are then reduced by
the analysis scripts.

Everything here is single-layer. No model is served, no scheduler is involved, and no
end-to-end request is measured.

## ep8/

Single host, 8 cards, EP8. Compares the fused MegaMoE kernel against the vLLM-Ascend path on
the same dispatch geometry, using real routed experts from the checkpoint.

| File | Role |
|---|---|
| `ep8.py` | MegaMoE path: loads `layers.10` weights, runs the fused kernel, records per-rank NPU event timings |
| `preselected.py` | vLLM-Ascend baseline on a pre-selected routing, for the same shapes |
| `summarize.py` | Reduces the `RESULT` lines from both into `summary.csv` / `samples.csv` and the HTML report |

Run with `torchrun --nproc-per-node 8`, one script at a time, on a host with all eight cards
idle. Both scripts take the model directories as arguments and load weights read-only.

## ep16/

Two hosts, 8 cards each, EP16. Compares aggregation strategies for a single MoE layer.

| File | Role |
|---|---|
| `ep16.py` | The measurement itself: builds the graphs and times `ag`, `mc2`, `one`, `serial2/4`, `pipe2/4` |
| `boot.sh` | Starts the container on each host and builds the extension from this checkout |
| `run.sh` | Launches one rank via `torchrun --nnodes 2` |
| `serve.sh` | Serves DeepSeek V4.1 Flash across both hosts with DP2 × TP8 + EP, for the serving-side check |
| `analyze.py` | Recomputes latency distributions and speedups from the raw `r*_224.jsonl` runs |
| `trace.py` | Counts intersecting HCCL/MegaMoE device intervals per graph replay from profiler CSV |
| `report.py` | Renders the HTML report from the reduced CSVs |
| `ep16_overlap.py` | Independently re-checks overlap numbers against an existing `kernel_details.csv` |

`boot.sh` and `run.sh` take their addresses from the environment (`MODEL_DIR`, `MASTER_ADDR`,
`LOCAL_IP`, `HCCL_IFNAME`) rather than hardcoding a site. Both hosts must run the same round
concurrently, with rank 0 and rank 1 respectively, on a fresh rendezvous port per round.

## Method notes that affect how the numbers can be read

- The cross-host path is a prototype: each token sends 5120 bytes of INT8 activation, a scale,
  routing weights and expert IDs; the lower half of the expert range is remapped by subtracting
  192 so the in-host kernel skips out-of-range IDs. Shared experts are computed on both hosts
  and merged with a BF16 ReduceScatter, halving the output projection scale on each side.
- **It requires equal-length, evenly divisible input across cards in a round.** Non-uniform
  load, vLLM scheduling, fault fallback and production serving are not integrated.
- `ag` and `mc2` are single-layer references built from image operators; their communication
  groups, shared-expert split and projection differ from what the service uses. They bound the
  comparison, they are not an implementation of the service path.
- Timings exclude routing matmul, weight transformation, compilation, graph capture, attention,
  KV and serving overhead. Buffers are zeroed and the 16 cards synchronized outside the timed
  region.
- Correctness is checked against the `ag` result: relative L2 below 0.035 and cosine above
  0.999. A single layer passing does not establish full-model accuracy.
- Profiler CSVs contain a stop-while-recording notice; each was verified to hold 12 complete
  replays before being used.

The reduced numbers live in `docs/910b4-1/README.md` and the reports in the original
measurement bundle. Raw logs and multi-hundred-megabyte CSVs are deliberately not tracked here.
