# Measurement results

Aggregated output from the three experiments, one directory per date. Everything here was
produced by the scripts one level up and is small enough to read without cloning the raw
traces, which are not kept.

Measurements on 2026-12-13, all on Ascend 910B4-1 with CANN 9.1.0 and the
`vllm-ascend:v0.30.0rc1` image (`sha256:b1f5d037…`).

Host names are replaced with `host-1`/`host-2` for the two machines under test, and
`prod-p1`…`prod-d2` for four unrelated production hosts that are only mentioned to explain a
config-hash difference. No address, container name or NIC name is recorded.

## What each file is

| File | Content | Trust it as |
|---|---|---|
| `ep16-single-layer-20261213.md` | Two-host EP16 prototype: 13 main configurations plus 6 re-seeded, comparing `ag`/`mc2`/`one` against 2- and 4-way serial and pipelined splits. Includes the reproduction recipe. | Single-layer, synthetic activation on real `layers.10` weights. The most detailed of the three. |
| `report-ep16.html` | The same data as an interactive report: per-configuration distributions, both device timelines, the overlap analysis. Self-contained. | View of the above, nothing extra. |
| `ep16-summary.csv` | Per-configuration medians and P95, one row per `(tokens, method)`. | Raw table behind the report. |
| `ep16-overlap.svg` | Communication/compute overlap diagram for the 2048 and 8192 token-per-card points. | Illustration, not a measurement. |
| `ep16-serving-20261213.md` | End-to-end serving comparison, stock vs. MegaMoE-patched, DP2×TP8 EP16 across two hosts. 5 scenarios, 64 timed requests each. | The only end-to-end number here. Read the boundary section. |
| `report-serving.html` | Serving metrics as charts: E2E, TTFT, TPOT, throughput. Self-contained. | View of the above. |
| `serving-comparison.csv` | Aggregated serving statistics. | Raw table behind the report. |
| `serving-verify.txt` | The checklist the serving run was gated on: weight packing, sampled step equality, cutover selection. | Pass/fail evidence, not timing. |
| `ep8-20261213.md` | Single host, 8 cards: fused kernel vs. the vLLM-Ascend path on real `layers.10` routed experts. | Where the fused kernel's per-layer advantage came from. |
| `report-ep8.html` | The 48 measured rows, both implementations, per-card timings. Self-contained. | View of the above. |
| `ep8-summary.csv` | 48 summary rows. | Raw table. |
| `ep8-evidence.txt` | Image ID, source hashes, topology, model parameters, the vLLM-Ascend files consulted. | Provenance for the EP8 numbers. |

## How far these numbers reach

Three caveats apply to all of them. They are stated in each document as well, repeated here
because the tables are easy to lift out of context.

**These are 910B4-1 numbers, not 910C.** 20 cores against 24, CANN 9.1 against 9.2. Nothing
here transfers to the 910C EP16 tables in the top-level README, and the two sets are not
comparable.

**The EP16 prototype is not a serving path.** It requires equal-length, evenly divisible
input per round and has no scheduling, no non-uniform load handling, no fault fallback. `ag`
and `mc2` are single-layer references built from image operators, with different
communication groups and shared-expert splits than the service uses. Timings exclude routing
matmul, weight repacking, compilation, graph capture, attention, KV cache and all serving
overhead.

**Per-layer and end-to-end do not multiply.** The serving run measured a 32.76–36.37% E2E
reduction on 5 scenarios, but it did not force a full no-split comparison at 16K, so the
whole gain cannot be attributed to the two-block pipeline and no optimal cutover point is
established. 20 of 64 identical requests produced different continuations between the two
versions; numerical reordering is the likely cause but it was not quantified against a
standard accuracy set.

## Regenerating

From `experiments/ep8` or `experiments/ep16`, with the raw logs in place:

```bash
python analyze.py && python trace.py && python report.py   # ep16
python summarize.py                                        # ep8
```

Only the Python standard library is needed. The raw logs, traces and the `samples.csv` dumps
are gitignored: they are host- and day-specific and run to hundreds of megabytes.
