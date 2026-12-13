"""Recompute latency distributions and speedups from raw 16-rank NPU events."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
cases={}
for source in sys.argv[1:] or ["r3_224.jsonl","r4_224.jsonl"]:
    for line in (root / source).read_text().splitlines():
        a=json.loads(line)
        t=a["t"]
        assert t not in cases
        cases[t]=a
prefix="repeat_" if sys.argv[1:]==["r5_224.jsonl"] else ""
with (root/(prefix+"summary.csv")).open("w",newline="") as table,(root/(prefix+"samples.csv")).open("w",newline="") as detail:
    out=csv.writer(table)
    raw=csv.writer(detail)
    out.writerow(["tokens_per_rank","method","n","median_us","p95_us","speedup_vs_ag",
                  "speedup_vs_mc2","speedup_vs_one","speedup_vs_same_chunks","rel_l2_max","cos_min"])
    raw.writerow(["tokens_per_rank","method","iteration","max_us"]+["rank_"+str(i) for i in range(16)])
    for t,a in sorted(cases.items()):
        times=a["us"]
        assert len(a["rank_us"])==16
        for i,(method,med) in enumerate(times.items()):
            iterations=list(zip(*(rank[i] for rank in a["rank_us"]),strict=True))
            maxima=[]
            for j,ranks in enumerate(iterations):
                assert min(ranks)>0 and all(map(math.isfinite,ranks))
                maxima.append(max(ranks))
                raw.writerow([t,method,j,max(ranks),*ranks])
            assert med==round(statistics.median(maxima),3)
            p95=sorted(maxima)[math.ceil(.95*len(maxima))-1]
            l2,cos=a["errors"][method]
            assert l2<.035 and cos>.999
            def speed(k):
                return round(times[k]/med,4) if k in times else ""
            out.writerow([t,method,len(maxima),med,round(p95,3),speed("ag"),speed("mc2"),speed("one"),
                          speed(method.replace("pipe","serial")) if method.startswith("pipe") else "",l2,cos])
        print(t,times)
