"""Count intersecting HCCL/MegaMoE device intervals for each graph replay."""
import csv,sys,statistics as st
from decimal import Decimal
from pathlib import Path

root=Path(__file__).resolve().parent
for case in sys.argv[1:] or ["trace3_224.csv","trace4_224.csv"]:
    graphs=[]
    for row in csv.DictReader((root/case).open(encoding="utf-8-sig")):
        op=row["Type"]
        if op=="DynamicQuant":
            graphs.append([])
        if not graphs: continue
        begin=Decimal(row["Start Time(us)"])
        end=begin+Decimal(row["Duration(us)"])
        graphs[-1].append((begin,end,"MegaMoE" if "mega_moe_impl" in op else op))
    assert len(graphs)==12
    with (root/case.replace(".csv","_intervals.csv")).open("w",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["method","replay","op","start_us","end_us","duration_us","overlap_with_mega_us"])
        for index,key in enumerate(["serial2","pipe2","serial4","pipe4"]):
            sums=[]
            for replay,g in enumerate(graphs[3*index:3*index+3]):
                start=g[0][0]
                mega=[(a,b) for a,b,op in g if op=="MegaMoE"]
                assert len(mega)==int(key[-1])
                comm=[(a,b) for a,b,op in g if op.startswith("hcom_")]
                assert len(comm)==2*len(mega)
                assert all(b<=c for (_,b),(c,_) in zip(comm,comm[1:]))
                ov=[]
                for a,b,op in g:
                    overlap=sum(max(0,min(b,d)-max(a,c)) for c,d in mega) if op.startswith("hcom_") else 0
                    writer.writerow([key,replay,op,a-start,b-start,b-a,overlap])
                    ov.append(overlap)
                sums.append([sum(b-a for a,b in comm),sum(b-a for a,b in mega),sum(ov),max(b for a,b,_ in g)-start])
            print(case,key,"HCCL / Mega / overlap / window (us)",[float(st.median(col)) for col in zip(*sums)])
