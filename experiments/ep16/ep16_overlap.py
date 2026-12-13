# Read Ascend kernel_details.csv locally on one EP16 host, without touching workers.
# Usage: python3 ep16_overlap.py /data/logs/profiling-dsv4.1-flash/analysis-stop-32k5-20261203-180916
# Counts are per-rank layer calls, not requests. Time intersections are kernel
# lifetimes only. AI_CPU companion events are excluded.
import csv
import glob
import re
import statistics
import sys
from collections import Counter
from decimal import Decimal

OPS = ['MoeDistributeDispatchV2', 'GroupedMatmulSwigluQuant', 'GroupedMatmul',
       'MoeDistributeCombineV2', 'QuantBatchMatmulV3', 'DequantSwigluQuant']


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def analyze(path):
    ev = []
    with open(path) as fp:
        rows = csv.reader(fp)
        h = next(rows)
        assert h[5] == 'Type' and h[8] == 'Start Time(us)' and h[14] == 'Input Shapes'
        for r in rows:
            if r[5] not in OPS:
                continue
            t = int(Decimal(r[8]) * 1000)
            end = t + int(Decimal(r[9]) * 1000)
            ev.append((t, end, OPS.index(r[5]), r[3], r[14].strip('"')))
    ev.sort()
    counts = Counter()
    medians = {}
    for i, d in enumerate(ev):
        if d[2] != 0 or d[4].split(';')[1].split(',')[-1] != '6':
            continue
        counts['top6'] += 1
        routed = [x for x in ev[i:i+9] if x[2] < 4][:4]
        if [x[2] for x in routed] != [0, 1, 2, 3] or ';24,' not in routed[1][4]:
            continue
        d, a, b, c = routed
        counts['paired'] += 1
        counts['same_stream'] += int(len(set(x[3] for x in routed)) == 1)
        counts['dispatch_gmm1'] += int(overlap(d, a) > 0)
        counts['gmm2_combine'] += int(overlap(b, c) > 0)
        # Shared expert weight shapes differ under TP2 and shared-expert DP.
        shared = []
        for x in ev[max(0, i-4):i+11]:
            if x[2] == 4 and (',5120;72,320,' in x[4] or ',5120;144,320,' in x[4]):
                shared = [x]
            elif len(shared) == 1 and x[2] == 5 and x[3] == shared[0][3]:
                shared.append(x)
            elif len(shared) == 2 and x[2] == 4 and x[3] == shared[0][3] and (
                    ',1152;160,72,' in x[4] or ',2304;160,144,' in x[4]):
                if (shared[0][0] < c[1] and x[1] >= b[0]) or c[1] <= shared[0][0] <= c[1]+100000:
                    shared.append(x)
                    break
                shared = []
        if len(shared) != 3:
            continue
        counts['shared_matched'] += 1
        counts['shared_distinct_stream'] += int(shared[0][3] != d[3])
        for name, lhs, rhs in zip(('dispatch_gate', 'gmm1_act', 'combine_down'), (d, a, c), shared):
            ns = overlap(lhs, rhs)
            counts[name] += int(ns > 0)
            medians.setdefault(name, []).append(ns)
    return counts, medians


def report(path):
    total = Counter()
    times = {}
    for f in sorted(glob.glob(path+'/10*/dp*/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')):
        counts, t = analyze(f)
        total.update(counts)
        for k, v in t.items():
            times.setdefault(k, []).extend(v)
        print('EP', re.search('_ep([0-9]+)_', f)[1], *counts.values())
    print(dict(total))
    print('median us including zero', {k: statistics.median(v)/1000 for k, v in times.items()})


if __name__ == '__main__':
    report(sys.argv[1])
