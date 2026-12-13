from pathlib import Path
import csv,json,statistics as st,math
def write(name,rows):
    with open(name,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
names={'/flash':'V4-Flash','/v41':'V4.1-Flash'}
seq=[1,8,16,32,64,128,256,512,1024,2048,4096,8192]
summary=[]
times=[]
blocks=[]
for name,label in [('routed','包含 Top-K'),('main','预选路由')]:
    assert Path(name+'.rc').read_text().strip()=='0'
    lines=Path(name+'.log').read_text(encoding='utf8').splitlines()
    assert 'DONE' in lines
    replay=[float(l.split()[-1]) for l in lines if l.startswith('REPLAY_CHECK ')]
    assert len(replay)==48 and max(replay)<0.005
    data=[json.loads(l[7:]) for l in lines if l.startswith('RESULT ')]
    assert [(r['model'],r['t']) for r in data]==[(m,t) for m in names for t in seq]
    grid={}
    for r in data:
        m,t=r['model'],r['t']
        checks=r['checks']
        assert len(checks)==8 and sum(c[2] for c in checks)==t*48
        l2=max(c[0] for c in checks)
        cos=min(c[1] for c in checks)
        assert l2<.035 and cos>.999
        x=r['rank_us']
        assert len(x)==8 and all(len(row)==2 and all(len(a)==20 for a in row) for row in x)
        med=[]
        for i,key in enumerate(['mega','ascend']):
            runs=list(zip(*(a[i] for a in x)))
            slow=[max(a) for a in runs]
            assert all(math.isfinite(v) and v>0 for a in runs for v in a)
            med.append(st.median(slow))
            assert abs(med[-1]-r[key])<1e-5
            for j,a in enumerate(runs):
                times.append(dict(口径=label,模型=names[m],每卡Token=t,路径=['MegaMoE','vLLM-Ascend'][i],轮次=j+1,最慢卡us=max(a),**{f'rank{k}_us':v for k,v in enumerate(a)}))
        a,b=med
        assert abs(r['ratio']-b/a)<1e-7
        grid[m,t]=(a,b,b/a)
        summary.append(dict(口径=label,模型=names[m],每卡Token=t,全机Token=8*t,**{'vLLM-Ascend_us':round(b,2)},MegaMoE_us=round(a,2),加速比=round(b/a,4),耗时降低百分比=round(100*(1-a/b),2),最大相对L2=round(l2,8),最小余弦相似度=round(cos,8),最大卡接收路由数=int(max(c[2] for c in checks)),最小卡接收路由数=int(min(c[2] for c in checks))))
    body=''
    for t in seq:
        cells=''
        for m in names:
            a,b,s=grid[m,t]
            cells+=f'<td>{b/1000:.3f}</td><td>{a/1000:.3f}</td><td class="s" style="--w:{(s-1)*60:.2f}%">{s:.2f}×</td>'
        body+=f'<tr><td>{t:,}</td><td>{8*t:,}</td>{cells}</tr>'
    blocks.append(f'<section class="{name}"><h2>{label} · 单层耗时（ms）</h2><div><table><thead><tr><th colspan="2">Token 数</th><th colspan="3">DeepSeek-V4-Flash</th><th colspan="3">DeepSeek-V4.1-Flash</th></tr><tr><th>每卡</th><th>全机</th>'+('<th>vLLM-Ascend</th><th>MegaMoE</th><th>加速比</th>'*2)+'</tr></thead><tbody>'+body+'</tbody></table></div></section>')
    for m in names:
        print(label,m,'min/max',min(grid[m,t][2] for t in seq),max(grid[m,t][2] for t in seq))
        print(' '.join(f'{t}={grid[m,t][1]/1000:.3f}/{grid[m,t][0]/1000:.3f}/{grid[m,t][2]:.2f}' for t in seq))
write('summary.csv',summary)
write('samples.csv',times)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DeepSeek Flash · EP8 MoE 实测</title>
<style>
*{box-sizing:border-box}body{max-width:1140px;padding:24px 4%;margin:auto;background:#f7f9fb;color:#112e44;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}header{font-weight:700;color:#0a746f;letter-spacing:1px}h1{font-size:clamp(24px,3vw,36px);margin:8px 0}h2{font-size:17px;margin:18px 0 10px}p,li{color:#40556a}strong{color:#006e64}div{overflow:auto;border:1px solid #dae4e8;border-radius:10px}table{border-collapse:collapse;width:100%;white-space:nowrap;background:white;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px 13px;border-bottom:1px solid #edf1f4}th{background:#e8f0f4;font-size:13px}thead tr:first-child th{text-align:center;background:#19374a;color:white}td:nth-child(3),td:nth-child(6),thead tr+tr th:nth-child(3),thead tr+tr th:nth-child(6){border-left:1px solid #dde4e8}td:first-child{font-weight:600}tr:hover{background:#edf6f8}.s{color:#016b5e;font-weight:700;background:linear-gradient(to right,#cef1e6 var(--w),transparent var(--w))}input{position:absolute;opacity:0}label{display:inline-block;padding:6px 18px;border-radius:5px;background:#e1eaf0;cursor:pointer}input:checked+label{background:#007568;color:white}input:focus-visible+label{outline:3px solid #ea9d3d}#a:checked~.main,#b:checked~.routed{display:none}article{margin-top:22px;border-top:1px solid #cad7de}ul{padding-left:20px}li{margin-bottom:7px}@media print{section{display:block!important;break-inside:avoid}label{display:none}body{font-size:11px}td,th{padding:3px 6px}}
</style><header>ASCEND 910B4-1　/　EP8　/　2026-12-13</header>
<h1>DeepSeek Flash 两代模型的 MoE 性能</h1>
<p>两套模型各测 12 档负载。含 Top-K 时，每卡 1,024 至 8,192 token 的单层加速比为 <strong>2.12–2.55×</strong>。每卡 32 token 时，V4-Flash 为 <strong>1.54×</strong>，V4.1-Flash 为 <strong>1.38×</strong>。</p>
<input id="a" name="mode" type="radio" checked><label for="a">含 Top-K</label> <input id="b" name="mode" type="radio"><label for="b">预选路由</label>
"""+''.join(blocks)+"""
<p>加速比 = vLLM-Ascend 耗时 ÷ MegaMoE 耗时。绿色条表示超过 1× 的部分。每卡 token 数指分发前每个 rank 的输入行数，EP8 全机数为其 8 倍。</p>
<article><h2>测试边界</h2><ul>
<li>同一台 8 卡 910B4-1，卡间 HCCS。镜像 vLLM-Ascend v0.30.0rc1，CANN 9.1.0，Torch 2.10.0、torch_npu 2.10.0.post4。使用适配 20 个 Cube 核、40 个 Vector 核及 UB 缓存刷新的 MegaMoE 版本。</li>
<li>加载两套 W8A8 检查点的 layers.10.ffn、门控和归一化参数。V4-Flash 的 H/I 为 4096/2048，256 个路由专家，32 个/卡。V4.1-Flash 为 5120/2304，384 个路由专家，48 个/卡。均使用 Top-6、1 个共享专家、路由系数 1.5、SwiGLU 截断 10。权重尺度按 BF16 精度对齐。</li>
<li>输入为固定种子的随机激活，经 RMS 归一化及真实门控投影。只测文本路由。含 Top-K 以本卡 BF16 激活和门控 logits 为起点，两边均调用 vLLM-Ascend 原生 moe_gating_top_k_hash。基线先聚合 logits，MegaMoE 在本卡选专家，核对了两边的专家编号和权重。预选路由单独测试，基线聚合已选的编号与权重，通信内容有变化，两表相减不能解释成选择专家的耗时。</li>
<li>基线按镜像 A2 EP8 的 AllGather 路径直接组合算子，包含输入动态量化、HCCL AllGather、init_routing_v2、原生 grouped_matmul_swiglu_quant_weight_nz、第二次 GMM、反排列、ReduceScatter、共享专家和输出相加。共享专家复用量化输入，未开多流重叠。MegaMoE 计入同一输入量化、对称缓冲区写入、融合通信和计算。两边都输出本卡 BF16。未启动 vLLM 服务，未计门控投影、注意力、调度或请求开销。</li>
<li>每个实现预热并捕获 NPU 图，分 4 轮交替顺序，每轮 6 次丢弃第一次，每次计时前写入 336 MiB 并执行跨卡同步。NPU Event 记录回放耗时，每次取最慢卡，20 次取中位数。结果只覆盖这些权重和输入分布，不能直接推算整模型加速。</li>
<li>逐专家接收数与路由直方图相符。两组共 48 个配置，跨实现最大相对 L2 约 1.20%，最低余弦相似度 0.99993。这里比较两个实现，未引入独立高精度真值。</li>
</ul></article></html>"""
Path('report.html').write_text(html,encoding='utf8')
print(len(summary),len(times),len(times)*8)

