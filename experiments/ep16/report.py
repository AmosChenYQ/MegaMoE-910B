import json,csv
from pathlib import Path
root=Path(__file__).resolve().parent
def raw(run):
    return {r["t"]:r["us"] for r in map(json.loads,(root/f"r{run}_224.jsonl").read_text().splitlines())}
D=raw(3)|raw(4)
R=raw(5)
prof={str(t):list(csv.DictReader((root/f'trace{i}_224_intervals.csv').open())) for t,i in [(2048,3),(8192,4)]}
html="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>MegaMoE · 910B4-1 双机 EP16</title>
<style>body{font:16px/1.65 system-ui,"Microsoft YaHei";background:#f4f7fa;color:#19324a;margin:0 auto;padding:28px;max-width:1140px}
h1{font-size:31px;line-height:1.3}h2{font-size:21px}section{margin:22px 0;background:white;border:1px solid #dbe5ef;padding:15px 22px;border-radius:15px;overflow:auto}
b,strong{color:#00695c}small,.note{color:#486179;font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px;border-bottom:1px solid #e1e8ef}th{background:#eaf1f8}td.win{color:#006d5c;font-weight:bold;background:#dcf6ea}select{padding:5px;color:#16456b;border-radius:6px;background:white}
svg{min-width:740px;width:100%}svg text{font-family:system-ui,"Microsoft YaHei";font-size:14px;fill:#344d68}p{margin:.6em 0}
</style><small>ASCEND 910B4-1　/　2 × 8 NPU　/　2026-12-13</small>
<h1>跨机 MegaMoE 在大批量下受益于两块流水</h1>
<p>DeepSeek-V4.1-Flash W8A8 第 10 层（从 0 编号）实际权重，合成文本激活。384 个路由专家，每卡 24 个，Top-6，另有一个共享专家。测试从激活和预计算的路由 logits 开始，到合并后的 MoE 输出结束。</p>
<section><h2>单层耗时　<select id=run><option value=0>主测</option><option value=1>更换输入复测</option></select>
<select id=unit><option value=1000>毫秒</option><option value=1>微秒</option></select></h2>
<div id=table></div>
<p class=note>每轮取 16 张卡 NPU Event 耗时最大值，交替顺序测 20 次取中位数。绿色为该行最低耗时。最后一列为两块流水相对不分块的时延降幅，负值代表更慢。AG 与 MC2 是调用镜像算子的独立基线。未测处留空。</p></section>
<section><h2>跨机通信与内核时间线　<select id=size><option>8192</option><option>2048</option></select> token / 卡　
<select id=chunks><option value=2>两块</option><option value=4>四块</option></select>　
<select id=rep><option value=1>第 2 次</option><option value=0>第 1 次</option><option value=2>第 3 次</option></select></h2>
<p class=note>EP rank 0 单卡图回放，横轴为毫秒。悬停色块可查看事件。仅显示跨机 HCCL 和机内 MegaMoE，空白处可能是量化、路由或数据打包。</p>
<div id=chart></div><p id=stats></p>
<p class=note>时间交集含算子内部等待，不能全部计为节省的时间。四块流水可以有更多重叠，也会增加内核调用数。这里的三个样本独立采集，不参与上表计时。</p></section>
<section><h2>如何阅读结果</h2>
<p>每对同号卡用 AllGather 交换量化输入、缩放系数和路由。两台机器各自用原有 MegaMoE 内核处理本机 192 个专家，使用 ReduceScatter 合并两边结果。共享专家在两边都计算，输出各乘 0.5。两块流水提前发起下一块输入交换，并让上一块回传与本块计算重叠。</p>
<p>AG 是 16 卡 AllGather + 本地分组矩阵乘 + ReduceScatter。MC2 采用 DispatchV2、分组矩阵乘、CombineV2 和共享专家辅助流，按每卡 64 token 的对比范围测试。单层计时不含完整 vLLM 调度、Attention、KV 传输或模型服务开销。</p>
<p>当前 Prefill 以 TP4、每个 DP 最多 8192 token 估算，序列均分后每卡约 2048。更大的点用于压力测试。请按实际路由形状决策。</p></section>
<script>
const runs=DATA, prof=PROF, el=id=>document.getElementById(id);
function render(){
 const d=runs[el('run').value],keys=['ag','mc2','one','serial2','pipe2','serial4','pipe4'];
 let s='<table><tr>'+['每卡 token','AG','MC2','不分块','两块串行','两块流水','四块串行','四块流水','降幅'].map(t=>'<th>'+t+'</th>').join('')+'</tr>';
 for(let [t,m] of Object.entries(d)){
 s+='<tr><td>'+t+'</td>'+keys.map(k=>'<td class="'+(m[k]===Math.min(...Object.values(m))?'win':'')+'">'+(m[k]?(m[k]/el('unit').value).toFixed(3):'')+'</td>').join('')+'<td>'+(m.pipe2?((1-m.pipe2/m.one)*100).toFixed(1)+'%':'')+'</td></tr>';}
 el('table').innerHTML=s+'</table>';
 let arr=['serial','pipe'].map(k=>prof[el('size').value].filter(a=>a.method==k+el('chunks').value&&a.replay==el('rep').value));
 let end=Math.ceil(Math.max(...arr.flat().map(a=>Number(a.end_us)))/1000);
 let svg='<svg viewBox="0 0 1080 286">', stats=[];
 for(let t=0;t<=end;t+=Math.ceil(end/10)){
 let x=140+900*t/end;svg+='<text x="'+x+'" y="22">'+t+'</text><path d="M'+x+' 34v238" stroke="#d7e3ec"/>';}
 arr.forEach((g,i)=>{
 let y=45+i*123,ov=0;
 let name=['串行','流水'][i];
 svg+='<text x="6" y="'+(y+22)+'">'+name+' · HCCL</text><text x="6" y="'+(y+67)+'">'+name+' · MegaMoE</text>';
 for(let a of g){
 let m=a.op==='MegaMoE',ag=a.op.includes('Gather');if(!m&&!a.op.includes('hcom'))continue;
 let x=140+.9*a.start_us/end,w=.9*a.duration_us/end,top=y+(m?45:0);ov+=Number(a.overlap_with_mega_us);
 svg+='<rect x="'+x+'" y="'+top+'" width="'+w+'" height="34" rx="3" fill="'+(m?'#147c6c':ag?'#276ab2':'#8053ac')+'"><title>'+a.op+' '+a.start_us+' – '+a.end_us+' μs</title></rect>';
 if(w>30)svg+='<text style="fill:white" text-anchor="middle" x="'+(x+w/2)+'" y="'+(top+22)+'">'+(m?'MegaMoE':ag?'AG':'RS')+'</text>';}
 stats.push(name+'的 HCCL 与 MegaMoE 时间交集为 <b>'+(ov/1000).toFixed(3)+' ms</b>');});
 el('chart').innerHTML=svg+'</svg>';el('stats').innerHTML=stats.join('，')+'。';}
document.querySelectorAll('select').forEach(e=>e.onchange=render);render();
</script></html>"""
(root/'report.html').write_text(html.replace('DATA',json.dumps([D,R])).replace('PROF',json.dumps(prof)),encoding='utf8')
