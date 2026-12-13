import os,json,glob,time,statistics,sys,gc
from pathlib import Path
import torch, torch_npu as n, torch.distributed as dist
from safetensors import safe_open
import mega_moe as mm
import vllm_ascend.vllm_ascend_C
from torch.nn import functional as F

BF=torch.bfloat16
R=int(os.environ['LOCAL_RANK'])
N=8
def log(*args):
    if R==0: print(*args,flush=True)
def ag(x):
    out=x.new_empty((x.shape[0]*N,*x.shape[1:]))
    dist.all_gather_into_tensor(out,x)
    return out
def nz(w):
    return n.npu_format_cast(w.transpose(-1,-2).contiguous(),29)

def read(d,e):
    ix=json.load(open(d+'/quant_model_weights.safetensors.index.json'))['weight_map']
    handles={}
    def get(name):
        key='layers.10.'+name
        f=ix[key]
        if f not in handles: handles[f]=safe_open(d+'/'+f,framework='pt')
        return handles[f].get_tensor(key)
    def expert(name):
        def one(i):
            p=f'ffn.{name}.w{i}.weight'
            a,b=get(p),get(p+'_scale').view(-1)
            assert a.dtype==torch.int8 and not get(p+'_offset').count_nonzero()
            return a,b
        g,u,w=one(1),one(3),one(2)
        return [torch.cat([g[0],u[0]]),torch.cat([g[1],u[1]]),*w]
    routed=[expert(f'experts.{i}') for i in range(e*R,e*(R+1))]
    def pack(a,b,c,f):
        return (a.npu(),b.to(BF).float().npu()),(c.npu(),f.to(BF).float().npu())
    rw=pack(*(torch.stack(t) for t in zip(*routed)))
    sw=pack(*expert('shared_experts'))
    gate,bias,norm=[get(k).float().clone() for k in ['ffn.gate.weight','ffn.gate.bias','ffn_norm.weight']]
    return rw,sw,gate,bias,norm,get('ffn.gate.bias_vl').clone().npu() if d=='/v41' else None

def inputs(t,H,K,gate,bias,norm):
    gen=torch.Generator().manual_seed(910000+R)
    x=torch.randn(t,H,generator=gen)
    x=(F.normalize(x)*H**0.5*norm).to(BF)
    return x.npu(),(x.float()@gate.T).npu()

def bench(d,sizes):
    cfg=json.load(open(d+'/config.json'))
    cfg=cfg.get('text_config',cfg)
    H,I,E,K,sh,limit,factor=[cfg[k] for k in ['hidden_size','moe_intermediate_size','n_routed_experts','num_experts_per_tok','n_shared_experts','swiglu_limit','routed_scaling_factor']]
    e=E//N
    assert sh==1 and E==e*N and cfg['scoring_func']=='sqrtsoftplus'
    log('CONFIG',d,H,I,E,K,sh,limit,factor)
    rw,sw,gate,bias,norm,vision=read(d,e)
    ma=mm.transform_weights_for_mega_moe(*rw)
    ms=mm.transform_weights_for_mega_moe(*sw)
    w1,w2=nz(rw[0][0]),nz(rw[1][0])
    s1,s2=rw[0][1],rw[1][1].to(BF)
    v1,v2=nz(sw[0][0]),nz(sw[1][0])
    u1,u2=sw[0][1].to(BF),sw[1][1].to(BF)
    del rw,sw
    dist.barrier()
    buf=mm.SymmBuffer(dist.group.WORLD,E,max(sizes),K,H,I,sh)
    log('BUFFER',buf.num_bytes)
    emap=torch.full((E,),-1,dtype=torch.int32,device='npu')
    emap[R*e:(R+1)*e]=torch.arange(e,dtype=torch.int32,device='npu')
    correction=bias.npu()
    def select(logits,tids):
        weights,which,_=torch.ops._C_ascend.moe_gating_top_k_hash(
            x=logits,k=K,bias=correction,input_ids=tids,tid2eid=None,k_group=1,group_count=1,
            routed_scaling_factor=1.,eps=1e-20,group_select_mode=1,renorm=0,norm_type=2,
            out_flag=False,bias_vl=vision,image_sentinel_lo=129257,image_sentinel_count=5)
        return weights.float(),which.int()
    for t in sizes:
        x,logits=inputs(t,H,K,gate,bias,norm)
        tids=torch.ones(t,dtype=torch.long,device='npu') if vision is not None else None
        p,idx=select(logits,tids)
        pa,ia=select(ag(logits),ag(tids) if tids is not None else None)
        assert torch.equal(ag(idx),ia) and torch.allclose(ag(p),pa,atol=1e-5)
        assert (p.sum(1)-1).abs().max().item()<1e-4
        out=torch.empty_like(x)
        def mega():
            q,s=n.npu_dynamic_quant(x)
            p,local_ids=select(logits,tids)
            buf.x[:t].copy_(q)
            buf.x_sf[:t].copy_(s)
            buf.topk_idx[:t].copy_(local_ids.long())
            buf.topk_weights[:t].copy_(p)
            mm.w8a8_mega_moe(out,*ma,buf,*ms,activation_clamp=limit,routed_scaling_factor=factor)
            return out
        def baseline():
            q,s=n.npu_dynamic_quant(x)
            xg=ag(q)
            lg=ag(logits)
            sg=ag(s)
            pg,ig=select(lg,ag(tids) if tids is not None else None)
            mask=emap[ig]!=-1
            weights=pg*mask
            z,row,counts,sc=n.npu_moe_init_routing_v2(xg,ig,scale=sg,active_num=N*t*K,
                expert_num=E,expert_tokens_num_type=1,expert_tokens_num_flag=True,
                active_expert_range=[R*e,(R+1)*e],quant_mode=-1)
            counts=counts.long()
            a,b,_=torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz(
                x=z,weight=w1,group_list=counts.cumsum(0),weight_scale=s1,
                x_scale=sc,bias=None,swiglu_limit=limit)
            y=n.npu_grouped_matmul(x=[a],weight=[w2],scale=[s2],bias=None,per_token_scale=[b],
                split_item=2,group_list_type=1,group_type=0,group_list=counts,output_dtype=BF)[0]
            y=n.npu_moe_token_unpermute(permuted_tokens=y,sorted_indices=row.abs(),probs=weights.to(BF))
            r=torch.empty_like(x)
            dist.reduce_scatter_tensor(r,y)
            h=n.npu_quant_matmul(q,v1,u1,pertoken_scale=s,output_dtype=BF)
            g,u=h.chunk(2,-1)
            g.clamp_(max=limit)
            u.clamp_(-limit,limit)
            h=n.npu_swiglu(h)
            h,hs=n.npu_dynamic_quant(h)
            shared=n.npu_quant_matmul(h,v2,u2,pertoken_scale=hs,output_dtype=BF)
            return shared.add(r,alpha=factor)
        log('CHECK',t)
        yb=baseline()
        torch.npu.synchronize()
        log('baseline ready')
        ym=mega()
        torch.npu.synchronize()
        def compare(a,b):
            a,b=a.float().flatten(),b.float().flatten()
            return (a-b).norm()/b.norm(),F.cosine_similarity(a,b,dim=0)
        l2,cos=compare(ym,yb)
        histogram=torch.bincount(ag(idx).cpu().flatten().long(),minlength=E)
        counts=buf.expert_recv_count.cpu().sum(0)
        assert torch.equal(counts,histogram[R*e:(R+1)*e])
        received=counts.sum().item()
        checks=ag(torch.stack([l2,cos,l2.new_tensor(received)]).view(1,-1)).cpu()
        log('MATCH',t,checks.tolist())
        assert torch.isfinite(checks).all() and checks[:,2].sum().item()==N*t*K
        assert checks[:,0].max().item()<0.035 and checks[:,1].min().item()>0.999
        # Isolate graph execution from Python dispatch, compilation and data preparation.
        def capture(fn,ref):
            for _ in range(3): fn()
            torch.npu.synchronize()
            dist.barrier()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=torch.npu.current_stream()):
                z=fn()
            z.fill_(float('nan'))
            for _ in range(4): graph.replay()
            torch.npu.synchronize()
            err=compare(z,ref)[0]
            err=ag(err.reshape(1)).max().item()
            log('REPLAY_CHECK',fn.__name__,t,err)
            assert err<0.005
            return graph,z
        ga,za=capture(mega,ym.clone())
        gb,zb=capture(baseline,yb)
        flush=torch.empty(336*1024*1024,dtype=torch.uint8,device='npu')
        sync=torch.zeros(1,device='npu')
        samples=[[],[]]
        for block in range(4):
            for which in ([0,1] if block%2==0 else [1,0]):
                graph=[ga,gb][which]
                events=[(torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)) for _ in range(6)]
                for start,end in events:
                    flush.zero_()
                    dist.all_reduce(sync)
                    start.record()
                    graph.replay()
                    end.record()
                torch.npu.synchronize()
                samples[which].extend(start.elapsed_time(end)*1000 for start,end in events[1:])
        timing=ag(torch.tensor(samples,device='npu').unsqueeze(0)).cpu()
        assert timing.min().item()>0
        slow=timing.max(dim=0).values
        us=[statistics.median(a.tolist()) for a in slow]
        log('RESULT',json.dumps(dict(model=d,t=t,H=H,I=I,E=E,K=K,mega=us[0],ascend=us[1],ratio=us[1]/us[0],
            checks=checks.tolist(),rank_us=timing.tolist())))
        del ga,gb,za,zb,flush,graph,events
        gc.collect()
    dist.barrier()
    buf.destroy()
    torch.npu.synchronize()
    dist.barrier()

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.npu.set_device(R)
    torch.npu.config.allow_internal_format=True
    dist.init_process_group('hccl',device_id=torch.device('npu',R))
    log('torch',torch.__version__,n.__version__,torch.npu.get_device_name(),dist.get_world_size())
    assert dist.get_world_size()==8
    with torch.inference_mode():
        for d in sys.argv[1].split(','):
            with torch.npu.stream(torch.npu.Stream()):
                bench(d,list(map(int,sys.argv[2:])))
            gc.collect()
            torch.npu.empty_cache()
    dist.destroy_process_group()
    log('DONE')

